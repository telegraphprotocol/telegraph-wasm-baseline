package runtime

import (
	"context"
	"errors"
	"testing"
	"time"
)

// When every resident adapter is mid-score and the cache bound is full, a new adapter must
// wait for one to finish (bounded by the per-call timeout), not load over the bound. Before
// this it loaded anyway.

func roomFixture(t *testing.T, cacheMax int) (*Foundation, *foundationEnv, [2]*LoRARuntime) {
	t.Helper()
	cfg := fixtureConfig(t)
	cfg.DeltaCacheMax = cacheMax
	f := loadFoundationWith(t, cfg)
	pkgs := syntheticDeltas(t, 2)
	var rts [2]*LoRARuntime
	for i := range rts {
		rts[i] = newRT(t, f, pkgs[i], ClassJudgment)
	}
	f.mu.Lock()
	env := f.env
	f.mu.Unlock()
	if env == nil {
		t.Fatal("no live environment")
	}
	return f, env, rts
}

type acquired struct {
	h   uint32
	err error
}

func acquireAsync(f *Foundation, ctx context.Context, env *foundationEnv, rt *LoRARuntime) <-chan acquired {
	ch := make(chan acquired, 1)
	go func() {
		h, err := f.acquireAdapter(ctx, env, rt)
		ch <- acquired{h, err}
	}()
	return ch
}

func TestFoundation_NewAdapterWaitsForAnInUseOne(t *testing.T) {
	f, env, rts := roomFixture(t, 1)
	ctx := context.Background()

	if _, err := f.acquireAdapter(ctx, env, rts[0]); err != nil { // adapter 0 is now mid-score
		t.Fatal(err)
	}
	second := acquireAsync(f, ctx, env, rts[1])
	select {
	case r := <-second:
		t.Fatalf("adapter 1 loaded while adapter 0 was still scoring and the bound was 1 (err=%v)", r.err)
	case <-time.After(400 * time.Millisecond):
	}
	if st := f.CacheStats(); st.Resident != 1 {
		t.Fatalf("while waiting, %d adapters resident, want 1", st.Resident)
	}

	f.releaseAdapter(env, rts[0].hash) // adapter 0's score ends
	select {
	case r := <-second:
		if r.err != nil {
			t.Fatalf("adapter 1 after the release: %v", r.err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("adapter 1 still waiting after adapter 0 was released")
	}
	f.releaseAdapter(env, rts[1].hash)
	if st := f.CacheStats(); st.Resident != 1 || st.Evictions == 0 {
		t.Fatalf("after the swap: resident %d evictions %d, want 1 and >0", st.Resident, st.Evictions)
	}
}

// No release within the per-call timeout: the wait ends with ErrAdapterBudgetUnavailable, which
// is the node being busy and must never read as the adapter's own failure.
func TestFoundation_WaitForRoomTimesOutAsBusyNotAdapterFault(t *testing.T) {
	f, env, rts := roomFixture(t, 1)
	ctx := context.Background()
	if _, err := f.acquireAdapter(ctx, env, rts[0]); err != nil {
		t.Fatal(err)
	}
	waitCtx, cancel := context.WithTimeout(ctx, 300*time.Millisecond) // the caller's clock, the only limit on a wait
	defer cancel()
	start := time.Now()
	_, err := f.acquireAdapter(waitCtx, env, rts[1])
	if !errors.Is(err, ErrAdapterBudgetUnavailable) || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("timed-out wait: %v", err)
	}
	if errors.Is(err, ErrFloatGuest) {
		t.Fatalf("a busy node must not look like the adapter failing: %v", err)
	}
	if d := time.Since(start); d < 250*time.Millisecond || d > 5*time.Second {
		t.Fatalf("waited %v, want about 300ms", d)
	}
	if st := f.CacheStats(); st.Resident != 1 {
		t.Fatalf("a timed-out wait left %d resident, want 1", st.Resident)
	}

	f.releaseAdapter(env, rts[0].hash) // once room opens the same adapter loads
	if _, err := f.acquireAdapter(ctx, env, rts[1]); err != nil {
		t.Fatalf("after the release: %v", err)
	}
	f.releaseAdapter(env, rts[1].hash)
}

func TestFoundation_WaitForRoomEndsWithTheCallersContext(t *testing.T) {
	f, env, rts := roomFixture(t, 1)
	if _, err := f.acquireAdapter(context.Background(), env, rts[0]); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	second := acquireAsync(f, ctx, env, rts[1])
	time.Sleep(150 * time.Millisecond)
	cancel()
	select {
	case r := <-second:
		if !errors.Is(r.err, ErrAdapterBudgetUnavailable) || !errors.Is(r.err, context.Canceled) {
			t.Fatalf("cancelled wait: %v", r.err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the wait ignored its context")
	}
	f.releaseAdapter(env, rts[0].hash)
}

// Several adapters waiting at once are all let through, one by one, as scores end.
func TestFoundation_ManyWaitersAllGetThrough(t *testing.T) {
	cfg := fixtureConfig(t)
	cfg.DeltaCacheMax = 1
	f := loadFoundationWith(t, cfg)
	pkgs := syntheticDeltas(t, 6)
	rts := make([]*LoRARuntime, len(pkgs))
	for i := range rts {
		rts[i] = newRT(t, f, pkgs[i], ClassJudgment)
	}
	f.mu.Lock()
	env := f.env
	f.mu.Unlock()
	if _, err := f.acquireAdapter(context.Background(), env, rts[0]); err != nil {
		t.Fatal(err)
	}
	type result struct {
		i   int
		err error
	}
	results := make(chan result, len(rts))
	for i := 1; i < len(rts); i++ {
		go func(i int) {
			_, err := f.acquireAdapter(context.Background(), env, rts[i])
			results <- result{i, err}
		}(i)
	}
	select {
	case r := <-results:
		t.Fatalf("waiter %d got through while the only slot was in use (err=%v)", r.i, r.err)
	case <-time.After(300 * time.Millisecond):
	}
	f.releaseAdapter(env, rts[0].hash)
	// Each waiter that gets through finishes its score, which lets the next one in line.
	for n := 1; n < len(rts); n++ {
		select {
		case r := <-results:
			if r.err != nil {
				t.Fatalf("waiter %d: %v", r.i, r.err)
			}
			f.releaseAdapter(env, rts[r.i].hash)
		case <-time.After(20 * time.Second):
			t.Fatalf("only %d of %d waiters got through", n-1, len(rts)-1)
		}
	}
}

// An adapter larger than the whole bound still loads when nothing is in use (the old
// behaviour): the wait is only for adapters that are really scoring, so it cannot deadlock.
func TestFoundation_OversizeAdapterLoadsAloneWithoutWaiting(t *testing.T) {
	cfg := fixtureConfig(t)
	cfg.DeltaCacheBytes = 1
	f := loadFoundationWith(t, cfg)
	exp := loadExpected(t)
	rt := newRT(t, f, readLoRAFixture(t, fixtureJudgment), ClassJudgment)
	done := make(chan struct{})
	go func() {
		defer close(done)
		scoreBits(t, rt, exp.Inputs[0])
	}()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatal("an oversize adapter waited for room with nothing in use")
	}
}

// Real scoring through the public path while adapters churn on a bound of one: every score
// completes, none fails, and the bits do not depend on who waited.
func TestFoundation_ConcurrentScoresOnABoundOfOne(t *testing.T) {
	cfg := fixtureConfig(t)
	cfg.DeltaCacheMax = 1
	f := loadFoundationWith(t, cfg)
	exp := loadExpected(t)
	pkgs := syntheticDeltas(t, 4)
	rts := make([]*LoRARuntime, len(pkgs))
	want := make([]uint32, len(pkgs))
	for i := range rts {
		rts[i] = newRT(t, f, pkgs[i], ClassJudgment)
		want[i] = scoreBits(t, rts[i], exp.Inputs[0])
	}
	errs := make(chan error, 64)
	for g := 0; g < 8; g++ {
		go func(g int) {
			for k := 0; k < 6; k++ {
				i := (g + k) % len(rts)
				s, err := rts[i].ScoreTokens(context.Background(), exp.Inputs[0])
				if err == nil && s.Bits() != want[i] {
					err = errors.New("score bits changed under contention")
				}
				errs <- err
			}
		}(g)
	}
	for n := 0; n < 8*6; n++ {
		select {
		case err := <-errs:
			if err != nil {
				t.Fatal(err)
			}
		case <-time.After(60 * time.Second):
			t.Fatal("scores stalled: a waiter was never woken")
		}
	}
}
