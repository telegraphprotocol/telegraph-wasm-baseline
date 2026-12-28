package runtime

import (
	"context"
	"errors"
	"testing"
	"time"
)

// A new adapter that finds every slot in use lines up first come, first served. Before this,
// all waiters woke at once and the winner was whoever got the lock.

// queueFixture is a bound of one slot with n distinct adapters.
func queueFixture(t *testing.T, n int) (*Foundation, *foundationEnv, []*LoRARuntime) {
	t.Helper()
	cfg := fixtureConfig(t)
	cfg.DeltaCacheMax = 1
	f := loadFoundationWith(t, cfg)
	pkgs := syntheticDeltas(t, n)
	rts := make([]*LoRARuntime, len(pkgs))
	for i := range rts {
		rts[i] = newRT(t, f, pkgs[i], ClassJudgment)
	}
	f.mu.Lock()
	env := f.env
	f.mu.Unlock()
	return f, env, rts
}

// lineUp starts one acquire per runtime, 150ms apart so the arrival order is known, and sends
// each runtime's index on the channel once it holds a slot.
func lineUp(f *Foundation, env *foundationEnv, rts []*LoRARuntime, ctxs map[int]context.Context) <-chan acquiredAt {
	out := make(chan acquiredAt, len(rts))
	for i, rt := range rts {
		ctx := context.Background()
		if c, ok := ctxs[i]; ok {
			ctx = c
		}
		go func(i int, rt *LoRARuntime, ctx context.Context) {
			_, err := f.acquireAdapter(ctx, env, rt)
			out <- acquiredAt{i, err}
		}(i, rt, ctx)
		time.Sleep(150 * time.Millisecond)
	}
	return out
}

type acquiredAt struct {
	i   int
	err error
}

func TestFoundation_WaitersGetASlotInArrivalOrder(t *testing.T) {
	f, env, rts := queueFixture(t, 7)
	if _, err := f.acquireAdapter(context.Background(), env, rts[0]); err != nil {
		t.Fatal(err)
	}
	results := lineUp(f, env, rts[1:], nil) // indexes 0..5 here are adapters 1..6

	f.releaseAdapter(env, rts[0].hash)
	for want := 0; want < 6; want++ {
		select {
		case r := <-results:
			if r.err != nil {
				t.Fatalf("waiter %d: %v", r.i, r.err)
			}
			if r.i != want {
				t.Fatalf("waiter %d got a slot before waiter %d, which arrived first", r.i, want)
			}
			f.releaseAdapter(env, rts[r.i+1].hash)
		case <-time.After(20 * time.Second):
			t.Fatalf("only %d of 6 waiters got through", want)
		}
	}
}

// A waiter that gives up, including the one at the front, must not block the line.
func TestFoundation_AWaiterThatLeavesDoesNotBlockTheLine(t *testing.T) {
	f, env, rts := queueFixture(t, 4)
	if _, err := f.acquireAdapter(context.Background(), env, rts[0]); err != nil {
		t.Fatal(err)
	}
	front, leave := context.WithCancel(context.Background())
	results := lineUp(f, env, rts[1:], map[int]context.Context{0: front}) // the first in line will give up

	leave()
	select {
	case r := <-results:
		if r.i != 0 || !errors.Is(r.err, ErrAdapterBudgetUnavailable) {
			t.Fatalf("the waiter that left: %+v, want waiter 0 with ErrAdapterBudgetUnavailable", r)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the waiter ignored its context")
	}

	f.releaseAdapter(env, rts[0].hash)
	for _, want := range []int{1, 2} {
		select {
		case r := <-results:
			if r.err != nil || r.i != want {
				t.Fatalf("got %+v, want waiter %d through in order", r, want)
			}
			f.releaseAdapter(env, rts[r.i+1].hash)
		case <-time.After(20 * time.Second):
			t.Fatalf("waiter %d never got through after the front waiter left", want)
		}
	}
}

// An adapter that is already resident needs no new slot, so it must not wait behind the line.
func TestFoundation_ResidentAdapterSkipsTheLine(t *testing.T) {
	f, env, rts := queueFixture(t, 3)
	if _, err := f.acquireAdapter(context.Background(), env, rts[0]); err != nil {
		t.Fatal(err)
	}
	waiting := lineUp(f, env, rts[1:2], nil)

	done := make(chan error, 1)
	go func() {
		_, err := f.acquireAdapter(context.Background(), env, rts[0]) // already resident and in use
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("a resident adapter waited behind the line")
	}
	f.releaseAdapter(env, rts[0].hash)
	f.releaseAdapter(env, rts[0].hash)
	select {
	case r := <-waiting:
		if r.err != nil {
			t.Fatal(r.err)
		}
		f.releaseAdapter(env, rts[1].hash)
	case <-time.After(20 * time.Second):
		t.Fatal("the waiter never got through")
	}
}

// The wait in line has no limit of its own: only a score or a load that is running is cut off
// (ADAPTER_SCORE_TIMEOUT), so the line keeps moving. A load that waits longer than that
// timeout must still get its slot when one frees.
func TestFoundation_WaitInTheLineHasNoLimitOfItsOwn(t *testing.T) {
	f, env, rts := queueFixture(t, 2)
	if _, err := f.acquireAdapter(context.Background(), env, rts[0]); err != nil {
		t.Fatal(err)
	}
	t.Setenv(ScoreTimeoutEnv, "300ms")
	got := lineUp(f, env, rts[1:], nil)

	time.Sleep(900 * time.Millisecond) // three times the timeout
	select {
	case r := <-got:
		t.Fatalf("the waiter ended after 1s in line while the slot was still held: %+v", r)
	default:
	}
	f.releaseAdapter(env, rts[0].hash)
	select {
	case r := <-got:
		if r.err != nil {
			t.Fatalf("the waiter that stood in line past the timeout: %v", r.err)
		}
		f.releaseAdapter(env, rts[1].hash)
	case <-time.After(20 * time.Second):
		t.Fatal("the waiter never got through")
	}
}
