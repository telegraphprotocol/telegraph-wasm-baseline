//go:build cgo

package runtime

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestFoundation_ScoreTokensBatch_ZeroULP(t *testing.T) {
	exp := loadExpected(t)
	cfg4 := fixtureConfig(t)
	cfg4.Lanes = 4
	f4 := loadFoundationWith(t, cfg4)

	rtJ := newRT(t, f4, readLoRAFixture(t, fixtureJudgment), ClassJudgment)
	rtH := newRT(t, f4, readLoRAFixture(t, fixtureHybrid), ClassHybrid)

	// Reference B=1 scores on 4 lanes.
	singleJ := make([]uint32, len(exp.Inputs))
	singleH := make([]uint32, len(exp.Inputs))
	for i, ids := range exp.Inputs {
		singleJ[i] = scoreBits(t, rtJ, ids)
		singleH[i] = scoreBits(t, rtH, ids)
	}

	// ScoreTokensBatch must match B=1 bit-for-bit (0 ULP).
	batchJ, err := rtJ.ScoreTokensBatch(context.Background(), exp.Inputs)
	if err != nil {
		t.Fatalf("ScoreTokensBatch judgment: %v", err)
	}
	if len(batchJ) != len(exp.Inputs) {
		t.Fatalf("batch len %d, want %d", len(batchJ), len(exp.Inputs))
	}
	for i, s := range batchJ {
		if s.Bits() != singleJ[i] {
			t.Fatalf("judgment batch[%d] = %08x, single = %08x (0 ULP violated)", i, s.Bits(), singleJ[i])
		}
	}

	// ScoreMultiAdapter (including duplicate adapter pointer) must match bit-for-bit (0 ULP).
	multi, err := f4.ScoreMultiAdapter(context.Background(), []*LoRARuntime{rtJ, rtH, rtJ}, exp.Inputs)
	if err != nil {
		t.Fatalf("ScoreMultiAdapter: %v", err)
	}
	if len(multi) != 3 {
		t.Fatalf("multi rows %d, want 3", len(multi))
	}
	for i := range exp.Inputs {
		if multi[0][i].Bits() != singleJ[i] || multi[2][i].Bits() != singleJ[i] {
			t.Fatalf("multi judgment[%d]: %08x / %08x vs %08x", i, multi[0][i].Bits(), multi[2][i].Bits(), singleJ[i])
		}
		if multi[1][i].Bits() != singleH[i] {
			t.Fatalf("multi hybrid[%d]: %08x vs %08x", i, multi[1][i].Bits(), singleH[i])
		}
	}

	// 1-lane batch must match 4-lane batch bit-for-bit (0 ULP).
	cfg1 := fixtureConfig(t)
	cfg1.Lanes = 1
	f1 := loadFoundationWith(t, cfg1)
	rtJ1 := newRT(t, f1, readLoRAFixture(t, fixtureJudgment), ClassJudgment)
	batchJ1, err := rtJ1.ScoreTokensBatch(context.Background(), exp.Inputs)
	if err != nil {
		t.Fatalf("1-lane ScoreTokensBatch: %v", err)
	}
	for i := range exp.Inputs {
		if batchJ1[i].Bits() != singleJ[i] {
			t.Fatalf("1-lane vs 4-lane[%d]: %08x vs %08x", i, batchJ1[i].Bits(), singleJ[i])
		}
	}
}

func TestFoundation_PermanentHashKeyedCache(t *testing.T) {
	f := loadFixtureFoundation(t)
	exp := loadExpected(t)
	pkg := readLoRAFixture(t, fixtureJudgment)

	rt1, err := NewLoRARuntime(context.Background(), f, pkg, ClassJudgment)
	if err != nil {
		t.Fatalf("rt1: %v", err)
	}
	st1 := f.CacheStats()
	if st1.Loads != 1 || st1.Resident != 1 {
		t.Fatalf("after first load: %+v, want Loads=1 Resident=1", st1)
	}

	// Second handle for identical wasm_hash must reuse the resident guest adapter (0 extra OP_LOAD).
	rt2, err := NewLoRARuntime(context.Background(), f, pkg, ClassJudgment)
	if err != nil {
		t.Fatalf("rt2: %v", err)
	}
	st2 := f.CacheStats()
	if st2.Loads != 1 || st2.Resident != 1 {
		t.Fatalf("after second handle for same wasm_hash: %+v, want Loads=1 Resident=1", st2)
	}

	b1 := scoreBits(t, rt1, exp.Inputs[0])
	// Closing rt1 must NOT evict the wasm_hash from the permanent cache.
	if err := rt1.Close(context.Background()); err != nil {
		t.Fatalf("rt1.Close: %v", err)
	}
	stAfterClose := f.CacheStats()
	if stAfterClose.Resident != 1 || stAfterClose.Evictions != 0 {
		t.Fatalf("after rt1.Close: %+v, want Resident=1 Evictions=0", stAfterClose)
	}
	// rt1 is closed, rt2 still scores with 0 extra loads and identical bits.
	if _, err := rt1.ScoreTokens(context.Background(), exp.Inputs[0]); err == nil {
		t.Fatal("closed rt1 must refuse ScoreTokens")
	}
	b2 := scoreBits(t, rt2, exp.Inputs[0])
	if b2 != b1 {
		t.Fatalf("rt2 bits %08x != rt1 bits %08x", b2, b1)
	}
	if st3 := f.CacheStats(); st3.Loads != 1 {
		t.Fatalf("after rt2 score: Loads=%d, want 1", st3.Loads)
	}
	_ = rt2.Close(context.Background())
}

func TestFoundation_LaneWaitTimeoutWrappedAsBudgetUnavailable(t *testing.T) {
	// Simulate a full jobs channel (lane 0 busy) so scoreBatch blocks before <-j.started.
	e := &foundationEnv{
		jobs: make(chan *envJob, 1),
		stop: make(chan struct{}),
	}
	// Pre-fill channel with a dummy job so enqueue blocks until ctx expires.
	e.jobs <- &envJob{done: make(chan envResult, 1), started: make(chan struct{})}

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	res := e.scoreBatch(ctx, 1, [][]int64{{1, 2}}, time.Minute)
	if !errors.Is(res.err, ErrAdapterBudgetUnavailable) {
		t.Fatalf("pre-enqueue ctx timeout err = %v, want ErrAdapterBudgetUnavailable", res.err)
	}
	if errors.Is(res.err, ErrFloatGuest) {
		t.Fatalf("busy lane wait must not look like ErrFloatGuest: %v", res.err)
	}

	// Drain dummy job and test waiting AFTER enqueue but BEFORE <-j.started closes.
	<-e.jobs
	ctx2, cancel2 := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel2()
	res2 := e.scoreBatch(ctx2, 1, [][]int64{{1, 2}}, time.Minute)
	if !errors.Is(res2.err, ErrAdapterBudgetUnavailable) {
		t.Fatalf("post-enqueue pre-start ctx timeout err = %v, want ErrAdapterBudgetUnavailable", res2.err)
	}
	if errors.Is(res2.err, ErrFloatGuest) {
		t.Fatalf("busy lane wait must not look like ErrFloatGuest: %v", res2.err)
	}
}

func TestFoundation_ScoreTokensBatch_EdgeCases(t *testing.T) {
	f := loadFixtureFoundation(t)
	rt := newRT(t, f, readLoRAFixture(t, fixtureJudgment), ClassJudgment)

	if out, err := rt.ScoreTokensBatch(context.Background(), nil); err != nil || len(out) != 0 {
		t.Fatalf("empty batch: out=%v err=%v", out, err)
	}
	if _, err := rt.ScoreTokensBatch(context.Background(), [][]int64{{1, 2}, {}}); err == nil {
		t.Fatal("empty token sequence in batch must fail")
	}
	if _, err := rt.ScoreTokensBatch(context.Background(), [][]int64{{1, -5, 2}}); err == nil {
		t.Fatal("negative token id in batch must fail")
	}
	// Oversized sequence (>512) must truncate identically to ScoreTokens.
	long := make([]int64, 600)
	long[0] = 1
	for i := 1; i < len(long); i++ {
		long[i] = int64((i*13)%1000 + 5)
	}
	s1, err := rt.ScoreTokens(context.Background(), long)
	if err != nil {
		t.Fatalf("ScoreTokens(600): %v", err)
	}
	sb, err := rt.ScoreTokensBatch(context.Background(), [][]int64{long})
	if err != nil {
		t.Fatalf("ScoreTokensBatch(600): %v", err)
	}
	if sb[0].Bits() != s1.Bits() {
		t.Fatalf("truncated batch %08x != single %08x", sb[0].Bits(), s1.Bits())
	}
}

func TestFoundation_MicroBatchPreemptionAndZeroULP(t *testing.T) {
	exp := loadExpected(t)
	cfg := fixtureConfig(t)
	cfg.Lanes = 2
	f := loadFoundationWith(t, cfg)
	// Force small micro-batches so a 16-sequence ranking batch yields between chunks.
	f.maxBatchTokens = 16
	rt := newRT(t, f, readLoRAFixture(t, fixtureJudgment), ClassJudgment)

	seqs := make([][]int64, 16)
	wantBits := make([]uint32, 16)
	for i := range seqs {
		src := exp.Inputs[i%len(exp.Inputs)]
		seqs[i] = src
		wantBits[i] = scoreBits(t, rt, src)
	}
	// Hold the single lane slot briefly, start the large WorkRanking batch and a
	// WorkValidation call, then release so both contend on laneq.
	hold, err := f.laneq.acquireCost(context.Background(), WorkRanking, 1024)
	if err != nil {
		t.Fatal(err)
	}
	rankDone := make(chan struct{})
	var rankScores []ModelScore
	var rankErr error
	go func() {
		defer close(rankDone)
		rankScores, rankErr = rt.ScoreTokensBatch(WithWork(context.Background(), WorkRanking), seqs)
	}()
	time.Sleep(30 * time.Millisecond)

	valDone := make(chan struct{})
	var valScore ModelScore
	var valErr error
	go func() {
		defer close(valDone)
		valScore, valErr = rt.ScoreTokens(WithWork(context.Background(), WorkValidation), exp.Inputs[0])
	}()
	time.Sleep(30 * time.Millisecond)
	hold()

	select {
	case <-valDone:
	case <-rankDone:
		t.Fatal("WorkValidation did not preempt WorkRanking micro-batch backlog")
	case <-time.After(30 * time.Second):
		t.Fatal("timed out waiting for WorkValidation")
	}
	<-rankDone
	if valErr != nil || valScore.Bits() != wantBits[0] {
		t.Fatalf("validation score = %08x err=%v, want %08x", valScore.Bits(), valErr, wantBits[0])
	}
	if rankErr != nil || len(rankScores) != len(seqs) {
		t.Fatalf("ranking batch: len=%d err=%v", len(rankScores), rankErr)
	}
	for i, sc := range rankScores {
		if sc.Bits() != wantBits[i] {
			t.Fatalf("micro-batched ranking[%d] = %08x != %08x (0 ULP violated)", i, sc.Bits(), wantBits[i])
		}
	}
}
