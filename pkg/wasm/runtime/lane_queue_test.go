package runtime

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

// The lane queue: every score waits here for one of the engine lanes before it takes an adapter
// slot, first come first served, with a guaranteed share of the lanes per kind of work.

// takeLane starts one acquire and reports on the returned channel when it holds a lane.
func takeLane(q *laneQueue, ctx context.Context, class WorkClass) <-chan laneGrant {
	out := make(chan laneGrant, 1)
	go func() {
		rel, err := q.acquire(ctx, class)
		out <- laneGrant{rel, err}
	}()
	return out
}

type laneGrant struct {
	release func()
	err     error
}

func mustHold(t *testing.T, ch <-chan laneGrant) func() {
	t.Helper()
	select {
	case g := <-ch:
		if g.err != nil {
			t.Fatalf("acquire: %v", g.err)
		}
		return g.release
	case <-time.After(5 * time.Second):
		t.Fatal("never got a lane")
		return nil
	}
}

func mustWait(t *testing.T, ch <-chan laneGrant, why string) {
	t.Helper()
	select {
	case g := <-ch:
		if g.release != nil {
			g.release()
		}
		t.Fatalf("got a lane but should still be waiting: %s", why)
	case <-time.After(200 * time.Millisecond):
	}
}

func TestLaneQueue_FirstComeFirstServed(t *testing.T) {
	q := newLaneQueue(1)
	first, _ := q.acquire(context.Background(), WorkOther)
	var chans []<-chan laneGrant
	for i := 0; i < 3; i++ {
		chans = append(chans, takeLane(q, context.Background(), WorkOther))
		time.Sleep(60 * time.Millisecond) // a known arrival order
	}
	first()
	for i, ch := range chans {
		rel := mustHold(t, ch)
		for _, later := range chans[i+1:] {
			mustWait(t, later, "an earlier waiter still holds the lane")
		}
		rel()
	}
}

func takeLaneCost(q *laneQueue, ctx context.Context, class WorkClass, cost int) <-chan laneGrant {
	out := make(chan laneGrant, 1)
	go func() {
		rel, err := q.acquireCost(ctx, class, cost)
		out <- laneGrant{rel, err}
	}()
	return out
}

// On a single-slot collaborative engine (size == 1), a newly-arriving
// WorkValidation call must jump ahead of queued WorkRanking/WorkEvaluation
// backlogs at the next micro-batch boundary, and sustained load must divide
// wall-time fairly (~2:1:1 token-weighted) without starving any class.
func TestLaneQueue_SizeOneFairSharePreventsValidationStarvation(t *testing.T) {
	q := newLaneQueue(1)
	runningRank, err := q.acquireCost(context.Background(), WorkRanking, 1024)
	if err != nil {
		t.Fatal(err)
	}
	var queuedRanks []<-chan laneGrant
	for i := 0; i < 4; i++ {
		queuedRanks = append(queuedRanks, takeLaneCost(q, context.Background(), WorkRanking, 1024))
		time.Sleep(15 * time.Millisecond)
	}
	val1 := takeLaneCost(q, context.Background(), WorkValidation, 128)
	time.Sleep(15 * time.Millisecond)
	val2 := takeLaneCost(q, context.Background(), WorkValidation, 128)
	time.Sleep(20 * time.Millisecond)

	// Releasing the running 1024-token ranking micro-batch advances WorkRanking's
	// pass to 1024 while WorkValidation is at 0 -> validation runs immediately.
	runningRank()
	r1 := mustHold(t, val1)
	mustWait(t, queuedRanks[0], "validation should preempt queued ranking backlog")
	r1()
	// After 128 tokens (pass=256 < 1024), the second short validation also runs before ranking.
	r2 := mustHold(t, val2)
	r2()

	for _, ch := range queuedRanks {
		mustHold(t, ch)()
	}

	// Queue drained idle -> virtual passes reset to 0.
	q.mu.Lock()
	for c := WorkClass(0); c < workClasses; c++ {
		if q.pass[c] != 0 {
			q.mu.Unlock()
			t.Fatalf("idle queue did not reset pass[%v] = %d", c, q.pass[c])
		}
	}
	q.mu.Unlock()
}

// A kind of work below its guaranteed share goes before an older waiter of a kind that is
// already above its share.
func TestLaneQueue_ReservedShareGoesFirst(t *testing.T) {
	q := newLaneQueue(4) // ranking 2, evaluation 1, validation 1
	var held []func()
	for i := 0; i < 4; i++ {
		rel, err := q.acquire(context.Background(), WorkValidation) // validation borrows every lane
		if err != nil {
			t.Fatal(err)
		}
		held = append(held, rel)
	}
	oldVal := takeLane(q, context.Background(), WorkValidation)
	time.Sleep(60 * time.Millisecond)
	rank := takeLane(q, context.Background(), WorkRanking)
	time.Sleep(60 * time.Millisecond)

	held[0]()
	rel := mustHold(t, rank)
	mustWait(t, oldVal, "ranking is below its share and goes first")
	rel()
	mustHold(t, oldVal)()
	for _, r := range held[1:] {
		r()
	}
}

func TestLaneQueue_IdleLanesAreLent(t *testing.T) {
	q := newLaneQueue(4)
	var held []func()
	for i := 0; i < 4; i++ {
		rel, err := q.acquire(context.Background(), WorkEvaluation) // 1 guaranteed, 3 lent
		if err != nil {
			t.Fatal(err)
		}
		held = append(held, rel)
	}
	for _, r := range held {
		r()
	}
}

func TestLaneQueue_NoSharesBelowFourLanes(t *testing.T) {
	q := newLaneQueue(2)
	a, _ := q.acquire(context.Background(), WorkValidation)
	b, _ := q.acquire(context.Background(), WorkValidation)
	a()
	b()
}

// A waiter that gives up leaves the line, keeps the busy mark (a free retry, never the
// adapter's fault) and does not lose a lane for anyone else.
func TestLaneQueue_AWaiterThatLeavesKeepsTheBusyMarkAndLosesNoLane(t *testing.T) {
	q := newLaneQueue(1)
	hold, _ := q.acquire(context.Background(), WorkOther)
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	_, err := q.acquire(ctx, WorkOther)
	if !errors.Is(err, ErrAdapterBudgetUnavailable) || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want the busy mark and the caller's deadline", err)
	}
	next := takeLane(q, context.Background(), WorkOther)
	hold()
	mustHold(t, next)()
}

// Standing in the lane queue does not use the evaluation's running-time budget.
func TestLaneQueue_WaitIsNotChargedToTheBudget(t *testing.T) {
	q := newLaneQueue(1)
	hold, _ := q.acquire(context.Background(), WorkOther)
	ctx, stop := WithBudgetClock(context.Background(), 300*time.Millisecond)
	defer stop()
	got := takeLane(q, ctx, WorkEvaluation)
	time.Sleep(900 * time.Millisecond) // three times the budget
	hold()
	rel := mustHold(t, got)
	rel()
	if err := ctx.Err(); err != nil {
		t.Fatalf("the budget was spent while the score stood in the lane queue: %v", err)
	}
}

func TestLaneQueue_NeverMoreRunningThanLanes(t *testing.T) {
	q := newLaneQueue(3)
	var mu sync.Mutex
	running, peak := 0, 0
	var wg sync.WaitGroup
	for i := 0; i < 24; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rel, err := q.acquire(context.Background(), WorkClass(i%4))
			if err != nil {
				t.Error(err)
				return
			}
			mu.Lock()
			running++
			if running > peak {
				peak = running
			}
			mu.Unlock()
			time.Sleep(5 * time.Millisecond)
			mu.Lock()
			running--
			mu.Unlock()
			rel()
		}()
	}
	wg.Wait()
	if peak > 3 {
		t.Fatalf("%d scores held a lane at once, want at most 3", peak)
	}
}

func TestWorkClass_TravelsInTheContext(t *testing.T) {
	if got := workOf(context.Background()); got != WorkOther {
		t.Fatalf("an untagged context is %v, want other", got)
	}
	ctx := WithWork(context.Background(), WorkRanking)
	if got := workOf(ctx); got != WorkRanking {
		t.Fatalf("workOf = %v, want ranking", got)
	}
	if got := workOf(WithWork(ctx, WorkValidation)); got != WorkValidation {
		t.Fatalf("an inner tag must win, got %v", got)
	}
}

// With the lane taken first, no more adapters are pinned than there are lanes. Before, a score
// pinned its adapter and then waited for a lane, so every waiting score held a slot.
func TestFoundation_AtMostLanesAdaptersPinned(t *testing.T) {
	cfg := fixtureConfig(t) // 2 lanes
	f := loadFoundationWith(t, cfg)
	pkgs := syntheticDeltas(t, 8)
	rts := make([]*LoRARuntime, len(pkgs))
	for i := range rts {
		rts[i] = newRT(t, f, pkgs[i], ClassJudgment)
	}
	stop := make(chan struct{})
	peak := make(chan int, 1)
	go func() {
		most := 0
		for {
			select {
			case <-stop:
				peak <- most
				return
			default:
			}
			f.mu.Lock()
			n := 0
			for _, r := range f.adapters {
				if r.pins > 0 {
					n++
				}
			}
			f.mu.Unlock()
			if n > most {
				most = n
			}
			time.Sleep(200 * time.Microsecond)
		}
	}()
	var wg sync.WaitGroup
	for round := 0; round < 4; round++ {
		for _, rt := range rts {
			wg.Add(1)
			go func(rt *LoRARuntime) {
				defer wg.Done()
				ids := []int64{1, 2, 3, 4, 5, 6, 7, 8}
				if _, err := f.score(context.Background(), rt, ids); err != nil {
					t.Error(err)
				}
			}(rt)
		}
	}
	wg.Wait()
	close(stop)
	if got := <-peak; got > cfg.Lanes {
		t.Fatalf("%d adapters were pinned at once with %d lanes", got, cfg.Lanes)
	}
}
