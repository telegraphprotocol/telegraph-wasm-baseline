package runtime

import (
	"context"
	"errors"
	"testing"
	"time"
)

// An evaluation's time budget stands still while one of its scores waits (in the lane queue or
// in the slot line).

func TestBudgetClock_RunsOutWhenNothingWaits(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), 200*time.Millisecond)
	defer stop()
	select {
	case <-ctx.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("the budget never ran out")
	}
	if !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		t.Fatalf("Err = %v, want the budget reported as a deadline", ctx.Err())
	}
}

func TestBudgetClock_PausedTimeIsNotSpent(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), 300*time.Millisecond)
	defer stop()
	resume := pauseBudgetClock(ctx)
	time.Sleep(900 * time.Millisecond) // three times the budget
	if err := ctx.Err(); err != nil {
		t.Fatalf("the budget ran out while paused: %v", err)
	}
	resumed := time.Now()
	resume()
	select {
	case <-ctx.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("the budget never ran out after resuming")
	}
	if left := time.Since(resumed); left < 200*time.Millisecond {
		t.Fatalf("only %v of the 300ms budget was left after the pause, the wait was charged", left)
	}
}

func TestBudgetClock_StopsAtTheCallersCancel(t *testing.T) {
	parent, cancel := context.WithCancel(context.Background())
	ctx, stop := WithBudgetClock(parent, time.Hour)
	defer stop()
	cancel()
	<-ctx.Done()
	if !errors.Is(ctx.Err(), context.Canceled) {
		t.Fatalf("Err = %v, want Canceled, a shutdown is not a spent budget", ctx.Err())
	}
}

// A ring of an alarm that was already switched off must not end the budget: the pause and the
// resume in between set a new alarm for the time that is left.
func TestBudgetClock_AStaleAlarmIsIgnored(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), time.Hour)
	defer stop()
	c := ctx.Value(budgetClockKey{}).(*budgetClock)
	c.mu.Lock()
	old := c.gen
	c.mu.Unlock()
	pauseBudgetClock(ctx)()
	c.fire(old)
	if err := ctx.Err(); err != nil {
		t.Fatalf("a stale alarm ended the budget: %v", err)
	}
}

// Code that asks the context for its deadline still gets one, and it moves out while the clock
// stands still.
func TestBudgetClock_AnswersWithItsDeadline(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), time.Hour)
	defer stop()
	dl, ok := ctx.Deadline()
	if !ok || time.Until(dl) < 59*time.Minute || time.Until(dl) > time.Hour {
		t.Fatalf("Deadline = %v, %v, want about an hour from now", dl, ok)
	}
	resume := pauseBudgetClock(ctx)
	time.Sleep(100 * time.Millisecond)
	dl2, ok := ctx.Deadline()
	resume()
	if !ok || !dl2.After(dl) {
		t.Fatalf("the deadline did not move out while paused: %v then %v", dl, dl2)
	}
}

func TestBudgetClock_ReportsRunningAndWaitingTime(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), time.Hour)
	defer stop()
	time.Sleep(120 * time.Millisecond)
	resume := pauseBudgetClock(ctx)
	time.Sleep(250 * time.Millisecond)
	resume()
	ran, waited, ok := BudgetUsed(ctx)
	if !ok || ran < 100*time.Millisecond || ran > 220*time.Millisecond || waited < 230*time.Millisecond || waited > 400*time.Millisecond {
		t.Fatalf("BudgetUsed = %v ran, %v waited, %v, want about 120ms and 250ms", ran, waited, ok)
	}
	if _, _, ok := BudgetUsed(context.Background()); ok {
		t.Fatal("a context without a budget clock reported usage")
	}
}

// The real wait: a load stands in the slot line for three times the evaluation budget and
// still has its whole budget when it gets the slot.
func TestFoundation_WaitInTheLineIsNotChargedToTheBudget(t *testing.T) {
	f, env, rts := queueFixture(t, 2)
	if _, err := f.acquireAdapter(context.Background(), env, rts[0]); err != nil {
		t.Fatal(err)
	}
	ctx, stop := WithBudgetClock(context.Background(), 300*time.Millisecond)
	defer stop()
	got := lineUp(f, env, rts[1:], map[int]context.Context{0: ctx})

	time.Sleep(900 * time.Millisecond)
	f.releaseAdapter(env, rts[0].hash)
	select {
	case r := <-got:
		if r.err != nil {
			t.Fatalf("the waiter lost its slot to the clock after standing in line: %v", r.err)
		}
		f.releaseAdapter(env, rts[1].hash)
	case <-time.After(20 * time.Second):
		t.Fatal("the waiter never got through")
	}
	if err := ctx.Err(); err != nil {
		t.Fatalf("the budget was spent while the load stood in line: %v", err)
	}
}

// An evaluation that was cancelled (shutdown, or its own cancel) must stay cancelled: a score
// that was waiting and resumes afterwards must not set the alarm again and turn the cancel into
// a spent budget, which would charge the author for what was a free retry.
func TestBudgetClock_ResumeAfterACancelDoesNotSetTheAlarmAgain(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), 150*time.Millisecond)
	resume := pauseBudgetClock(ctx)
	stop() // the evaluation was cancelled while a score waited
	resume()
	time.Sleep(400 * time.Millisecond) // well past the budget
	if err := ctx.Err(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Err = %v, want Canceled: a cancel is not a spent budget", err)
	}
}

func TestBudgetClock_ACancelledParentIsNotASpentBudget(t *testing.T) {
	parent, cancel := context.WithCancel(context.Background())
	ctx, stop := WithBudgetClock(parent, 150*time.Millisecond)
	defer stop()
	resume := pauseBudgetClock(ctx)
	cancel() // shutdown while a score waits
	resume()
	time.Sleep(400 * time.Millisecond)
	if err := ctx.Err(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Err = %v, want Canceled", err)
	}
}

// The running time reported after the budget fired is the budget, not twice of it.
func TestBudgetClock_RunningTimeIsNotCountedTwiceAfterTheBudgetFired(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), 120*time.Millisecond)
	defer stop()
	<-ctx.Done()
	time.Sleep(300 * time.Millisecond)
	ran, _, ok := BudgetUsed(ctx)
	if !ok || ran > 250*time.Millisecond {
		t.Fatalf("running = %v, want about the 120ms budget", ran)
	}
}

// A context derived from the evaluation context sees a spent budget as a deadline too.
func TestBudgetClock_ADerivedContextSeesTheDeadline(t *testing.T) {
	ctx, stop := WithBudgetClock(context.Background(), 120*time.Millisecond)
	defer stop()
	child, cancel := context.WithTimeout(ctx, time.Hour)
	defer cancel()
	select {
	case <-child.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("the derived context never ended")
	}
	if err := child.Err(); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("derived Err = %v, want DeadlineExceeded", err)
	}
}
