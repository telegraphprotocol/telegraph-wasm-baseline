package runtime

import (
	"context"
	"sync"
	"time"

	"github.com/rs/zerolog/log"
)

type budgetClockKey struct{}

// budgetClock is an evaluation's time budget that stands still while any of its scores waits (in
// the lane queue or in the slot line), so standing in line never costs the candidate its time.
//
// ponytail: it stands still while ANY score waits, even if others of the same evaluation are
// running. A running score is still cut off by ADAPTER_SCORE_TIMEOUT, so the evaluation can only
// stretch for as long as the lines are long. Count only idle time if that stops being true.
type budgetClock struct {
	mu       sync.Mutex
	budget   time.Duration
	left     time.Duration
	since    time.Time // start of the running stretch (valid while paused == 0)
	pausedAt time.Time // start of the waiting stretch (valid while paused > 0)
	ran      time.Duration
	waited   time.Duration
	paused   int
	gen      uint64 // numbers the alarm: a ring of an older alarm is ignored
	timer    *time.Timer
	fired    bool // the budget ran out (mu)
	done     chan struct{}
	finish   sync.Once
}

// budgetCtx is a context that ends when the budget runs out, the caller cancels, or the parent
// ends. It has its own done channel and does not embed a context.WithCancel, so a context
// derived from it (context.WithTimeout, WithCancel) follows our Err and sees a spent budget as
// context.DeadlineExceeded, like context.WithTimeout, and a cancel as context.Canceled.
type budgetCtx struct {
	parent context.Context
	c      *budgetClock
}

func (b budgetCtx) Done() <-chan struct{} { return b.c.done }

func (b budgetCtx) Err() error {
	select {
	case <-b.c.done:
	default:
		return nil
	}
	b.c.mu.Lock()
	fired := b.c.fired
	b.c.mu.Unlock()
	if fired {
		return context.DeadlineExceeded
	}
	if err := b.parent.Err(); err != nil {
		return err
	}
	return context.Canceled
}

func (b budgetCtx) Value(key any) any {
	if _, ok := key.(budgetClockKey); ok {
		return b.c
	}
	return b.parent.Value(key)
}

// Deadline is when the budget ends if nothing waits from now on (while something waits, that
// moves out). An earlier deadline of the parent wins.
func (b budgetCtx) Deadline() (time.Time, bool) {
	b.c.mu.Lock()
	dl := time.Now().Add(b.c.left)
	if b.c.paused == 0 {
		dl = b.c.since.Add(b.c.left)
	}
	b.c.mu.Unlock()
	if pd, ok := b.parent.Deadline(); ok && pd.Before(dl) {
		return pd, true
	}
	return dl, true
}

// WithBudgetClock is context.WithTimeout for an evaluation, except that the time a score
// spends waiting for a lane or a slot is not counted: the budget is for work, not for the queue.
func WithBudgetClock(parent context.Context, budget time.Duration) (context.Context, context.CancelFunc) {
	c := &budgetClock{budget: budget, left: budget, since: time.Now(), done: make(chan struct{})}
	c.arm()
	go func() { // the parent ending ends the evaluation
		select {
		case <-parent.Done():
			c.end()
		case <-c.done:
		}
	}()
	return budgetCtx{parent: parent, c: c}, func() {
		c.end()
		c.mu.Lock()
		if c.timer != nil {
			c.timer.Stop()
		}
		c.gen++
		c.mu.Unlock()
	}
}

// end closes the context. It is safe to call more than once.
func (c *budgetClock) end() { c.finish.Do(func() { close(c.done) }) }

func (c *budgetClock) over() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// arm sets a new alarm for the time left. Called with mu held (or before the clock is shared).
func (c *budgetClock) arm() {
	c.gen++
	g := c.gen
	c.timer = time.AfterFunc(c.left, func() { c.fire(g) })
}

func (c *budgetClock) fire(g uint64) {
	c.mu.Lock()
	if g != c.gen || c.paused > 0 || c.fired || c.over() {
		c.mu.Unlock()
		return
	}
	c.fired = true
	c.ran += time.Since(c.since)
	c.since = time.Now()
	ran, waited := c.ran, c.waited
	c.mu.Unlock()
	log.Warn().Dur("budget", c.budget).Dur("running", ran).Dur("waiting_not_counted", waited).
		Msg("[eval_clock] the evaluation used its whole running-time budget (time spent waiting in the lane queue or the slot line is not counted)")
	c.end()
}

// BudgetUsed reports how long the evaluation clock in ctx has run and how long it stood still.
func BudgetUsed(ctx context.Context) (ran, waited time.Duration, ok bool) {
	c, _ := ctx.Value(budgetClockKey{}).(*budgetClock)
	if c == nil {
		return 0, 0, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	ran, waited = c.ran, c.waited
	switch {
	case c.fired:
		// the final running stretch was added when the alarm rang
	case c.paused == 0:
		ran += time.Since(c.since)
	default:
		waited += time.Since(c.pausedAt)
	}
	return ran, waited, true
}

// pauseBudgetClock stops the evaluation clock in ctx until the returned func is called. Without
// a clock in ctx it does nothing.
func pauseBudgetClock(ctx context.Context) func() {
	c, _ := ctx.Value(budgetClockKey{}).(*budgetClock)
	if c == nil {
		return func() { /* no evaluation clock to stop */ }
	}
	c.mu.Lock()
	if c.paused == 0 {
		now := time.Now()
		spent := now.Sub(c.since)
		c.ran += spent
		c.left -= spent
		c.pausedAt = now
		c.gen++ // a ring of the alarm switched off now is ignored
		if c.timer != nil {
			c.timer.Stop()
		}
	}
	c.paused++
	c.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			c.mu.Lock()
			defer c.mu.Unlock()
			c.paused--
			if c.paused == 0 {
				now := time.Now()
				c.waited += now.Sub(c.pausedAt)
				c.since = now
				if !c.fired && !c.over() { // a cancelled or finished evaluation stays so
					c.arm() // zero or less fires at once
				}
			}
		})
	}
}
