package runtime

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/rs/zerolog/log"
)

// WorkClass is the kind of work a score belongs to. Callers tag their context with WithWork so
// the lane queue can give each kind its guaranteed share of the engine lanes.
type WorkClass int

const (
	WorkOther      WorkClass = iota // untagged: no share of its own, only borrows idle lanes
	WorkRanking                     // epoch ranking of miners
	WorkEvaluation                  // adapter registration evaluation (the evaluation workers)
	WorkValidation                  // miner validation and spot checks
	workClasses
)

var workNames = [workClasses]string{WorkOther: "other", WorkRanking: "ranking", WorkEvaluation: "evaluation", WorkValidation: "validation"}

func (c WorkClass) String() string {
	if c < 0 || c >= workClasses {
		return workNames[WorkOther]
	}
	return workNames[c]
}

type workClassKey struct{}

// WithWork tags ctx with the kind of work that scores under it. An inner tag wins.
func WithWork(ctx context.Context, c WorkClass) context.Context {
	return context.WithValue(ctx, workClassKey{}, c)
}

func workOf(ctx context.Context) WorkClass {
	if c, ok := ctx.Value(workClassKey{}).(WorkClass); ok {
		return c
	}
	return WorkOther
}

// laneQueue hands out the engine lanes: at most `size` scores compute at once, so at most
// `size` adapters are pinned. A score waits here first and takes its adapter slot only once it
// holds a lane. Waiting has no limit of its own: it ends with the caller's context.
//
// Order: when a lane frees, the oldest waiter whose kind of work is below its guaranteed share
// goes first; with none, the oldest waiter goes. An idle share is lent to whoever waits, and a
// borrowed lane comes back when that score ends (no score is cut short for it).
//
// ponytail: no limit on the queue length or the wait, and authors are not told their position.
// Under sustained overload the wait grows without bound. Add a bounded queue or a position
// report if that becomes a problem.
// workWeights sets the relative wall-time share of each work class when the
// engine runs one collaborative batch at a time (size == 1): 50% ranking,
// 25% evaluation, 25% validation, and lowest share for untagged WorkOther.
var workWeights = [workClasses]int64{
	WorkOther:      1,
	WorkRanking:    4,
	WorkEvaluation: 2,
	WorkValidation: 2,
}

const strideNumerator int64 = 4

type laneQueue struct {
	mu      sync.Mutex
	size    int
	inUse   int
	used    [workClasses]int
	reserve [workClasses]int
	pass    [workClasses]int64 // virtual time per class for size == 1 fair-share scheduling
	waiters []*laneWaiter
}

type laneWaiter struct {
	class   WorkClass
	since   time.Time
	granted chan struct{}
	done    bool // granted, under mu
}

func newLaneQueue(lanes int) *laneQueue {
	if lanes < 1 {
		lanes = 1
	}
	q := &laneQueue{size: lanes}
	if lanes >= 4 { // half for ranking, a quarter each for evaluation and validation
		q.reserve[WorkRanking] = lanes / 2
		q.reserve[WorkEvaluation] = lanes / 4
		q.reserve[WorkValidation] = lanes / 4
	}
	return q
}

// acquire waits for a lane with unit cost. The returned release must be called
// once the score is done. While it waits, the evaluation clock in ctx (if any)
// stands still.
func (q *laneQueue) acquire(ctx context.Context, class WorkClass) (func(), error) {
	return q.acquireCost(ctx, class, 1)
}

// acquireCost waits for a lane and accounts `cost` (e.g. token count) toward
// class's virtual time when size == 1 so short validation calls get true
// wall-time fair share against larger ranking/evaluation micro-batches.
func (q *laneQueue) acquireCost(ctx context.Context, class WorkClass, cost int) (func(), error) {
	if class < 0 || class >= workClasses {
		class = WorkOther
	}
	if cost < 1 {
		cost = 1
	}
	q.mu.Lock()
	if q.size == 1 {
		q.catchUpPassLocked(class)
	}
	if q.inUse < q.size && len(q.waiters) == 0 {
		q.grantLocked(class)
		q.mu.Unlock()
		return q.releaser(class, cost), nil
	}
	w := &laneWaiter{class: class, since: time.Now(), granted: make(chan struct{})}
	q.waiters = append(q.waiters, w)
	ahead, running := len(q.waiters)-1, q.used
	q.mu.Unlock()

	resumeClock := pauseBudgetClock(ctx)
	defer resumeClock()
	log.Debug().Str("work", class.String()).Int("ahead", ahead).Int("lanes", q.size).
		Int("running_ranking", running[WorkRanking]).Int("running_evaluation", running[WorkEvaluation]).
		Int("running_validation", running[WorkValidation]).Int("running_other", running[WorkOther]).
		Msg("[lanes] every lane is busy: the score waits in the lane queue")
	select {
	case <-w.granted:
		if waited := time.Since(w.since); waited >= laneWaitLogMin {
			log.Info().Str("work", class.String()).Dur("waited", waited).Msg("[lanes] the score got its lane after waiting in the lane queue")
		}
		return q.releaser(class, cost), nil
	case <-ctx.Done():
	}
	q.mu.Lock()
	if w.done { // granted at the same moment: give the lane back
		q.mu.Unlock()
		q.releaser(class, 0)()
	} else {
		q.removeLocked(w)
		if q.size == 1 && q.inUse == 0 && len(q.waiters) == 0 {
			q.pass = [workClasses]int64{}
		}
		q.mu.Unlock()
	}
	waited := time.Since(w.since)
	log.Warn().Str("work", class.String()).Dur("waited", waited).Int("lanes", q.size).Err(ctx.Err()).
		Msg("[lanes] the wait for a lane ended before a lane was free: the caller's clock or shutdown ended it, a free retry, never the adapter's fault")
	return nil, fmt.Errorf("%w: no free scoring lane for %s work after %s, all %d lanes busy: %w",
		ErrAdapterBudgetUnavailable, class, waited.Round(time.Millisecond), q.size, ctx.Err())
}

// laneWaitLogMin is the wait from which a lane wait is logged when it ends well.
const laneWaitLogMin = 5 * time.Second

func (q *laneQueue) hasWaiterLocked(class WorkClass) bool {
	for _, w := range q.waiters {
		if w.class == class {
			return true
		}
	}
	return false
}

// catchUpPassLocked initializes an idle class's virtual time to the minimum
// active pass so it neither hoards unbounded burst credit nor starts behind
// long-running classes.
func (q *laneQueue) catchUpPassLocked(class WorkClass) {
	if q.used[class] > 0 || q.hasWaiterLocked(class) {
		return
	}
	found := false
	var minPass int64
	for c := WorkClass(0); c < workClasses; c++ {
		if q.used[c] > 0 || q.hasWaiterLocked(c) {
			if !found || q.pass[c] < minPass {
				minPass = q.pass[c]
				found = true
			}
		}
	}
	if found {
		q.pass[class] = minPass
	}
}

func (q *laneQueue) releaser(class WorkClass, cost int) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			q.mu.Lock()
			q.used[class]--
			q.inUse--
			if q.size == 1 && cost > 0 {
				q.pass[class] += int64(cost) * (strideNumerator / workWeights[class])
			}
			q.dispatchLocked()
			if q.size == 1 && q.inUse == 0 && len(q.waiters) == 0 {
				q.pass = [workClasses]int64{}
			}
			q.mu.Unlock()
		})
	}
}

func (q *laneQueue) grantLocked(class WorkClass) {
	q.used[class]++
	q.inUse++
}

func (q *laneQueue) removeLocked(w *laneWaiter) {
	for i, x := range q.waiters {
		if x == w {
			q.waiters = append(q.waiters[:i], q.waiters[i+1:]...)
			return
		}
	}
}

// dispatchLocked gives every free lane to the next waiter in order.
func (q *laneQueue) dispatchLocked() {
	for q.inUse < q.size && len(q.waiters) > 0 {
		pick := 0
		if q.size == 1 {
			bestPass := q.pass[q.waiters[0].class]
			for i := 1; i < len(q.waiters); i++ {
				if p := q.pass[q.waiters[i].class]; p < bestPass {
					bestPass = p
					pick = i
				}
			}
		} else {
			for i, w := range q.waiters {
				if q.used[w.class] < q.reserve[w.class] {
					pick = i
					break
				}
			}
		}
		w := q.waiters[pick]
		q.waiters = append(q.waiters[:pick], q.waiters[pick+1:]...)
		q.grantLocked(w.class)
		w.done = true
		close(w.granted)
	}
}
