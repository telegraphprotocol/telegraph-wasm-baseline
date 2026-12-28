package runtime

import "time"

// slotLine is the line of adapter loads waiting for a slot in the resident cache, first come
// first served. The front of the line is the only one told when room may have opened. It is
// guarded by Foundation.mu.
type slotLine struct{ turns []*slotTurn }

// slotTurn is one load's place in the line.
type slotTurn struct {
	since time.Time
	wake  chan struct{} // holds one token: look for room now
}

// join puts a new load at the back of the line.
func (l *slotLine) join() *slotTurn {
	t := &slotTurn{since: time.Now(), wake: make(chan struct{}, 1)}
	l.turns = append(l.turns, t)
	return t
}

// mayTake reports whether the load holding t may take a free slot: it is at the front, or
// nobody is waiting. A load that never joined passes t == nil, so it cannot jump a line.
func (l *slotLine) mayTake(t *slotTurn) bool {
	return len(l.turns) == 0 || l.turns[0] == t
}

// ahead is how many loads stand in front of the one at the back.
func (l *slotLine) ahead() int { return len(l.turns) - 1 }

// leave takes t out of the line, if it is in it, and wakes the new front: it may fit too.
func (l *slotLine) leave(t *slotTurn) {
	for i, w := range l.turns {
		if w == t {
			l.turns = append(l.turns[:i], l.turns[i+1:]...)
			l.wakeFront()
			return
		}
	}
}

// wakeFront tells the front of the line that room may have opened.
func (l *slotLine) wakeFront() {
	if len(l.turns) > 0 {
		l.turns[0].poke()
	}
}

// wakeAll tells every waiter to look again (the environment changed or was closed).
func (l *slotLine) wakeAll() {
	for _, t := range l.turns {
		t.poke()
	}
}

func (t *slotTurn) poke() {
	select {
	case t.wake <- struct{}{}:
	default: // a token is already waiting
	}
}
