package runtime

import (
	"context"
	"testing"
	"time"
)

// loopingWasm is a hand-assembled module whose `alloc` never returns:
// its body is `loop br 0`. It exports the three functions New requires plus a
// memory, so it loads like any other candidate — and then hangs on first use.
//
// This is the shape that took the node down. A real fixture is not possible
// here: no toolchain in this repo emits a deliberately non-terminating module,
// and the whole point is that the bytes are hostile.
var loopingWasm = []byte{
	0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version

	// Type section: (i32)->i32, (i32,i32)->(), ()->()
	0x01, 0x0e, 0x03,
	0x60, 0x01, 0x7f, 0x01, 0x7f,
	0x60, 0x02, 0x7f, 0x7f, 0x00,
	0x60, 0x00, 0x00,

	// Function section: three funcs using types 0,1,2
	0x03, 0x04, 0x03, 0x00, 0x01, 0x02,

	// Memory section: one memory, min 1 page
	0x05, 0x03, 0x01, 0x00, 0x01,

	// Export section: memory, alloc, dealloc, rank_answer
	0x07, 0x2a, 0x04,
	0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0x00,
	0x05, 'a', 'l', 'l', 'o', 'c', 0x00, 0x00,
	0x07, 'd', 'e', 'a', 'l', 'l', 'o', 'c', 0x00, 0x01,
	0x0b, 'r', 'a', 'n', 'k', '_', 'a', 'n', 's', 'w', 'e', 'r', 0x00, 0x02,

	// Code section
	0x0a, 0x10, 0x03,
	// alloc: loop { br 0 } — never returns
	0x08, 0x00, 0x03, 0x40, 0x0c, 0x00, 0x0b, 0x00, 0x0b,
	0x02, 0x00, 0x0b, // dealloc: nop
	0x02, 0x00, 0x0b, // rank_answer: nop
}

// TestNewInterruptibleTerminatesLoopingModule is the regression test for the
// node freeze.
//
// A module that never returns pins its OS thread — Go cannot async-preempt
// runtime-generated machine code — so the next GC stop-the-world blocks behind
// it and the entire process stops answering, API and pprof included. A context
// deadline does not help by itself: wazero only checks the context mid-run when
// the runtime is built for it.
//
// The call must come back around the deadline. If this test hangs instead of
// failing, that IS the bug.
func TestNewInterruptibleTerminatesLoopingModule(t *testing.T) {
	rt, err := NewInterruptible(context.Background(), loopingWasm)
	if err != nil {
		t.Fatalf("loading the looping module failed: %v", err)
	}
	defer rt.Close(context.Background()) //nolint:errcheck

	const budget = 2 * time.Second
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()

	done := make(chan error, 1)
	go func() {
		// RankAnswer writes its arguments first, so this enters the looping
		// alloc. Deliberately NOT an already-expired context: that would be
		// caught by wazero's call-entry guard and would prove nothing about
		// interrupting a call already in flight, which is the actual fix.
		_, err := rt.RankAnswer(ctx, "q", "ground truth", "an answer")
		done <- err
	}()

	select {
	case err := <-done:
		if err == nil {
			t.Fatal("a module that loops forever returned success")
		}
	case <-time.After(budget * 4):
		// Not t.Fatal from here — the goroutine is wedged on a thread that
		// will never come back, so say so clearly and let the suite fail.
		t.Fatal("call did not return after 4x its deadline — execution is not " +
			"interruptible, so a looping module will pin an OS thread and freeze the process")
	}
}
