package runtime

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

// testWasmBytes loads a minimal WASM module for pool tests. It tries the
// compiled test-double module (pkg/wasm/test_wasm, built via
// `cargo build --release --target wasm32-unknown-unknown` — see that
// crate's Cargo.toml) at a couple of likely locations, then falls back to
// the real scoring module if present. If neither is found (e.g. the wasm
// hasn't been built in this environment), the test is skipped rather than
// failed, since building the wasm target is outside the scope of what
// `go test` can do on its own.
func testWasmBytes(t *testing.T) []byte {
	t.Helper()

	candidates := []string{
		filepath.Join("..", "test_wasm", "target", "wasm32-unknown-unknown", "release", "test_wasm.wasm"),
		filepath.Join("..", "..", "wasm", "test_wasm", "target", "wasm32-unknown-unknown", "release", "test_wasm.wasm"),
		filepath.Join("..", "..", "scoring", "scoring.wasm"),
	}

	if envPath := os.Getenv("TEST_WASM_PATH"); envPath != "" {
		candidates = append([]string{envPath}, candidates...)
	}

	for _, path := range candidates {
		b, err := os.ReadFile(path)
		if err == nil {
			return b
		}
	}

	t.Skipf("no test wasm module found (tried %v) — build pkg/wasm/test_wasm or set TEST_WASM_PATH", candidates)
	return nil
}

// TestPoolClose_ConcurrentCheckin reproduces the original deadlock directly:
// a runtime is checked out, Close() is started concurrently (and will block
// until all `size` runtimes are back), and only after Close() has had a
// chance to start draining is the held runtime released via checkin. With
// the old mu+done implementation this hung forever, since Close held p.mu
// for its entire drain loop and checkin needed that same lock to push the
// runtime back. With the fix, checkin is lock-free and Close must complete
// promptly once the outstanding runtime comes back.
func TestPoolClose_ConcurrentCheckin(t *testing.T) {
	ctx := context.Background()
	pool, err := NewPool(ctx, testWasmBytes(t), 2)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}

	rt, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}

	closeDone := make(chan error, 1)
	go func() {
		closeDone <- pool.Close(ctx)
	}()

	// Give Close a real chance to start its drain loop and block on the
	// still-checked-out runtime before we release it — this is the window
	// in which the old implementation deadlocked.
	time.Sleep(100 * time.Millisecond)
	pool.Release(rt)

	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close returned error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close deadlocked waiting for checkin — mutex/done regression")
	}
}

// TestPoolClose_ManyInFlight simulates the Scorer.Promote scenario more
// realistically: several goroutines are actively scoring (checkout →
// simulated work → checkin) when Close() is called on the pool out from
// under them. All in-flight checkins must complete, and Close must return,
// within a bounded time.
func TestPoolClose_ManyInFlight(t *testing.T) {
	ctx := context.Background()
	const poolSize = 4
	pool, err := NewPool(ctx, testWasmBytes(t), poolSize)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}

	var wg sync.WaitGroup
	start := make(chan struct{})

	for i := 0; i < poolSize; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			rt, err := pool.Acquire(ctx)
			if err != nil {
				// Pool may already be closing by the time we get here —
				// that's an acceptable outcome, not a failure, as long as
				// we don't hang.
				return
			}
			time.Sleep(50 * time.Millisecond)
			pool.Release(rt)
		}()
	}

	closeDone := make(chan error, 1)
	go func() {
		<-start
		time.Sleep(10 * time.Millisecond) // let workers grab runtimes first
		closeDone <- pool.Close(ctx)
	}()

	close(start)

	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close returned error: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Close deadlocked with concurrent in-flight checkouts")
	}

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("worker goroutines never finished — checkin likely blocked")
	}
}

// TestPoolClose_Idempotent verifies Close can be called multiple times,
// including concurrently, and always returns the same result without
// hanging or double-closing runtimes.
func TestPoolClose_Idempotent(t *testing.T) {
	ctx := context.Background()
	pool, err := NewPool(ctx, testWasmBytes(t), 2)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}

	var wg sync.WaitGroup
	errs := make([]error, 5)
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			errs[idx] = pool.Close(ctx)
		}(i)
	}

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("concurrent Close calls deadlocked")
	}

	for i, err := range errs {
		if err != nil {
			t.Errorf("Close call %d returned error: %v", i, err)
		}
	}
}

// TestPoolCheckout_AfterClose documents existing (pre-fix, out-of-scope)
// behavior: once the pool is closed, checkout receiving from the now-closed
// channel returns the zero value with a nil error rather than an error —
// this is a latent footgun flagged separately from the deadlock fix, not
// something this test asserts is *correct*, just that it doesn't panic or
// hang so callers aren't surprised by a hang on top of the nil-runtime risk.
func TestPoolCheckout_AfterClose(t *testing.T) {
	ctx := context.Background()
	pool, err := NewPool(ctx, testWasmBytes(t), 1)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}

	if err := pool.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = pool.checkout(ctx) //nolint:errcheck
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("checkout after Close hung instead of returning")
	}
}
