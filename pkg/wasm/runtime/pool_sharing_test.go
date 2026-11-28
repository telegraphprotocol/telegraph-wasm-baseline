package runtime

import (
	"context"
	"os"
	"path/filepath"
	goruntime "runtime"
	"testing"
)

// TestNewPoolCompilesOnce is the regression guard for the memory blowup.
//
// Every pooled instance must live in the pool's single wazero runtime rather
// than carry one of its own. A runtime per instance meant a CompileModule per
// instance, which kept `size` copies of the module's decoded data segments
// resident. On a node running ~45 promoted champions at pool size 4 that was
// 180 compiles and the dominant term in a 9.4GB heap.
//
// Asserting on the shared runtime is deliberate: the thing that actually costs
// memory is the number of compiles, and pointer identity is the only
// deterministic way to observe it from a test.
func TestNewPoolCompilesOnce(t *testing.T) {
	ctx := context.Background()
	const size = 4

	pool, err := NewPool(ctx, testWasmBytes(t), size)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	defer pool.Close(ctx) //nolint:errcheck

	if pool.wrt == nil {
		t.Fatal("pool has no shared wazero runtime")
	}

	held := make([]*Runtime, 0, size)
	for i := 0; i < size; i++ {
		rt, err := pool.Acquire(ctx)
		if err != nil {
			t.Fatalf("Acquire %d: %v", i, err)
		}
		held = append(held, rt)
	}

	for i, rt := range held {
		if rt.wrt != pool.wrt {
			t.Errorf("instance %d has its own wazero runtime — the module is being compiled once per pool slot", i)
		}
		if rt.ownsRuntime {
			t.Errorf("instance %d claims ownership of the shared runtime; closing it would tear down its siblings", i)
		}
		if rt.mod == nil || rt.mem == nil {
			t.Errorf("instance %d is missing its module or memory", i)
		}
	}

	// Sharing the compiled artifact must NOT mean sharing an instance: each
	// pooled entry needs its own module (and so its own linear memory), or
	// concurrent scoring calls would trample each other.
	for i := 0; i < len(held); i++ {
		for j := i + 1; j < len(held); j++ {
			if held[i].mod == held[j].mod {
				t.Errorf("instances %d and %d share one module instance — concurrent scoring would not be isolated", i, j)
			}
			if held[i].mem == held[j].mem {
				t.Errorf("instances %d and %d share one linear memory — concurrent scoring would corrupt each other", i, j)
			}
		}
	}

	for _, rt := range held {
		pool.Release(rt)
	}
}

// TestPooledInstancesHaveIsolatedMemory proves the isolation claim above with
// real writes rather than pointer identity: two instances from the same pool
// each write a different string into their own linear memory, and each must
// read back exactly what it wrote.
func TestPooledInstancesHaveIsolatedMemory(t *testing.T) {
	ctx := context.Background()

	pool, err := NewPool(ctx, testWasmBytes(t), 2)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	defer pool.Close(ctx) //nolint:errcheck

	a, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatalf("Acquire a: %v", err)
	}
	defer pool.Release(a)

	b, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatalf("Acquire b: %v", err)
	}
	defer pool.Release(b)

	const strA = "instance-a-instance-a-instance-a"
	const strB = "instance-b-instance-b-instance-b"

	ptrA, sizeA, freeA, err := a.writeStr(ctx, strA)
	if err != nil {
		t.Fatalf("writeStr a: %v", err)
	}
	defer freeA(ctx)

	ptrB, sizeB, freeB, err := b.writeStr(ctx, strB)
	if err != nil {
		t.Fatalf("writeStr b: %v", err)
	}
	defer freeB(ctx)

	gotA, ok := a.mem.Read(ptrA, sizeA)
	if !ok {
		t.Fatal("read back from instance a failed")
	}
	gotB, ok := b.mem.Read(ptrB, sizeB)
	if !ok {
		t.Fatal("read back from instance b failed")
	}

	if string(gotA) != strA {
		t.Errorf("instance a read %q, want %q — memory is not isolated", gotA, strA)
	}
	if string(gotB) != strB {
		t.Errorf("instance b read %q, want %q — memory is not isolated", gotB, strB)
	}
}

// TestPooledInstanceCloseLeavesSiblingsAlive covers the hazard the
// ownsRuntime flag exists for. Pooled instances share one wazero runtime, so
// an instance that closed the runtime along with its own module would take
// every sibling down with it — turning a single superseded instance into a
// dead pool.
func TestPooledInstanceCloseLeavesSiblingsAlive(t *testing.T) {
	ctx := context.Background()

	pool, err := NewPool(ctx, testWasmBytes(t), 2)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}

	a, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatalf("Acquire a: %v", err)
	}
	b, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatalf("Acquire b: %v", err)
	}

	if err := a.Close(ctx); err != nil {
		t.Fatalf("closing instance a: %v", err)
	}

	// b must still be usable: same runtime, untouched module.
	ptr, size, free, err := b.writeStr(ctx, "still alive")
	if err != nil {
		t.Fatalf("sibling instance unusable after another instance closed: %v", err)
	}
	defer free(ctx)

	got, ok := b.mem.Read(ptr, size)
	if !ok || string(got) != "still alive" {
		t.Errorf("sibling read back %q (ok=%v), want %q", got, ok, "still alive")
	}

	pool.Release(a)
	pool.Release(b)
	_ = pool.Close(ctx) //nolint:errcheck // a is already closed; double close is not what this test asserts
}

// TestNewClosesItsOwnRuntime pins the other half of the ownership rule: a
// Runtime from New() has no pool to close its runtime for it, so it must
// release it itself. Asserted by consequence rather than by reading the flag —
// after Close, the module must actually be gone.
func TestNewClosesItsOwnRuntime(t *testing.T) {
	ctx := context.Background()

	rt, err := New(ctx, testWasmBytes(t))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if !rt.ownsRuntime {
		t.Fatal("New() must own its wazero runtime, or Close leaks it")
	}

	if err := rt.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !rt.mod.IsClosed() {
		t.Error("module still open after Close — New()'s runtime was not released")
	}
	if _, _, _, err := rt.writeStr(ctx, "after close"); err == nil {
		t.Error("expected a call on a closed Runtime to fail, but it succeeded")
	}
}

// TestNewPoolRejectsBadWasmWithoutPanic exercises NewPool's failure paths.
// They are not rare: Stage 1 candidate validation runs untrusted, frequently
// malformed WASM through this constructor, so a bad module is a normal event.
//
// Both paths now unwind through the shared runtime — on failure NewPool closes
// wrt, and the deferred compiled.Close(ctx) then runs against an
// already-closed runtime. That ordering must stay panic-free.
func TestNewPoolRejectsBadWasmWithoutPanic(t *testing.T) {
	ctx := context.Background()

	for _, tc := range []struct {
		name  string
		bytes []byte
	}{
		{"garbage", []byte("this is not wasm at all")},
		{"empty", nil},
		{"truncated header", []byte{0x00, 0x61, 0x73, 0x6d}},
		// Valid module, but missing the required exports — fails inside
		// instantiate() rather than at compile, which is the path that runs
		// after the shared runtime already exists.
		{"valid header, no exports", []byte{0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("NewPool panicked instead of returning an error: %v", r)
				}
			}()

			pool, err := NewPool(ctx, tc.bytes, 4)
			if err == nil {
				pool.Close(ctx) //nolint:errcheck
				t.Fatal("expected an error for a malformed module")
			}
		})
	}
}

// TestPoolCloseReleasesCompiledModule is the champion-replacement leak guard.
//
// A champion's pool is replaced on every promotion (Scorer.Promote builds a new
// pool and closes the old one) and dropped on demotion. Now that one runtime
// holds the whole pool's compiled code, Pool.Close is the only thing that frees
// it — so if Close failed to release the shared runtime, every promotion would
// strand a copy of the module and the node would leak its way back to the
// out-of-memory freeze this change fixes, just more slowly.
//
// Repeated create/close cycles must therefore return to roughly the starting
// heap rather than accumulating.
func TestPoolCloseReleasesCompiledModule(t *testing.T) {
	ctx := context.Background()
	// Deliberately the real 24 MB module, not testWasmBytes: that helper prefers
	// a ~50 KB test fixture when one has been built, and against a module that
	// small the budget below is unfalsifiable — the guard would silently pass
	// even with the leak present.
	b := realScoringWasmBytes(t)

	// One warm-up cycle absorbs the one-time costs (wazero engine setup,
	// lazily-built internal tables) that would otherwise look like a leak.
	warm, err := NewPool(ctx, b, 2)
	if err != nil {
		t.Fatalf("NewPool warm-up: %v", err)
	}
	if err := warm.Close(ctx); err != nil {
		t.Fatalf("Close warm-up: %v", err)
	}

	base := heapAllocMB()

	const cycles = 5

	// The closed pools are deliberately kept reachable. Letting them go out of
	// scope would let the GC collect the shared runtime on its own and mask a
	// Close that never released it — which is exactly the regression this test
	// exists to catch. Measured: holding them, a missing wrt.Close strands
	// ~23MB per pool; releasing them, it strands nothing and the test is blind.
	closed := make([]*Pool, 0, cycles)
	for i := 0; i < cycles; i++ {
		p, err := NewPool(ctx, b, 2)
		if err != nil {
			t.Fatalf("NewPool cycle %d: %v", i, err)
		}
		if err := p.Close(ctx); err != nil {
			t.Fatalf("Close cycle %d: %v", i, err)
		}
		closed = append(closed, p)
	}

	growth := heapAllocMB() - base
	goruntime.KeepAlive(closed)
	t.Logf("heap grew %.1f MB over %d create/close cycles", growth, cycles)

	// A single live pool of this module is tens of MB. Leaking even one per
	// cycle would show up far above this budget; the allowance is for GC
	// timing noise, not for a retained compile.
	const budgetMB = 40
	if growth > budgetMB {
		t.Errorf("heap grew %.1f MB over %d create/close cycles (budget %d MB) — "+
			"Pool.Close is not releasing the shared runtime's compiled module, "+
			"so every champion promotion would leak one",
			growth, cycles, budgetMB)
	}
}

// heapAllocMB reports live heap after a GC, for the leak guard above.
func heapAllocMB() float64 {
	goruntime.GC()
	goruntime.GC() // second pass finalises what the first made unreachable
	var m goruntime.MemStats
	goruntime.ReadMemStats(&m)
	return float64(m.HeapAlloc) / (1024 * 1024)
}

// TestSharedRuntimeScoresIdenticallyToOwnRuntime is the requirement guard: this
// change was allowed to reduce memory and nothing else. Scores must be
// unchanged.
//
// It compares the new topology (instances sharing one runtime and one compile)
// against the old one (each instance with its own runtime and its own compile)
// on the same inputs, and requires bit-exact equality — not approximate, since
// any drift at all would mean instances are no longer independent and miner
// rankings could shift depending on which pool slot happened to serve a call.
func TestSharedRuntimeScoresIdenticallyToOwnRuntime(t *testing.T) {
	ctx := context.Background()
	b := testWasmBytes(t)

	cases := []struct{ question, groundTruth, answer string }{
		{"What is the capital of France?", "Paris", "Paris"},
		{"What is the capital of France?", "Paris", "Berlin"},
		{"What is the capital of France?", "Paris", "The capital city of France is Paris."},
		{"Explain photosynthesis.", "Plants convert light into chemical energy.", "Plants turn sunlight into energy."},
		{"Explain photosynthesis.", "Plants convert light into chemical energy.", "The mitochondria is the powerhouse of the cell."},
		{"2+2?", "4", "4"},
	}

	// Old topology: separate runtime per instance, each with its own compile.
	own := make([]*Runtime, 0, 2)
	for i := 0; i < 2; i++ {
		rt, err := New(ctx, b)
		if err != nil {
			t.Fatalf("New %d: %v", i, err)
		}
		defer rt.Close(ctx) //nolint:errcheck
		own = append(own, rt)
	}

	baseline := make([]float32, len(cases))
	for i, c := range cases {
		s, err := own[i%len(own)].RankAnswer(ctx, c.question, c.groundTruth, c.answer)
		if err != nil {
			t.Fatalf("baseline RankAnswer case %d: %v", i, err)
		}
		baseline[i] = s
	}

	// New topology: one runtime, one compile, four instances.
	pool, err := NewPool(ctx, b, 4)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	defer pool.Close(ctx) //nolint:errcheck

	// Every case on every slot: a score must not depend on which instance
	// serves it, which is what a shared runtime could plausibly break.
	for slot := 0; slot < 4; slot++ {
		rt, err := pool.Acquire(ctx)
		if err != nil {
			t.Fatalf("Acquire slot %d: %v", slot, err)
		}
		for i, c := range cases {
			got, err := rt.RankAnswer(ctx, c.question, c.groundTruth, c.answer)
			if err != nil {
				t.Fatalf("pooled RankAnswer slot %d case %d: %v", slot, i, err)
			}
			if got != baseline[i] {
				t.Errorf("slot %d case %d: pooled score %v != own-runtime score %v — sharing a runtime changed scoring",
					slot, i, got, baseline[i])
			}
		}
		pool.Release(rt)
	}
}

// realScoringWasmBytes loads the genuine 24 MB scoring module specifically,
// rather than testWasmBytes' preference for a small test fixture.
//
// Size matters for the leak guard: the budget it asserts is meaningful only
// against a module big enough that a stranded copy shows up. Against the ~50 KB
// test fixture the same assertion passes whether or not the leak is present.
func realScoringWasmBytes(t *testing.T) []byte {
	t.Helper()
	for _, p := range []string{
		filepath.Join("..", "..", "scoring", "scoring.wasm"),
		filepath.Join("..", "..", "..", "pkg", "scoring", "scoring.wasm"),
	} {
		if b, err := os.ReadFile(p); err == nil {
			return b
		}
	}
	if env := os.Getenv("SCORING_WASM_PATH"); env != "" {
		if b, err := os.ReadFile(env); err == nil {
			return b
		}
	}
	t.Skip("pkg/scoring/scoring.wasm not found — the leak guard needs the real module to be meaningful")
	return nil
}
