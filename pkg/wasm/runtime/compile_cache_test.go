package runtime

import (
	"context"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// smallComparatorFixture is the vendored 52KB comparator module. Small, so the
// test is fast; the property under test (compiled code reused from disk) is
// the same for the foundation engine.
func smallComparatorFixture(t *testing.T) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "test_wasm_comparator", "comparator.wasm"))
	if err != nil {
		t.Skipf("comparator fixture not readable: %v", err)
	}
	return b
}

// cacheEntries lists the regular files under the cache dir with their mtimes.
func cacheEntries(t *testing.T, dir string) map[string]time.Time {
	t.Helper()
	out := map[string]time.Time{}
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		info, ierr := d.Info()
		if ierr != nil {
			return ierr
		}
		out[p] = info.ModTime()
		return nil
	})
	if err != nil {
		t.Fatalf("walk cache dir: %v", err)
	}
	return out
}

// A second load of the same bytes must be served from the compile cache, both
// within the process and after a "restart" (a fresh cache over the same dir).
//
// Proof of a hit, not just a timing hint: wazero writes one file per compiled
// module and rewrites it (new mtime) on every miss. After the second and third
// loads there is still exactly one entry and its mtime has not moved.
func TestCompileCache_SecondLoadHitsDiskCache(t *testing.T) {
	wasmBytes := smallComparatorFixture(t)
	dir := t.TempDir()
	if err := InitCompilationCache(dir); err != nil {
		t.Fatalf("InitCompilationCache: %v", err)
	}
	t.Cleanup(func() { _ = CloseCompilationCache(context.Background()) })
	if got := CompilationCacheDir(); got != dir {
		t.Fatalf("cache dir = %q, want %q", got, dir)
	}
	ctx := context.Background()

	load := func() time.Duration {
		start := time.Now()
		rt, err := NewDeterministic(ctx, wasmBytes)
		if err != nil {
			t.Fatalf("NewDeterministic: %v", err)
		}
		el := time.Since(start)
		if err := rt.Close(ctx); err != nil {
			t.Fatalf("close: %v", err)
		}
		return el
	}

	first := load()
	after1 := cacheEntries(t, dir)
	if len(after1) != 1 {
		t.Fatalf("after the first load the cache holds %d entries, want 1 (compiled code persisted)", len(after1))
	}

	// Ensure a rewrite would be visible as an mtime change.
	time.Sleep(20 * time.Millisecond)
	second := load()
	after2 := cacheEntries(t, dir)
	if len(after2) != 1 {
		t.Fatalf("after the second load the cache holds %d entries, want 1", len(after2))
	}
	for p, m := range after1 {
		if !after2[p].Equal(m) {
			t.Fatalf("cache entry %s was rewritten on the second load (a miss)", p)
		}
	}

	// Restart: a brand-new cache object over the same directory.
	if err := InitCompilationCache(dir); err != nil {
		t.Fatalf("re-init: %v", err)
	}
	time.Sleep(20 * time.Millisecond)
	third := load()
	after3 := cacheEntries(t, dir)
	if len(after3) != 1 {
		t.Fatalf("after a restart the cache holds %d entries, want 1", len(after3))
	}
	for p, m := range after1 {
		if !after3[p].Equal(m) {
			t.Fatalf("cache entry %s was rewritten after a restart (a miss)", p)
		}
	}
	t.Logf("compile cache: first load (compile) %v, second load (cache hit) %v, after restart (cache hit) %v; entries=%d",
		first, second, third, len(after3))
}

// The interruptible build changes codegen, so it must get its OWN cache entry,
// never reuse the plain build's.
func TestCompileCache_InterruptibleIsSeparateEntry(t *testing.T) {
	wasmBytes := smallComparatorFixture(t)
	dir := t.TempDir()
	if err := InitCompilationCache(dir); err != nil {
		t.Fatalf("InitCompilationCache: %v", err)
	}
	t.Cleanup(func() { _ = CloseCompilationCache(context.Background()) })
	ctx := context.Background()

	a, err := NewDeterministic(ctx, wasmBytes)
	if err != nil {
		t.Fatal(err)
	}
	_ = a.Close(ctx)
	b, err := NewDeterministicInterruptible(ctx, wasmBytes)
	if err != nil {
		t.Fatal(err)
	}
	_ = b.Close(ctx)
	if n := len(cacheEntries(t, dir)); n != 2 {
		t.Fatalf("cache entries = %d, want 2 (plain and interruptible are distinct)", n)
	}
}

// An unset dir means an in-memory cache: runtimes still build.
func TestCompileCache_InMemoryWhenUnset(t *testing.T) {
	wasmBytes := smallComparatorFixture(t)
	if err := InitCompilationCache(""); err != nil {
		t.Fatalf("in-memory init: %v", err)
	}
	t.Cleanup(func() { _ = CloseCompilationCache(context.Background()) })
	if CompilationCacheDir() != "" {
		t.Fatal("expected an in-memory cache")
	}
	rt, err := NewDeterministic(context.Background(), wasmBytes)
	if err != nil {
		t.Fatal(err)
	}
	_ = rt.Close(context.Background())
}
