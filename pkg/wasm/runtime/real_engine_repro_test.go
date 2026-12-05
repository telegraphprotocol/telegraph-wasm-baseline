package runtime

import (
	"context"
	"encoding/hex"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/ethereum/go-ethereum/crypto"
)

// Repro for the "guest pointer outside linear memory" rejections (registrations
// 292, 306, 307, 312 on beta3, 2026-11-27..29). These tests use the REAL
// MiniCheck foundation and engine copied from beta3, and the real packages that
// failed, so they only run when both are given:
//
//	REPRO_MODELS  dir holding minicheck-512-675c4647/, engine-7927d9c8/, adapters-512-675c4647/
//	REPRO_PKGS    dir holding <registration id>.safetensors (292 306 307 308 312)
//
// The foundation config is built from the same FOUNDATION_* env the node uses,
// so FOUNDATION_MEMORY_MIB, FOUNDATION_LANES and the delta cache bounds can be
// varied. Never run against the live beta3 box: copy the files to the GPU server.

const (
	reproFoundationHash = "675c4647469e021e184631ad5bf2b68ca518fcdc192100eee439a420a757300c"
	reproEngineHash     = "7927d9c857e575ac21b3f2a7b6d5b2fa0d1af8f2c8dd68ef75078ff56ef9a5e8"
)

func reproTokens(n int) []int64 {
	ids := make([]int64, n)
	for i := range ids {
		ids[i] = int64((i*7 + 3) % 1000)
	}
	return ids
}

func reproPackages(t *testing.T) map[string][]byte {
	t.Helper()
	dir := os.Getenv("REPRO_PKGS")
	if dir == "" {
		t.Skip("REPRO_PKGS not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(files) == 0 {
		t.Skipf("no .safetensors in %s", dir)
	}
	out := map[string][]byte{}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		out[strings.TrimSuffix(filepath.Base(f), ".safetensors")] = b
	}
	return out
}

func sortedKeys(m map[string][]byte) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

// Step 2 of the plan: print what each package looks like, no engine needed, so
// 307 (fails) and 308 (loads) can be diffed by eye.
func TestRepro_PackageHeaders(t *testing.T) {
	pkgs := reproPackages(t)
	for _, id := range sortedKeys(pkgs) {
		b := pkgs[id]
		h, dataStart, err := ParseLoRAHeader(b)
		if err != nil {
			t.Errorf("%s: header does not parse: %v", id, err)
			continue
		}
		var end int64
		odd := 0
		for _, te := range h.Tensors {
			if e := te.Offset + te.Length; e > end {
				end = e
			}
			if te.Offset%4 != 0 {
				odd++
			}
		}
		t.Logf("%s: keccak=%s size=%d dataStart=%d dataEnd=%d trailing=%d tensors=%d unaligned=%d rank=%d alpha=%v class=%s intent=%s targets=%v maxTokens=%d format=%d abi=%s",
			id, hex.EncodeToString(crypto.Keccak256(b))[:12], len(b), dataStart, int64(dataStart)+end,
			int64(len(b))-int64(dataStart)-end, len(h.Tensors), odd, h.Rank, h.Alpha, h.Class, h.Intent,
			h.TargetModules, h.MaxTokens, h.FormatVersion, h.ABI)
		t.Logf("%s: metadata=%v", id, h.Metadata)
	}
}

func loadRealFoundation(t *testing.T) *Foundation {
	t.Helper()
	root := os.Getenv("REPRO_MODELS")
	if root == "" {
		t.Skip("REPRO_MODELS not set")
	}
	tokHash, _, err := SHA256File(filepath.Join(root, "minicheck-512-675c4647", "tokenizer.json"))
	if err != nil {
		t.Skipf("tokenizer missing: %v", err)
	}
	t.Setenv(FoundationModelPathEnv, filepath.Join(root, "minicheck-512-675c4647", "foundation.json"))
	t.Setenv(FoundationModelHashEnv, reproFoundationHash)
	t.Setenv(FoundationModelVersionEnv, "minicheck-deberta-v3-large")
	t.Setenv(FoundationEngineWasmEnv, filepath.Join(root, "engine-7927d9c8", "foundation_engine.wasm"))
	t.Setenv(FoundationEngineHashEnv, reproEngineHash)
	cfg, err := FoundationConfigFromEnv(tokHash)
	if err != nil {
		t.Fatalf("FoundationConfigFromEnv: %v", err)
	}
	t.Logf("foundation config: lanes=%d memoryMiB=%d cacheMax=%d cacheBytes=%d", cfg.Lanes, cfg.MemoryMiB, cfg.DeltaCacheMax, cfg.DeltaCacheBytes)
	f, err := LoadFoundation(context.Background(), cfg)
	if err != nil {
		t.Fatalf("LoadFoundation (real files): %v", err)
	}
	t.Cleanup(func() { f.Close(context.Background()) })
	return f
}

// Step 3: each package alone on a fresh foundation, then scored once. A failure
// that mentions "linear memory" is the reported bug.
func TestRepro_EachPackageAlone(t *testing.T) {
	pkgs := reproPackages(t)
	for _, id := range sortedKeys(pkgs) {
		id := id
		t.Run(id, func(t *testing.T) {
			f := loadRealFoundation(t)
			rt, err := NewLoRARuntime(context.Background(), f, pkgs[id], "")
			if err != nil {
				t.Fatalf("REJECTED at load: %v", err)
			}
			defer rt.Close(context.Background()) //nolint:errcheck
			s, err := rt.ScoreTokens(context.Background(), reproTokens(32))
			if err != nil {
				t.Fatalf("loaded but failed to score: %v", err)
			}
			t.Logf("%s loaded and scored: %+v", id, s)
		})
	}
}

// Leak check: one good package loaded, scored and closed again and again on one
// foundation. If this fails after N rounds, loads leak engine memory and no
// single package is to blame.
func TestRepro_LoadCloseCycles(t *testing.T) {
	pkgs := reproPackages(t)
	b, ok := pkgs["308"]
	if !ok {
		t.Skip("needs 308.safetensors")
	}
	f := loadRealFoundation(t)
	for i := 1; i <= 40; i++ {
		rt, err := NewLoRARuntime(context.Background(), f, b, "")
		if err != nil {
			t.Fatalf("load #%d of the SAME package failed: %v", i, err)
		}
		if _, err := rt.ScoreTokens(context.Background(), reproTokens(32)); err != nil {
			t.Fatalf("score #%d: %v", i, err)
		}
		rt.Close(context.Background()) //nolint:errcheck
	}
	t.Log("40 load/score/close cycles of one package: no failure")
}

// Timing: how long a load and a score really take on the real engine, to judge
// the 5 minute per-call timeout (ADAPTER_SCORE_TIMEOUT).
func TestRepro_Timing(t *testing.T) {
	pkgs := reproPackages(t)
	b, ok := pkgs["308"]
	if !ok {
		t.Skip("needs 308.safetensors")
	}
	f := loadRealFoundation(t)
	for i := 0; i < 3; i++ {
		t0 := time.Now()
		rt, err := NewLoRARuntime(context.Background(), f, b, "")
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("load #%d: %v", i+1, time.Since(t0))
		for _, n := range []int{32, 128, 512} {
			ids := reproTokens(n)
			t1 := time.Now()
			if _, err := rt.ScoreTokens(context.Background(), ids); err != nil {
				t.Fatal(err)
			}
			t.Logf("  score %3d tokens: %v", n, time.Since(t1))
		}
		rt.Close(context.Background()) //nolint:errcheck
	}
}

// Step 5: the node's history. Load every production adapter first (as the node
// holds them), then each reported package on the same foundation.
func TestRepro_AfterProductionAdapters(t *testing.T) {
	pkgs := reproPackages(t)
	f := loadRealFoundation(t)
	prod, _ := filepath.Glob(filepath.Join(os.Getenv("REPRO_MODELS"), "adapters-512-675c4647", "*.safetensors"))
	for _, p := range prod {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		rt, err := NewLoRARuntime(context.Background(), f, b, "")
		if err != nil {
			t.Fatalf("production adapter %s: %v", filepath.Base(p), err)
		}
		if _, err := rt.ScoreTokens(context.Background(), reproTokens(32)); err != nil {
			t.Fatalf("production adapter %s score: %v", filepath.Base(p), err)
		}
		t.Cleanup(func() { rt.Close(context.Background()) })
	}
	t.Logf("%d production adapters resident", len(prod))
	for _, id := range sortedKeys(pkgs) {
		rt, err := NewLoRARuntime(context.Background(), f, pkgs[id], "")
		if err != nil {
			t.Errorf("%s REJECTED after production adapters: %v", id, err)
			continue
		}
		t.Logf("%s loaded after production adapters", id)
		rt.Close(context.Background()) //nolint:errcheck
	}
}
