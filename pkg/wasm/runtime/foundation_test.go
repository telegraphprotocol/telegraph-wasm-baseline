//go:build cgo

package runtime

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// The tiny Foundation Model fixtures (pkg/wasm/testdata/lora, built by
// tools/minicheck/make_tiny_fixtures.py): a randomly initialised DeBERTa-v2 with the MiniCheck
// architecture at hidden size 8 / 2 layers, exported exactly like the real foundation
// (tiny_foundation/: graph + one weights file + manifest), two lora-v2 packages, the PyTorch
// reference scores (tiny_expected.json), and the engine module built from engines/foundation.
const (
	loraFixtureDir  = "../testdata/lora"
	fixtureTokHash  = "8bfb874b90f3b3ea9481289bf351eef77462f0935f526ea107f53789708cc5d4"
	fixtureJudgment = "tiny_judgment.safetensors"
	fixtureHybrid   = "tiny_hybrid.safetensors"
	fixtureManifest = "tiny_foundation/foundation.json"
)

var updateGolden = flag.Bool("update-golden", false, "rewrite testdata/lora/tiny_golden_bits.json from this engine")

func fixturePath(name string) string { return filepath.Join(loraFixtureDir, name) }

func readLoRAFixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(fixturePath(name))
	if err != nil {
		t.Fatalf("fixture %s missing: %v (tools/minicheck/make_tiny_fixtures.py)", name, err)
	}
	return b
}

// fixtureConfig is the FoundationConfig of the tiny fixtures, hashes computed from the files.
func fixtureConfig(t *testing.T) FoundationConfig {
	t.Helper()
	mh, _, err := SHA256File(fixturePath(fixtureManifest))
	if err != nil {
		t.Fatal(err)
	}
	eh, _, err := SHA256File(fixturePath("foundation_engine.wasm"))
	if err != nil {
		t.Fatal(err)
	}
	return FoundationConfig{ModelPath: fixturePath(fixtureManifest), ModelHash: mh, Version: "tiny-v3",
		EnginePath: fixturePath("foundation_engine.wasm"), EngineHash: eh, Lanes: 2, TokenizerSH: fixtureTokHash,
		MemoryMiB: 256}
}

func loadFoundationWith(t *testing.T, cfg FoundationConfig) *Foundation {
	t.Helper()
	f, err := LoadFoundation(context.Background(), cfg)
	if err != nil {
		t.Fatalf("LoadFoundation: %v", err)
	}
	t.Cleanup(func() { f.Close(context.Background()) })
	return f
}

func loadFixtureFoundation(t *testing.T) *Foundation { return loadFoundationWith(t, fixtureConfig(t)) }

// rewriteHeader re-encodes pkg with mutate applied to its safetensors header (the tensor data
// is kept), so a variant differs in bytes and hash.
func rewriteHeader(t *testing.T, pkg []byte, mutate func(h map[string]any)) []byte {
	t.Helper()
	hl := int(binary.LittleEndian.Uint64(pkg[:8]))
	var h map[string]any
	if err := json.Unmarshal(pkg[8:8+hl], &h); err != nil {
		t.Fatal(err)
	}
	mutate(h)
	hj, err := json.Marshal(h)
	if err != nil {
		t.Fatal(err)
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(hj)))
	out = append(out, hj...)
	return append(out, pkg[8+hl:]...)
}

// withMetaValue is rewriteHeader for one __metadata__ value ("" deletes the key).
func withMetaValue(t *testing.T, pkg []byte, key, value string) []byte {
	t.Helper()
	return rewriteHeader(t, pkg, func(h map[string]any) {
		m := h["__metadata__"].(map[string]any)
		if value == "" {
			delete(m, key)
		} else {
			m[key] = value
		}
	})
}

// tensorDataOffset is where tensor name's data starts, relative to the file.
func tensorDataOffset(t *testing.T, pkg []byte, name string) int {
	t.Helper()
	h, dataStart, err := ParseLoRAHeader(pkg)
	if err != nil {
		t.Fatal(err)
	}
	for _, te := range h.Tensors {
		if te.Name == name {
			return dataStart + int(te.Offset)
		}
	}
	t.Fatalf("no tensor %s", name)
	return 0
}

type expectedFile struct {
	FoundationHash string               `json:"foundation_hash"`
	Inputs         [][]int64            `json:"inputs"`
	Scores         map[string][]float64 `json:"scores"`
}

func loadExpected(t *testing.T) expectedFile {
	t.Helper()
	var e expectedFile
	if err := json.Unmarshal(readLoRAFixture(t, "tiny_expected.json"), &e); err != nil {
		t.Fatal(err)
	}
	return e
}

func newRT(t *testing.T, f *Foundation, pkg []byte, class string) *LoRARuntime {
	t.Helper()
	rt, err := NewLoRARuntime(context.Background(), f, pkg, class)
	if err != nil {
		t.Fatalf("NewLoRARuntime: %v", err)
	}
	t.Cleanup(func() { rt.Close(context.Background()) })
	return rt
}

func scoreBits(t *testing.T, rt *LoRARuntime, ids []int64) uint32 {
	t.Helper()
	s, err := rt.ScoreTokens(context.Background(), ids)
	if err != nil {
		t.Fatalf("ScoreTokens: %v", err)
	}
	return s.Bits()
}

// syntheticDeltas makes n distinct packages from the judgment fixture: a different intent and
// head.bias each, so every adapter has its own hash and its own scores.
func syntheticDeltas(t *testing.T, n int) [][]byte {
	t.Helper()
	base := readLoRAFixture(t, fixtureJudgment)
	out := make([][]byte, n)
	for i := range out {
		pkg := withMetaValue(t, base, "intent", fmt.Sprintf("SYNTH_%02d", i))
		at := tensorDataOffset(t, pkg, "head.bias")
		binary.LittleEndian.PutUint32(pkg[at:], math.Float32bits(float32(i)*0.05-0.3))
		out[i] = pkg
	}
	return out
}

// The engine's scores are the PyTorch reference's (the frozen model + the adapter as plain
// math), up to f32 operation-order rounding, on real tokenized inputs including 512 tokens.
func TestFoundation_MatchesTorchReference(t *testing.T) {
	f := loadFixtureFoundation(t)
	exp := loadExpected(t)
	if exp.FoundationHash != f.Hash() {
		t.Fatalf("expected scores are for foundation %s, loaded %s", exp.FoundationHash, f.Hash())
	}
	for cls, file := range map[string]string{ClassJudgment: fixtureJudgment, ClassHybrid: fixtureHybrid} {
		rt := newRT(t, f, readLoRAFixture(t, file), cls)
		for i, ids := range exp.Inputs {
			s, err := rt.ScoreTokens(context.Background(), ids)
			if err != nil {
				t.Fatalf("%s input %d: %v", cls, i, err)
			}
			want := exp.Scores[cls][i]
			if d := math.Abs(float64(s.Float32()) - want); d > 1e-4*math.Max(1, math.Abs(want)) {
				t.Errorf("%s input %d (%d tokens): engine %v, torch %v (|d| %.2g)", cls, i, len(ids), s.Float32(), want, d)
			}
		}
	}
}

// Golden bits pin the engine's exact output across hosts and rebuilds of the node: the same
// foundation, adapter and input give the same f32 bits on every validator.
func TestFoundation_GoldenBits(t *testing.T) {
	f := loadFixtureFoundation(t)
	exp := loadExpected(t)
	got := map[string][]uint32{}
	for cls, file := range map[string]string{ClassJudgment: fixtureJudgment, ClassHybrid: fixtureHybrid} {
		rt := newRT(t, f, readLoRAFixture(t, file), cls)
		for _, ids := range exp.Inputs {
			got[cls] = append(got[cls], scoreBits(t, rt, ids))
		}
	}
	path := fixturePath("tiny_golden_bits.json")
	if *updateGolden {
		b, _ := json.MarshalIndent(map[string]any{"engine_hash": f.EngineHash(), "foundation_hash": f.Hash(), "bits": got}, "", " ")
		if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	var want struct {
		EngineHash string              `json:"engine_hash"`
		Bits       map[string][]uint32 `json:"bits"`
	}
	if err := json.Unmarshal(readLoRAFixture(t, "tiny_golden_bits.json"), &want); err != nil {
		t.Fatal(err)
	}
	if want.EngineHash != f.EngineHash() {
		t.Fatalf("golden bits are for engine %s, testdata has %s: rerun with -update-golden after an engine rebuild and review the diff", want.EngineHash, f.EngineHash())
	}
	for cls := range got {
		for i := range got[cls] {
			if got[cls][i] != want.Bits[cls][i] {
				t.Errorf("%s input %d: bits %08x, golden %08x", cls, i, got[cls][i], want.Bits[cls][i])
			}
		}
	}
}

// One environment, one weight set: many adapters, many lanes, interleaved concurrent scores
// all bit-identical to a serial single-lane run, with no environment rebuilt.
func TestFoundation_BitIdenticalAcrossLanesAndInterleaving(t *testing.T) {
	exp := loadExpected(t)
	pkgs := syntheticDeltas(t, 6)
	serial := map[int][]uint32{}
	cfg1 := fixtureConfig(t)
	cfg1.Lanes = 1
	f1 := loadFoundationWith(t, cfg1)
	for a, p := range pkgs {
		rt := newRT(t, f1, p, ClassJudgment)
		for _, ids := range exp.Inputs {
			serial[a] = append(serial[a], scoreBits(t, rt, ids))
		}
	}
	cfg4 := fixtureConfig(t)
	cfg4.Lanes = 4
	f4 := loadFoundationWith(t, cfg4)
	rts := make([]*LoRARuntime, len(pkgs))
	for a, p := range pkgs {
		rts[a] = newRT(t, f4, p, ClassJudgment)
	}
	var wg sync.WaitGroup
	errs := make(chan error, 1000)
	for rep := 0; rep < 3; rep++ {
		for a := range rts {
			for i := range exp.Inputs {
				wg.Add(1)
				go func(a, i int) {
					defer wg.Done()
					s, err := rts[a].ScoreTokens(context.Background(), exp.Inputs[i])
					if err != nil {
						errs <- err
						return
					}
					if s.Bits() != serial[a][i] {
						errs <- fmt.Errorf("adapter %d input %d: %08x with 4 lanes, %08x serial", a, i, s.Bits(), serial[a][i])
					}
				}(a, i)
			}
		}
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if f4.InstancesBuilt() != 1 || f1.InstancesBuilt() != 1 {
		t.Fatalf("environments built: %d and %d, want 1 each (one resident weight set)", f4.InstancesBuilt(), f1.InstancesBuilt())
	}
	if m := f4.MemoryBytes(); m == 0 || m > uint64(cfg4.MemoryMiB)<<20 {
		t.Fatalf("memory %d", m)
	}
}

// The resident cache is bounded: past the bound the least recently scored adapter is unloaded
// and reloaded on its next score, with the same bits.
func TestFoundation_CacheEvictsAndReloadsBitIdentically(t *testing.T) {
	cfg := fixtureConfig(t)
	cfg.DeltaCacheMax = 2
	f := loadFoundationWith(t, cfg)
	exp := loadExpected(t)
	pkgs := syntheticDeltas(t, 5)
	rts := make([]*LoRARuntime, len(pkgs))
	first := make([]uint32, len(pkgs))
	for a, p := range pkgs {
		rts[a] = newRT(t, f, p, ClassJudgment)
		first[a] = scoreBits(t, rts[a], exp.Inputs[0])
	}
	for rep := 0; rep < 2; rep++ {
		for a := range rts {
			if b := scoreBits(t, rts[a], exp.Inputs[0]); b != first[a] {
				t.Fatalf("adapter %d after eviction: %08x, first %08x", a, b, first[a])
			}
		}
	}
	st := f.CacheStats()
	if st.Resident > 2 || st.Evictions == 0 || st.Loads <= int64(len(pkgs)) || st.Instances != 1 {
		t.Fatalf("cache %+v", st)
	}
	for a := 1; a < len(first); a++ {
		if first[a] == first[0] {
			t.Fatalf("synthetic adapters %d and 0 score alike", a)
		}
	}
}

// A score past its deadline is stopped IN the guest (the lane's cancel word): the environment
// survives and keeps scoring the same bits.
func TestFoundation_TimeoutCancelsInGuest(t *testing.T) {
	f := loadFixtureFoundation(t)
	exp := loadExpected(t)
	rt := newRT(t, f, readLoRAFixture(t, fixtureJudgment), ClassJudgment)
	long := exp.Inputs[len(exp.Inputs)-1]
	want := scoreBits(t, rt, long)
	t.Setenv(ScoreTimeoutEnv, "200us")
	_, err := rt.ScoreTokens(context.Background(), long)
	if !errors.Is(err, ErrScoreTimeout) || !errors.Is(err, ErrFloatGuest) {
		t.Fatalf("timed-out score: %v", err)
	}
	t.Setenv(ScoreTimeoutEnv, "")
	if b := scoreBits(t, rt, long); b != want {
		t.Fatalf("after a cancelled score: %08x, want %08x", b, want)
	}
	if f.InstancesBuilt() != 1 {
		t.Fatalf("environments built %d: a cooperative cancel must not retire it", f.InstancesBuilt())
	}
}

// The caller's context ending stops the score in the guest too.
func TestFoundation_ContextCancelStopsScore(t *testing.T) {
	f := loadFixtureFoundation(t)
	exp := loadExpected(t)
	rt := newRT(t, f, readLoRAFixture(t, fixtureHybrid), ClassHybrid)
	long := exp.Inputs[len(exp.Inputs)-1]
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Microsecond)
	defer cancel()
	if _, err := rt.ScoreTokens(ctx, long); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("cancelled score: %v", err)
	}
	if _, err := rt.ScoreTokens(context.Background(), long); err != nil {
		t.Fatal(err)
	}
}

// A lane that does not stop on its cancel word is trapped by the epoch backstop: the score
// fails as a guest timeout, the environment is retired and rebuilt, and the next score of the
// same adapter (reloaded) gives the same bits.
func TestFoundation_BackstopTrapRetiresAndRebuilds(t *testing.T) {
	f := loadFixtureFoundation(t)
	exp := loadExpected(t)
	rt := newRT(t, f, readLoRAFixture(t, fixtureJudgment), ClassJudgment)
	long := exp.Inputs[len(exp.Inputs)-1]
	want := scoreBits(t, rt, long)
	envCancelInGuest, envBackstopGrace = false, 0
	t.Cleanup(func() { envCancelInGuest, envBackstopGrace = true, 5*time.Second })
	t.Setenv(ScoreTimeoutEnv, "1ms")
	trapped := false
	for i := 0; i < 20 && !trapped; i++ { // a score shorter than two epoch ticks finishes first
		_, err := rt.ScoreTokens(context.Background(), long)
		trapped = errors.Is(err, ErrScoreTimeout) && f.InstancesBuilt() == 1 && f.env != nil && f.env.retired.Load()
		if err != nil && !errors.Is(err, ErrScoreTimeout) {
			t.Fatalf("unexpected error: %v", err)
		}
	}
	if !trapped {
		t.Skip("the tiny score always finished inside two epoch ticks on this machine")
	}
	envCancelInGuest, envBackstopGrace = true, 5*time.Second
	t.Setenv(ScoreTimeoutEnv, "")
	if b := scoreBits(t, rt, long); b != want {
		t.Fatalf("after rebuild: %08x, want %08x", b, want)
	}
	if f.InstancesBuilt() != 2 {
		t.Fatalf("environments built %d, want 2 (one rebuild)", f.InstancesBuilt())
	}
}

// Bad requests are refused by the engine without harming the environment.
func TestFoundation_EngineValidatesRequests(t *testing.T) {
	f := loadFixtureFoundation(t)
	rt := newRT(t, f, readLoRAFixture(t, fixtureJudgment), ClassJudgment)
	if _, err := rt.ScoreTokens(context.Background(), []int64{1, int64(f.Manifest().VocabSize), 2}); err == nil {
		t.Fatal("a token id past the vocabulary must be refused")
	}
	if _, err := rt.ScoreTokens(context.Background(), nil); err == nil {
		t.Fatal("no tokens must be refused")
	}
	env, err := f.liveEnv()
	if err != nil {
		t.Fatal(err)
	}
	// The engine re-validates adapters itself: a v1 package and garbage are rejected with a
	// reason, never loaded.
	v1 := withMetaValue(t, readLoRAFixture(t, fixtureJudgment), "abi", "lora-v1")
	for name, payload := range map[string][]byte{"v1": v1, "garbage": bytes.Repeat([]byte{7}, 64), "empty": nil} {
		res, _ := env.control(envOpLoad, 9999, payload, time.Minute)
		if res.err != nil || res.status != envStatusReject {
			t.Fatalf("%s: status %d err %v msg %q", name, res.status, res.err, res.msg)
		}
	}
	if res := env.scoreBatch(context.Background(), 4242, [][]int64{{1, 2}}, time.Minute); res.status != envStatusNoAdapter {
		t.Fatalf("unknown handle: status %d %q %v", res.status, res.msg, res.err)
	}
	if _, err := rt.ScoreTokens(context.Background(), []int64{1, 5, 2}); err != nil {
		t.Fatal(err)
	}
	if f.InstancesBuilt() != 1 {
		t.Fatalf("environments built %d", f.InstancesBuilt())
	}
}

func TestFoundation_RefusesWrongFiles(t *testing.T) {
	cfg := fixtureConfig(t)
	for name, mut := range map[string]func(c *FoundationConfig){
		"manifest hash": func(c *FoundationConfig) { c.ModelHash = strings.Repeat("0", 64) },
		"engine hash":   func(c *FoundationConfig) { c.EngineHash = strings.Repeat("0", 64) },
	} {
		c := cfg
		mut(&c)
		if _, err := LoadFoundation(context.Background(), c); !errors.Is(err, ErrFoundationMismatch) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	c := cfg
	c.TokenizerSH = strings.Repeat("a", 64)
	if _, err := LoadFoundation(context.Background(), c); err == nil || !strings.Contains(err.Error(), "tokenizer") {
		t.Fatalf("tokenizer mismatch: %v", err)
	}
	// Tampered graph / weights next to an intact manifest.
	for _, file := range []string{"foundation.onnx", "foundation.onnx.data"} {
		dir := t.TempDir()
		for _, n := range []string{"foundation.json", "foundation.onnx", "foundation.onnx.data"} {
			b := readLoRAFixture(t, "tiny_foundation/"+n)
			if n == file {
				b[len(b)/2] ^= 1
			}
			if err := os.WriteFile(filepath.Join(dir, n), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		c := cfg
		c.ModelPath = filepath.Join(dir, "foundation.json")
		if _, err := LoadFoundation(context.Background(), c); !errors.Is(err, ErrFoundationMismatch) {
			t.Fatalf("tampered %s: %v", file, err)
		}
	}
}

func TestFoundationConfigFromEnv(t *testing.T) {
	for _, k := range []string{FoundationModelPathEnv, FoundationModelHashEnv, FoundationEngineWasmEnv, FoundationEngineHashEnv,
		FoundationLanesEnv, FoundationMemoryEnv, "FOUNDATION_POOL_SIZE", "FOUNDATION_INTERRUPT"} {
		t.Setenv(k, "")
	}
	c, err := FoundationConfigFromEnv("t")
	if err != nil || c.Enabled() {
		t.Fatalf("unset: %+v %v", c, err)
	}
	t.Setenv(FoundationModelPathEnv, "/x/foundation.json")
	if _, err := FoundationConfigFromEnv("t"); err == nil {
		t.Fatal("path without hash must be refused")
	}
	t.Setenv(FoundationModelHashEnv, strings.Repeat("a", 64))
	t.Setenv(FoundationEngineWasmEnv, "/x/e.wasm")
	t.Setenv(FoundationEngineHashEnv, strings.Repeat("b", 64))
	c, err = FoundationConfigFromEnv("t")
	if err != nil || c.Lanes != DefaultLanes(poolCPUs()) || c.MemoryMiB != defaultFoundationMemoryMiB() {
		t.Fatalf("defaults: %+v %v", c, err)
	}
	t.Setenv(FoundationLanesEnv, "6")
	if c, err = FoundationConfigFromEnv("t"); err != nil || c.Lanes != 6 {
		t.Fatalf("lanes: %+v %v", c, err)
	}
	for _, v := range []string{"0", "65", "x"} {
		t.Setenv(FoundationLanesEnv, v)
		if _, err := FoundationConfigFromEnv("t"); err == nil {
			t.Fatalf("lanes %q accepted", v)
		}
	}
	t.Setenv(FoundationLanesEnv, "")
	t.Setenv("FOUNDATION_POOL_SIZE", "4")
	if _, err := FoundationConfigFromEnv("t"); err == nil || !strings.Contains(err.Error(), FoundationLanesEnv) {
		t.Fatalf("retired FOUNDATION_POOL_SIZE: %v", err)
	}
	t.Setenv("FOUNDATION_POOL_SIZE", "")
	t.Setenv("FOUNDATION_INTERRUPT", "loop")
	if _, err := FoundationConfigFromEnv("t"); err == nil {
		t.Fatal("retired FOUNDATION_INTERRUPT accepted")
	}
	if DefaultLanes(1) != 1 || DefaultLanes(8) != 4 || DefaultLanes(256) != MaxFoundationLanes {
		t.Fatal("DefaultLanes")
	}
}

// Default-deny imports: an engine importing anything beyond the protocol is refused before it
// is compiled.
func TestCheckFoundationEngine_ImportAllowList(t *testing.T) {
	if err := CheckFoundationEngine(readLoRAFixture(t, "foundation_engine.wasm")); err != nil {
		t.Fatalf("the real engine: %v", err)
	}
	// (module (import "wasi_snapshot_preview1" "sock_open" (func)))
	mod := []byte{0, 'a', 's', 'm', 1, 0, 0, 0, 1, 4, 1, 0x60, 0, 0}
	imp := []byte{1}
	for _, s := range []string{"wasi_snapshot_preview1", "sock_open"} {
		imp = append(imp, byte(len(s)))
		imp = append(imp, s...)
	}
	imp = append(imp, 0, 0)
	mod = append(mod, 2, byte(len(imp)))
	mod = append(mod, imp...)
	if err := CheckFoundationEngine(mod); err == nil || !strings.Contains(err.Error(), "sock_open") {
		t.Fatalf("sock_open import: %v", err)
	}
}

func TestLoRA_MismatchesAreRejectedWithReasons(t *testing.T) {
	f := loadFixtureFoundation(t)
	base := readLoRAFixture(t, fixtureJudgment)
	sp := f.Spec()
	nanPkg := append([]byte(nil), base...)
	binary.LittleEndian.PutUint32(nanPkg[tensorDataOffset(t, nanPkg, "head.bias"):], math.Float32bits(float32(math.NaN())))
	cases := []struct {
		name, reason string
		pkg          []byte
		class        string
	}{
		{"v1 package", LoRAReasonBadABI, withMetaValue(t, base, "abi", "lora-v1"), ""},
		{"format version", LoRAReasonBadVersion, withMetaValue(t, base, "format_version", "1"), ""},
		{"foundation", LoRAReasonFoundationMismatch, withMetaValue(t, base, "foundation_hash", strings.Repeat("c", 64)), ""},
		{"tokenizer", LoRAReasonTokenizerMismatch, withMetaValue(t, base, "tokenizer_hash", strings.Repeat("d", 64)), ""},
		{"class", LoRAReasonClassMismatch, base, ClassHybrid},
		{"rank", LoRAReasonRankTooLarge, withMetaValue(t, base, "rank", "17"), ""},
		{"target", LoRAReasonBadTargetModule, withMetaValue(t, base, "target_modules", `["attn.query","mlp.Wi"]`), ""},
		{"target subset vs tensors", LoRAReasonBadShape, withMetaValue(t, base, "target_modules", `["attn.query"]`), ""},
		{"missing key", LoRAReasonMissingMetadata, withMetaValue(t, base, "alpha", ""), ""},
		{"unknown key", LoRAReasonBadHeader, withMetaValue(t, base, "colour", "red"), ""},
		{"non-finite", LoRAReasonNonFinite, nanPkg, ""},
		{"trailing", LoRAReasonTrailingBytes, append(append([]byte(nil), base...), 0, 0, 0, 0), ""},
		{"head shape", LoRAReasonBadShape, rewriteHeader(t, base, func(h map[string]any) {
			h["head.weight"].(map[string]any)["shape"] = []int{sp.HiddenSize * 2, 1}
		}), ""},
		{"dtype", LoRAReasonBadDType, rewriteHeader(t, base, func(h map[string]any) {
			h["head.bias"].(map[string]any)["dtype"] = "F16"
		}), ""},
	}
	for _, c := range cases {
		_, err := NewLoRARuntime(context.Background(), f, c.pkg, c.class)
		if got := LoRARejectReason(err); got != c.reason {
			t.Errorf("%s: reason %q (%v), want %q", c.name, got, err, c.reason)
		}
	}
	if !strings.Contains(fmt.Sprint(func() error {
		_, err := NewLoRARuntime(context.Background(), f, withMetaValue(t, base, "abi", "lora-v1"), "")
		return err
	}()), "ModernBERT") {
		t.Error("a v1 package's rejection must say why (the retired ModernBERT foundation)")
	}
	if _, err := NewLoRARuntime(context.Background(), nil, base, ""); LoRARejectReason(err) != LoRAReasonNoFoundation {
		t.Errorf("no foundation: %v", err)
	}
}

func TestNewModelRuntime_PicksByKind(t *testing.T) {
	f := loadFixtureFoundation(t)
	SetActiveFoundation(f)
	t.Cleanup(func() { SetActiveFoundation(nil) })
	pkg := readLoRAFixture(t, fixtureJudgment)
	head := 8 + int(binary.LittleEndian.Uint64(pkg[:8]))
	if ArtifactKindOf(pkg) != KindLoRAAdapter || !IsLoRAPackage(pkg[:head]) || IsLoRAPackage(pkg[:7]) {
		t.Fatalf("kind %s", ArtifactKindOf(pkg))
	}
	rt, err := NewModelRuntime(context.Background(), pkg, ClassJudgment)
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close(context.Background())
	if rt.Meta().Class != ClassJudgment || rt.Meta().Runtime != LoRAABI || rt.MaxTokens() != 512 {
		t.Fatalf("meta %+v max %d", rt.Meta(), rt.MaxTokens())
	}
	id := rt.Identity()
	if id.ABI != FoundationABIVersion || id.FoundationHash != f.Hash() || id.TokenizerHash != fixtureTokHash || id.Precision != ScorePrecision {
		t.Fatalf("identity %+v", id)
	}
	if _, err := NewModelRuntime(context.Background(), []byte("IMWQ...."), ""); err == nil || !strings.Contains(err.Error(), "retired") {
		t.Fatalf("retired artifact: %v", err)
	}
	if _, err := NewModelRuntime(context.Background(), bytes.Repeat([]byte{1}, 16), ""); err == nil {
		t.Fatal("garbage must be refused")
	}
}

func TestLoRA_InputHashAndIdentityJSON(t *testing.T) {
	a, b := InputHash([]int64{1, 2, 3}), InputHash([]int64{1, 2, 4})
	if a == b || len(a) != 64 {
		t.Fatalf("%s %s", a, b)
	}
	j, _ := json.Marshal(ScoreIdentity{FoundationHash: "f", AdapterHash: "a", TokenizerHash: "t"})
	if string(j) != `{"foundation_hash":"f","adapter_hash":"a","tokenizer_hash":"t"}` {
		t.Fatalf("%s", j)
	}
}

func TestFoundation_CloseIsIdempotentAndFinal(t *testing.T) {
	f, err := LoadFoundation(context.Background(), fixtureConfig(t))
	if err != nil {
		t.Fatal(err)
	}
	rt, err := NewLoRARuntime(context.Background(), f, readLoRAFixture(t, fixtureJudgment), "")
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := rt.ScoreTokens(context.Background(), []int64{1, 5, 2}); err == nil {
		t.Fatal("scored on a closed foundation")
	}
}
