//go:build cgo

package runtime

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestGate0_MiniCheckBenchmarkAndParity runs the Gate 0 parity, 0-ULP invariance, and
// throughput benchmark against real MiniCheck-DeBERTa-v3-Large weights and lora-v2 adapters.
// Skipped unless GATE0_FOUNDATION_DIR is set.
func TestGate0_MiniCheckBenchmarkAndParity(t *testing.T) {
	dir := os.Getenv("GATE0_FOUNDATION_DIR")
	if dir == "" {
		t.Skip("set GATE0_FOUNDATION_DIR to run the real MiniCheck Gate 0 benchmark")
	}
	enginePath := os.Getenv("GATE0_ENGINE_WASM")
	if enginePath == "" {
		enginePath = fixturePath("foundation_engine.wasm")
	}

	var ref struct {
		FoundationHash string               `json:"foundation_hash"`
		Lengths        []int                `json:"lengths"`
		Inputs         [][]int64            `json:"inputs"`
		Scores         map[string][]float64 `json:"scores"`
	}
	rawRef, err := os.ReadFile(filepath.Join(dir, "gate0_ref.json"))
	if err != nil {
		t.Fatalf("read gate0_ref.json: %v", err)
	}
	if err := json.Unmarshal(rawRef, &ref); err != nil {
		t.Fatalf("parse gate0_ref.json: %v", err)
	}

	manPath := filepath.Join(dir, "foundation.json")
	mh, _, err := SHA256File(manPath)
	if err != nil {
		t.Fatal(err)
	}
	eh, _, err := SHA256File(enginePath)
	if err != nil {
		t.Fatal(err)
	}
	pkgQV, err := os.ReadFile(filepath.Join(dir, "adapter_qv_r8.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	pkgAll4, err := os.ReadFile(filepath.Join(dir, "adapter_all4_r8.safetensors"))
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	loadF := func(lanes int) (*Foundation, time.Duration) {
		t0 := time.Now()
		f, err := LoadFoundation(ctx, FoundationConfig{
			ModelPath:       manPath,
			ModelHash:       mh,
			Version:         "minicheck-deberta-v3-large",
			EnginePath:      enginePath,
			EngineHash:      eh,
			Lanes:           lanes,
			TokenizerSH:     fixtureTokHash,
			MemoryMiB:       6144,
			DeltaCacheMax:   64,
			DeltaCacheBytes: 1536 << 20,
		})
		if err != nil {
			t.Fatalf("LoadFoundation(lanes=%d): %v", lanes, err)
		}
		return f, time.Since(t0)
	}

	// 1. Load with 4 lanes.
	f4, loadDur4 := loadF(4)
	t.Logf("[LOAD 4-lane] dur=%v mem=%.1f MiB engine_sha=%s", loadDur4.Round(time.Millisecond), float64(f4.MemoryBytes())/(1<<20), eh[:12])

	tLoadAd := time.Now()
	rtQV4, err := NewLoRARuntime(ctx, f4, pkgQV, ClassJudgment)
	if err != nil {
		t.Fatalf("load qv_r8: %v", err)
	}
	adLoadDur := time.Since(tLoadAd)
	rtAll4_4, err := NewLoRARuntime(ctx, f4, pkgAll4, ClassHybrid)
	if err != nil {
		t.Fatalf("load all4_r8: %v", err)
	}
	t.Logf("[ADAPTER LOAD] qv_r8 (%d B) loaded in %v; cache=%+v", len(pkgQV), adLoadDur.Round(time.Millisecond), f4.CacheStats())

	// 2. Key B=1 latencies (S=16, 64, 128, 256, 512) on 4 lanes.
	b1Idxs := []int{6, 8, 9, 11, 15}
	b1Scores4 := map[int]ModelScore{}
	var b1SampleSum time.Duration
	for _, idx := range b1Idxs {
		ids := ref.Inputs[idx]
		t0 := time.Now()
		s, err := rtQV4.ScoreTokens(ctx, ids)
		dt := time.Since(t0)
		if err != nil {
			t.Fatalf("B=1[%d]: %v", idx, err)
		}
		b1Scores4[idx] = s
		b1SampleSum += dt
		d := math.Abs(float64(s.Float32()) - ref.Scores["qv_r8"][idx])
		t.Logf("  [B=1 4-lane qv_r8] S=%3d: %6.1f ms | got=%.6f torch=%.6f diff=%.2e bits=%08x",
			len(ids), float64(dt.Microseconds())/1000.0, s.Float32(), ref.Scores["qv_r8"][idx], d, s.Bits())
	}

	// 3. Ragged batch of the exact same 5 sequences (batch speedup + 0 ULP vs B=1).
	sub5 := make([][]int64, len(b1Idxs))
	for i, idx := range b1Idxs {
		sub5[i] = ref.Inputs[idx]
	}
	t0 := time.Now()
	batch5, err := rtQV4.ScoreTokensBatch(ctx, sub5)
	batch5Dur := time.Since(t0)
	if err != nil {
		t.Fatalf("ScoreTokensBatch(5): %v", err)
	}
	for i, idx := range b1Idxs {
		if batch5[i].Bits() != b1Scores4[idx].Bits() {
			t.Fatalf("0-ULP VIOLATION B=1 vs B=5 at S=%d: %08x vs %08x", len(sub5[i]), b1Scores4[idx].Bits(), batch5[i].Bits())
		}
	}
	t.Logf("[BATCH B=5 (S=16,64,128,256,512) 4-lane] total=%v (%.1f ms/text) vs B=1 sum=%v -> speedup=%.2fx | 0 ULP PASS",
		batch5Dur.Round(time.Millisecond), float64(batch5Dur.Microseconds())/5000.0,
		b1SampleSum.Round(time.Millisecond), float64(b1SampleSum)/float64(batch5Dur))

	// 4. Short-sequence batch speedup (B=16 x S=16 vs 16 x B=1 S=16).
	s16 := ref.Inputs[6]
	b16_s16 := make([][]int64, 16)
	for i := range b16_s16 {
		b16_s16[i] = s16
	}
	t0 = time.Now()
	outS16, err := rtQV4.ScoreTokensBatch(ctx, b16_s16)
	b16_s16Dur := time.Since(t0)
	if err != nil {
		t.Fatal(err)
	}
	for i := range outS16 {
		if outS16[i].Bits() != b1Scores4[6].Bits() {
			t.Fatalf("0-ULP VIOLATION S=16 B=16[%d]: %08x vs %08x", i, outS16[i].Bits(), b1Scores4[6].Bits())
		}
	}
	t.Logf("[BATCH B=16 x S=16 4-lane] total=%v (%.1f ms/text) | 0 ULP PASS",
		b16_s16Dur.Round(time.Millisecond), float64(b16_s16Dur.Microseconds())/16000.0)

	// 5. Full 16-prompt parity for BOTH qv_r8 and all4_r8 via ScoreMultiAdapter(K=2, B=16) + 0 ULP vs B=1.
	t0 = time.Now()
	multi2, err := f4.ScoreMultiAdapter(ctx, []*LoRARuntime{rtQV4, rtAll4_4}, ref.Inputs)
	multi2Dur := time.Since(t0)
	if err != nil {
		t.Fatalf("ScoreMultiAdapter(K=2, B=16): %v", err)
	}
	var maxDiffQV, sumDiffQV, maxDiffAll4, sumDiffAll4 float64
	var worstQV, worstAll4 int
	for i := range ref.Inputs {
		dqv := math.Abs(float64(multi2[0][i].Float32()) - ref.Scores["qv_r8"][i])
		sumDiffQV += dqv
		if dqv > maxDiffQV {
			maxDiffQV, worstQV = dqv, i
		}
		da4 := math.Abs(float64(multi2[1][i].Float32()) - ref.Scores["all4_r8"][i])
		sumDiffAll4 += da4
		if da4 > maxDiffAll4 {
			maxDiffAll4, worstAll4 = da4, i
		}
	}
	for _, idx := range b1Idxs {
		if multi2[0][idx].Bits() != b1Scores4[idx].Bits() {
			t.Fatalf("0-ULP VIOLATION Multi(K=2,B=16) vs B=1 at idx=%d: %08x vs %08x", idx, multi2[0][idx].Bits(), b1Scores4[idx].Bits())
		}
	}
	t.Logf("[PARITY qv_r8   16 prompts] max_abs=%.3e (idx=%d S=%d) mean=%.3e (gate <= 1e-4)",
		maxDiffQV, worstQV, len(ref.Inputs[worstQV]), sumDiffQV/16.0)
	t.Logf("[PARITY all4_r8 16 prompts] max_abs=%.3e (idx=%d S=%d) mean=%.3e (gate <= 1e-4)",
		maxDiffAll4, worstAll4, len(ref.Inputs[worstAll4]), sumDiffAll4/16.0)
	t.Logf("[MULTI K=2 x B=16 (avg_S=221) 4-lane] total=%v (%.1f ms/(ad*text)) | 0 ULP PASS",
		multi2Dur.Round(time.Millisecond), float64(multi2Dur.Microseconds())/32000.0)
	if maxDiffQV > 1e-4 || maxDiffAll4 > 1e-4 {
		t.Fatalf("PARITY FAILED: qv=%.3e all4=%.3e", maxDiffQV, maxDiffAll4)
	}

	// 6. Multi-adapter K=5 x B=8 (4-pair chunk, avg_S=128) to measure multi-adapter sharing vs B=1.
	candRTs := make([]*LoRARuntime, 5)
	candRTs[0] = rtQV4
	for k := 1; k < 5; k++ {
		pkg := withMetaValue(t, pkgQV, "intent", fmt.Sprintf("CAND_%d", k))
		rt, err := NewLoRARuntime(ctx, f4, pkg, ClassJudgment)
		if err != nil {
			t.Fatalf("cand %d: %v", k, err)
		}
		candRTs[k] = rt
	}
	chunk8 := make([][]int64, 8)
	for i := range chunk8 {
		chunk8[i] = ref.Inputs[9] // S=128
	}
	t0 = time.Now()
	multi5, err := f4.ScoreMultiAdapter(ctx, candRTs, chunk8)
	multi5Dur := time.Since(t0)
	if err != nil {
		t.Fatal(err)
	}
	if multi5[0][0].Bits() != b1Scores4[9].Bits() {
		t.Fatalf("0-ULP VIOLATION Multi(K=5,B=8) vs B=1 S=128: %08x vs %08x", multi5[0][0].Bits(), b1Scores4[9].Bits())
	}
	t.Logf("[MULTI K=5 x B=8 (S=128) 4-lane] total=%v (%.1f ms/(ad*text)) | 0 ULP PASS",
		multi5Dur.Round(time.Millisecond), float64(multi5Dur.Microseconds())/40000.0)

	// Close 4-lane env before opening 1-lane env (keeps peak host RAM under 4 GiB).
	f4.Close(ctx)

	// 7. 1-lane vs 4-lane 0 ULP invariance + lane speedup on sub5 (S=16..512).
	f1, loadDur1 := loadF(1)
	defer f1.Close(ctx)
	rtQV1, err := NewLoRARuntime(ctx, f1, pkgQV, ClassJudgment)
	if err != nil {
		t.Fatal(err)
	}
	t0 = time.Now()
	batch5_1, err := rtQV1.ScoreTokensBatch(ctx, sub5)
	batch5Dur1 := time.Since(t0)
	if err != nil {
		t.Fatal(err)
	}
	for i, idx := range b1Idxs {
		if batch5_1[i].Bits() != b1Scores4[idx].Bits() {
			t.Fatalf("0-ULP VIOLATION 1-lane vs 4-lane at S=%d: %08x vs %08x", len(sub5[i]), batch5_1[i].Bits(), b1Scores4[idx].Bits())
		}
	}
	t.Logf("[1-LANE vs 4-LANE] load1=%v | B=5(S=16..512) 1-lane=%v vs 4-lane=%v -> lane_speedup=%.2fx | 0 ULP PASS",
		loadDur1.Round(time.Millisecond),
		batch5Dur1.Round(time.Millisecond), batch5Dur.Round(time.Millisecond),
		float64(batch5Dur1)/float64(batch5Dur))
}
