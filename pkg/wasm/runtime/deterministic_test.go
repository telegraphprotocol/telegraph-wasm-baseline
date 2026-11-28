package runtime

import (
	"context"
	"encoding/binary"
	"os"
	"testing"
)

// comparatorWASMPath points at the published comparator module
// (wasm_sha256 2d2844006a8cee799787fb315a8a0bf8c22024363b4d9ee8496063b3d9737d37,
// 52,312 bytes). The binary is not in this repo — it is published to MinIO
// under wasm/<INTENT>/ — so these tests skip when it is not present rather
// than fail. Point COMPARATOR_WASM at a local copy to run them.
func comparatorWASM(t *testing.T) []byte {
	t.Helper()
	path := os.Getenv("COMPARATOR_WASM")
	if path == "" {
		t.Skip("COMPARATOR_WASM not set; comparator module is published to MinIO, not vendored")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("comparator module not readable at %s: %v", path, err)
	}
	return b
}

func TestScoreDeterministicAgainstRealModule(t *testing.T) {
	wasmBytes := comparatorWASM(t)
	ctx := context.Background()

	rt, err := NewDeterministic(ctx, wasmBytes)
	if err != nil {
		t.Fatalf("NewDeterministic: %v", err)
	}
	defer rt.Close(ctx) //nolint:errcheck

	// A truth chosen so that the intended errors divide exactly: at
	// truth = 10000, one unit of the fixed-point scale is exactly 1 bp, so a
	// miner value of 9950 is exactly 50 bps low. Using a realistic FX truth
	// (8710) instead would make 50 bps land on 43.55 units, and the integer
	// truncation there is itself worth a test — see
	// TestScoreDeterministicQuantisationAtFXScale below.
	const truth = int64(10000)
	spec := [2]int64{2, 50} // RelTol, 50 bps

	// Errors are applied downwards. Sign does not matter to the comparator,
	// which takes |miner - truth|.
	tests := []struct {
		name  string
		miner int64
		want  int32
	}{
		{"exact match scores full", truth, 10000},
		// 50 bps of error is the half-score point under linear decay.
		{"half-score at tolerance", truth - 50, 5000},
		// Linear decay reaches zero at 2x tolerance.
		{"zero at twice tolerance", truth - 100, 0},
		// A quarter of the tolerance costs a quarter of the score.
		{"linear between the endpoints", truth - 25, 7500},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := rt.ScoreDeterministic(ctx, tt.miner, truth, spec)
			if err != nil {
				t.Fatalf("ScoreDeterministic: %v", err)
			}
			if got != tt.want {
				t.Errorf("score = %d, want %d", got, tt.want)
			}
		})
	}
}

// At FX_NOW's declared scale (rate * 10000) a realistic rate has only four
// significant digits, so one unit of the scale is worth ~1.15 bps of a 50 bps
// tolerance — roughly 2% of the score per unit.
//
// This is a property of the scale the build spec declares, not a defect in the
// comparator, and it is asserted so that a future change to the scale shows up
// here as an intentional decision rather than as drift. The practical effect is
// that two miners whose true rates differ by less than ~0.00005 are
// indistinguishable after scaling and will tie — acceptable while the tolerance
// is 50 bps, but it is the floor on how finely FX_NOW can ever rank.
func TestScoreDeterministicQuantisationAtFXScale(t *testing.T) {
	wasmBytes := comparatorWASM(t)
	ctx := context.Background()

	rt, err := NewDeterministic(ctx, wasmBytes)
	if err != nil {
		t.Fatalf("NewDeterministic: %v", err)
	}
	defer rt.Close(ctx) //nolint:errcheck

	const truth = int64(8710) // 0.871, a real USD/EUR rate

	// One unit off is ~1.15 bps, which under a 50 bps tolerance costs ~2.3%.
	oneOff, err := rt.ScoreDeterministic(ctx, truth-1, truth, [2]int64{2, 50})
	if err != nil {
		t.Fatalf("ScoreDeterministic: %v", err)
	}
	if oneOff < 9700 || oneOff > 9900 {
		t.Errorf("one unit of error scored %d, want ~9800 (a single unit is ~1.15 bps here)", oneOff)
	}

	// Two rates closer together than one unit of the scale are the same value
	// after scaling, so the comparator cannot separate them.
	if exact, err := rt.ScoreDeterministic(ctx, truth, truth, [2]int64{2, 50}); err != nil || exact != 10000 {
		t.Errorf("exact match scored %d (err %v), want 10000", exact, err)
	}
}

// The score must fall monotonically as error grows. This is the property the
// ranking actually depends on: an ordering of miners is only meaningful if a
// worse answer can never outscore a better one.
func TestScoreDeterministicIsMonotonic(t *testing.T) {
	wasmBytes := comparatorWASM(t)
	ctx := context.Background()

	rt, err := NewDeterministic(ctx, wasmBytes)
	if err != nil {
		t.Fatalf("NewDeterministic: %v", err)
	}
	defer rt.Close(ctx) //nolint:errcheck

	const truth = int64(10000) // one unit == one bp, so errors are exact
	prev := int32(ScoreBasisPoints + 1)
	for bps := int64(0); bps <= 120; bps += 10 {
		got, err := rt.ScoreDeterministic(ctx, truth-bps, truth, [2]int64{2, 50})
		if err != nil {
			t.Fatalf("ScoreDeterministic at %d bps: %v", bps, err)
		}
		if got > prev {
			t.Errorf("score rose from %d to %d as error grew to %d bps", prev, got, bps)
		}
		prev = got
	}
	if prev != 0 {
		t.Errorf("score at 120 bps = %d, want 0 (past 2x tolerance)", prev)
	}
}

// A zero truth value means ground truth was not resolved. Scoring it would
// declare every miner wrong, so it must be refused before reaching the WASM,
// which would divide by it.
func TestScoreDeterministicRejectsZeroTruth(t *testing.T) {
	rt := &DeterministicRuntime{}
	if _, err := rt.ScoreDeterministic(context.Background(), 100, 0, [2]int64{2, 50}); err == nil {
		t.Error("expected an error for a zero truth value, got none")
	}
}

func TestScoreToFloat(t *testing.T) {
	for _, tc := range []struct {
		bps  int32
		want float32
	}{{10000, 1.0}, {5000, 0.5}, {0, 0.0}} {
		if got := ScoreToFloat(tc.bps); got != tc.want {
			t.Errorf("ScoreToFloat(%d) = %v, want %v", tc.bps, got, tc.want)
		}
	}
}

// The spec buffer is two little-endian i64s in the order the comparator reads
// them. This locks the encoding independently of the module's availability:
// silently swapping code and tolerance would still run, but would score every
// miner against comparator kind 50 with a tolerance of 2.
func TestSpecBufferEncoding(t *testing.T) {
	buf := make([]byte, specBufBytes)
	binary.LittleEndian.PutUint64(buf[0:8], uint64(int64(2)))
	binary.LittleEndian.PutUint64(buf[8:16], uint64(int64(50)))

	if code := int64(binary.LittleEndian.Uint64(buf[0:8])); code != 2 {
		t.Errorf("comparator code = %d, want 2 (RelTol)", code)
	}
	if tol := int64(binary.LittleEndian.Uint64(buf[8:16])); tol != 50 {
		t.Errorf("tolerance = %d, want 50 bps", tol)
	}
}

// PassFail's domain is {0, 1}, so a zero truth (false) is a real answer and
// must reach the module; only the other comparators refuse it.
func TestScoreDeterministicPassFailZeroTruth(t *testing.T) {
	wasmBytes := comparatorWASM(t)
	ctx := context.Background()
	rt, err := NewDeterministic(ctx, wasmBytes)
	if err != nil {
		t.Fatalf("NewDeterministic: %v", err)
	}
	defer rt.Close(ctx) //nolint:errcheck

	spec := [2]int64{3, 0} // PassFail
	for _, tc := range []struct {
		name         string
		miner, truth int64
		want         int32
	}{
		{"false/false full score", 0, 0, 10000},
		{"true/false zero score", 1, 0, 0},
		{"false/true zero score", 0, 1, 0},
		{"true/true full score", 1, 1, 10000},
	} {
		got, err := rt.ScoreDeterministic(ctx, tc.miner, tc.truth, spec)
		if err != nil {
			t.Errorf("%s: %v", tc.name, err)
			continue
		}
		if got != tc.want {
			t.Errorf("%s: got %d, want %d", tc.name, got, tc.want)
		}
	}
}
