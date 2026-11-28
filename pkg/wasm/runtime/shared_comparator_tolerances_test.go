package runtime

import (
	"context"
	"os"
	"testing"
)

// The seven newly-wired deterministic intents all ship the SAME comparator
// binary and differ only in their tolerance. This verifies that one binary
// behaves correctly at each of those tolerances, so a failure here is a
// protocol-level problem rather than a per-intent porting mistake.
//
//	CMP_WASM=C:/Work/intent_training_experiments/builds/FX_NOW.wasm \
//	  go test ./pkg/wasm/runtime/ -run SharedComparator -v
func TestSharedComparatorAcrossTolerances(t *testing.T) {
	path := os.Getenv("CMP_WASM")
	if path == "" {
		t.Skip("CMP_WASM unset")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("reading %s: %v", path, err)
	}
	rt, err := NewDeterministic(context.Background(), b)
	if err != nil {
		t.Fatalf("NewDeterministic: %v", err)
	}
	defer rt.Close(context.Background())

	cases := []struct {
		intent string
		tol    int64
	}{
		{"ONCHAIN_METRIC_VERIFY", 5},
		{"GRID_POWER_PRICE", 30},
		{"ASSET_RESERVE_ATTESTATION", 150},
		{"MACRO_ECONOMIC_INDICATOR", 150},
		{"LIVE_SHELF_PRICE", 300},
		{"LIQUIDITY_DEPTH_VERIFY", 300},
		{"MINING_HASHPRICE_VERIFY", 400},
	}
	const truth = int64(1_000_000)
	ctx := context.Background()

	for _, c := range cases {
		spec := [2]int64{2, c.tol} // 2 == CmpRelTol

		exact, err := rt.ScoreDeterministic(ctx, truth, truth, spec)
		if err != nil {
			t.Fatalf("%s exact: %v", c.intent, err)
		}
		atTol, err := rt.ScoreDeterministic(ctx, truth+truth*c.tol/10000, truth, spec)
		if err != nil {
			t.Fatalf("%s at tolerance: %v", c.intent, err)
		}
		at2x, err := rt.ScoreDeterministic(ctx, truth+2*truth*c.tol/10000, truth, spec)
		if err != nil {
			t.Fatalf("%s at 2x tolerance: %v", c.intent, err)
		}
		t.Logf("%-28s tol=%4d  exact=%5d  at_tol=%5d  at_2x=%5d", c.intent, c.tol, exact, atTol, at2x)

		if exact != ScoreBasisPoints {
			t.Errorf("%s: an exact match scored %d, want %d", c.intent, exact, ScoreBasisPoints)
		}
		// Score must fall as error grows, or the tolerance is not being applied.
		if atTol >= exact || at2x > atTol {
			t.Errorf("%s: score is not monotonic in error: exact=%d at_tol=%d at_2x=%d",
				c.intent, exact, atTol, at2x)
		}
	}
}
