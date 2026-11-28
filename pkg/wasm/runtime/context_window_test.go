//go:build cgo

package runtime

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func TestFoundationTwoKContext(t *testing.T) {
	const limit = 2048
	cfg := fixtureConfig(t)
	// Attention at 2k exceeds the small 512-token fixture's memory budget.
	cfg.MemoryMiB = 1024
	var manifest FoundationManifest
	if err := json.Unmarshal(readLoRAFixture(t, fixtureManifest), &manifest); err != nil {
		t.Fatal(err)
	}
	manifest.MaxTokens = limit
	dir := t.TempDir()
	for _, name := range []string{manifest.Graph, manifest.Weights} {
		if err := os.WriteFile(filepath.Join(dir, name), readLoRAFixture(t, "tiny_foundation/"+name), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	raw, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	cfg.ModelPath = filepath.Join(dir, "foundation.json")
	cfg.ModelHash = sha256Hex(raw)
	cfg.Lanes = 1
	if err := os.WriteFile(cfg.ModelPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	f := loadFoundationWith(t, cfg)
	pkg := withMetaValue(t, readLoRAFixture(t, fixtureJudgment), "foundation_hash", f.Hash())
	pkg = withMetaValue(t, pkg, "max_tokens", "2048")
	rt := newRT(t, f, pkg, ClassJudgment)
	if rt.MaxTokens() != limit || rt.Identity().MaxTokens != limit {
		t.Fatalf("2k limit lost: cap=%d identity=%+v", rt.MaxTokens(), rt.Identity())
	}
	ids := make([]int64, limit)
	for i := range ids {
		ids[i] = int64(1 + i%20)
	}
	scoreBits(t, rt, ids) // Real shared WASM engine, not a scoring stub.
	if _, err := ParseLoRAAdapter(withMetaValue(t, pkg, "max_tokens", strconv.Itoa(MaxFloatMaxTokens+1)), f.Expect(ClassJudgment)); LoRARejectReason(err) != LoRAReasonBadMaxTokens {
		t.Fatalf("adapter above host ceiling accepted: %v", err)
	}
	manifest.MaxTokens = MaxFloatMaxTokens + 1
	raw, err = json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	cfg.ModelPath = filepath.Join(dir, "over-limit.json")
	cfg.ModelHash = sha256Hex(raw)
	if err := os.WriteFile(cfg.ModelPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, weights, _, err := readManifest(cfg); err == nil {
		if weights != nil {
			weights.Close()
		}
		t.Fatal("foundation above host ceiling accepted")
	}
	legacy := newRT(t, f, withMetaValue(t, readLoRAFixture(t, fixtureJudgment), "foundation_hash", f.Hash()), ClassJudgment)
	if legacy.MaxTokens() != 512 || DefaultFloatMaxTokens != 512 {
		t.Fatalf("legacy cap changed: %d", legacy.MaxTokens())
	}
	if _, err := legacy.ScoreTokens(context.Background(), ids); err != nil {
		t.Fatalf("legacy capped scoring: %v", err)
	}
}
