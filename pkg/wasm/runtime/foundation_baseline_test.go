//go:build cgo

package runtime

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The foundation baseline: the zero-change package the node builds from the head file the
// manifest pins. The proof it is the same thing as a head-only adapter is that it scores the
// same f32 bits as one (a package with every LoRA matrix zero and the same head).

// headOf returns the head tensors of a fixture package: raw bytes and shapes.
func headOf(t *testing.T, pkg []byte) (w, b []byte, rows, cols int) {
	t.Helper()
	h, dataStart, err := ParseLoRAHeader(pkg)
	if err != nil {
		t.Fatal(err)
	}
	for _, te := range h.Tensors {
		raw := pkg[dataStart+int(te.Offset) : dataStart+int(te.Offset+te.Length)]
		switch te.Name {
		case "head.weight":
			w, rows, cols = raw, te.Shape[0], te.Shape[1]
		case "head.bias":
			b = raw
		}
	}
	if w == nil || b == nil {
		t.Fatal("the fixture has no head")
	}
	return w, b, rows, cols
}

// headOnly is pkg with every LoRA matrix zeroed and the same head: the head-only package a
// kit export of "the foundation, no adapter" gives, built for foundation hash.
func headOnly(t *testing.T, pkg []byte, hash string) []byte {
	t.Helper()
	h, dataStart, err := ParseLoRAHeader(pkg)
	if err != nil {
		t.Fatal(err)
	}
	meta := map[string]string{}
	for k, v := range h.Metadata {
		meta[k] = v
	}
	meta["foundation_hash"] = hash
	var ts []stTensor
	for _, te := range h.Tensors {
		st := stTensor{name: te.Name, shape: te.Shape}
		if strings.HasPrefix(te.Name, "head.") {
			st.data = pkg[dataStart+int(te.Offset) : dataStart+int(te.Offset+te.Length)]
		}
		ts = append(ts, st)
	}
	out, err := encodeSafetensors(meta, ts)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// copyFoundation copies the tiny foundation into a temp dir, optionally with a head file
// (made from the judgment fixture's head) listed in the manifest. mutate may change the
// manifest map before it is written. It returns the config for it.
func copyFoundation(t *testing.T, withHead bool, mutate func(m map[string]any, dir string)) FoundationConfig {
	t.Helper()
	dir := t.TempDir()
	for _, n := range []string{"foundation.onnx", "foundation.onnx.data"} {
		if err := os.WriteFile(filepath.Join(dir, n), readLoRAFixture(t, "tiny_foundation/"+n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	var m map[string]any
	if err := json.Unmarshal(readLoRAFixture(t, "tiny_foundation/foundation.json"), &m); err != nil {
		t.Fatal(err)
	}
	if withHead {
		w, b, rows, cols := headOf(t, readLoRAFixture(t, fixtureJudgment))
		head, err := encodeSafetensors(map[string]string{"format": "tg-foundation-head-v1"},
			[]stTensor{{"head.weight", []int{rows, cols}, w}, {"head.bias", []int{cols}, b}})
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "head.safetensors"), head, 0o644); err != nil {
			t.Fatal(err)
		}
		m["head"], m["head_sha256"] = "head.safetensors", sha256Hex(head)
	}
	if mutate != nil {
		mutate(m, dir)
	}
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	mp := filepath.Join(dir, "foundation.json")
	if err := os.WriteFile(mp, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := fixtureConfig(t)
	cfg.ModelPath, cfg.ModelHash = mp, sha256Hex(raw)
	return cfg
}

// The baseline scores the same bits as the head-only package, for both classes, on the
// fixture's inputs (up to 512 tokens).
func TestBaseline_ScoresTheSameBitsAsTheHeadOnlyPackage(t *testing.T) {
	cfg := copyFoundation(t, true, nil)
	f := loadFoundationWith(t, cfg)
	if !f.HasBaseline() {
		t.Fatal("a manifest with a head entry has a baseline")
	}
	exp := loadExpected(t)
	for _, cls := range []string{ClassJudgment, ClassHybrid} {
		base, err := f.BaselinePackage(cls)
		if err != nil {
			t.Fatalf("%s: %v", cls, err)
		}
		// The head-only package: the same head, every LoRA matrix zero (the class is metadata).
		ref := withMetaValue(t, headOnly(t, readLoRAFixture(t, fixtureJudgment), f.Hash()), "class", cls)
		baseRT, refRT := newRT(t, f, base, cls), newRT(t, f, ref, cls)
		for i, ids := range exp.Inputs {
			if got, want := scoreBits(t, baseRT, ids), scoreBits(t, refRT, ids); got != want {
				t.Errorf("%s input %d (%d tokens): baseline 0x%08x, head-only package 0x%08x", cls, i, len(ids), got, want)
			}
		}
		// It really is the head: a different head gives different scores, so the match above is not vacuous.
		other := rewriteHeadBias(t, ref, 1.5)
		if scoreBits(t, newRT(t, f, other, cls), exp.Inputs[0]) == scoreBits(t, baseRT, exp.Inputs[0]) {
			t.Errorf("%s: a different head bias must change the score", cls)
		}
	}
}

func rewriteHeadBias(t *testing.T, pkg []byte, v float32) []byte {
	t.Helper()
	out := append([]byte(nil), pkg...)
	at := tensorDataOffset(t, out, "head.bias")
	binary.LittleEndian.PutUint32(out[at:], math.Float32bits(v))
	return withMetaValue(t, out, "intent", "OTHER_HEAD")
}

// The package is a normal lora-v2 package for this foundation: it passes every check an
// adapter does, its bytes are the same every time, and the class follows the intent.
func TestBaseline_IsAValidDeterministicPackage(t *testing.T) {
	f := loadFoundationWith(t, copyFoundation(t, true, nil))
	for _, cls := range []string{ClassJudgment, ClassHybrid} {
		a, err := f.BaselinePackage(cls)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := f.BaselinePackage(cls)
		if string(a) != string(b) {
			t.Errorf("%s: two builds differ", cls)
		}
		ad, err := ParseLoRAAdapter(a, f.Expect(cls))
		if err != nil {
			t.Fatalf("%s: the node's own checks refuse the baseline: %v", cls, err)
		}
		if ad.Header.Intent != BaselineIntent || ad.Header.Class != cls || ad.Header.Rank != 1 {
			t.Errorf("%s: header %+v", cls, ad.Header)
		}
		if _, err := ParseLoRAAdapter(a, f.Expect(map[string]string{ClassJudgment: ClassHybrid, ClassHybrid: ClassJudgment}[cls])); LoRARejectReason(err) != LoRAReasonClassMismatch {
			t.Errorf("%s: the baseline must carry the class it was built for, got %v", cls, err)
		}
	}
	if _, err := f.BaselinePackage("comparator"); err == nil {
		t.Error("only judgment and hybrid have a baseline")
	}
}

// Today's released foundation has no head entry: it starts, it has no baseline.
func TestBaseline_OldFoundationStartsWithoutOne(t *testing.T) {
	f := loadFixtureFoundation(t)
	if f.HasBaseline() {
		t.Fatal("the released fixture foundation ships no head")
	}
	if _, err := f.BaselinePackage(ClassJudgment); !errors.Is(err, ErrNoBaseline) {
		t.Fatalf("want ErrNoBaseline, got %v", err)
	}
}

// A head entry that does not match its file refuses to start, and a half entry is refused.
func TestBaseline_HeadEntryMustMatchItsFile(t *testing.T) {
	cases := map[string]func(m map[string]any, dir string){
		"wrong hash": func(m map[string]any, _ string) { m["head_sha256"] = strings.Repeat("0", 64) },
		"file changed after the manifest was written": func(m map[string]any, dir string) {
			p := filepath.Join(dir, "head.safetensors")
			b, _ := os.ReadFile(p)
			b[len(b)-1] ^= 1
			_ = os.WriteFile(p, b, 0o644)
		},
		"missing file": func(m map[string]any, dir string) { _ = os.Remove(filepath.Join(dir, "head.safetensors")) },
		"path outside": func(m map[string]any, _ string) { m["head"] = "../head.safetensors" },
		"hash only":    func(m map[string]any, _ string) { delete(m, "head") },
		"name only":    func(m map[string]any, _ string) { delete(m, "head_sha256") },
	}
	for name, mut := range cases {
		cfg := copyFoundation(t, true, mut)
		f, err := LoadFoundation(context.Background(), cfg)
		if err == nil {
			f.Close(context.Background())
			t.Errorf("%s: the node started", name)
			continue
		}
		if name == "wrong hash" || strings.HasPrefix(name, "file changed") {
			if !errors.Is(err, ErrFoundationMismatch) {
				t.Errorf("%s: want ErrFoundationMismatch, got %v", name, err)
			}
		}
	}
}

// A head with the wrong width for the graph has a hash that matches but no usable baseline.
func TestBaseline_WrongShapeIsRefused(t *testing.T) {
	cfg := copyFoundation(t, true, func(m map[string]any, dir string) {
		head, err := encodeSafetensors(map[string]string{"format": "tg-foundation-head-v1"},
			[]stTensor{{"head.weight", []int{3, 2}, nil}, {"head.bias", []int{2}, nil}})
		if err != nil {
			panic(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "head.safetensors"), head, 0o644); err != nil {
			panic(err)
		}
		m["head_sha256"] = sha256Hex(head)
	})
	f := loadFoundationWith(t, cfg)
	if f.HasBaseline() {
		t.Fatal("a head of the wrong size is no baseline")
	}
	if _, err := f.BaselinePackage(ClassJudgment); err == nil || errors.Is(err, ErrNoBaseline) {
		t.Fatalf("want a shape error, got %v", err)
	}
}

// A head file edited on disk after start is never used.
func TestBaseline_HeadChangedAfterStartIsRefused(t *testing.T) {
	cfg := copyFoundation(t, true, nil)
	f := loadFoundationWith(t, cfg)
	p := filepath.Join(filepath.Dir(cfg.ModelPath), "head.safetensors")
	b, _ := os.ReadFile(p)
	b[len(b)-1] ^= 1
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := f.BaselinePackage(ClassJudgment); !errors.Is(err, ErrFoundationMismatch) {
		t.Fatalf("want ErrFoundationMismatch, got %v", err)
	}
}
