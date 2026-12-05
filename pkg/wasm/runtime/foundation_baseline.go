package runtime

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// The foundation's baseline: its own score, with no trained adapter on top.
//
// The graph takes the scoring head as an input, so the foundation files alone score nothing.
// tools/minicheck/export_foundation.py therefore writes the exported model's own classifier
// next to the weights (head.safetensors, listed in the manifest with its sha256). From that
// head the node builds, in memory, a lora-v2 package whose LoRA matrices are all zero: scored
// through the normal adapter path it returns exactly what the foundation's head gives, and a
// registered adapter competes against it when the intent has no incumbent. Nothing is
// registered, and the package follows the foundation: a new foundation ships its own head.
//
// The head entry is optional. A manifest without one (an older foundation) has no baseline
// (ErrNoBaseline); a manifest whose head entry does not match its file refuses to start.

// BaselineIntent is the intent a baseline package names.
const BaselineIntent = "FOUNDATION_BASELINE"

const foundationHeadMaxBytes = 1 << 20

// ErrNoBaseline: the foundation manifest has no head entry, so there is no baseline to score.
var ErrNoBaseline = errors.New("this foundation ships no head file (re-export it with tools/minicheck/export_foundation.py), so it has no baseline score")

// foundationManifestFile is foundation.json as read from disk: the pinned artifacts plus the
// optional head file.
type foundationManifestFile struct {
	FoundationManifest
	Head       string `json:"head,omitempty"`
	HeadSHA256 string `json:"head_sha256,omitempty"`
}

// foundationHead is the verified head: weight [rows, cols] and bias [cols] as little-endian f32.
type foundationHead struct {
	rows, cols int
	weight     []byte
	bias       []byte
}

// readFoundationHead reads and verifies the head file named by mf, in dir. ErrNoBaseline when
// the manifest has no head entry; ErrFoundationMismatch when the file's sha256 differs.
func readFoundationHead(dir string, mf foundationManifestFile) (*foundationHead, error) {
	if mf.Head == "" && mf.HeadSHA256 == "" {
		return nil, ErrNoBaseline
	}
	if mf.Head == "" || mf.HeadSHA256 == "" {
		return nil, fmt.Errorf("wasm/runtime: foundation manifest: head and head_sha256 go together")
	}
	if mf.Head != filepath.Base(mf.Head) || strings.ContainsAny(mf.Head, `/\`) || mf.Head == "." || mf.Head == ".." {
		return nil, fmt.Errorf("wasm/runtime: foundation manifest names head file %q (a bare file name next to the manifest)", mf.Head)
	}
	want := normalizeSHA(mf.HeadSHA256)
	if want == "" {
		return nil, fmt.Errorf("wasm/runtime: foundation manifest: head_sha256 %q is not a sha256", mf.HeadSHA256)
	}
	p := filepath.Join(dir, mf.Head)
	st, err := os.Stat(p)
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation head: %w", err)
	}
	if st.Size() > foundationHeadMaxBytes {
		return nil, fmt.Errorf("wasm/runtime: foundation head %s is %d bytes, above %d", p, st.Size(), foundationHeadMaxBytes)
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation head: %w", err)
	}
	if got := sha256Hex(b); got != want {
		return nil, fmt.Errorf("%w: head %s has sha256 %s, the manifest pins %s", ErrFoundationMismatch, p, got, mf.HeadSHA256)
	}
	return parseFoundationHead(b)
}

// parseFoundationHead reads the head safetensors: exactly head.weight [rows, cols] and
// head.bias [cols], F32, finite, tiling the data.
func parseFoundationHead(b []byte) (*foundationHead, error) {
	_, tensors, dataStart, err := readSafetensorsHeader(b)
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation head: %w", err)
	}
	data := b[dataStart:]
	h := &foundationHead{}
	var off int64
	seen := map[string]bool{}
	for _, t := range tensors {
		n := int64(4)
		for _, d := range t.Shape {
			n *= int64(d)
		}
		if seen[t.Name] || t.DType != LoRADType || t.Offset != off || t.Length != n || off+n > int64(len(data)) {
			return nil, fmt.Errorf("wasm/runtime: foundation head: tensor %q is repeated, not F32, or does not tile the data", t.Name)
		}
		seen[t.Name] = true
		raw := data[off : off+n]
		for i := 0; i+4 <= len(raw); i += 4 {
			if f := math.Float32frombits(binary.LittleEndian.Uint32(raw[i:])); math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
				return nil, fmt.Errorf("wasm/runtime: foundation head: tensor %q holds a value that is not finite", t.Name)
			}
		}
		switch t.Name {
		case "head.weight":
			if len(t.Shape) != 2 {
				return nil, fmt.Errorf("wasm/runtime: foundation head: head.weight shape %v, want [hidden, classes]", t.Shape)
			}
			h.rows, h.cols, h.weight = t.Shape[0], t.Shape[1], raw
		case "head.bias":
			h.bias = raw
		default:
			return nil, fmt.Errorf("wasm/runtime: foundation head: unexpected tensor %q", t.Name)
		}
		off += n
	}
	if off != int64(len(data)) || h.weight == nil || h.bias == nil || len(h.bias) != 4*h.cols {
		return nil, fmt.Errorf("wasm/runtime: foundation head: want exactly head.weight [hidden, classes] and head.bias [classes]")
	}
	return h, nil
}

// HasBaseline reports whether this foundation ships a head file, so BaselinePackage can work.
func (f *Foundation) HasBaseline() bool {
	_, err := f.baselineHead()
	return err == nil
}

// baselineHead re-reads the manifest (its hash is checked again) and the head it pins, so a
// file changed on disk after start is never used.
func (f *Foundation) baselineHead() (*foundationHead, error) {
	raw, err := os.ReadFile(f.cfg.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation manifest: %w", err)
	}
	if got := sha256Hex(raw); got != f.cfg.ModelHash {
		return nil, fmt.Errorf("%w: manifest %s has sha256 %s, %s=%s", ErrFoundationMismatch, f.cfg.ModelPath, got, FoundationModelHashEnv, f.cfg.ModelHash)
	}
	var mf foundationManifestFile
	if err := json.Unmarshal(raw, &mf); err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation manifest: %w", err)
	}
	h, err := readFoundationHead(filepath.Dir(f.cfg.ModelPath), mf)
	if err != nil {
		return nil, err
	}
	if h.rows != f.spec.HiddenSize || h.cols != f.spec.HeadClasses {
		return nil, fmt.Errorf("wasm/runtime: foundation head is [%d, %d], the foundation graph needs [%d, %d]", h.rows, h.cols, f.spec.HiddenSize, f.spec.HeadClasses)
	}
	return h, nil
}

// BaselinePackage is the zero-change lora-v2 package for class (ClassJudgment or ClassHybrid):
// rank 1 on one target with every A and B zero, and the foundation's own head. The bytes are
// canonical, so the same foundation always gives the same package and the same hash. It
// returns ErrNoBaseline for a foundation without a head file.
func (f *Foundation) BaselinePackage(class string) ([]byte, error) {
	if class != ClassJudgment && class != ClassHybrid {
		return nil, fmt.Errorf("wasm/runtime: baseline class %q; want %q or %q", class, ClassJudgment, ClassHybrid)
	}
	h, err := f.baselineHead()
	if err != nil {
		return nil, err
	}
	targets := f.spec.TargetNames()
	if len(targets) == 0 {
		return nil, fmt.Errorf("wasm/runtime: foundation spec has no LoRA targets")
	}
	target := targets[0]
	dims := f.spec.Targets[target]
	mods, _ := json.Marshal([]string{target})
	meta := map[string]string{
		"format_version": strconv.Itoa(LoRAFormatVersion), "abi": LoRAABI, "class": class, "intent": BaselineIntent,
		"foundation_hash": f.cfg.ModelHash, "foundation_version": f.cfg.Version, "tokenizer_hash": f.cfg.TokenizerSH,
		"rank": "1", "alpha": "1", "target_modules": string(mods), "max_tokens": strconv.Itoa(f.manifest.MaxTokens),
	}
	var ts []stTensor
	for l := 0; l < f.spec.NumLayers; l++ {
		ts = append(ts,
			stTensor{fmt.Sprintf("lora.%d.%s.A", l, target), []int{dims[0], 1}, nil},
			stTensor{fmt.Sprintf("lora.%d.%s.B", l, target), []int{1, dims[1]}, nil})
	}
	ts = append(ts, stTensor{"head.weight", []int{h.rows, h.cols}, h.weight}, stTensor{"head.bias", []int{h.cols}, h.bias})
	return encodeSafetensors(meta, ts)
}

// stTensor is one F32 tensor to write; data nil means zeros.
type stTensor struct {
	name  string
	shape []int
	data  []byte
}

// encodeSafetensors writes the canonical container: tensors sorted by name, data in that
// order, the header JSON compact with sorted keys and padded to 8 bytes, so the same inputs
// always give the same bytes (the layout tools/minicheck/lorav2.py safetensors_bytes writes).
func encodeSafetensors(meta map[string]string, ts []stTensor) ([]byte, error) {
	sort.Slice(ts, func(i, j int) bool { return ts[i].name < ts[j].name })
	header := map[string]any{"__metadata__": meta}
	var body []byte
	for _, t := range ts {
		n := 4
		for _, d := range t.shape {
			n *= d
		}
		data := t.data
		if data == nil {
			data = make([]byte, n)
		}
		if len(data) != n {
			return nil, fmt.Errorf("wasm/runtime: tensor %s: %d bytes, its shape needs %d", t.name, len(data), n)
		}
		header[t.name] = safetensorsEntry{DType: LoRADType, Shape: t.shape, DataOffsets: [2]int64{int64(len(body)), int64(len(body) + n)}}
		body = append(body, data...)
	}
	hj, err := json.Marshal(header) // map keys are sorted: the same bytes every time
	if err != nil {
		return nil, err
	}
	for (loraPreamble+len(hj))%8 != 0 {
		hj = append(hj, ' ')
	}
	out := binary.LittleEndian.AppendUint64(make([]byte, 0, loraPreamble+len(hj)+len(body)), uint64(len(hj)))
	out = append(out, hj...)
	return append(out, body...), nil
}
