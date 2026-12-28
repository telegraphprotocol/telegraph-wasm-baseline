package runtime

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/rs/zerolog/log"

	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/perftrace"
	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/wasm/wasmbin"
)

// The shared Foundation Model: ONE frozen F32 graph (MiniCheck-DeBERTa-v3-Large, LoRA
// branches and the 2-class scoring head as graph inputs) in ONE persistent full-WASM
// environment (foundation_env.go) per validator process: one resident weight set, shared by
// every Evaluator adapter and every score, scored by `Lanes` engine threads over that one
// weight set. An adapter is a lora-v2 safetensors delta package (lora_adapter.go) loaded into
// the environment's bounded resident cache; the foundation is never mutated or copied.
//
// This is the sole Evaluator execution path: there is no pool of full model copies, no other
// runtime and no native inference. A missing or invalid artifact refuses to start; a failed
// score is an error under the existing retry rules, never a score from somewhere else.
//
// Engine ABI 3 (engines/foundation): a wasm32-wasip1-threads command importing one shared
// memory (env.memory) and the tg host protocol; see foundation_env.go.
const (
	FoundationABIVersion = 4

	// Env: the pinned foundation. FOUNDATION_MODEL_PATH is the foundation manifest
	// (foundation.json, written by tools/minicheck/export_foundation.py) and
	// FOUNDATION_MODEL_HASH its sha256: the foundation identity F every adapter names. The
	// manifest pins the graph and weights files (sha256), the base model revision and the
	// tokenizer; every file is checked before anything loads.
	FoundationModelPathEnv    = "FOUNDATION_MODEL_PATH"
	FoundationModelHashEnv    = "FOUNDATION_MODEL_HASH"
	FoundationModelVersionEnv = "FOUNDATION_MODEL_VERSION"
	FoundationEngineWasmEnv   = "FOUNDATION_ENGINE_WASM_PATH"
	FoundationEngineHashEnv   = "FOUNDATION_ENGINE_WASM_HASH"
	// FoundationLanesEnv is how many engine threads collaborate over the one resident
	// weight set (0 ULP invariant to lane count). Unset: DefaultLanes, one per physical
	// core this process may run on.
	FoundationLanesEnv = "FOUNDATION_LANES"
	// FoundationMemoryEnv caps the environment's shared linear memory (MiB, default
	// DefaultFoundationMemoryMiB; at most 64 GiB on Memory64, further bounded by the
	// engine artifact's declared maximum).
	FoundationMemoryEnv = "FOUNDATION_MEMORY_MIB"
	MaxFoundationLanes  = 64
	// DefaultFoundationMemoryMiB is the Memory64 shared linear memory cap: ~1.8 GiB for
	// packed MiniCheck weights + precomputed rel_proj, up to 1.5 GiB for permanent
	// resident adapters, and shared batch activation workspaces.
	DefaultFoundationMemoryMiB = 6144

	// The bounded resident adapter cache: keyed permanently by wasm_hash so every active
	// adapter (~3.5-13 MB sparse rank-r + rel_A) stays resident with zero evictions.
	FoundationDeltaCacheMaxEnv   = "FOUNDATION_DELTA_CACHE_MAX"
	FoundationDeltaCacheBytesEnv = "FOUNDATION_DELTA_CACHE_BYTES"
	DefaultDeltaCacheMax         = 256
	DefaultDeltaCacheBytes       = int64(1536) << 20

	// FoundationManifestFormat is the manifest format this node reads.
	FoundationManifestFormat = "tg-foundation-v3"
	// FoundationLoadTimeout bounds the engine's load (parse + optimize, measured ~9 s for
	// MiniCheck on one core).
	FoundationLoadTimeout = 10 * time.Minute

	foundationStdioCap      = 16 << 10
	foundationMaxGraphBytes = int64(256) << 20
	foundationMaxManifest   = int64(64) << 10
)

// Retired operational settings: the per-instance pool and the watchdog/loop interrupt
// modes do not exist in the shared environment. Setting one refuses to start rather than
// being silently ignored.
var retiredFoundationEnv = map[string]string{
	"FOUNDATION_POOL_SIZE": "the foundation is one shared environment; set " + FoundationLanesEnv + " (scoring threads over the one weight set)",
	"FOUNDATION_INTERRUPT": "cancellation is always in-guest (cancel word + epoch deadline)",
}

// ErrFoundationMismatch marks a configured file whose sha256 is not the configured one. The
// node refuses to start on it.
var ErrFoundationMismatch = errors.New("foundation file hash mismatch")

// FoundationConfig locates the Foundation Model and its engine.
type FoundationConfig struct {
	ModelPath   string // the foundation manifest
	ModelHash   string // its sha256, lowercase hex (F)
	Version     string
	EnginePath  string
	EngineHash  string // sha256, lowercase hex
	Lanes       int
	TokenizerSH string // the node's pinned tokenizer digest; must equal the manifest's
	// DeltaCacheMax / DeltaCacheBytes bound the resident adapter cache (0 = the defaults).
	DeltaCacheMax   int
	DeltaCacheBytes int64
	// MemoryMiB caps the environment's shared memory (0 = DefaultFoundationMemoryMiB).
	MemoryMiB int
}

// FoundationManifest is foundation.json: the pinned foundation artifacts.
type FoundationManifest struct {
	Format          string `json:"format"`
	Model           string `json:"model"`
	Revision        string `json:"revision"`
	Layout          string `json:"layout"`
	Precision       string `json:"precision"`
	Graph           string `json:"graph"`
	GraphSHA256     string `json:"graph_sha256"`
	Weights         string `json:"weights"`
	WeightsSHA256   string `json:"weights_sha256"`
	WeightsBytes    int64  `json:"weights_bytes"`
	TokenizerSHA256 string `json:"tokenizer_sha256"`
	// Tokenizer optionally names the tokenizer.json shipped next to the manifest (a bare file
	// name). The node loads it when TOKENIZER_JSON is unset, so the base model (graph,
	// weights, tokenizer) is chosen by the manifest alone.
	Tokenizer string `json:"tokenizer,omitempty"`
	VocabSize int    `json:"vocab_size"`
	MaxTokens int    `json:"max_tokens"`
}

// DefaultLanes is the scoring thread count when FOUNDATION_LANES is unset: one per
// physical core this process may run on (cpus = poolCPUs(), two per core), 1..16. A lane is
// one single-threaded score; the weights are shared, so a lane costs only its workspace.
func DefaultLanes(cpus int) int {
	n := cpus / 2
	if n < 1 {
		n = 1
	}
	if n > MaxFoundationLanes {
		n = MaxFoundationLanes
	}
	return n
}

// availableMemoryBytes is the memory this process may use on Linux: MemTotal,
// capped by a cgroup limit when one is set (a container). 0 elsewhere, when
// the size is unknown.
func availableMemoryBytes() int64 {
	var total int64
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, line := range strings.Split(string(b), "\n") {
			if strings.HasPrefix(line, "MemTotal:") {
				f := strings.Fields(line)
				if len(f) >= 2 {
					if kb, err := strconv.ParseInt(f[1], 10, 64); err == nil {
						total = kb * 1024
					}
				}
			}
		}
	}
	for _, p := range []string{"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"} {
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		v := strings.TrimSpace(string(b))
		if v == "max" {
			continue
		}
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n > 0 && n < 1<<50 && (total == 0 || n < total) {
			total = n
		}
	}
	return total
}

// AvailableMemoryBytes is availableMemoryBytes for other packages, so the
// foundation environment and the adapter budget size themselves from one number.
func AvailableMemoryBytes() int64 { return availableMemoryBytes() }

func defaultFoundationMemoryMiB() int {
	mib := DefaultFoundationMemoryMiB
	if avail := availableMemoryBytes(); avail > 0 && avail < 8<<30 {
		clamped := int((avail * 3 / 4) >> 20)
		if clamped < 1024 {
			clamped = 1024
		}
		if clamped < mib {
			mib = clamped
		}
	}
	return mib
}

// FoundationResidentBytes is the RAM the shared MiniCheck environment will hold
// (the configured FOUNDATION_MEMORY_MIB cap), 0 when no foundation is configured.
func FoundationResidentBytes() int64 {
	c, err := FoundationConfigFromEnv("")
	if err != nil || !c.Enabled() {
		return 0
	}
	mib := c.MemoryMiB
	if mib <= 0 {
		mib = defaultFoundationMemoryMiB()
	}
	return int64(mib) << 20
}

// Enabled reports whether a foundation is configured at all.
func (c FoundationConfig) Enabled() bool { return strings.TrimSpace(c.ModelPath) != "" }

// FoundationConfigFromEnv reads the FOUNDATION_* variables. tokenizerHash is the digest of
// the tokenizer the node loaded. It returns an error for a half-configured foundation or a
// retired setting.
func FoundationConfigFromEnv(tokenizerHash string) (FoundationConfig, error) {
	c := FoundationConfig{
		ModelPath:       strings.TrimSpace(os.Getenv(FoundationModelPathEnv)),
		ModelHash:       normalizeSHA(os.Getenv(FoundationModelHashEnv)),
		Version:         strings.TrimSpace(os.Getenv(FoundationModelVersionEnv)),
		EnginePath:      strings.TrimSpace(os.Getenv(FoundationEngineWasmEnv)),
		EngineHash:      normalizeSHA(os.Getenv(FoundationEngineHashEnv)),
		Lanes:           DefaultLanes(poolCPUs()),
		TokenizerSH:     tokenizerHash,
		DeltaCacheMax:   DefaultDeltaCacheMax,
		DeltaCacheBytes: DefaultDeltaCacheBytes,
		MemoryMiB:       defaultFoundationMemoryMiB(),
	}
	for k, why := range retiredFoundationEnv {
		if strings.TrimSpace(os.Getenv(k)) != "" {
			return c, fmt.Errorf("%s is no longer supported: %s", k, why)
		}
	}
	if !c.Enabled() {
		return c, nil
	}
	if c.ModelHash == "" {
		return c, fmt.Errorf("%s is set but %s is not: the foundation hash is required", FoundationModelPathEnv, FoundationModelHashEnv)
	}
	if c.EnginePath == "" {
		return c, fmt.Errorf("%s is set but %s is not: the engine module is required", FoundationModelPathEnv, FoundationEngineWasmEnv)
	}
	if c.EngineHash == "" {
		return c, fmt.Errorf("%s is set but %s is not: the engine hash is required", FoundationEngineWasmEnv, FoundationEngineHashEnv)
	}
	if v := strings.TrimSpace(os.Getenv(FoundationLanesEnv)); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > MaxFoundationLanes {
			return c, fmt.Errorf("%s=%q: want a whole number in 1..%d", FoundationLanesEnv, v, MaxFoundationLanes)
		}
		c.Lanes = n
	}
	if v := strings.TrimSpace(os.Getenv(FoundationMemoryEnv)); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 64 || n > 65536 {
			return c, fmt.Errorf("%s=%q: want MiB in 64..65536", FoundationMemoryEnv, v)
		}
		c.MemoryMiB = n
	}
	if v := strings.TrimSpace(os.Getenv(FoundationDeltaCacheMaxEnv)); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return c, fmt.Errorf("%s=%q: want a whole number >= 1", FoundationDeltaCacheMaxEnv, v)
		}
		c.DeltaCacheMax = n
	}
	if v := strings.TrimSpace(os.Getenv(FoundationDeltaCacheBytesEnv)); v != "" {
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil || n < 1 {
			return c, fmt.Errorf("%s=%q: want bytes >= 1", FoundationDeltaCacheBytesEnv, v)
		}
		c.DeltaCacheBytes = n
	}
	return c, nil
}

func normalizeSHA(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.TrimPrefix(s, "0x")
	if len(s) != 64 {
		return ""
	}
	if _, err := hex.DecodeString(s); err != nil {
		return ""
	}
	return s
}

// SHA256File is the lowercase hex sha256 of a file (streamed).
func SHA256File(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// Foundation is the loaded, shared Foundation Model: the compiled engine and one live
// environment holding the weights. Safe for concurrent use.
type Foundation struct {
	cfg      FoundationConfig
	spec     FoundationSpec
	manifest FoundationManifest
	rt       *envRuntime
	art      envArtifacts
	weightSt os.FileInfo

	mu     sync.Mutex // guards env / closed / adapters / handles / line
	env    *foundationEnv
	closed bool
	// adapters is the resident cache of the live environment keyed by lowercase wasm_hash
	// (cleared on rebuild). Multiple LoRARuntime handles for the same wasm_hash share one
	// resident guest adapter with reference/pin counting and zero duplicate OP_LOAD calls.
	adapters       map[string]*residentAdapter
	nextHandle     uint32
	tick           uint64
	resBytes       uint64
	ctlMu          sync.Mutex // one control request at a time
	line           slotLine   // loads waiting for a slot, first come first served
	laneq          *laneQueue // batch queue (all engine lanes collaborate on each active batch)
	maxBatchTokens int        // token cap per micro-batch (defaults to DefaultMaxBatchTokens)

	envsBuilt      atomic.Int64
	cacheLoads     atomic.Int64
	cacheEvictions atomic.Int64
	peakMemory     atomic.Uint64
}

type residentAdapter struct {
	hash    string
	handle  uint32
	bytes   uint64
	lastUse uint64
	pins    int
	loading chan struct{} // closed when the load finished (ok or not)
	err     error
}

// DeltaCacheStats is the state of the resident adapter cache.
type DeltaCacheStats struct {
	MaxEntries    int    `json:"max_entries"`
	MaxBytes      int64  `json:"max_bytes"`
	Instances     int    `json:"instances"` // live environments (1)
	Resident      int    `json:"resident"`
	ResidentBytes uint64 `json:"resident_bytes"`
	Loads         int64  `json:"loads"`
	Evictions     int64  `json:"evictions"`
}

// readManifest reads and checks the manifest and its files against cfg. It returns the
// manifest, the verified graph bytes and the opened, verified weights file.
func readManifest(cfg FoundationConfig) (FoundationManifest, []byte, *os.File, os.FileInfo, error) {
	var m FoundationManifest
	st, err := os.Stat(cfg.ModelPath)
	if err != nil {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation manifest: %w", err)
	}
	if st.Size() > foundationMaxManifest {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation manifest %s is %d bytes", cfg.ModelPath, st.Size())
	}
	raw, err := os.ReadFile(cfg.ModelPath)
	if err != nil {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation manifest: %w", err)
	}
	if got := sha256Hex(raw); got != cfg.ModelHash {
		return m, nil, nil, nil, fmt.Errorf("%w: manifest %s has sha256 %s, %s=%s", ErrFoundationMismatch, cfg.ModelPath, got, FoundationModelHashEnv, cfg.ModelHash)
	}
	var mf foundationManifestFile
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&mf); err != nil {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation manifest: %w", err)
	}
	m = mf.FoundationManifest
	// The optional head entry is checked here, before anything loads: a wrong hash refuses to start.
	if _, err := readFoundationHead(filepath.Dir(cfg.ModelPath), mf); err != nil && !errors.Is(err, ErrNoBaseline) {
		return m, nil, nil, nil, err
	}
	if m.Format != FoundationManifestFormat {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation manifest format %q, this node reads %q", m.Format, FoundationManifestFormat)
	}
	if m.Precision != "f32" || m.VocabSize < 1 || m.MaxTokens < 2 || m.MaxTokens > MaxFloatMaxTokens {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation manifest: precision %q, vocab %d, max_tokens %d", m.Precision, m.VocabSize, m.MaxTokens)
	}
	if cfg.TokenizerSH == "" || !strings.EqualFold(m.TokenizerSHA256, cfg.TokenizerSH) {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: the foundation was exported for tokenizer %s, this node loaded %s", short(m.TokenizerSHA256), short(cfg.TokenizerSH))
	}
	dir := filepath.Dir(cfg.ModelPath)
	file := func(name string) (string, error) {
		if name == "" || name != filepath.Base(name) || strings.ContainsAny(name, `/\`) || name == "." || name == ".." {
			return "", fmt.Errorf("wasm/runtime: foundation manifest names file %q (a bare file name next to the manifest)", name)
		}
		return filepath.Join(dir, name), nil
	}
	gp, err := file(m.Graph)
	if err != nil {
		return m, nil, nil, nil, err
	}
	wp, err := file(m.Weights)
	if err != nil {
		return m, nil, nil, nil, err
	}
	gst, err := os.Stat(gp)
	if err != nil {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation graph: %w", err)
	}
	if gst.Size() > foundationMaxGraphBytes {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation graph %s is %d bytes, above %d", gp, gst.Size(), foundationMaxGraphBytes)
	}
	graph, err := os.ReadFile(gp)
	if err != nil {
		return m, nil, nil, nil, fmt.Errorf("wasm/runtime: foundation graph: %w", err)
	}
	if got := sha256Hex(graph); got != normalizeSHA(m.GraphSHA256) {
		return m, nil, nil, nil, fmt.Errorf("%w: graph %s has sha256 %s, the manifest pins %s", ErrFoundationMismatch, gp, got, m.GraphSHA256)
	}
	wf, wst, err := openVerified(wp, m.WeightsSHA256, m.WeightsBytes)
	if err != nil {
		return m, nil, nil, nil, err
	}
	return m, graph, wf, wst, nil
}

// ManifestTokenizer reads the manifest at path, checks its sha256 against hash, and returns
// the tokenizer digest it pins and the path of the tokenizer.json it ships ("" when it names
// none). The node uses it to load the foundation's own tokenizer before the foundation.
func ManifestTokenizer(path, hash string) (sha, tokPath string, err error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", "", fmt.Errorf("wasm/runtime: foundation manifest: %w", err)
	}
	if got := sha256Hex(raw); got != normalizeSHA(hash) {
		return "", "", fmt.Errorf("%w: manifest %s has sha256 %s, %s=%s", ErrFoundationMismatch, path, got, FoundationModelHashEnv, hash)
	}
	var m FoundationManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return "", "", fmt.Errorf("wasm/runtime: foundation manifest: %w", err)
	}
	if m.Tokenizer != "" {
		if m.Tokenizer != filepath.Base(m.Tokenizer) || strings.ContainsAny(m.Tokenizer, `/\`) {
			return "", "", fmt.Errorf("wasm/runtime: foundation manifest names tokenizer %q (a bare file name next to the manifest)", m.Tokenizer)
		}
		tokPath = filepath.Join(filepath.Dir(path), m.Tokenizer)
	}
	return normalizeSHA(m.TokenizerSHA256), tokPath, nil
}

// openVerified opens path, checks its size and sha256 (streamed) and returns the open file
// and its stat (re-checked after every load: a file changed on disk is never read silently).
func openVerified(path, sha string, size int64) (*os.File, os.FileInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("wasm/runtime: foundation weights: %w", err)
	}
	st, err := f.Stat()
	if err != nil || st.Size() != size {
		f.Close()
		return nil, nil, fmt.Errorf("wasm/runtime: foundation weights %s: size %v, the manifest pins %d (%v)", path, sizeOf(st), size, err)
	}
	h := sha256.New()
	if _, err := io.Copy(h, io.NewSectionReader(f, 0, size)); err != nil {
		f.Close()
		return nil, nil, fmt.Errorf("wasm/runtime: foundation weights: %w", err)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != normalizeSHA(sha) {
		f.Close()
		return nil, nil, fmt.Errorf("%w: weights %s have sha256 %s, the manifest pins %s", ErrFoundationMismatch, path, got, sha)
	}
	return f, st, nil
}

func sizeOf(st os.FileInfo) int64 {
	if st == nil {
		return -1
	}
	return st.Size()
}

// unchanged reports whether the open weights file is still the verified one.
func (f *Foundation) unchanged() error {
	st, err := f.art.weights.Stat()
	if err != nil {
		return err
	}
	if st.Size() != f.weightSt.Size() || !st.ModTime().Equal(f.weightSt.ModTime()) || !os.SameFile(st, f.weightSt) {
		return fmt.Errorf("%w: the foundation weights changed on disk after they were verified", ErrFoundationMismatch)
	}
	return nil
}

// LoadFoundation checks every pinned file, compiles the engine and starts the shared
// environment. It refuses (and loads nothing) when any hash differs from its pin.
func LoadFoundation(ctx context.Context, cfg FoundationConfig) (*Foundation, error) {
	if !cfg.Enabled() {
		return nil, fmt.Errorf("wasm/runtime: no foundation configured (%s)", FoundationModelPathEnv)
	}
	if cfg.Lanes < 1 {
		cfg.Lanes = 1
	}
	if cfg.Lanes > MaxFoundationLanes {
		cfg.Lanes = MaxFoundationLanes
	}
	if cfg.TokenizerSH == "" {
		return nil, fmt.Errorf("wasm/runtime: foundation needs the node's tokenizer hash")
	}
	if cfg.DeltaCacheMax < 1 {
		cfg.DeltaCacheMax = DefaultDeltaCacheMax
	}
	if cfg.DeltaCacheBytes < 1 {
		cfg.DeltaCacheBytes = DefaultDeltaCacheBytes
	}
	if cfg.MemoryMiB <= 0 {
		cfg.MemoryMiB = defaultFoundationMemoryMiB()
	}
	if cfg.MemoryMiB > 65536 {
		cfg.MemoryMiB = 65536
	}
	engine, err := os.ReadFile(cfg.EnginePath)
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation engine: %w", err)
	}
	if got := sha256Hex(engine); got != cfg.EngineHash {
		return nil, fmt.Errorf("%w: engine %s has sha256 %s, %s=%s", ErrFoundationMismatch, cfg.EnginePath, got, FoundationEngineHashEnv, cfg.EngineHash)
	}
	if err := CheckFoundationEngine(engine); err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation engine: %w", err)
	}
	m, graph, wf, wst, err := readManifest(cfg)
	if err != nil {
		return nil, err
	}
	rt, err := newEnvRuntime(engine)
	if err != nil {
		wf.Close()
		return nil, fmt.Errorf("wasm/runtime: foundation engine: %w", err)
	}
	f := &Foundation{cfg: cfg, manifest: m, rt: rt, art: envArtifacts{graph: graph, weights: wf, wsize: m.WeightsBytes},
		weightSt: wst, adapters: map[string]*residentAdapter{}, laneq: newLaneQueue(1), maxBatchTokens: DefaultMaxBatchTokens}
	env, spec, err := f.startEnv()
	if err != nil {
		f.closeFiles()
		return nil, err
	}
	f.env, f.spec = env, spec
	return f, nil
}

func (f *Foundation) envSpec() envSpec {
	return envSpec{lanes: f.cfg.Lanes, vocab: f.manifest.VocabSize, maxTokens: f.manifest.MaxTokens,
		maxAdapter: int(LoRADefaultMaxBytes), memMaxPages: uint64(f.cfg.MemoryMiB) << 20 / (64 << 10),
		loadTimeout: FoundationLoadTimeout}
}

// startEnv starts a fresh environment on the verified artifacts.
func (f *Foundation) startEnv() (*foundationEnv, FoundationSpec, error) {
	if err := f.unchanged(); err != nil {
		return nil, FoundationSpec{}, err
	}
	t0 := time.Now()
	env, js, err := startFoundationEnv(f.rt, f.envSpec(), f.art)
	if err != nil {
		return nil, FoundationSpec{}, err
	}
	if err := f.unchanged(); err != nil { // read while it changed: refuse what was loaded
		env.close()
		return nil, FoundationSpec{}, err
	}
	var spec FoundationSpec
	if err := json.Unmarshal([]byte(js), &spec); err != nil {
		env.close()
		return nil, FoundationSpec{}, fmt.Errorf("wasm/runtime: engine spec is not JSON: %w", err)
	}
	if err := spec.Check(); err != nil {
		env.close()
		return nil, FoundationSpec{}, fmt.Errorf("wasm/runtime: %w", err)
	}
	if spec.ABI != FoundationABIVersion || spec.VocabSize != f.manifest.VocabSize || spec.MaxTokens != f.manifest.MaxTokens || spec.Lanes != f.cfg.Lanes {
		env.close()
		return nil, FoundationSpec{}, fmt.Errorf("wasm/runtime: engine reports abi %d vocab %d max_tokens %d lanes %d", spec.ABI, spec.VocabSize, spec.MaxTokens, spec.Lanes)
	}
	f.envsBuilt.Add(1)
	f.notePeak(env.memoryBytes())
	log.Info().Int("lanes", f.cfg.Lanes).Dur("load", time.Since(t0)).Uint64("memory_bytes", env.memoryBytes()).
		Msg("[foundation] shared environment ready: one resident weight set")
	return env, spec, nil
}

func (f *Foundation) closeFiles() {
	if f.art.weights != nil {
		f.art.weights.Close()
	}
	f.rt.close()
}

func (f *Foundation) notePeak(n uint64) {
	for {
		p := f.peakMemory.Load()
		if n <= p || f.peakMemory.CompareAndSwap(p, n) {
			return
		}
	}
}

// liveEnv returns the live environment, rebuilding a retired one first.
func (f *Foundation) liveEnv() (*foundationEnv, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return nil, errors.New("wasm/runtime: foundation is closed")
	}
	if f.env != nil && !f.env.retired.Load() {
		return f.env, nil
	}
	old := f.env
	f.env = nil
	f.adapters = map[string]*residentAdapter{}
	f.resBytes = 0
	f.line.wakeAll() // waiters of the old environment must see it is gone
	if old != nil {
		go old.close()
	}
	env, spec, err := f.startEnv()
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: rebuilding the foundation environment: %w", err)
	}
	if !sameSpec(spec, f.spec) {
		env.close()
		return nil, fmt.Errorf("wasm/runtime: rebuilt foundation environment reports a different spec")
	}
	f.env = env
	return env, nil
}

func sameSpec(a, b FoundationSpec) bool {
	ja, _ := json.Marshal(a)
	jb, _ := json.Marshal(b)
	return string(ja) == string(jb)
}

// CheckFoundationEngine is the structural check of an engine module: a wasm32 command
// (exports _start and wasi_thread_start) importing only the ABI-3 host functions and one
// memory.
func CheckFoundationEngine(b []byte) error {
	imps, err := wasmImports(b)
	if err != nil {
		return err
	}
	var bad []string
	mem := 0
	for _, im := range imps {
		if !foundationEngineImports[im] {
			bad = append(bad, im)
		}
		if im == "env.memory" {
			mem++
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("imports the host does not provide: %s", strings.Join(bad, ", "))
	}
	if mem != 1 {
		return fmt.Errorf("imports %d memories, the engine shares exactly one (env.memory)", mem)
	}
	exps, err := exportNames(b)
	if err != nil {
		return err
	}
	rawImps, err := wasmbin.Imports(b)
	if err != nil {
		return err
	}
	mem64 := false
	for _, im := range rawImps {
		if im.Module == "env" && im.Name == "memory" {
			mem64 = im.Memory64
		}
	}
	req := []string{fnStart, "wasi_thread_start"}
	if mem64 {
		req = []string{fnStart, "tg_lane", "__stack_pointer"}
	}
	for _, name := range req {
		if _, ok := exps[name]; !ok {
			return fmt.Errorf("missing export %q (ABI %d)", name, FoundationABIVersion)
		}
	}
	return nil
}

// Hash is the foundation identity F: the sha256 of its manifest.
func (f *Foundation) Hash() string { return f.cfg.ModelHash }

// Version is FOUNDATION_MODEL_VERSION.
func (f *Foundation) Version() string { return f.cfg.Version }

// EngineHash is the engine module's sha256.
func (f *Foundation) EngineHash() string { return f.cfg.EngineHash }

// TokenizerHash is the digest of the tokenizer every adapter must name (T).
func (f *Foundation) TokenizerHash() string { return f.cfg.TokenizerSH }

// Manifest is the pinned foundation manifest.
func (f *Foundation) Manifest() FoundationManifest { return f.manifest }

// Spec is the LoRA input layout the engine reported.
func (f *Foundation) Spec() FoundationSpec { return f.spec }

// Interrupt names how a score is stopped: in the guest (cancel word, epoch deadline).
func (f *Foundation) Interrupt() string { return "in-guest" }

// Lanes is how many engine threads score at once over the one weight set.
func (f *Foundation) Lanes() int { return f.cfg.Lanes }

// PoolSize is the scoring parallelism the scheduler may use (the lane count).
func (f *Foundation) PoolSize() int { return f.cfg.Lanes }

// InstancesBuilt counts environments started so far (1, plus one per rebuild after a
// fault). Tests pin it.
func (f *Foundation) InstancesBuilt() int64 { return f.envsBuilt.Load() }

// MemoryBytes is the environment's linear memory: the largest measured so far. It holds
// the one weight set, the adapter cache and every lane's workspace.
func (f *Foundation) MemoryBytes() uint64 {
	f.mu.Lock()
	env := f.env
	f.mu.Unlock()
	if env != nil {
		f.notePeak(env.memoryBytes())
	}
	return f.peakMemory.Load()
}

// InstanceMemoryBytes is MemoryBytes (there is one environment).
func (f *Foundation) InstanceMemoryBytes() uint64 { return f.MemoryBytes() }

// CacheStats reports the resident adapter cache.
func (f *Foundation) CacheStats() DeltaCacheStats {
	f.mu.Lock()
	defer f.mu.Unlock()
	st := DeltaCacheStats{MaxEntries: f.cfg.DeltaCacheMax, MaxBytes: f.cfg.DeltaCacheBytes,
		Loads: f.cacheLoads.Load(), Evictions: f.cacheEvictions.Load()}
	if f.env != nil && !f.closed {
		st.Instances = 1
		for _, r := range f.adapters {
			if r.err == nil {
				st.Resident++
			}
		}
		st.ResidentBytes = f.resBytes
	}
	return st
}

// Expect is what a delta package must match to run on this foundation for an intent of
// class ("" accepts either).
func (f *Foundation) Expect(class string) LoRAExpect {
	return LoRAExpect{FoundationHash: f.cfg.ModelHash, TokenizerHash: f.cfg.TokenizerSH, Class: class, Spec: f.spec}
}

// acquireAdapter makes rt resident in env and pins it for one score. Before a load, the
// least recently scored unpinned adapters are unloaded until the new one fits the bounds.
// A load that finds no room joins the line and gets a slot in arrival order. The wait has no
// limit of its own: it ends with the caller's context, and the line keeps moving because every
// running score and load is cut off by FloatScoreTimeout.
func (f *Foundation) acquireAdapter(ctx context.Context, env *foundationEnv, rt *LoRARuntime) (uint32, error) {
	var need uint64
	var turn *slotTurn     // our place in the line, set once we have to wait
	var resumeClock func() // restarts the evaluation's time budget once the wait is over
	defer func() {
		if turn != nil {
			f.mu.Lock()
			f.line.leave(turn) // gave up or failed: do not hold the line
			f.mu.Unlock()
		}
		if resumeClock != nil {
			resumeClock()
		}
	}()
	for {
		f.mu.Lock()
		if f.env != env {
			f.mu.Unlock()
			return 0, errEnvRetired
		}
		f.tick++
		key := rt.hash
		if r, ok := f.adapters[key]; ok {
			r.pins++
			r.lastUse = f.tick
			ld := r.loading
			f.mu.Unlock()
			<-ld
			if r.err != nil {
				f.releaseAdapter(env, key)
				return 0, r.err
			}
			return r.handle, nil
		}
		need = rt.GuestBytes()
		if f.roomLocked(need) && f.line.mayTake(turn) {
			if turn != nil {
				f.line.leave(turn)
			}
			if resumeClock != nil {
				resumeClock() // the slot is ours: loading and scoring count against the budget again
			}
			break // f.mu stays held
		}
		joined := turn == nil
		if joined {
			turn = f.line.join()
			resumeClock = pauseBudgetClock(ctx)
		}
		inUse, ahead, wake := len(f.adapters), f.line.ahead(), turn.wake
		f.mu.Unlock()
		if joined {
			log.Info().Str("for_adapter", short(rt.hash)).Int("in_use", inUse).Int("ahead", ahead).Int("max_entries", f.cfg.DeltaCacheMax).Int64("max_bytes", f.cfg.DeltaCacheBytes).
				Msg("[foundation] no room for the adapter: waiting in line for a slot")
		}
		select {
		case <-wake:
		case <-ctx.Done():
			log.Warn().Str("for_adapter", short(rt.hash)).Str("work", workOf(ctx).String()).Dur("waited", time.Since(turn.since)).Int("in_use", inUse).Err(ctx.Err()).
				Msg("[foundation] the wait for an adapter slot ended before a slot was free: the caller's clock or shutdown ended it, a free retry, never the adapter's fault")
			return 0, fmt.Errorf("%w: no room for adapter %s, %d resident adapters still scoring: %w", ErrAdapterBudgetUnavailable, short(rt.hash), inUse, ctx.Err())
		}
	}
	var victims []*residentAdapter
	for len(f.adapters)+1 > f.cfg.DeltaCacheMax || f.resBytes+need > uint64(f.cfg.DeltaCacheBytes) {
		v, vkey := f.lruVictim()
		if v == nil {
			break // everything resident is in use: bounded by active sweep, logged below
		}
		delete(f.adapters, vkey)
		f.resBytes -= v.bytes
		victims = append(victims, v)
		f.cacheEvictions.Add(1)
		log.Info().Str("evicted_adapter", short(vkey)).Str("for_adapter", short(rt.hash)).Uint64("delta_bytes", v.bytes).
			Int("resident", len(f.adapters)).Uint64("resident_bytes", f.resBytes).Int("max_entries", f.cfg.DeltaCacheMax).
			Int64("max_bytes", f.cfg.DeltaCacheBytes).Msg("[foundation] adapter cache bound reached: unloaded the least recently scored adapter (reloaded from its validated package on its next score)")
	}
	f.nextHandle++
	key := rt.hash
	r := &residentAdapter{hash: key, handle: f.nextHandle, bytes: need, lastUse: f.tick, pins: 1, loading: make(chan struct{})}
	f.adapters[key] = r
	f.resBytes += need
	f.mu.Unlock()
	if turn != nil {
		log.Info().Str("for_adapter", short(rt.hash)).Dur("waited", time.Since(turn.since)).Msg("[foundation] the adapter got its slot after waiting in line")
	}

	f.ctlMu.Lock()
	for _, v := range victims {
		if res, _ := env.control(envOpUnload, v.handle, nil, FloatScoreTimeout()); res.err != nil {
			break
		}
	}
	tl := time.Now()
	res, bytes := env.control(envOpLoad, r.handle, rt.adapter.Raw, FloatScoreTimeout())
	f.ctlMu.Unlock()
	perftrace.SpanNote(ctx, "delta_load", "", short(rt.hash), tl, 0)
	switch {
	case res.err != nil:
		r.err = res.err
	case res.status == envStatusReject:
		r.err = fmt.Errorf("%w: %w", ErrFloatGuest, &LoRARejectError{Reason: loraGuestReason(res.msg), Detail: "the engine refused the adapter: " + res.msg})
	case res.status != envStatusOK:
		r.err = res.error("load_adapter")
	default:
		f.cacheLoads.Add(1)
		f.mu.Lock()
		if f.env == env && bytes > 0 {
			f.resBytes += uint64(bytes) - r.bytes
			r.bytes = uint64(bytes)
		}
		f.mu.Unlock()
	}
	close(r.loading)
	if r.err != nil {
		f.mu.Lock()
		if f.adapters[key] == r {
			delete(f.adapters, key)
			f.resBytes -= r.bytes
			f.line.wakeFront()
		}
		f.mu.Unlock()
		return 0, r.err
	}
	return r.handle, nil
}

func (f *Foundation) lruVictim() (*residentAdapter, string) {
	var victim *residentAdapter
	var vkey string
	for k, r := range f.adapters {
		if r.pins > 0 {
			continue
		}
		if victim == nil || r.lastUse < victim.lastUse {
			victim, vkey = r, k
		}
	}
	return victim, vkey
}

func (f *Foundation) releaseAdapter(env *foundationEnv, hash string) {
	f.mu.Lock()
	if r, ok := f.adapters[hash]; ok && f.env == env && r.pins > 0 {
		r.pins--
		f.line.wakeFront()
	}
	f.mu.Unlock()
}

// ErrAdapterBudgetUnavailable means there was no room for an adapter within the wait: the
// node was busy with other adapters, which is never the candidate's fault. scoring aliases it.
var ErrAdapterBudgetUnavailable = errors.New("adapter RAM budget unavailable")

// roomLocked reports whether an adapter of need bytes fits the cache bounds once every
// adapter that is not mid-score is unloaded. With nothing in use it always does, so an
// adapter larger than the whole bound still loads, alone.
func (f *Foundation) roomLocked(need uint64) bool {
	var n int
	var b uint64
	for _, r := range f.adapters {
		if r.pins > 0 {
			n++
			b += r.bytes
		}
	}
	return n == 0 || (n+1 <= f.cfg.DeltaCacheMax && b+need <= uint64(f.cfg.DeltaCacheBytes))
}

// loraGuestReason maps the engine's "reason: detail" message to a reason.
func loraGuestReason(msg string) string {
	if i := strings.IndexByte(msg, ':'); i > 0 {
		return strings.TrimSpace(msg[:i])
	}
	return LoRAReasonBadHeader
}

// ScoreMultiAdapter scores seqs across all adapters (`out[k][b]` is adapter k's exact 0-ULP
// score on seqs[b]). Per Gate 0 roofline measurements, each unique wasm_hash adapter is scored
// via ScoreTokensBatch (preserving L2/L3 locality while deduplicating identical adapter hashes).
func (f *Foundation) ScoreMultiAdapter(ctx context.Context, adapters []*LoRARuntime, seqs [][]int64) ([][]ModelScore, error) {
	if f == nil {
		return nil, fmt.Errorf("wasm/runtime: foundation is nil")
	}
	if len(adapters) == 0 {
		return nil, nil
	}
	if len(seqs) == 0 {
		return make([][]ModelScore, len(adapters)), nil
	}
	for i, rt := range adapters {
		if rt == nil || rt.adapter == nil {
			return nil, fmt.Errorf("wasm/runtime: lora adapter %d is not loaded", i)
		}
		if rt.f != f {
			return nil, fmt.Errorf("wasm/runtime: lora adapter %d belongs to a different foundation", i)
		}
	}

	type hashCap struct {
		hash   string
		maxTok int
	}
	rowByKey := make(map[hashCap][]ModelScore, len(adapters))
	out := make([][]ModelScore, len(adapters))
	for i, rt := range adapters {
		k := hashCap{hash: rt.hash, maxTok: rt.MaxTokens()}
		if row, ok := rowByKey[k]; ok {
			cp := make([]ModelScore, len(row))
			copy(cp, row)
			out[i] = cp
			continue
		}
		row, err := rt.ScoreTokensBatch(ctx, seqs)
		if err != nil {
			return nil, err
		}
		rowByKey[k] = row
		cp := make([]ModelScore, len(row))
		copy(cp, row)
		out[i] = cp
	}
	return out, nil
}

// DefaultMaxBatchTokens bounds total tokens per guest micro-batch so large
// caller batches cannot hold the single collaborative engine slot indefinitely
// or spike guest activation workspace RAM, while keeping SIMD128 GEMM saturated.
const DefaultMaxBatchTokens = 1024

func (f *Foundation) batchTokenCap() int {
	if f != nil && f.maxBatchTokens > 0 {
		return f.maxBatchTokens
	}
	return DefaultMaxBatchTokens
}

func splitTokenBatches(seqs [][]int64, maxTokens int) [][][]int64 {
	if len(seqs) <= 1 || maxTokens <= 0 {
		return [][][]int64{seqs}
	}
	var chunks [][][]int64
	start, tokSum := 0, 0
	for i, s := range seqs {
		n := len(s)
		if i > start && tokSum+n > maxTokens {
			chunks = append(chunks, seqs[start:i])
			start, tokSum = i, 0
		}
		tokSum += n
	}
	chunks = append(chunks, seqs[start:])
	return chunks
}

func batchTokenCost(seqs [][]int64) int {
	n := 0
	for _, s := range seqs {
		n += len(s)
	}
	if n < 64 {
		return 64
	}
	return n
}

// scoreBatch runs one adapter over a ragged batch of already-truncated token
// sequences, splitting oversized batches into token-budgeted micro-batches so
// other work classes (e.g. miner validation) can interleave at chunk boundaries
// with exact 0-ULP invariance.
func (f *Foundation) scoreBatch(ctx context.Context, rt *LoRARuntime, seqs [][]int64) ([]ModelScore, error) {
	chunks := splitTokenBatches(seqs, f.batchTokenCap())
	if len(chunks) == 1 {
		return f.scoreBatchChunk(ctx, rt, chunks[0])
	}
	out := make([]ModelScore, 0, len(seqs))
	for _, chunk := range chunks {
		part, err := f.scoreBatchChunk(ctx, rt, chunk)
		if err != nil {
			return nil, err
		}
		out = append(out, part...)
	}
	return out, nil
}

func (f *Foundation) scoreBatchChunk(ctx context.Context, rt *LoRARuntime, seqs [][]int64) ([]ModelScore, error) {
	for attempt := 0; ; attempt++ {
		out, err := f.scoreBatchOnce(ctx, rt, seqs)
		if errors.Is(err, errEnvRetired) && attempt == 0 && ctx.Err() == nil {
			continue
		}
		return out, err
	}
}

func (f *Foundation) scoreBatchOnce(ctx context.Context, rt *LoRARuntime, seqs [][]int64) ([]ModelScore, error) {
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation score stopped: %w", err)
	}
	env, err := f.liveEnv()
	if err != nil {
		return nil, err
	}
	work := workOf(ctx)
	tl := time.Now()
	releaseLane, err := f.laneq.acquireCost(ctx, work, batchTokenCost(seqs))
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: scoring lane: %w", err)
	}
	defer releaseLane()
	laneWait := time.Since(tl)

	ts := time.Now()
	h, err := f.acquireAdapter(ctx, env, rt)
	if err != nil {
		if errors.Is(err, errEnvRetired) {
			return nil, err
		}
		return nil, fmt.Errorf("wasm/runtime: lora adapter: %w", err)
	}
	defer f.releaseAdapter(env, rt.hash)
	slotWait := time.Since(ts)

	tw := time.Now()
	res := env.scoreBatch(ctx, h, seqs, FloatScoreTimeout())
	runDur := time.Since(tw)
	perftrace.Span(ctx, "score_call", "", tw, 0)
	f.logScore(rt, work, laneWait, slotWait, runDur, res.err)
	if res.err != nil {
		if ctx.Err() != nil && !errors.Is(res.err, errEnvRetired) && !errors.Is(res.err, ErrAdapterBudgetUnavailable) {
			return nil, fmt.Errorf("wasm/runtime: foundation score stopped: %w", ctx.Err())
		}
		return nil, res.err
	}
	if res.status == envStatusNoAdapter {
		return nil, fmt.Errorf("wasm/runtime: foundation: adapter %s was not resident (%s)", short(rt.hash), res.msg)
	}
	if res.status != envStatusOK {
		return nil, res.error("score")
	}
	out := make([]ModelScore, len(seqs))
	for si := range seqs {
		sc, err := NewModelScoreFromBits(res.bits[si])
		if err != nil {
			return nil, err
		}
		out[si] = sc
	}
	return out, nil
}

// score runs one score of rt on ids under the per-score deadline.
func (f *Foundation) score(ctx context.Context, rt *LoRARuntime, ids []int64) (ModelScore, error) {
	out, err := f.scoreBatch(ctx, rt, [][]int64{ids})
	if err != nil {
		return ModelScore{}, err
	}
	return out[0], nil
}

// logScore says where one score spent its time: waiting for a lane, waiting for or loading into a
// slot, and running. A slow or failed one is logged at info or warn so a stall can be placed.
func (f *Foundation) logScore(rt *LoRARuntime, work WorkClass, laneWait, slotWait, run time.Duration, err error) {
	ev := log.Debug()
	switch {
	case err != nil:
		ev = log.Warn().Err(err)
	case laneWait >= laneWaitLogMin || slotWait >= laneWaitLogMin || run >= slowScoreLog:
		ev = log.Info()
	}
	ev.Str("adapter", short(rt.hash)).Str("work", work.String()).Dur("lane_wait", laneWait).Dur("slot_wait_and_load", slotWait).Dur("run", run).
		Msg("[foundation] score: time in the lane queue, in the slot line and load, and running")
}

// slowScoreLog is the running time from which a score is logged at info.
const slowScoreLog = time.Minute

// unload is retained for tests that explicitly evict a specific adapter hash when unpinned.
func (f *Foundation) unload(rt *LoRARuntime) {
	f.mu.Lock()
	env := f.env
	r, ok := f.adapters[rt.hash]
	if ok && r.pins == 0 && env != nil {
		delete(f.adapters, rt.hash)
		f.resBytes -= r.bytes
		f.line.wakeFront()
	} else {
		ok = false
	}
	f.mu.Unlock()
	if ok && r.err == nil {
		f.ctlMu.Lock()
		_, _ = env.control(envOpUnload, r.handle, nil, FloatScoreTimeout())
		f.ctlMu.Unlock()
	}
}

// Close stops the environment and frees it. Idempotent.
func (f *Foundation) Close(ctx context.Context) error {
	if f == nil {
		return nil
	}
	f.mu.Lock()
	if f.closed {
		f.mu.Unlock()
		return nil
	}
	f.closed = true
	env := f.env
	f.env = nil
	f.line.wakeAll()
	f.mu.Unlock()
	if env != nil {
		env.close()
	}
	f.closeFiles()
	return nil
}

// The process-wide active foundation: loaded once at startup (main.go) and read by Stage 1,
// the installer and the loader. Nil when the node runs none.
var (
	activeFoundationMu sync.RWMutex
	activeFoundation   *Foundation
)

// SetActiveFoundation installs f as the process's foundation (nil clears it).
func SetActiveFoundation(f *Foundation) {
	activeFoundationMu.Lock()
	activeFoundation = f
	activeFoundationMu.Unlock()
}

// ActiveFoundation returns the process's foundation, or nil.
func ActiveFoundation() *Foundation {
	activeFoundationMu.RLock()
	defer activeFoundationMu.RUnlock()
	return activeFoundation
}

// ActiveFoundationHash is the active foundation's hash, or "".
func ActiveFoundationHash() string {
	if f := ActiveFoundation(); f != nil {
		return f.Hash()
	}
	return ""
}
