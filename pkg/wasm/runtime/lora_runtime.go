package runtime

import (
	"context"
	"encoding/hex"
	"fmt"
	"sync"

	"github.com/ethereum/go-ethereum/crypto"
)

// LoRARuntime is one loaded Evaluator adapter on the shared Foundation Model:
// the scoring surface the scorers use (ScoreTokens, MaxTokens, Meta,
// MemoryBytes, Close), so the scorers, the gate and the competition do not
// care which one serves an intent. It holds the Foundation and its validated
// safetensors delta package; the shared environment keeps the adapter's tensors resident
// (bounded cache; reloaded from this package after an eviction or an environment rebuild).
type LoRARuntime struct {
	f       *Foundation
	adapter *LoRAAdapter
	hash    string // keccak256 of the package (wasm_hash)
	once    sync.Once
	closed  bool
	mu      sync.Mutex
}

// NewLoRARuntime validates pkg against f (every rule of ParseLoRAAdapter,
// with the intent's class) and loads it into the shared environment, so a
// package the engine refuses fails here, not at the first score. wantClass
// "" accepts either class.
func NewLoRARuntime(ctx context.Context, f *Foundation, pkg []byte, wantClass string) (*LoRARuntime, error) {
	if f == nil {
		return nil, &LoRARejectError{Reason: LoRAReasonNoFoundation, Detail: "this node runs no Foundation Model (" + FoundationModelPathEnv + " unset)"}
	}
	a, err := ParseLoRAAdapter(pkg, f.Expect(wantClass))
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: lora adapter: %w", err)
	}
	rt := &LoRARuntime{f: f, adapter: a, hash: hex.EncodeToString(crypto.Keccak256(pkg))}
	env, err := f.liveEnv()
	if err != nil {
		return nil, fmt.Errorf("wasm/runtime: foundation: %w", err)
	}
	if _, err := f.acquireAdapter(ctx, env, rt); err != nil {
		return nil, fmt.Errorf("wasm/runtime: lora adapter: %w", err)
	}
	f.releaseAdapter(env, rt.hash)
	return rt, nil
}

// Foundation is the shared foundation this adapter runs on.
func (r *LoRARuntime) Foundation() *Foundation { return r.f }

// Adapter is the validated package.
func (r *LoRARuntime) Adapter() *LoRAAdapter { return r.adapter }

// Meta is the adapter's metadata in the legacy section's shape.
func (r *LoRARuntime) Meta() AdapterMeta {
	if r == nil {
		return AdapterMeta{}
	}
	return r.adapter.Meta()
}

// MaxTokens is the token cap this adapter is scored with.
func (r *LoRARuntime) MaxTokens() int {
	if r == nil || r.adapter.Header.MaxTokens <= 0 {
		return DefaultFloatMaxTokens
	}
	return r.adapter.Header.MaxTokens
}

// MemoryBytes is what this adapter adds to the resident foundation: the package itself
// (kept for reloads) and the engine's padded resident copy. The foundation's own memory is
// accounted once, by the budget, not per adapter.
func (r *LoRARuntime) MemoryBytes() uint64 {
	if r == nil || r.adapter == nil {
		return 0
	}
	return uint64(len(r.adapter.Raw)) + r.GuestBytes()
}

// GuestBytes is what the adapter holds in the ABI-4 engine while resident:
// only its trained targets at true rank (SIMD-packed to NR=8) plus rel_A for query/key.
func (r *LoRARuntime) GuestBytes() uint64 {
	if r == nil || r.adapter == nil {
		return 0
	}
	sp := r.f.spec
	rank := uint64(r.adapter.Header.Rank)
	rankPad := (rank + 7) &^ 7
	var n uint64
	for _, t := range r.adapter.Header.TargetModules {
		d := sp.Targets[t]
		outPad := (uint64(d[1]) + 7) &^ 7
		n += uint64(sp.NumLayers) * (uint64(d[0])*rankPad + rank*outPad)
		if t == "attn.query" || t == "attn.key" {
			n += uint64(sp.NumLayers) * 512 * rank
		}
	}
	n += uint64(sp.HiddenSize*sp.HeadClasses + sp.HeadClasses)
	return 4 * n
}

// Identity is everything a score of this adapter is a function of besides
// the input: the foundation (F) and its engine, the adapter (A), the
// tokenizer (T), the ABI, the precision and the token limit.
func (r *LoRARuntime) Identity() ScoreIdentity {
	if r == nil {
		return ScoreIdentity{}
	}
	return ScoreIdentity{FoundationHash: r.f.Hash(), FoundationVersion: r.f.Version(), EngineHash: r.f.EngineHash(),
		AdapterHash: r.hash, TokenizerHash: r.f.TokenizerHash(), ABI: FoundationABIVersion, Precision: ScorePrecision, MaxTokens: r.MaxTokens()}
}

// ScoreTokens scores ids (truncated to MaxTokens) on the
// foundation and returns the exact f32 bits.
func (r *LoRARuntime) ScoreTokens(ctx context.Context, ids []int64) (ModelScore, error) {
	out, err := r.ScoreTokensBatch(ctx, [][]int64{ids})
	if err != nil {
		return ModelScore{}, err
	}
	return out[0], nil
}

// ScoreTokensBatch scores seqs (each truncated to MaxTokens) in one ragged batch on the
// foundation, returning exact 0-ULP-identical f32 bits to individual ScoreTokens calls.
func (r *LoRARuntime) ScoreTokensBatch(ctx context.Context, seqs [][]int64) ([]ModelScore, error) {
	if r == nil || r.adapter == nil {
		return nil, fmt.Errorf("wasm/runtime: lora adapter is not loaded")
	}
	r.mu.Lock()
	closed := r.closed
	r.mu.Unlock()
	if closed {
		return nil, fmt.Errorf("wasm/runtime: lora adapter is closed")
	}
	if len(seqs) == 0 {
		return nil, nil
	}
	maxTok := r.MaxTokens()
	trunc := make([][]int64, len(seqs))
	for si, ids := range seqs {
		if len(ids) == 0 {
			return nil, fmt.Errorf("wasm/runtime: score called with no tokens at seq %d — the text was not tokenised", si)
		}
		for ti, id := range ids {
			if id < 0 {
				return nil, fmt.Errorf("wasm/runtime: seq %d token %d is negative (%d)", si, ti, id)
			}
		}
		trunc[si] = TruncateTokens(ids, maxTok)
	}
	return r.f.scoreBatch(ctx, r, trunc)
}

// Close marks this handle closed without eagerly unloading its wasm_hash from the
// foundation's permanent resident cache (LRU eviction bounds guest memory instead).
func (r *LoRARuntime) Close(ctx context.Context) error {
	if r == nil {
		return nil
	}
	r.once.Do(func() {
		r.mu.Lock()
		r.closed = true
		r.mu.Unlock()
	})
	return nil
}
