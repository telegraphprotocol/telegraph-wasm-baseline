"""Shared pieces of the MiniCheck foundation tools: the LoRA-input graph (export), the
foundation manifest (tg-foundation-v3) and the lora-v2 delta package.

The graph is the frozen DeBERTa-v2/v3 sequence classifier with, per layer l and target t in
TARGETS, a LoRA branch whose matrices are graph INPUTS, and the scoring head as an input:

    y = x.W^T + b + ((x.A).B) * s           A [in, R_MAX], B [R_MAX, out], s = alpha/r
    logits2 = pooled . head.weight + head.bias          head.weight [H, 2], head.bias [2]
    score = logits2[:, 1] - logits2[:, 0]               output "logits" [batch, 1]

Input order: input_ids, attention_mask, lora.scale [1], head.weight, head.bias, then per layer
the A/B of every target in TARGETS order. The engine (engines/foundation) reads this layout
from the graph itself and refuses anything else.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

R_MAX = 16
TARGETS = ["attn.query", "attn.key", "attn.value", "attn.out"]
PEFT_NAME = {"attn.query": "attention.self.query_proj", "attn.key": "attention.self.key_proj",
             "attn.value": "attention.self.value_proj", "attn.out": "attention.output.dense"}
OPSET = 17
MANIFEST_FORMAT = "tg-foundation-v3"
LAYOUT = "lora-v2/deberta-v2"
GRAPH_FILE = "foundation.onnx"
WEIGHTS_FILE = "foundation.onnx.data"


def input_names(L):
    n = ["input_ids", "attention_mask", "lora.scale", "head.weight", "head.bias"]
    for i in range(L):
        for t in TARGETS:
            n += [f"lora.{i}.{t}.A", f"lora.{i}.{t}.B"]
    return n


def patch_deberta_for_export():
    """Replace DeBERTa-v2's torch.jit.script helpers with their plain-Python bodies so the
    exported graph has no ONNX If / scripted control flow. Semantics are identical for
    self-attention, where query and key always have the same length (build_rpos's only branch)."""
    import transformers.models.deberta_v2.modeling_deberta_v2 as md

    def make_log_bucket_position(relative_pos, bucket_size: int, max_position: int):
        sign = torch.sign(relative_pos)
        mid = bucket_size // 2
        abs_pos = torch.where((relative_pos < mid) & (relative_pos > -mid),
                              torch.tensor(mid - 1).type_as(relative_pos), torch.abs(relative_pos))
        log_pos = torch.ceil(torch.log(abs_pos / mid) / torch.log(torch.tensor((max_position - 1) / mid)) * (mid - 1)) + mid
        return torch.where(abs_pos <= mid, relative_pos.type_as(log_pos), log_pos * sign)

    def c2p_dynamic_expand(c2p_pos, query_layer, relative_pos):
        return c2p_pos.expand([query_layer.size(0), query_layer.size(1), query_layer.size(2), relative_pos.size(-1)])

    def p2c_dynamic_expand(c2p_pos, query_layer, key_layer):
        return c2p_pos.expand([query_layer.size(0), query_layer.size(1), key_layer.size(-2), key_layer.size(-2)])

    def pos_dynamic_expand(pos_index, p2c_att, key_layer):
        return pos_index.expand(p2c_att.size()[:2] + (pos_index.size(-2), key_layer.size(-2)))

    def scaled_size_sqrt(query_layer, scale_factor: int):
        return torch.sqrt(torch.tensor(query_layer.size(-1), dtype=torch.float) * scale_factor)

    def build_rpos(query_layer, key_layer, relative_pos, position_buckets: int, max_relative_positions: int):
        if not torch.jit.is_tracing() and key_layer.size(-2) != query_layer.size(-2):
            raise RuntimeError("self-attention only: query/key lengths differ")
        return relative_pos

    def fast_disentangled_bias(self, query_layer, key_layer, relative_pos, rel_embeddings, scale_factor):
        if relative_pos is None:
            relative_pos = md.build_relative_position(
                query_layer, key_layer,
                bucket_size=self.position_buckets,
                max_position=self.max_relative_positions,
            )
        if relative_pos.dim() == 2:
            relative_pos = relative_pos.unsqueeze(0).unsqueeze(0)
        elif relative_pos.dim() == 3:
            relative_pos = relative_pos.unsqueeze(1)
        elif relative_pos.dim() != 4:
            raise ValueError(f"Relative position ids must be of dim 2 or 3 or 4. {relative_pos.dim()}")

        att_span = self.pos_ebd_size
        relative_pos = relative_pos.to(device=query_layer.device, dtype=torch.long)
        rel_embeddings = rel_embeddings[0 : att_span * 2, :].unsqueeze(0)
        if self.share_att_key:
            pos_query_layer = self.transpose_for_scores(
                self.query_proj(rel_embeddings), self.num_attention_heads
            ).repeat(query_layer.size(0) // self.num_attention_heads, 1, 1)
            pos_key_layer = self.transpose_for_scores(
                self.key_proj(rel_embeddings), self.num_attention_heads
            ).repeat(query_layer.size(0) // self.num_attention_heads, 1, 1)
        else:
            if "c2p" in self.pos_att_type:
                pos_key_layer = self.transpose_for_scores(
                    self.pos_key_proj(rel_embeddings), self.num_attention_heads
                ).repeat(query_layer.size(0) // self.num_attention_heads, 1, 1)
            if "p2c" in self.pos_att_type:
                pos_query_layer = self.transpose_for_scores(
                    self.pos_query_proj(rel_embeddings), self.num_attention_heads
                ).repeat(query_layer.size(0) // self.num_attention_heads, 1, 1)

        score = 0
        L = query_layer.size(1)
        BH = query_layer.size(0)
        row_ids = torch.arange(L, device=query_layer.device, dtype=torch.long).unsqueeze(1)

        if "c2p" in self.pos_att_type:
            scale = md.scaled_size_sqrt(pos_key_layer, scale_factor)
            c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
            c2p_pos = torch.clamp(relative_pos + att_span, 0, att_span * 2 - 1)
            c2p_flat = (row_ids * c2p_att.size(-1) + c2p_pos[0, 0]).reshape(-1)
            c2p_att = torch.index_select(c2p_att.reshape(BH, -1), 1, c2p_flat).reshape(BH, L, L)
            score += c2p_att / scale.to(dtype=c2p_att.dtype)

        if "p2c" in self.pos_att_type:
            scale = md.scaled_size_sqrt(pos_query_layer, scale_factor)
            r_pos = build_rpos(query_layer, key_layer, relative_pos, self.max_relative_positions, self.position_buckets)
            p2c_pos = torch.clamp(-r_pos + att_span, 0, att_span * 2 - 1)
            p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
            p2c_flat = (row_ids * p2c_att.size(-1) + p2c_pos[0, 0]).reshape(-1)
            p2c_att = torch.index_select(p2c_att.reshape(BH, -1), 1, p2c_flat).reshape(BH, L, L).transpose(-1, -2)
            score += p2c_att / scale.to(dtype=p2c_att.dtype)

        return score

    for f in (make_log_bucket_position, c2p_dynamic_expand, p2c_dynamic_expand, pos_dynamic_expand,
              scaled_size_sqrt, build_rpos):
        if hasattr(md, f.__name__):
            setattr(md, f.__name__, f)
    md.DisentangledSelfAttention.disentangled_attention_bias = fast_disentangled_bias


def lora_graph(m):
    """Wrap a DebertaV2ForSequenceClassification m (fp32, eval) as the LoRA-input graph module."""
    cfg = m.config
    assert cfg.model_type == "deberta-v2", cfg.model_type

    class Feed:
        lora = {}
        scale = w = b = None

    feed = Feed()

    class LoRALinear(nn.Module):
        def __init__(s, inner, key):
            super().__init__()
            s.inner, s.key = inner, key

        def forward(s, x):
            a, b = feed.lora[s.key]
            return s.inner(x) + torch.matmul(torch.matmul(x, a), b) * feed.scale

    class Head(nn.Module):
        def forward(s, x):
            lg = torch.matmul(x, feed.w) + feed.b
            return lg[..., 1:2] - lg[..., 0:1]

    for i, layer in enumerate(m.deberta.encoder.layer):
        sa, out = layer.attention.self, layer.attention.output
        sa.query_proj = LoRALinear(sa.query_proj, f"{i}.attn.query")
        sa.key_proj = LoRALinear(sa.key_proj, f"{i}.attn.key")
        sa.value_proj = LoRALinear(sa.value_proj, f"{i}.attn.value")
        out.dense = LoRALinear(out.dense, f"{i}.attn.out")
    m.classifier = Head()
    keys = [f"{i}.{t}" for i in range(cfg.num_hidden_layers) for t in TARGETS]

    class G(nn.Module):
        def __init__(s):
            super().__init__()
            s.m = m

        def forward(s, input_ids, attention_mask, lora_scale, head_weight, head_bias, *lora):
            feed.scale, feed.w, feed.b = lora_scale, head_weight, head_bias
            feed.lora = {k: (lora[2 * j], lora[2 * j + 1]) for j, k in enumerate(keys)}
            return s.m(input_ids=input_ids, attention_mask=attention_mask).logits

    return G().eval()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def export_foundation(m, out, *, model, revision, tokenizer_sha256, max_tokens=512, tokenizer_file=None):
    """Export m as GRAPH_FILE + WEIGHTS_FILE (every initializer above 1 KiB in ONE external
    file, which the host serves to the engine by bounded reads) and write foundation.json.
    Returns (manifest_path, manifest_sha256)."""
    import onnx

    patch_deberta_for_export()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = m.config
    L, H = cfg.num_hidden_layers, cfg.hidden_size
    g = lora_graph(m)
    gen = torch.Generator().manual_seed(0)
    trace = [torch.ones(1), torch.randn(H, 2, generator=gen) * .02, torch.zeros(2)]
    for _ in range(L):
        for _t in TARGETS:
            trace += [torch.randn(H, R_MAX, generator=gen) * .02, torch.randn(R_MAX, H, generator=gen) * .02]
    ids = torch.tensor([[1] + list(range(1000, 1030)) + [2]], dtype=torch.long)
    tmp = out / "foundation.tmp.onnx"
    with torch.no_grad():
        torch.onnx.export(g, (ids, torch.ones_like(ids), *trace), str(tmp), dynamo=False,
                          input_names=input_names(L), output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                        "logits": {0: "batch"}},
                          opset_version=OPSET, do_constant_folding=True)
    mo = onnx.load(str(tmp))
    ops = sorted({n.op_type for n in mo.graph.node})
    assert "If" not in ops and "Loop" not in ops, f"control flow left in the graph: {ops}"
    for p in (out / GRAPH_FILE, out / WEIGHTS_FILE):
        if p.exists():
            p.unlink()
    onnx.save_model(mo, str(out / GRAPH_FILE), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=WEIGHTS_FILE, size_threshold=1024)
    del mo
    for p in out.glob("foundation.tmp.onnx*"):
        p.unlink()
    for p in out.iterdir():  # torch may leave per-tensor files next to the temp graph
        if p.name not in (GRAPH_FILE, WEIGHTS_FILE, "foundation.json") and p.is_file() and not p.suffix:
            p.unlink()
    manifest = {
        "format": MANIFEST_FORMAT, "model": model, "revision": revision, "layout": LAYOUT, "precision": "f32",
        "graph": GRAPH_FILE, "graph_sha256": sha256_file(out / GRAPH_FILE),
        "weights": WEIGHTS_FILE, "weights_sha256": sha256_file(out / WEIGHTS_FILE),
        "weights_bytes": (out / WEIGHTS_FILE).stat().st_size,
        "tokenizer_sha256": tokenizer_sha256, "vocab_size": cfg.vocab_size, "max_tokens": max_tokens,
    }
    if tokenizer_file:  # ship the tokenizer next to the manifest: the node loads it from there
        import shutil
        shutil.copyfile(tokenizer_file, out / "tokenizer.json")
        assert sha256_file(out / "tokenizer.json") == tokenizer_sha256
        manifest["tokenizer"] = "tokenizer.json"
    mp = out / "foundation.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n")
    return mp, sha256_file(mp), ops


def write_lora_v2(path, *, tensors, rank, alpha, targets, cls, intent, foundation_hash, foundation_version,
                  tokenizer_hash, max_tokens, extra=None):
    """Write a lora-v2 package. tensors: name -> float32 array (lora.<l>.<t>.A [in, r],
    lora.<l>.<t>.B [r, out] for every trained target and layer, head.weight [H, 2], head.bias [2])."""
    for k, v in tensors.items():
        assert v.dtype == np.float32 and np.isfinite(v).all(), k
    meta = {"format_version": "2", "abi": "lora-v2", "class": cls, "intent": intent,
            "foundation_hash": foundation_hash, "foundation_version": foundation_version,
            "tokenizer_hash": tokenizer_hash, "rank": str(rank), "alpha": repr(float(alpha)),
            "target_modules": json.dumps(sorted(targets)), "max_tokens": str(max_tokens)}
    for k, v in (extra or {}).items():
        assert k.startswith("x-"), k
        meta[k] = v
    Path(path).write_bytes(safetensors_bytes(tensors, meta))


def safetensors_bytes(tensors, meta):
    """A safetensors file with a canonical header (metadata keys and tensors sorted by name,
    data in that order), so the same adapter always has the same bytes and so the same hash
    (the safetensors library orders metadata nondeterministically)."""
    header = {"__metadata__": dict(sorted(meta.items()))}
    blobs, off = [], 0
    for name in sorted(tensors):
        v = np.ascontiguousarray(tensors[name], dtype="<f4")
        b = v.tobytes()
        header[name] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-(8 + len(h)) % 8)
    return len(h).to_bytes(8, "little") + h + b"".join(blobs)


def graph_feed(tensors, rank, alpha, cfg):
    """The graph inputs after input_ids/attention_mask for a lora-v2 tensor set: exactly what
    the engine builds (A/B zero-padded to R_MAX, untrained targets zero, scale alpha/r)."""
    L = cfg.num_hidden_layers
    feed = [np.array([np.float32(alpha / rank)], np.float32), tensors["head.weight"], tensors["head.bias"]]
    for i in range(L):
        for t in TARGETS:
            a_in, b_out = (cfg.hidden_size, cfg.hidden_size)
            a = np.zeros((a_in, R_MAX), np.float32)
            b = np.zeros((R_MAX, b_out), np.float32)
            if f"lora.{i}.{t}.A" in tensors:
                a[:, :rank] = tensors[f"lora.{i}.{t}.A"]
                b[:rank, :] = tensors[f"lora.{i}.{t}.B"]
            feed += [a, b]
    return feed


def torch_score(g, ids, feed):
    """The reference score in PyTorch (fp32) of one input through the LoRA graph module."""
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        out = g(x, torch.ones_like(x), *[torch.from_numpy(f) for f in feed])
    return float(out[0, 0])
