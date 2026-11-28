#!/usr/bin/env python3
"""Convert a PEFT LoRA checkpoint of MiniCheck-DeBERTa-v3-Large into a lora-v2 delta package.

    python tools/minicheck/export_adapter.py --peft ckpt_dir --manifest /srv/foundation/foundation.json \
        --class judgment --intent FULFILLMENT --out FULFILLMENT.safetensors

The checkpoint must be plain LoRA (no DoRA / rsLoRA / rank or alpha patterns) on a subset of
query_proj, key_proj, value_proj, attention.output.dense, with the classifier as the only
fully trained module (modules_to_save). Anything else is refused: a weight the package cannot
carry would be silently dropped and the score would not be the trained model's.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lorav2  # noqa: E402

PEFT_TO_TARGET = {"query_proj": "attn.query", "key_proj": "attn.key", "value_proj": "attn.value",
                  "attention.output.dense": "attn.out"}
KEY = re.compile(r"^base_model\.model\.deberta\.encoder\.layer\.(\d+)\.(attention\.self\.(query_proj|key_proj|value_proj)|attention\.output\.dense)\.lora_([AB])\.weight$")
HEAD = {"base_model.model.classifier.weight": "w", "base_model.model.classifier.bias": "b",
        "base_model.model.classifier.modules_to_save.default.weight": "w",
        "base_model.model.classifier.modules_to_save.default.bias": "b"}


def convert(peft_dir, num_layers, hidden):
    from safetensors.numpy import load_file
    d = Path(peft_dir)
    ac = json.loads((d / "adapter_config.json").read_text())
    if ac.get("peft_type", "LORA") != "LORA" or ac.get("use_dora") or ac.get("use_rslora"):
        sys.exit("only plain LoRA is supported (no DoRA, no rsLoRA)")
    if ac.get("rank_pattern") or ac.get("alpha_pattern"):
        sys.exit("rank_pattern / alpha_pattern are not supported: one rank and alpha per adapter")
    r, alpha = int(ac["r"]), float(ac["lora_alpha"])
    if not (1 <= r <= lorav2.R_MAX):
        sys.exit(f"rank {r} outside 1..{lorav2.R_MAX}")
    sd = load_file(str(d / "adapter_model.safetensors"))
    tensors, head, trained = {}, {}, set()
    for k, v in sd.items():
        m = KEY.match(k)
        if m:
            layer, mod, ab = int(m.group(1)), (m.group(3) or "attention.output.dense"), m.group(4)
            t = PEFT_TO_TARGET[mod]
            trained.add(t)
            v = v.astype(np.float32)
            if ab == "A":  # PEFT lora_A [r, in] -> package A [in, r]
                assert v.shape == (r, hidden), (k, v.shape)
                tensors[f"lora.{layer}.{t}.A"] = np.ascontiguousarray(v.T)
            else:  # PEFT lora_B [out, r] -> package B [r, out]
                assert v.shape == (hidden, r), (k, v.shape)
                tensors[f"lora.{layer}.{t}.B"] = np.ascontiguousarray(v.T)
        elif k in HEAD:
            head[HEAD[k]] = v.astype(np.float32)
        else:
            sys.exit(f"checkpoint tensor {k} cannot be carried by a lora-v2 package (only LoRA on the attention projections and the classifier)")
    if set(head) != {"w", "b"}:
        sys.exit("the checkpoint has no trained classifier (modules_to_save: [classifier])")
    if head["w"].shape != (2, hidden):
        sys.exit(f"classifier weight {head['w'].shape}, want (2, {hidden})")
    tensors["head.weight"] = np.ascontiguousarray(head["w"].T)
    tensors["head.bias"] = head["b"].reshape(2)
    for t in trained:  # a target trained on some layers only: the others carry an exact zero delta
        for layer in range(num_layers):
            tensors.setdefault(f"lora.{layer}.{t}.A", np.zeros((hidden, r), np.float32))
            tensors.setdefault(f"lora.{layer}.{t}.B", np.zeros((r, hidden), np.float32))
    return tensors, r, alpha, sorted(trained)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peft", required=True)
    ap.add_argument("--manifest", required=True, help="the foundation.json the adapter runs on")
    ap.add_argument("--class", dest="cls", required=True, choices=["judgment", "hybrid"])
    ap.add_argument("--intent", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.set_defaults(version="minicheck-deberta-v3-large", layers=24, hidden=1024)
    a = ap.parse_args()
    if not 1 <= a.max_tokens <= 512:
        ap.error("participant adapters support 1..512 tokens only")
    man_raw = Path(a.manifest).read_bytes()
    man = json.loads(man_raw)
    if man.get("max_tokens") != 512 or man.get("model") != "lytang/MiniCheck-DeBERTa-v3-Large":
        ap.error("use the released 512-token MiniCheck foundation manifest")
    tensors, r, alpha, targets = convert(a.peft, a.layers, a.hidden)
    lorav2.write_lora_v2(a.out, tensors=tensors, rank=r, alpha=alpha, targets=targets, cls=a.cls, intent=a.intent,
                         foundation_hash=hashlib.sha256(man_raw).hexdigest(), foundation_version=a.version,
                         tokenizer_hash=man["tokenizer_sha256"], max_tokens=a.max_tokens)
    print(f"{a.out}: rank {r} alpha {alpha} targets {targets} ({Path(a.out).stat().st_size} bytes)")


if __name__ == "__main__":
    main()
