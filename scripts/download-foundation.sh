#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-foundation}"
BASE=https://github.com/telegraphprotocol/telegraph-foundation/releases/download/minicheck-deberta-v3-large-512-v1
mkdir -p "$DEST"
cd "$DEST"
for f in foundation.json foundation.onnx foundation.onnx.data foundation_engine.wasm tokenizer.json SHA256SUMS THIRD_PARTY_NOTICES.md; do
  curl -fL --retry 3 -o "$f" "$BASE/$f"
done
if command -v sha256sum >/dev/null 2>&1; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
