#!/usr/bin/env bash
# Download the fine-tuned MiniCheck 512 foundation (the one that judges against a reference) and
# verify every file. The earlier release, minicheck-deberta-v3-large-512-v1, is retired: adapters
# built for it do not fit this foundation.
#
#   bash scripts/download-foundation.sh [DEST] [--training-base]
#
# --training-base also fetches the foundation's PyTorch weights into DEST/training-base/. Only people
# who train adapters need them (1.7 GB); validators and executor operators do not.
set -euo pipefail
DEST=foundation
TRAINING_BASE=0
for a in "$@"; do
  case "$a" in
    --training-base) TRAINING_BASE=1 ;;
    *) DEST="$a" ;;
  esac
done
TAG=minicheck-deberta-v3-large-512-with-ref-v1-with-training-base
# The foundation identity: SHA-256 of foundation.json. Checked after the download, so a changed or
# swapped release is refused even if its own SHA256SUMS agrees with its files.
IDENTITY=ec915083f2861de46875bfafee1a9c93070d81d71a91cb22689a4adb4705b726
# The PyTorch weights foundation.onnx was exported from (model.safetensors and config.json on the
# same release), pinned here and again in float_runtime/train_adapter.py.
TB_MODEL_SHA256=49bca68b9a2988f5ded2fe43407460d1c0e97b42b902ead7d2b699841b84b891
TB_CONFIG_SHA256=5116f3a0490b00a695ef87f14eb7c33a38ae8970115e5fcdab226c29ebf0512d
BASE=https://github.com/telegraphprotocol/telegraph-foundation/releases/download/$TAG
sum() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
mkdir -p "$DEST"
cd "$DEST"
for f in foundation.json foundation.onnx foundation.onnx.data head.safetensors foundation_engine.wasm tokenizer.json SHA256SUMS THIRD_PARTY_NOTICES.md; do
  curl -fL --retry 3 -o "$f" "$BASE/$f"
done
sum -c SHA256SUMS
got=$(sum foundation.json | cut -d' ' -f1)
if [ "$got" != "$IDENTITY" ]; then
  echo "foundation.json is $got, not the expected foundation $IDENTITY" >&2
  exit 1
fi
echo "Foundation $IDENTITY verified in $DEST/"

if [ "$TRAINING_BASE" = 1 ]; then
  mkdir -p training-base
  curl -fL --retry 3 -o training-base/model.safetensors "$BASE/model.safetensors"
  curl -fL --retry 3 -o training-base/config.json "$BASE/config.json"
  for pair in "model.safetensors $TB_MODEL_SHA256" "config.json $TB_CONFIG_SHA256"; do
    set -- $pair
    got=$(sum "training-base/$1" | cut -d' ' -f1)
    if [ "$got" != "$2" ]; then
      echo "training-base/$1 is $got, not the expected $2" >&2
      exit 1
    fi
  done
  echo "Training base verified in $DEST/training-base/"
fi
