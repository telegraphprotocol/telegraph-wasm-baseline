# MiniCheck training and export

The supported participant workflow is documented in the [root README](../README.md).

- `train_adapter.py` trains a pinned MiniCheck attention-LoRA checkpoint with a saved two-class classifier.
- `export_adapter.py` forwards to `tools/minicheck/export_adapter.py`; use the flags shown in the root README.
- Inputs are limited to 512 tokens. Use the released foundation and engine; do not rebuild a foundation for registration.

The former ModernBERT exporter, engine and lora-v1 writer are retired and remain in Git history.
