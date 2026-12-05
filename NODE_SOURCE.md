# Node runtime provenance

The shared MiniCheck runtime (including the foundation manifest and head-file loader), Wasmtime C binding, WASM parser, perftrace helper, the intent catalog, the small `redact` helper, the remote-executor types and runtime fixtures are copied from Telegraph node commit `b1e8fefefcb17894d25538fe54557b57a2330560` (branch `exp/stage-node-fixes`). Only Go import paths are rewritten from `telegraph/pkg/` to this repository's module path; execution constants, protocol strings and scoring arithmetic are preserved. To refresh the copy, run `bash scripts/sync-node-packages.sh <path to the telegraph repo> <commit>` with the commit validators run: it also removes files the node no longer has. The foundation engine distributed to participants is the hash-pinned release engine deployed with the foundation.

The comparator, response parser, intent-format, fetch-spec and LLM-client packages are no longer copied: the node retired comparator modules and the kit does not need them.

Training, export and participant CLI integration are maintained in this repository. This kit requires the fine-tuned 512-token foundation release (`minicheck-deberta-v3-large-512-with-ref-v1-with-training-base`, manifest `ec915083f2861de46875bfafee1a9c93070d81d71a91cb22689a4adb4705b726`) and bounds training/export accordingly.
