# Node runtime provenance

The shared MiniCheck runtime, Wasmtime C binding, WASM parser, perftrace helper and runtime fixtures are copied from Telegraph node commit `d11480c0111a3802c7e7536cc5528c4505b5ff3e`. Only Go import paths are rewritten from `telegraph/pkg/` to this repository's module path; execution constants, protocol strings and scoring arithmetic are preserved. The foundation engine distributed to participants is the hash-pinned release engine deployed on Beta3.

Training, export and participant CLI integration are maintained in this repository. This kit requires the released 512-token manifest and bounds training/export accordingly.
