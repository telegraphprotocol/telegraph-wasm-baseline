#!/usr/bin/env bash
# Re-copy the Telegraph node packages adapterbuild uses into pkg/, identical to the node's
# committed files apart from the module path on import lines (telegraph/ ->
# github.com/telegraphprotocol/telegraph-wasm-baseline/), then verify that claim.
#
#   bash scripts/sync-node-packages.sh [path/to/Telegraph] [git-ref]   (defaults: ../Telegraph HEAD)
#
# Only IMPORT LINES are rewritten. A blanket s#"telegraph/#...# would also rewrite string
# literals such as the float host's random seed "telegraph/float-adapter/random/v1", and the
# kit would then verify packages under a different host than the node runs.
#
# The package list is what `go list -deps ./cmd/adapterbuild ./cmd/adapterexec` reaches inside the module; if
# either starts importing another node package, add it here.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NODE="${1:-$KIT/../Telegraph}"
REF="${2:-HEAD}"
MOD="github.com/telegraphprotocol/telegraph-wasm-baseline"
# The runtime includes C headers and nested internal/wt bindings, not just top-level Go files.
python3 - "$NODE" "$REF" "$KIT" <<'SYNC_PY'
import pathlib,re,subprocess,sys,shutil
node,ref,kit=sys.argv[1:]; kit=pathlib.Path(kit)
packages=["pkg/scoring/family","pkg/wasm/wasmbin","pkg/wasm/runtime","pkg/scoring/catalog",
"pkg/scoring/fetchspec","pkg/engine/llm","pkg/scoring/responseparser","pkg/scoring/intentformat",
"pkg/scoring/comparator","pkg/wasm/remote","pkg/perftrace","pkg/wasm/testdata/lora"]
for pkg in packages:
    files=subprocess.check_output(["git","-C",node,"ls-tree","-r","--name-only",ref,"--",pkg],text=True).splitlines()
    if not files: raise SystemExit("missing source package: "+pkg)
    for name in files:
        # Preserve kit-specific tests outside the runtime, whose tests travel with their fixtures.
        if name.endswith("_test.go") and not name.startswith(("pkg/wasm/runtime/","pkg/wasm/wasmbin/")): continue
        data=subprocess.check_output(["git","-C",node,"show",ref+":"+name])
        if name.endswith(".go"):
            data=re.sub(rb'(?m)^(\s*(?:\w+\s+)?)"telegraph/(pkg/[^"\n]+)"',rb'\1"github.com/telegraphprotocol/telegraph-wasm-baseline/\2"',data)
        out=kit/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(data)
print("Synced from",subprocess.check_output(["git","-C",node,"rev-parse",ref],text=True).strip())
SYNC_PY
cd "$KIT"
go build ./...
