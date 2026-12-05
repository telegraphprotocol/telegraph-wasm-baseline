#!/usr/bin/env bash
# Re-copy the Telegraph node packages adapterbuild uses into pkg/, identical to the node's
# committed files apart from the module path on import lines (telegraph/ ->
# github.com/telegraphprotocol/telegraph-wasm-baseline/), and drop kit files the node no
# longer has. Then build.
#
#   bash scripts/sync-node-packages.sh [path/to/telegraph] [git-ref]   (defaults: ../telegraph HEAD)
#
# Use the node commit validators run (the stage branch, exp/stage-node-fixes, until a release is
# cut) and record it in NODE_SOURCE.md. The runtime copied here loads the foundation manifest
# (including its head file), so a kit built from an older node commit refuses a newer foundation.json.
#
# Only IMPORT LINES are rewritten. A blanket s#"telegraph/#...# would also rewrite string
# literals such as the float host's random seed "telegraph/float-adapter/random/v1", and the
# kit would then verify packages under a different host than the node runs.
#
# The package list is what `go list -deps ./cmd/adapterbuild ./cmd/adapterexec` reaches inside the module; if
# either starts importing another node package, add it here. Do NOT add node packages that pull in
# the rest of the node (the comparator, response parser and LLM client import the dispatcher config
# and several more packages); the kit does not need them.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NODE="${1:-$KIT/../telegraph}"
REF="${2:-HEAD}"
MOD="github.com/telegraphprotocol/telegraph-wasm-baseline"
# The runtime includes C headers and nested internal/wt bindings, not just top-level Go files.
python3 - "$NODE" "$REF" "$KIT" <<'SYNC_PY'
import os,pathlib,re,subprocess,sys
node,ref,kit=sys.argv[1:]; kit=pathlib.Path(kit)
packages=["pkg/scoring/family","pkg/wasm/wasmbin","pkg/wasm/runtime","pkg/scoring/catalog",
"pkg/redact","pkg/wasm/remote","pkg/perftrace","pkg/wasm/testdata/lora"]
def kit_test(name):
    # Kit-specific tests outside the runtime and wasmbin travel with the kit, not the node.
    return name.endswith("_test.go") and not name.startswith(("pkg/wasm/runtime/","pkg/wasm/wasmbin/"))
removed=0
for pkg in packages:
    files=subprocess.check_output(["git","-C",node,"ls-tree","-r","--name-only",ref,"--",pkg],text=True).splitlines()
    if not files: raise SystemExit("missing source package: "+pkg)
    for name in files:
        if kit_test(name): continue
        data=subprocess.check_output(["git","-C",node,"show",ref+":"+name])
        if name.endswith(".go"):
            data=re.sub(rb'(?m)^(\s*(?:\w+\s+)?)"telegraph/(pkg/[^"\n]+)"',rb'\1"github.com/telegraphprotocol/telegraph-wasm-baseline/\2"',data)
        out=kit/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(data)
    # A file the node has since removed must not stay behind (it would still be compiled).
    keep=set(files)
    root=kit/pkg
    if root.exists():
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rel=path.relative_to(kit).as_posix()
                if rel not in keep and not kit_test(rel):
                    path.unlink(); removed+=1; print("removed (the node no longer has it):",rel)
        for d in sorted((p for p in root.rglob("*") if p.is_dir()),reverse=True):
            if not any(d.iterdir()): d.rmdir()
print("Synced from",subprocess.check_output(["git","-C",node,"rev-parse",ref],text=True).strip(),"; removed",removed,"stale file(s)")
SYNC_PY
cd "$KIT"
go build ./...
