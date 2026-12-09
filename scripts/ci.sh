#!/bin/bash
# CPU regression, no GPU and no model weights needed:
#   1. the unit tests (tests/): the controller on three mock engines (sampled token by token,
#      streaming, and the base back end against a mock stock engine), the llama.cpp and SGLang
#      transports against mock servers, the audit log and replayer, the MCP bridge (with a real
#      MCP server when the `mcp` package is installed), and the TLA+ specifications against TLC
#      (skipped without Java and tla2tools.jar: set JAVA and TLA2TOOLS);
#   2. the model check of the controller's state machine (escrow.check): the real controller on
#      the three mock engines, both checkpoint styles, bounded breadth-first plus random walks.
#
#   bash scripts/ci.sh            (from any directory; uses the python on PATH)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CUDA_VISIBLE_DEVICES= "$PY" -m pytest -q -p no:warnings tests
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
for e in local stream plain; do
  for c in kv kv+recurrent; do
    CUDA_VISIBLE_DEVICES= "$PY" -m escrow.check --depth 2 --random 100 --length 10 \
      --checkpoint "$c" --engine "$e" --jobs "${JOBS:-8}" --json "$T/$e-$c.json" > /dev/null
    "$PY" -c 'import json, sys; r = json.load(open(sys.argv[1])); print("check", sys.argv[2], {k: v for k, v in r["bfs"].items() if not isinstance(v, (list, dict))}, "%.0f s" % r["seconds"])' \
      "$T/$e-$c.json" "$e/$c"
  done
done
echo "CI OK"
