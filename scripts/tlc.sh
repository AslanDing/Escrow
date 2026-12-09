#!/bin/bash
# Model-check a TLA+ specification in spec/ with TLC (spec/README.md lists the bounds):
#   bash scripts/tlc.sh [MaxSteps] [workers]                              the controller
#   MODULE=CounterfactualRelease bash scripts/tlc.sh [MaxCalls] [workers] counterfactual endorsement
#   MODULE=CleanBranch bash scripts/tlc.sh [MaxCalls] [workers]           the clean branch
# The first argument replaces the .cfg's MaxSteps or MaxCalls; DEPTH, EVENTS and SEEN replace
# MaxDepth, MaxEvents and MaxSeen. Needs Java 11 or later (JAVA, default: java on the PATH) and
# tla2tools.jar (TLA2TOOLS, default: tools/tla2tools.jar).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
J=${JAVA:-java}
T=${TLA2TOOLS:-$ROOT/tools/tla2tools.jar}
M=${MODULE:-EscrowController}
[ -f "$T" ] || { echo "no tla2tools.jar at $T (set TLA2TOOLS)" >&2; exit 1; }
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
sed -e "${1:+s/MaxSteps = [0-9]*/MaxSteps = $1/; s/MaxCalls = [0-9]*/MaxCalls = $1/}" \
    -e "${DEPTH:+s/MaxDepth = [0-9]*/MaxDepth = $DEPTH/}" \
    -e "${EVENTS:+s/MaxEvents = [0-9]*/MaxEvents = $EVENTS/}" \
    -e "${SEEN:+s/MaxSeen = [0-9]*/MaxSeen = $SEEN/}" \
    "$ROOT/spec/$M.cfg" > "$OUT/$M.cfg"
grep -E "^ +Max" "$OUT/$M.cfg"
cd "$ROOT/spec"
"$J" -XX:+UseParallelGC -Xmx"${TLC_HEAP:-8g}" -cp "$T" tlc2.TLC -workers "${2:-8}" \
  -config "$OUT/$M.cfg" -metadir "$OUT/states" -deadlock "$M.tla"
