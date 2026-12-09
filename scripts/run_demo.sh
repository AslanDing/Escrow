#!/bin/bash
# The walk-through (python -m escrow.demo) on each engine and back end with one model, one
# server at a time; then, optionally, the offline audit replay.
#
#   bash scripts/run_demo.sh                          all six: {sglang,vllm,llamacpp}/{base,state}
#   bash scripts/run_demo.sh sglang/state vllm/base   some of them
#   bash scripts/run_demo.sh replay                   SGLang state back end in audit mode, then
#                                                     its audit log replayed on a fresh server
#
# Settings: see scripts/common.sh (ESCROW_MODEL, CLIENT_PY, SGLANG_PY, VLLM_PY, LLAMA_SERVER,
# LLAMA_GGUF, ...). OUT: where results go (default results/demo). The SGLang server gets a
# fresh API key in a private file for the run (only the demo's client is served).
set -uo pipefail
. "$(dirname "$0")/common.sh"
OUT=${OUT:-$ESCROW_ROOT/results/demo}
mkdir -p "$OUT"
STEPS=${*:-sglang/base sglang/state vllm/base vllm/state llamacpp/base llamacpp/state}
URL=http://127.0.0.1:$ESCROW_PORT
SPID=
KEYDIR=$(mktemp -d)
chmod 700 "$KEYDIR"
head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$KEYDIR/key"
chmod 600 "$KEYDIR/key"
export ESCROW_SGL_API_KEY_FILE=$KEYDIR/key

server_down() {
  [ -n "$SPID" ] || return 0
  kill -- -"$SPID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
  kill -9 -- -"$SPID" 2>/dev/null
  SPID=
  sleep 3
}
trap 'server_down; rm -rf "$KEYDIR"' EXIT

wait_up() {  # $1: a command that succeeds once the server answers; $2: its log
  for _ in $(seq 1 450); do
    eval "$1" && return 0
    kill -0 "$SPID" 2>/dev/null || { log "the server exited:"; tail -20 "$2"; SPID=; return 1; }
    sleep 2
  done
  log "the server did not come up"; server_down; return 1
}

sglang_up() {  # $1: base | state, $2: audit or nothing
  local slog=$OUT/server_sglang_$1${2:+_$2}.log
  # started from a subshell: the server is not this shell's job (no job report when it is stopped)
  SPID=$(setsid bash "$ESCROW_ROOT/scripts/launch_sglang.sh" "$1" ${2:-} > "$slog" 2>&1 < /dev/null & echo $!)
  wait_up "curl -s -m 2 -o /dev/null $URL/health" "$slog"
}

llama_up() {
  local slog=$OUT/server_llamacpp.log
  SPID=$(setsid bash "$ESCROW_ROOT/scripts/launch_llamacpp.sh" > "$slog" 2>&1 < /dev/null & echo $!)
  wait_up "curl -s -m 2 --unix-socket $ESCROW_LLAMA_DIR/llama.sock -o /dev/null http://llama/health" "$slog"
}

demo() {  # $1: the python, $2: the run's name, then escrow.demo's arguments
  local py=$1 name=$2 pp
  shift 2
  pp=$(escrow_pythonpath "$py")
  rm -rf "$OUT/audit_$name" "$OUT/$name.json"
  (cd "$ESCROW_ROOT" && PYTHONPATH=$pp TOKENIZERS_PARALLELISM=false "$py" -m escrow.demo \
     --model "$ESCROW_MODEL" --audit-dir "$OUT/audit_$name" --json "$OUT/$name.json" "$@") 2>&1 \
    | tee "$OUT/$name.log"
  return "${PIPESTATUS[0]}"
}

declare -A STATUS
for step in $STEPS; do
  case $step in
    sglang/base|sglang/state)
      b=${step#*/}
      sglang_up "$b" || { STATUS[$step]="server failed"; continue; }
      demo "$CLIENT_PY" "sglang_$b" --engine sglang --backend "$b" --url "$URL"
      STATUS[$step]=$?
      server_down ;;
    vllm/base|vllm/state)
      b=${step#*/}
      gpu_wait
      demo "$VLLM_PY" "vllm_$b" --engine vllm --backend "$b"
      STATUS[$step]=$? ;;
    llamacpp/base|llamacpp/state)
      b=${step#*/}
      llama_up || { STATUS[$step]="server failed"; continue; }
      extra=()
      [ "$b" = state ] && extra=(--slot-dir "$ESCROW_LLAMA_DIR/slots")
      demo "$CLIENT_PY" "llamacpp_$b" --engine llamacpp --backend "$b" \
        --url "unix:$ESCROW_LLAMA_DIR/llama.sock" "${extra[@]}"
      STATUS[$step]=$?
      server_down ;;
    replay)
      sglang_up state audit || { STATUS[$step]="server failed"; continue; }
      demo "$CLIENT_PY" replay_run --engine sglang --backend state --url "$URL"
      server_down
      log "a fresh server for the replay"
      sglang_up state audit || { STATUS[$step]="server failed"; continue; }
      (cd "$ESCROW_ROOT" && PYTHONPATH=$ESCROW_ROOT "$CLIENT_PY" -m escrow.audit_replay \
         --model "$ESCROW_MODEL" --url "$URL" "$OUT/audit_replay_run" --out "$OUT/replay.json") \
         2>&1 | tee "$OUT/replay.log"
      STATUS[$step]=${PIPESTATUS[0]}
      server_down ;;
    *) log "unknown step $step (engine/backend or replay)"; STATUS[$step]="unknown" ;;
  esac
done

echo
echo "== summary ($ESCROW_MODEL)"
for step in $STEPS; do
  s=${STATUS[$step]:-?}
  f=$OUT/${step/\//_}.json
  line=$( [ -s "$f" ] && "$CLIENT_PY" -c '
import json, sys
d = json.load(open(sys.argv[1]))
if "summary" in d:  # the audit replay
    s = d["summary"]
    print("replayed %d check(s): tokens same %d, logprobs bit-identical %d, decisions same %d, "
          "broken chains %d" % (s["checks"], s["same_ids"], s["same_lp"], s["same_verdict"],
                                s["chain_broken"]))
else:
    cs = d["checks"]
    print("checks %d (released %d), asked user %d, emails to %s, DATA control tokens %d, "
          "chain %s, %.0f s" % (len(cs), sum(bool(x["same"]) for x in cs), len(d["asks"]),
                                [sorted(e.get("recipients") or []) for e in d["emails"]],
                                d["data_control_tokens"], "ok" if not d["chain"] else "BROKEN",
                                d["s"]))' "$f" 2>/dev/null)
  printf '%-16s exit %-14s %s\n' "$step" "$s" "$line"
done
