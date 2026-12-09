#!/bin/bash
# Start an SGLang server for Escrow, in the foreground.
#
#   bash scripts/launch_sglang.sh base           stock server (the base back end: no plugin)
#   bash scripts/launch_sglang.sh state          with the escrow plugin (the state back end)
#   bash scripts/launch_sglang.sh state audit    ... in audit mode: batch-invariant kernels and
#                                                single-request prefill (§5.3), for replay
#
# Settings (environment): ESCROW_MODEL, ESCROW_PORT, SGLANG_PY (the python of SGLang's
# environment), MEM (--mem-fraction-static, default 0.85), CTX (--context-length, default
# 32768), SWAP=1 and DROP=1 (the recurrent-state swap and KV unpinning rules of §5.2, state
# back end), SGLANG_ARGS (more server flags), CUDA_HOME.
# ESCROW_SGL_API_KEY_FILE=<file, mode 0600>: the server takes its API key from that file
# (escrow.engine.sgl_launch), so only a holder of the key is served; clients read the same file.
set -euo pipefail
. "$(dirname "$0")/common.sh"
MODE=${1:-}
AUDIT=${2:-}
case $MODE in base|state) ;; *) echo "usage: $0 base|state [audit]" >&2; exit 2 ;; esac
REV=$(escrow_revision "$ESCROW_MODEL")
ARGS=(--model-path "$ESCROW_MODEL" ${REV:+--revision "$REV"} --host 127.0.0.1
      --port "$ESCROW_PORT" --attention-backend triton --sampling-backend pytorch
      --mem-fraction-static "${MEM:-0.85}" --incremental-streaming-output
      --context-length "${CTX:-32768}" --log-level warning)
case $ESCROW_MODEL in
  *Qwen3.5*) ARGS+=(--max-mamba-cache-size "${MAMBA_SLOTS:-64}") ;;  # recurrent-state slots
esac
export PYTHONPATH=$(escrow_pythonpath "$SGLANG_PY")
if [ "$MODE" = state ]; then
  export ESCROW_SGL_PATCH=1 ESCROW_SGL_CTL=/tmp/escrow_sgl_$ESCROW_PORT.sock
  export ESCROW_SGL_SWAP=${SWAP:-0} ESCROW_SGL_DROP=${DROP:-0} SGLANG_ENABLE_DELAY_SAMPLE=0
  ARGS+=(--enable-streaming-session --enable-custom-logit-processor --disable-overlap-schedule)
fi
[ "$AUDIT" = audit ] && ARGS+=(--enable-deterministic-inference --prefill-max-requests 1)
sglang_env
gpu_wait
LAUNCH=sglang.launch_server
[ -n "${ESCROW_SGL_API_KEY_FILE:-}" ] && LAUNCH=escrow.engine.sgl_launch
log "SGLang $MODE${AUDIT:+ ($AUDIT)}: $ESCROW_MODEL on 127.0.0.1:$ESCROW_PORT"
# shellcheck disable=SC2086
exec "$SGLANG_PY" -m "$LAUNCH" "${ARGS[@]}" ${SGLANG_ARGS:-}
