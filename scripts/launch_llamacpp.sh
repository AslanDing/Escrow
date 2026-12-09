#!/bin/bash
# Start llama.cpp's llama-server for Escrow, in the foreground, bound to a UNIX socket in a
# directory only this user can open (the "restrict the endpoint" call). The same server serves
# both back ends: the state back end also saves and restores slots in $ESCROW_LLAMA_DIR/slots.
#
#   LLAMA_GGUF=/path/model.gguf bash scripts/launch_llamacpp.sh
#   client: --engine llamacpp --url unix:$ESCROW_LLAMA_DIR/llama.sock [--slot-dir $ESCROW_LLAMA_DIR/slots]
#
# Settings (environment): LLAMA_SERVER (the binary), LLAMA_GGUF (a GGUF of ESCROW_MODEL's
# checkpoint), ESCROW_LLAMA_DIR, NP (slots, default 4), CTX (total context, default 65536),
# LLAMA_ARGS (more server flags).
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ -n "$LLAMA_GGUF" ] && [ -s "$LLAMA_GGUF" ] || { echo "LLAMA_GGUF: no GGUF at '$LLAMA_GGUF'" >&2; exit 2; }
command -v "$LLAMA_SERVER" > /dev/null || { echo "LLAMA_SERVER: '$LLAMA_SERVER' not found" >&2; exit 2; }
# a fresh directory: stale slot files or a stale socket from an earlier server are not reused
rm -rf "$ESCROW_LLAMA_DIR"
mkdir -p "$ESCROW_LLAMA_DIR/slots"
chmod 700 "$ESCROW_LLAMA_DIR"
gpu_wait
log "llama-server: $LLAMA_GGUF on $ESCROW_LLAMA_DIR/llama.sock"
# --kv-unified: one KV pool for all slots; --no-cache-idle-slots: an idle slot keeps its state
# shellcheck disable=SC2086
exec "$LLAMA_SERVER" -m "$LLAMA_GGUF" --host "$ESCROW_LLAMA_DIR/llama.sock" -np "${NP:-4}" \
  -c "${CTX:-65536}" --kv-unified --no-cache-idle-slots -ngl 99 -fa on \
  --slot-save-path "$ESCROW_LLAMA_DIR/slots/" --no-webui ${LLAMA_ARGS:-}
