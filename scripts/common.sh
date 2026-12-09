#!/bin/bash
# Settings and helpers shared by the launch and demo scripts (sourced, not run).
# Every setting can be overridden from the environment.

ESCROW_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ESCROW_MODEL=${ESCROW_MODEL:-Qwen/Qwen3.5-4B}
# The Python interpreters: the client's (needs transformers), SGLang's environment, and vLLM's
# environment (the vLLM back ends run the engine inside the client's process).
CLIENT_PY=${CLIENT_PY:-python3}
SGLANG_PY=${SGLANG_PY:-python3}
VLLM_PY=${VLLM_PY:-python3}
# llama.cpp: the llama-server binary and a GGUF of the same checkpoint as ESCROW_MODEL.
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
LLAMA_GGUF=${LLAMA_GGUF:-}
ESCROW_PORT=${ESCROW_PORT:-30000}
# Private directory for llama-server's UNIX socket and slot files (mode 0700).
ESCROW_LLAMA_DIR=${ESCROW_LLAMA_DIR:-/tmp/escrow_llama_$(id -u)}
# Wait before starting a server while another program holds more GPU memory than this
# (MiB; "off" never waits).
GPU_BUSY_MIB=${GPU_BUSY_MIB:-1500}

log() { echo "$(date +%T) $*"; }

# The pinned revision of a model (escrow/models.lock.json), or nothing.
escrow_revision() {
  "$CLIENT_PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]) or "")' \
    "$ESCROW_ROOT/escrow/models.lock.json" "$1"
}

# PYTHONPATH that makes escrow and its engine plugins visible to the python in $1. Without an
# install, the plugins are found through an entry-point stub (a .dist-info directory) next to
# the code; with `pip install -e .` in that environment the stub is not needed (and not added,
# so a plugin is never registered twice).
escrow_pythonpath() {
  local py=$1 stub=$ESCROW_ROOT/.entry_points
  if (cd / && PYTHONPATH= "$py" -c '
import sys
from importlib.metadata import entry_points
groups = ("sglang.srt.plugins", "vllm.general_plugins")
sys.exit(0 if any(e.name == "escrow" for g in groups for e in entry_points(group=g)) else 1)
' 2>/dev/null); then
    echo "$ESCROW_ROOT"
    return
  fi
  mkdir -p "$stub/escrow-0.1.0.dist-info"
  printf 'Metadata-Version: 2.1\nName: escrow\nVersion: 0.1.0\n' \
    > "$stub/escrow-0.1.0.dist-info/METADATA"
  printf '[sglang.srt.plugins]\nescrow = escrow.engine.sgl_patch:register\n\n[vllm.general_plugins]\nescrow = escrow.engine.vllm_patch:register\n' \
    > "$stub/escrow-0.1.0.dist-info/entry_points.txt"
  echo "$ESCROW_ROOT:$stub"
}

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1; }

gpu_wait() {
  [ "$GPU_BUSY_MIB" = off ] && return 0
  command -v nvidia-smi > /dev/null || return 0
  local used n=0
  while :; do
    used=$(gpu_used)
    [ "${used:-0}" -lt "$GPU_BUSY_MIB" ] && return 0
    [ $((n % 30)) = 0 ] && log "the GPU holds $used MiB (another program?): waiting until it is below $GPU_BUSY_MIB MiB"
    n=$((n + 1))
    sleep 20
  done
}

# The environment SGLang's JIT kernel builds need: the venv's own tools (ninja) on PATH, and
# CUDA_HOME's toolkit when it is set.
sglang_env() {
  export PATH="$(dirname "$SGLANG_PY"):$PATH"
  if [ -n "${CUDA_HOME:-}" ]; then
    export CUDA_PATH=${CUDA_PATH:-$CUDA_HOME} PATH="$CUDA_HOME/bin:$PATH"
    export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
  fi
  # WSL: libcuda.so lives here
  [ -d /usr/lib/wsl/lib ] && export LIBRARY_PATH="${LIBRARY_PATH:+$LIBRARY_PATH:}/usr/lib/wsl/lib"
  return 0
}
