#!/usr/bin/env bash
set -euo pipefail

# Turnkey launcher for DeepSeek-V4.1-Flash-1214-DERISKED-XENO (TP=2, 2x DGX Spark).
# Configure cluster paths/addresses via scripts/local.sh (see scripts/local.sh.example).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -f scripts/local.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/local.sh
fi

IMAGE="${IMAGE:-levier/tensorfold-dsv41-xeno:v1}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-XENO}"
WORKER_MODEL_DIR="${WORKER_MODEL_DIR:-$MODEL_DIR}"
HEAD_ENGRAM_DIR="${HEAD_ENGRAM_DIR:-$MODEL_DIR/engram}"
WORKER_ENGRAM_DIR="${WORKER_ENGRAM_DIR:-$WORKER_MODEL_DIR/engram}"
SIDECAR_PATH="${SIDECAR_PATH:-$MODEL_DIR/sidecars}"
WORKER_SIDECAR_PATH="${WORKER_SIDECAR_PATH:-$WORKER_MODEL_DIR/sidecars}"
SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214-DERISKED-XENO}"
PORT="${PORT:-8888}"
CONTEXT="${CONTEXT:-1048576}"
POOL_TOKENS="${POOL_TOKENS:-1048576}"
PARALLEL="${PARALLEL:-4}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-xeno-tp2}"
VISION="${VISION:-1}"
VISION_PORT="${VISION_PORT:-18950}"
TF_DSV41_XENO_CSA2_Q4="${TF_DSV41_XENO_CSA2_Q4:-0}"
TF_DSV41_KV_SPLIT="${TF_DSV41_KV_SPLIT:-0}"

: "${WORKER:?Set WORKER=<user>@<worker_ip> in scripts/local.sh}"
: "${FABRIC_PEER:?Set FABRIC_PEER=<worker_roce_ip> in scripts/local.sh}"

echo "Launching $SERVED_NAME (TP=2, ctx=$CONTEXT, pool=$POOL_TOKENS, port=$PORT)"
echo "  Head model : $MODEL_DIR"
echo "  Head engram: $HEAD_ENGRAM_DIR (XNF8 O_DIRECT io_uring)"
echo "  Worker     : $WORKER (RoCE peer $FABRIC_PEER)"
echo "  Sidecars   : $SIDECAR_PATH"
echo "  CSA2 Q4 KV : TF_DSV41_XENO_CSA2_Q4=$TF_DSV41_XENO_CSA2_Q4"
echo "  KV Split   : TF_DSV41_KV_SPLIT=$TF_DSV41_KV_SPLIT"

if [[ -f ./upstream_start.sh ]]; then
  exec env IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" WORKER_MODEL_DIR="$WORKER_MODEL_DIR" \
    HEAD_ENGRAM_DIR="$HEAD_ENGRAM_DIR" WORKER_ENGRAM_DIR="$WORKER_ENGRAM_DIR" \
    SIDECAR_PATH="$SIDECAR_PATH" WORKER_SIDECAR_PATH="$WORKER_SIDECAR_PATH" \
    SERVED_NAME="$SERVED_NAME" PORT="$PORT" CONTEXT="$CONTEXT" POOL_TOKENS="$POOL_TOKENS" \
    PARALLEL="$PARALLEL" CONTAINER_NAME="$CONTAINER_NAME" VISION="$VISION" \
    VISION_PORT="$VISION_PORT" WORKER="$WORKER" FABRIC_PEER="$FABRIC_PEER" \
    TF_DSV41_XENO_CSA2_Q4="$TF_DSV41_XENO_CSA2_Q4" \
    TF_DSV41_KV_SPLIT="$TF_DSV41_KV_SPLIT" \
    ./upstream_start.sh "$@"
fi

echo "Missing ./upstream_start.sh — copy start.sh from MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks." >&2
exit 1
