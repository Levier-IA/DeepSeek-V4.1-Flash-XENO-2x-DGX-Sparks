#!/usr/bin/env bash
set -euo pipefail

# One-command switcher between DeepSeek-V4.1-Flash-1214-DERISKED-XENO (TP=2)
# and Qwen4-35B-A3B-XENO-v7e4 (1x DGX Spark) on port 8888.
#
# Usage:
#   ./switch-levier-model.sh deepseek
#   ./switch-levier-model.sh qwen4
#   ./switch-levier-model.sh status

DSV41_DIR="${DSV41_DIR:-$HOME/DeepSeek-V4.1-Flash-XENO-build/repo}"
QWEN4_DIR="${QWEN4_DIR:-$HOME/Qwen4-35B-XENO-DGX-Spark}"
QWEN4_MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/models/hf/Qwen4-35B-A3B-XENO-xnt-mode3}"
PORT="${PORT:-8888}"

cmd="${1:-status}"

show_status() {
  echo "=== Containers (head node) ==="
  docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"
  echo "=== API :${PORT} ==="
  curl -sf "http://127.0.0.1:${PORT}/v1/models" | head -c 400 || echo "(not responding)"
  echo
  echo "=== Sidecar Surgeon :8899 ==="
  curl -sf "http://127.0.0.1:8899/v1/sidecars/status" | head -c 400 || echo "(not responding)"
  echo
}

stop_all() {
  docker stop qwen4-35b-a3b-fp8 >/dev/null 2>&1 || true
  docker rm qwen4-35b-a3b-fp8 >/dev/null 2>&1 || true
  if [[ -x "$DSV41_DIR/stop.sh" ]]; then
    (cd "$DSV41_DIR" && ./stop.sh >/dev/null 2>&1) || true
  fi
  docker rm -f dsv41-vision dsv41-1017-exl3-tf dsv41-xeno-tp2 >/dev/null 2>&1 || true
  sleep 2
}

case "$cmd" in
  deepseek)
    stop_all
    echo "Starting DeepSeek-V4.1-Flash-1214-DERISKED-XENO (TP=2)..."
    cd "$DSV41_DIR"
    PREPARE=0 exec ./start.sh
    ;;
  qwen4)
    stop_all
    echo "Starting Qwen4-35B-A3B-XENO-v7e4 (1x DGX Spark)..."
    cd "$QWEN4_DIR"
    MODEL_DIR="$QWEN4_MODEL_DIR" IMAGE="${QWEN4_IMAGE:-tensorfold:levier-xeno-v1}" exec ./start.sh
    ;;
  status)
    show_status
    ;;
  *)
    echo "Usage: $0 {deepseek|qwen4|status}" >&2
    exit 2
    ;;
esac
