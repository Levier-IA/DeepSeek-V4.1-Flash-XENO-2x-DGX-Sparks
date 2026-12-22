#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-dsv41-xeno-tp2}"
VISION_CONTAINER="${VISION_CONTAINER:-dsv41-vision}"
WORKER="${WORKER:-}"

docker stop "$CONTAINER_NAME" "$VISION_CONTAINER" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER_NAME" "$VISION_CONTAINER" >/dev/null 2>&1 || true
if [[ -n "$WORKER" ]]; then
  ssh "$WORKER" "docker stop '$CONTAINER_NAME' '$VISION_CONTAINER' >/dev/null 2>&1 || true; docker rm -f '$CONTAINER_NAME' '$VISION_CONTAINER' >/dev/null 2>&1 || true"
fi
echo "Stopped $CONTAINER_NAME and $VISION_CONTAINER."
