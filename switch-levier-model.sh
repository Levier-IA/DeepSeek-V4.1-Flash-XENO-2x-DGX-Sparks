#!/usr/bin/env bash
set -euo pipefail

# sparkDash-supervisor-native 3-topology fleet switcher for dual DGX Sparks.
#
# Topologies:
#   mode-a            Dual-Spark Simultaneous:
#                       - Node 0: Qwen4-35B-A3B-XENO-v7e4 (1x Spark) on :8888
#                       - Node 1: DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO (1x Spark) on :8888
#   mode-b-selfwrite  Verify serving mode + run XVM v5 Persistent Mode tournament
#   mode-c | deepseek TP=2 DeepSeek-V4.1-Flash-1214-DERISKED-XENO across both Sparks
#                     (stops Node 1 standalone + clears Node 1 supervisor so it never fights Rank 1)
#   qwen4 [--keep-s2] Single-Spark Qwen4 on Node 0 (optionally leaves Node 1 untouched)
#   status            Show sparkDash supervisor state, :8888/v1/models on both nodes, and :8899 sidecar
#
# All hosts, launcher IDs, and URLs are configurable via environment variables or
# an optional local env file ($LEVIER_FLEET_ENV or $HOME/.config/levier-fleet.env).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLEET_ENV="${LEVIER_FLEET_ENV:-$HOME/.config/levier-fleet.env}"
if [[ -f "$FLEET_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$FLEET_ENV"
fi

SPARKDASH_URL="${SPARKDASH_URL:-http://127.0.0.1:5555}"
SPARKDASH_TOKEN="${SPARKDASH_TOKEN:-}"
SPARK1_ID="${SPARK1_ID:-node-0}"
SPARK2_ID="${SPARK2_ID:-node-1}"
SPARK1_URL="${SPARK1_URL:-http://127.0.0.1:8888}"
SPARK2_URL="${SPARK2_URL:-}"
SIDECAR_URL="${SIDECAR_URL:-http://127.0.0.1:8899}"
WAIT_TIMEOUT_S="${WAIT_TIMEOUT_S:-600}"

# Optional explicit launcher ID overrides; otherwise resolved dynamically from sparkDash.
TP2_LAUNCHER_ID="${TP2_LAUNCHER_ID:-}"
QWEN4_LAUNCHER_ID="${QWEN4_LAUNCHER_ID:-}"
ONESPARK_LAUNCHER_ID="${ONESPARK_LAUNCHER_ID:-}"

sd_curl() {
  local method="$1"
  local path="$2"
  local body="${3:-}"
  local -a args=(-sfS -X "$method" -H "Content-Type: application/json")
  if [[ -n "$SPARKDASH_TOKEN" ]]; then
    args+=(-H "Authorization: Bearer ${SPARKDASH_TOKEN}")
  fi
  if [[ -n "$body" ]]; then
    args+=(-d "$body")
  fi
  curl "${args[@]}" "${SPARKDASH_URL%/}${path}"
}

resolve_launcher_id() {
  local spark_id="$1"
  local override="$2"
  local match_token="$3"
  if [[ -n "$override" ]]; then
    echo "$override"
    return 0
  fi
  local json
  json="$(sd_curl GET "/api/sparks/${spark_id}/llm-launchers")"
  python3 - "$json" "$match_token" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
needle = sys.argv[2].lower()
for item in data.get("launchers", []):
    hay = " ".join([
        str(item.get("id", "")),
        str(item.get("name", "")),
        str(item.get("servedModelId", "")),
    ]).lower()
    if needle in hay:
        print(item["id"])
        sys.exit(0)
sys.exit(1)
PY
}

get_selected_launcher_id() {
  local spark_id="$1"
  local json
  json="$(sd_curl GET "/api/sparks/${spark_id}/llm-launchers")"
  python3 - "$json" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
sel = (data.get("supervision") or {}).get("selectedLauncherId")
print(sel or "")
PY
}

wait_for_job() {
  local spark_id="$1"
  local job_id="$2"
  local deadline=$(( $(date +%s) + WAIT_TIMEOUT_S ))
  while (( $(date +%s) < deadline )); do
    local resp st
    resp="$(sd_curl GET "/api/sparks/${spark_id}/llm-launchers/jobs/${job_id}" 2>/dev/null || true)"
    if [[ -n "$resp" ]]; then
      st="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print((d.get("job") or d).get("status",""))' "$resp")"
      case "$st" in
        completed)
          echo "  [${spark_id}] job ${job_id} completed"
          return 0
          ;;
        failed|cancelled|error)
          echo "ERROR: [${spark_id}] job ${job_id} ended with status=${st}" >&2
          echo "$resp" >&2
          return 1
          ;;
      esac
    fi
    sleep 3
  done
  echo "ERROR: [${spark_id}] timed out waiting for job ${job_id}" >&2
  return 1
}

wait_for_serving() {
  local spark_id="$1"
  local expected_lid="$2"
  local deadline=$(( $(date +%s) + WAIT_TIMEOUT_S ))
  while (( $(date +%s) < deadline )); do
    local resp line
    resp="$(sd_curl GET "/api/sparks/${spark_id}/llm-launchers" 2>/dev/null || true)"
    if [[ -n "$resp" ]]; then
      line="$(python3 - "$resp" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
sup = d.get("supervision") or {}
print(f"{sup.get('status','')}|{sup.get('selectedLauncherId') or ''}|{sup.get('lastError') or ''}")
PY
)"
      IFS='|' read -r sup_status sup_lid sup_err <<< "$line"
      if [[ "$sup_status" == "serving" && "$sup_lid" == "$expected_lid" ]]; then
        echo "  [${spark_id}] supervision=serving (${expected_lid})"
        return 0
      fi
      if [[ "$sup_status" == "failed" ]]; then
        echo "  [${spark_id}] WARN supervision=failed err=${sup_err} (continuing until timeout)" >&2
      fi
    fi
    sleep 4
  done
  echo "ERROR: [${spark_id}] timed out waiting for supervision.status=serving (${expected_lid})" >&2
  return 1
}

set_supervisor() {
  local spark_id="$1"
  local json_body="$2"
  sd_curl PUT "/api/sparks/${spark_id}/llm-supervisor" "$json_body" >/dev/null
}

stop_active_if_any() {
  local spark_id="$1"
  local skip_lid="${2:-}"
  local cur_lid
  cur_lid="$(get_selected_launcher_id "$spark_id")"
  if [[ -z "$cur_lid" ]]; then
    return 0
  fi
  if [[ -n "$skip_lid" && "$cur_lid" == "$skip_lid" ]]; then
    echo "  [${spark_id}] keeping active launcher ${cur_lid}"
    return 0
  fi
  echo "  [${spark_id}] stopping launcher ${cur_lid}..."
  local resp job_id
  resp="$(sd_curl POST "/api/sparks/${spark_id}/llm-launchers/${cur_lid}/stop" '{}')"
  job_id="$(python3 -c 'import json,sys; print((json.loads(sys.argv[1]).get("job") or {}).get("id",""))' "$resp")"
  if [[ -n "$job_id" ]]; then
    wait_for_job "$spark_id" "$job_id"
  fi
}

start_supervised() {
  local spark_id="$1"
  local lid="$2"
  echo "  [${spark_id}] starting ${lid} under sparkDash supervision..." >&2
  local resp job_id
  resp="$(sd_curl POST "/api/sparks/${spark_id}/llm-launchers/${lid}/start" '{"supervise":true}')"
  set_supervisor "$spark_id" '{"restoreOnBoot":true,"restartOnFailure":true}'
  job_id="$(python3 -c 'import json,sys; print((json.loads(sys.argv[1]).get("job") or {}).get("id",""))' "$resp")"
  echo "$job_id"
}

show_status() {
  echo "=== sparkDash (${SPARKDASH_URL}) ==="
  for sid in "$SPARK1_ID" "$SPARK2_ID"; do
    echo "--- ${sid} ---"
    local resp
    if resp="$(sd_curl GET "/api/sparks/${sid}/llm-launchers" 2>/dev/null)"; then
      python3 - "$resp" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
sup = d.get("supervision") or {}
job = d.get("job") or {}
print(f"  supervision: status={sup.get('status')} selected={sup.get('selectedLauncherId')} restoreOnBoot={sup.get('restoreOnBoot')} restartOnFailure={sup.get('restartOnFailure')}")
if job:
    print(f"  latest_job:  {job.get('action')} {job.get('launcherId')} status={job.get('status')} exit={job.get('exitCode')}")
for l in d.get("launchers", []):
    print(f"  launcher:    {l.get('id')}  port={l.get('port')}  model={l.get('servedModelId') or '-'}")
PY
    else
      echo "  (sparkDash unreachable for ${sid})"
    fi
  done

  echo "=== Node 0 API (${SPARK1_URL}) ==="
  curl -sf "${SPARK1_URL%/}/v1/models" | head -c 400 || echo "(not responding)"
  echo

  echo "=== Node 1 API (${SPARK2_URL:-unset}) ==="
  if [[ -n "$SPARK2_URL" ]]; then
    curl -sf "${SPARK2_URL%/}/v1/models" | head -c 400 || echo "(not responding)"
  else
    echo "(SPARK2_URL not configured)"
  fi
  echo

  echo "=== Sidecar Surgeon (${SIDECAR_URL}) ==="
  curl -sf "${SIDECAR_URL%/}/v1/sidecars/status" | head -c 400 || echo "(not responding)"
  echo
}

cmd_mode_a() {
  local qwen4_id onespark_id tp2_id cur_s1
  qwen4_id="$(resolve_launcher_id "$SPARK1_ID" "$QWEN4_LAUNCHER_ID" "qwen4-35b-a3b-xeno")" || {
    echo "ERROR: could not resolve Qwen4 launcher on ${SPARK1_ID}" >&2
    exit 1
  }
  onespark_id="$(resolve_launcher_id "$SPARK2_ID" "$ONESPARK_LAUNCHER_ID" "one-spark-xeno")" || {
    echo "ERROR: could not resolve One-Spark DeepSeek XENO launcher on ${SPARK2_ID}" >&2
    exit 1
  }
  tp2_id="$(resolve_launcher_id "$SPARK1_ID" "$TP2_LAUNCHER_ID" "derisked-xeno-2" 2>/dev/null || true)"
  cur_s1="$(get_selected_launcher_id "$SPARK1_ID")"

  echo "=== Mode A: Dual-Spark Simultaneous ==="
  if [[ -n "$cur_s1" && "$cur_s1" != "$qwen4_id" ]]; then
    if [[ -n "$tp2_id" && "$cur_s1" == "$tp2_id" ]]; then
      echo "  Stopping TP=2 (${cur_s1}) cleanly before launching Mode A..."
    fi
    stop_active_if_any "$SPARK1_ID" "$qwen4_id"
  fi
  stop_active_if_any "$SPARK2_ID" "$onespark_id"

  local job1="" job2=""
  if [[ "$(get_selected_launcher_id "$SPARK1_ID")" != "$qwen4_id" ]] || ! curl -sf "${SPARK1_URL%/}/v1/models" >/dev/null 2>&1; then
    job1="$(start_supervised "$SPARK1_ID" "$qwen4_id")"
  fi
  if [[ "$(get_selected_launcher_id "$SPARK2_ID")" != "$onespark_id" ]] || [[ -z "$SPARK2_URL" ]] || ! curl -sf "${SPARK2_URL%/}/v1/models" >/dev/null 2>&1; then
    job2="$(start_supervised "$SPARK2_ID" "$onespark_id")"
  fi

  [[ -n "$job1" ]] && wait_for_job "$SPARK1_ID" "$job1"
  [[ -n "$job2" ]] && wait_for_job "$SPARK2_ID" "$job2"
  wait_for_serving "$SPARK1_ID" "$qwen4_id"
  wait_for_serving "$SPARK2_ID" "$onespark_id"
  echo "Mode A active: both Sparks serving under sparkDash supervision."
}

cmd_mode_c() {
  local tp2_id
  tp2_id="$(resolve_launcher_id "$SPARK1_ID" "$TP2_LAUNCHER_ID" "derisked-xeno-2")" || {
    echo "ERROR: could not resolve TP=2 DeepSeek XENO launcher on ${SPARK1_ID}" >&2
    exit 1
  }

  echo "=== Mode C: TP=2 DeepSeek-V4.1-Flash-1214-DERISKED-XENO ==="
  stop_active_if_any "$SPARK2_ID"
  echo "  [${SPARK2_ID}] clearing supervisor so Rank 1 is never contested..."
  set_supervisor "$SPARK2_ID" '{"selectedLauncherId":null,"restoreOnBoot":false,"restartOnFailure":false}'

  stop_active_if_any "$SPARK1_ID" "$tp2_id"
  local job1
  job1="$(start_supervised "$SPARK1_ID" "$tp2_id")"
  [[ -n "$job1" ]] && wait_for_job "$SPARK1_ID" "$job1"
  wait_for_serving "$SPARK1_ID" "$tp2_id"
  echo "Mode C (TP=2) active on ${SPARK1_ID} + ${SPARK2_ID}."
}

cmd_qwen4() {
  local keep_s2=0
  if [[ "${1:-}" == "--keep-s2" ]]; then
    keep_s2=1
  fi
  local qwen4_id
  qwen4_id="$(resolve_launcher_id "$SPARK1_ID" "$QWEN4_LAUNCHER_ID" "qwen4-35b-a3b-xeno")" || {
    echo "ERROR: could not resolve Qwen4 launcher on ${SPARK1_ID}" >&2
    exit 1
  }

  echo "=== Qwen4 (1x Spark on ${SPARK1_ID}, keep_s2=${keep_s2}) ==="
  stop_active_if_any "$SPARK1_ID" "$qwen4_id"
  if [[ "$keep_s2" -eq 0 ]]; then
    stop_active_if_any "$SPARK2_ID"
    echo "  [${SPARK2_ID}] clearing supervisor..."
    set_supervisor "$SPARK2_ID" '{"selectedLauncherId":null,"restoreOnBoot":false,"restartOnFailure":false}'
  fi
  local job1
  job1="$(start_supervised "$SPARK1_ID" "$qwen4_id")"
  [[ -n "$job1" ]] && wait_for_job "$SPARK1_ID" "$job1"
  wait_for_serving "$SPARK1_ID" "$qwen4_id"
  echo "Qwen4 active on ${SPARK1_ID}."
}

cmd_mode_b_selfwrite() {
  echo "=== Mode B: XVM v5 Persistent Sidecar Tournament ==="
  if ! curl -sf "${SPARK1_URL%/}/v1/models" >/dev/null 2>&1; then
    echo "ERROR: serving endpoint ${SPARK1_URL} is not responding; start mode-a, mode-c, or qwen4 first." >&2
    exit 1
  fi
  local runner="${SCRIPT_DIR}/sidecar/xvm5_persistent_tournament.py"
  if [[ ! -f "$runner" ]]; then
    echo "ERROR: missing tournament runner: ${runner}" >&2
    exit 1
  fi
  local wal_path="${XVM_WAL_PATH:-$HOME/.local/state/levier-xvm5/tournament.wal.jsonl}"
  local deadline_s="${XVM_DEADLINE_S:-120s}"
  local ram_mb="${XVM_RAM_BUDGET_MB:-2}"
  if [[ $# -eq 0 ]]; then
    exec python3 "$runner" \
      --api-url "$SIDECAR_URL" \
      --deadline-s "$deadline_s" \
      --ram-budget-mb "$ram_mb" \
      --wal-path "$wal_path"
  else
    exec python3 "$runner" \
      --api-url "$SIDECAR_URL" \
      --deadline-s "$deadline_s" \
      --ram-budget-mb "$ram_mb" \
      --wal-path "$wal_path" \
      "$@"
  fi
}

cmd="${1:-status}"
shift || true

case "$cmd" in
  mode-a)
    cmd_mode_a "$@"
    ;;
  mode-b-selfwrite)
    cmd_mode_b_selfwrite "$@"
    ;;
  mode-c|deepseek)
    cmd_mode_c "$@"
    ;;
  qwen4)
    cmd_qwen4 "$@"
    ;;
  status)
    show_status
    ;;
  *)
    echo "Usage: $0 {mode-a|mode-b-selfwrite [args...]|mode-c|deepseek|qwen4 [--keep-s2]|status}" >&2
    exit 2
    ;;
esac
