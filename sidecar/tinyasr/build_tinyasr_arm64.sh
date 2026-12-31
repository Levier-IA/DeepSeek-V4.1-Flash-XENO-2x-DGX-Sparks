#!/usr/bin/env bash
# Build libtinyasr.so (cdylib, C API v10 + tinylid) for Linux ARM64 (NVIDIA Grace Neoverse V2)
# without modifying upstream Cargo.toml (which defaults to crate-type = ["rlib", "staticlib"]).
#
# Usage:
#   ./build_tinyasr_arm64.sh [TINYASR_REPO_DIR] [OUT_DIR]
#
# Environment overrides:
#   TINYASR_REPO_DIR   Path to dkaraush/tinyasr clone (default: ./tinyasr)
#   OUT_DIR            Destination directory for libtinyasr.so (default: script directory)
#   TARGET_CPU         rustc -C target-cpu value (default: native)
#   CARGO_BIN          cargo executable (default: cargo)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${1:-${TINYASR_REPO_DIR:-${SCRIPT_DIR}/tinyasr}}"
OUT_DIR="${2:-${OUT_DIR:-${SCRIPT_DIR}}}"
TARGET_CPU="${TARGET_CPU:-native}"
CARGO_BIN="${CARGO_BIN:-cargo}"

if [[ ! -f "${REPO_DIR}/Cargo.toml" ]]; then
  echo "ERROR: Cargo.toml not found in ${REPO_DIR}" >&2
  echo "Clone sparsely first (without 1.3 GiB models/):" >&2
  echo "  git clone --filter=blob:none --no-checkout --sparse https://github.com/dkaraush/tinyasr.git ${REPO_DIR}" >&2
  echo "  git -C ${REPO_DIR} sparse-checkout set src include Cargo.toml README.md" >&2
  echo "  git -C ${REPO_DIR} checkout" >&2
  exit 1
fi

if ! command -v "${CARGO_BIN}" >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
  echo "ERROR: rustc/cargo not found in PATH (requires Rust >= 1.85 for edition = \"2024\")" >&2
  exit 1
fi

RUSTC_VER="$(rustc --version)"
RUSTC_NUM="$(echo "${RUSTC_VER}" | awk '{print $2}')"
RUSTC_MAJOR="$(echo "${RUSTC_NUM}" | cut -d. -f1)"
RUSTC_MINOR="$(echo "${RUSTC_NUM}" | cut -d. -f2)"
if [[ "${RUSTC_MAJOR}" -lt 1 || ( "${RUSTC_MAJOR}" -eq 1 && "${RUSTC_MINOR}" -lt 85 ) ]]; then
  echo "ERROR: tinyasr uses edition = \"2024\" which requires rustc >= 1.85 (found ${RUSTC_VER})" >&2
  exit 1
fi

ARCH="$(uname -m)"
echo "==> Building libtinyasr.so on arch=${ARCH} (${RUSTC_VER}, target-cpu=${TARGET_CPU})"
if [[ "${ARCH}" == "aarch64" && -r /proc/cpuinfo ]]; then
  FEATURES="$(grep -m1 '^Features' /proc/cpuinfo | cut -d: -f2- || true)"
  echo "==> ARM64 CPU features:${FEATURES}"
  for feat in asimd asimddp i8mm; do
    if grep -qw "${feat}" <<<"${FEATURES}"; then
      echo "    [+] ${feat} detected"
    else
      echo "    [-] ${feat} not listed (tinyasr will fall back cleanly at runtime)"
    fi
  done
fi

# Note: tinyasr kernels.rs also performs runtime detection via is_aarch64_feature_detected!("i8mm" / "dotprod")
# and supports TINYASR_KERNEL=i8mm|dot|neon|scalar|f32. Compiling with -C target-cpu=native optimizes the
# entire library (fbank, VAD, Zipformer, Zapformer, tinylid, tinypar) for the host Grace ARM64 core.
RUSTFLAGS="-C target-cpu=${TARGET_CPU} ${RUSTFLAGS:-}" \
  "${CARGO_BIN}" rustc \
    --manifest-path "${REPO_DIR}/Cargo.toml" \
    --release \
    --features c-api \
    --crate-type cdylib

SRC_SO="${REPO_DIR}/target/release/libtinyasr.so"
if [[ ! -f "${SRC_SO}" ]]; then
  echo "ERROR: Expected build artifact not found at ${SRC_SO}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
DST_SO="${OUT_DIR}/libtinyasr.so"
cp -f "${SRC_SO}" "${DST_SO}"
chmod 0755 "${DST_SO}"

echo "==> Installed ${DST_SO} ($(du -h "${DST_SO}" | awk '{print $1}'))"

if command -v nm >/dev/null 2>&1; then
  SYM_COUNT="$(nm -D --defined-only "${DST_SO}" | grep -Ec ' T (tinyasr_|tinylid_)')"
  echo "==> Exported tinyasr_/tinylid_ C ABI symbols: ${SYM_COUNT}"
  if [[ "${SYM_COUNT}" -lt 39 ]]; then
    echo "ERROR: Expected at least 39 C ABI symbols, found ${SYM_COUNT}" >&2
    exit 1
  fi
fi

if command -v python3 >/dev/null 2>&1; then
  API_VER="$(python3 -c 'import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); lib.tinyasr_version.restype = ctypes.c_uint32; print(lib.tinyasr_version())' "${DST_SO}")"
  echo "==> Verified ctypes load: tinyasr_version() == ${API_VER}"
  if [[ "${API_VER}" != "10" ]]; then
    echo "ERROR: Unexpected tinyasr API version ${API_VER} (expected 10)" >&2
    exit 1
  fi
fi

echo "==> Build complete."
