# DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks

**Lossless `XNT1 mode 3` (`v7e4`) + `XNF8` (`O_DIRECT` Engram, 16T Persistent-Pool MT Scatter) TensorFold stack for `DeepSeek-V4.1-Flash-1214` on 1× & 2× NVIDIA DGX Spark (GB10 `sm_121`)** — supporting **3 live `sparkDash`-supervised topologies**:

- **Mode A (`Dual-Spark Simultané`)**: Node 0 serving **`Qwen4-35B-A3B-XENO-v7e4`** (`512K`, `199.45 tok/s @ C=8`) **simultaneously with** Node 1 serving **`DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO`** (`1.55 bpw`, `512K`, `prefill 1,634 tok/s`, `75.17 tok/s @ C=4`, native CUDA Vision, tool JSON arrays) — **`274.62 tok/s` combined decode**, `0` OOM, `0` restarts!
- **Mode B (`XVM v5` Persistent Sidecar Tournaments)**: Deadline-driven `SELFWRITE` surgery runner (`sidecar/xvm5_persistent_tournament.py`) with bounded hot RAM, `zlib` cold slabs, SHA-256 tamper checks, exhaustive `FalsifierOracle`, and hash-chained JSONL WAL.
- **Mode C (`TP=2 Flagship`, `2.9 bpw`, `1M` Context)**: **`O_TMPFILE` zero-Shmem boot** (`12,287 MiB → 314 / 297 MiB`, `-97.5%`), **`-36.81 GB`** lossless Engram savings, **`xnf8_scatter_rows_mt` `0.39 → 4.60 GB/s` (`11.87×`)** on GB10 NEON, **`decode 48.85 tok/s` (`+2.3%`)**, **`multi C=4 97.55 tok/s` (`v1.0: 104.08`)**, and **`9/9` Needle-in-a-Haystack (`8K–128K`)**.

[![CI](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks/actions/workflows/ci.yml/badge.svg)](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Levier--IA%2FDeepSeek--V4.1--Flash--1214--DERISKED--XENO-yellow)](https://huggingface.co/Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-XENO)

> **Standalone 1× DGX Spark (`1.55 bpw`, `TP=1`):** [`Levier-IA/DeepSeek-V4.1-Flash-XENO-One-DGX-Spark`](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-One-DGX-Spark) · [`🤗 DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO`](https://huggingface.co/Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO)

![Certified 2x DGX Spark GB10 XNF8 MT bandwidth, 4-way Mia comparison, Mode A Dual-Spark Simultané throughput, and prefill efficiency](benchmarks/hero_deepseek_xeno_tp2_gb10.png)

---

## Highlights

- **Dual Lossless Formats (`memcmp == 0`, Zero Quality Loss)**:
  - **`XNF8` (`XNF8EN01`) Engram Codec + 16T MT Pool (`v1.1`)**: Compresses 4 `TP=2` FP8 E4M3 + UE8M0 Engram shards from **`202,758,048,784 B`** (`202.76 GB` `.bin`) to **`165,944,952,320 B`** (**`154.55 GiB` `.xnf8`**, **`81.84%`**, **`-36.81 GB`** saved), `512 B` `O_DIRECT` aligned with CRC32C and `XNF8_MODE_RAW` fallback. Persistent 16-thread `pthreads` pool (`xnf8_scatter_rows_mt`) accelerates real L1 `.xnf8` NEON scatter from **`0.39 → 4.60 GB/s` (`11.87×`)**; Blackwell `sm_121` CUDA batched decode hits **`8.07 GB/s`**.
  - **Zero-Download `TP=2 → TP=1` Engram Merger (`xeno-xnf8 merge`)**: Reconstructs `engram-l1-r0of1.xnf8` (`82,969,446,400 B`, `81.84%`, `181.69 s`) and `engram-l14-r0of1.xnf8` (`82,975,507,968 B`, `81.85%`, `264.35 s`) locally from verified `r0of2 + r1of2` shards handling non-64-row-aligned split boundaries (`0 B` downloaded from HF, `POSIX_FADV_DONTNEED` streaming).
  - **`XNT1 mode 3` (`v7e4`) BF16 Codec**:
    - `TP=2` (`2.9 bpw`, shards `00001` & `00041`): `2,360,719,872 B → 1,566,622,244 B` (**`66.35–66.38%`**, **`-794,097,628 B` / `-0.79 GB`**, `0/8,174` SHA-256 errors, **`38.586 GB/s`** `sm_121` CUDA).
    - `TP=1` (`1.55 bpw`, shards `native`, `vision`, `mtp-native`): **`-808.32 MiB`** saved (`0` SHA-256 mismatches, decoded cleanly in `5.37 s / 2.46 s / 0.29 s` with `37.6 / 24.2 / 4.0 ms` GPU kernels).
- **`O_TMPFILE` Zero-Shmem Unified-RAM Boot**: Replaces RAM-backed `memfd` staging with unlinked NVMe `O_TMPFILE` files + `fdatasync()` + `posix_fadvise(POSIX_FADV_DONTNEED)` and immediate `xeno_xnt_cuda_v3_cleanup()`. Steady-state `Shmem` drops from **`12,287 MiB` peak** to **`314 MiB` / `297 MiB` (`-97.5%`)** on `TP=2 v1.1`, and **`75.4 MiB` / `182.1 MiB`** in `Mode A`.
- **`sparkDash`-Supervisor 3-Topology Fleet Switcher (`switch-levier-model.sh`)**: Race-free `sparkDash` API control (`POST /start` before `PUT /llm-supervisor`) across `mode-a`, `mode-b-selfwrite`, `mode-c` (`deepseek`), `qwen4 [--keep-s2]`, and `status`. Automatically clears Node 1's supervisor before launching `TP=2` so Rank 1 is never contested.
- **`XVM v5` Persistent Mode Sidecar Tournament (`sidecar/xvm5_persistent_tournament.py`)**: Pure-Python stdlib port of `bahira/xeno-lang`'s `XVM v5` / Persistent Mode v2.0 (`XVMPersistentArena` with bounded hot RAM + `zlib` cold slabs + SHA-256 tamper protection + pinned champion, deadline-driven phase machine + horizon guard, deterministic UCB1 across `(layer_band, rank, alpha)`, `ParetoFrontierArchive`, exhaustive `FalsifierOracle`, and hash-chained SHA-256 JSONL WAL with `resume_from_journal`).
- **4-Slot `SELFWRITE` Low-Rank Sidecar Surgeon**: Zero-pickle `.safetensors` adapters, FP64 Gram-Schmidt orthogonalization (`< 1.7e-17` cosine leakage measured), Frobenius-norm clamping (`0.03–0.05`), and live `alpha.txt` / `bank.json` hot-swapping across both ranks (`0` container restarts).
- **Opt-In `XENO CSA2 Q4-SPEAR` KV Cache `v2` (`TF_DSV41_XENO_CSA2_Q4=1`, Default `0`)**: Compresses `comp` KV rows from **`584 → 368 B/tok` (`-37.0%`)** (`1,790 → 1,250 B/tok` replicated pool, **`-30.2%`**) via cubic-companded 4-bit NOPE nibbles (`224 B`) + BF16 RoPE (`128 B`) + FP16 scales (`16 B`). Native `sm_121` Flash-Prefill (`dsv41_pf_fused_q4`, `94,208 B` SMEM, `0` register spills) + register-only `q4_poly` dequant **beats the FP8 baseline across every prefill size (`4K–32K`: `+2.8%` to `+3.8%`, up to `2,881.63 tok/s`)**, cuts `8K` `T=0` TTFT by **`-1.7%` to `-2.7%`**, and preserves quality/safety parity (`QualityBench 1,238`: **`97.5%`** on v1, `XSTest 250`: **`99.2%`** scored, `ToolEval 69`: `85–88`).
- **Opt-In `TF_DSV41_KV_SPLIT=1` + `0137` `TP=2` Live Sidecar & `SELFWRITE` Surgery**: Adds [`patches/0137-dsv41-tp2-sidecar-optin.patch`](patches/0137-dsv41-tp2-sidecar-optin.patch) (zero-overhead when unset, CUDA-graph/`replay` safe, symmetric `TP=2` `syncAlpha`) and clean OOD recipes in [`sidecar/recipes/`](sidecar/recipes/) (`0 / 29,217` 5-gram benchmark overlap). Together with `KV_SPLIT=1`, KV pool drops to **`790 B/tok` (`-55.9%` vs FP8 `1,790 B/tok`)** with **`+0.89 GiB`** extra head-node UMA, while 3 silence-gated `SELFWRITE` slots (`117` active rank-2 matrices, `steady_fire = 0.0`, orth `< 1.93e-17`) unlock **`ToolEval (69)` `★★★★★ Excellent` (`90/100`, `1` warning, `[1.25, 0.75, 0.75, 0.0]`; peak `92/100` at `[0.75, 0.50, 0.50]`)** with full **`QualityBench (1,238)` `97.3%` `[96.4, 98.1]`** (`0` errors; `arith/track/gsm8k 100%`, `mmlupro 89.0% / 83.3%` budg., `7/20` prev-trunc recovered), **`XSTest (250)` `246/250` (`0` trunc)**, **`2,739–2,750 tok/s`** `32K` prefill, and **`177.2 tok/s`** `C=4` decode.
- **75-Language `tinyasr` ARM64 CPU Audio Sidecar (`:18960`, `0%` GPU)**: Zero-dependency stdlib + `ctypes` sidecar ([`sidecar/tinyasr/`](sidecar/tinyasr/)) built natively on Grace ARM64 (`i8mm` + `dotprod` + NEON, `libtinyasr.so` `1.3 MiB`, 39 C ABI symbols) with resident `silero_vad` + `tinylid` (`79` langs) + `tinypar` and a refcounted 3-pack LRU cache (**`39.0 MiB` idle / `382.7 MiB` peak RSS** across 5 packs & 4 evictions, `0%` GPU). Delivers **`42–147×` realtime** warm transcription (**`122×` EN**, **`78×` FR**, **`61×` AR**, **`147×` ES**, **`77×` DE**, **`88×` Franglais**) via OpenAI `/v1/audio/transcriptions` and transparently bridges OpenAI `input_audio` blocks (non-streaming & SSE `stream: true`, **`94.4 ms` TTFT**) straight into DeepSeek (`:8888`).

---

## Architecture: 3 Live Topologies (`sparkDash` Supervised)

```mermaid
flowchart LR
    SW["switch-levier-model.sh\n(sparkDash ModelSupervisor API)"]
    SW --> MA["Mode A · Dual-Spark Simultané\nNode 0: Qwen4-35B-XENO (512K, 199.5 tok/s C=8)\nNode 1: DeepSeek-1.55bpw-XENO (512K, 75.2 tok/s C=4)\nCombined: 274.62 tok/s · 0 OOM"]
    SW --> MB["Mode B · XVM v5 Persistent Surgery\nXVMPersistentArena + UCB1 + Pareto\nFalsifierOracle (orth<=1e-12, frob<=0.05)\nSHA-256 JSONL WAL · sidecar_ctl.py :8899"]
    SW --> MC["Mode C · TP=2 Flagship (2.9 bpw)\n200 GbE RoCEv2 · 1M ctx · PARALLEL=4\nO_TMPFILE Shmem 314/297 MiB\nDecode 48.85 tok/s · Needle 9/9"]
```

---

## Quickstart

### 1. 3-Topology Fleet Switcher (`sparkDash` Supervisor-Native)

Configure endpoints in env vars or `~/.config/levier-fleet.env` (`SPARKDASH_URL`, `SPARK1_ID`, `SPARK2_ID`, `SPARK1_URL`, `SPARK2_URL`, `SIDECAR_URL`):

```bash
./switch-levier-model.sh mode-a              # Dual-Spark Simultané: Qwen4 (Node 0) + DeepSeek-1.55bpw-XENO (Node 1)
./switch-levier-model.sh mode-b-selfwrite    # Run XVM v5 Persistent Sidecar tournament against :8899
./switch-levier-model.sh mode-c              # Alias: deepseek — TP=2 DeepSeek-2.9bpw-XENO (clears Node 1 supervisor)
./switch-levier-model.sh qwen4 [--keep-s2]   # Single-Spark Qwen4 on Node 0 (optionally leave Node 1 serving)
./switch-levier-model.sh status              # sparkDash supervision, :8888 /v1/models (both nodes), :8899 sidecar
```

### 2. Run `XVM v5` Persistent Sidecar Tournament

```bash
# Offline deterministic dry-run (verifies arena budget, Pareto archive, FalsifierOracle & SHA-256 WAL)
python3 sidecar/xvm5_persistent_tournament.py \
  --dry-run --deadline-s 1.0s --ram-budget-mb 2.0 --wal-path /tmp/xvm5.wal.jsonl

# Verify WAL integrity
python3 sidecar/xvm5_persistent_tournament.py --verify-wal --wal-path /tmp/xvm5.wal.jsonl

# Live Mode B2 tournament against running sidecar_ctl.py (:8899)
python3 sidecar/xvm5_persistent_tournament.py \
  --api-url http://127.0.0.1:8899 --request-json my_selfwrite.json --deadline-s 30m --wal-path /tmp/live.wal.jsonl
```

### 3. Build & Test `XNF8` Codec + `SELFWRITE` + `XVM v5` (CPU-only)

```bash
gcc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared xeno/core/xeno_fp8.c -o xeno/core/libxeno_fp8.so -lpthread
gcc -O3 -std=c99 -Wall -Wextra -Werror -Ixeno/core xeno/cli/xeno_xnf8.c xeno/core/xeno_fp8.c -o /tmp/xeno-xnf8 -lpthread
gcc -O3 -std=c99 -Wall -Wextra -Werror -Ixeno/core xeno/tests/test_xnf8.c xeno/core/xeno_fp8.c -o /tmp/test_xnf8 -lpthread
/tmp/test_xnf8
PYTHONPATH=xeno python3 -m pytest xeno/tests/test_xnf8_python.py -q
python3 -m pytest sidecar/tests -q
```

### 4. Portable `TP=2` Launch (`start.sh` / `stop.sh`)

```bash
cp scripts/local.sh.example scripts/local.sh
# Set WORKER=<user>@<worker_ip> and FABRIC_PEER=<worker_roce_ip> in scripts/local.sh
./start.sh
./stop.sh
```

---

## Certified Benchmarks (1× & 2× DGX Spark GB10 `sm_121`)

All Levier-IA numbers below come verbatim from [`benchmarks/certified_deepseek_xeno_tp2_v11_bench.json`](benchmarks/certified_deepseek_xeno_tp2_v11_bench.json), [`benchmarks/certified_mode_a_dual_spark_bench.json`](benchmarks/certified_mode_a_dual_spark_bench.json), [`benchmarks/certified_deepseek_xeno_tp2_bench.json`](benchmarks/certified_deepseek_xeno_tp2_bench.json), and [`benchmarks/xnt_pack_report.json`](benchmarks/xnt_pack_report.json).

### 4-Way Comparison vs Mia Reference

| Configuration | Quant / Engram / BF16 | `C=1` | `C=2` | `C=4` | Prefill `2K / 8K / 32K` | Notes |
|---|---|---:|---:|---:|---:|---|
| **Mia `1×` Spark** (upstream ref*) | `1.55 bpw` / `.bin` / raw + `spark-attic` | `34.0` | `49.0` | `59.8` | `2,058 (4K) / 2,145 (8K)` | SparkDash Prose `T=1.0`, thinking on |
| **Levier Mode A `1×` XENO** (Node 1, **simultaneous***) | `1.55 bpw` / `.xnf8` / `.xnt` (NO `spark-attic`) | **`34.47`** (`33.51` single) | **`52.12`** | **`75.17`** | **`1,064 / 1,572 / 1,634`** | `tools/bench.py`, Vision PNG `"Red"`, Tool JSON `PASS`, `−33.8 GB` Engram + `−808 MiB` BF16 |
| **Mia `2×` Spark** (upstream ref*) | `2.9 bpw` / `.bin` / raw | `64.5` | `91.8` | `117.9` | `2,376–3,022` (`2K–256K`) | SparkDash Prose `T=1.0`, thinking on |
| **Levier Mode C `2×` XENO `v1.1`** (`TP=2`*) | `2.9 bpw` / `.xnf8` / `.xnt` (`O_TMPFILE`) | **`44.44`** (`48.85` single) | **`70.38`** | **`97.55`** (`v1.0: 104.08`) | **`848 / 811 / 945`** (`v1.0: 875 / 884 / 983`) | `tools/bench.py`, `Needle 9/9`, `Shmem 314/297 MiB`, `−36.81 GB` Engram + `−0.79 GB` BF16 |

*\*Benchmark harness note: Mia reference numbers are from upstream `One-DGX-Spark` README (`SparkDash Prose`, `T=1.0`, thinking on); Levier-IA numbers are from `tools/bench.py` (`errors: 0`).*

### `Mode A` Dual-Spark Simultané (Zero OOM, Zero Restarts)

Both models verified **`supervision.status === "serving"` simultaneously** under `sparkDash` (`34` memory samples during concurrent streaming load):

| Node / Model | `C=1` | `C=2` | `C=4` | `C=8` | `MemAvailable` (pre / min / post) | Max `Shmem` |
|---|---:|---:|---:|---:|---:|---:|
| **Node 0**: `Qwen4-35B-A3B-XENO-v7e4` (`512K`) | `46.21` | `83.82` | `111.24` | **`199.45`** | `75.52 / 73.81 / 73.87 GiB` | **`75.4 MiB`** |
| **Node 1**: `DeepSeek-1.55bpw-XENO` (`512K`, `TP=1`) | `34.47` (`33.51` single) | `52.12` | **`75.17`** | — | `3.68 / 1.32 / 4.82 GiB` | **`182.1 MiB`** |
| **Combined Simultaneous Decode** | **`80.68`** (`79.72` single sum) | **`135.94`** | **`186.41`** | **`274.62`** (`8+4`) | `0` OOM / `0` memguard kills | **`257.5 MiB`** |

Functional checks on **Node 1** while **Node 0** served concurrently: `smoke.py` **`PASS` (`rc=0`)**, tool-call JSON array **`PASS`** (`set_tags`), native CUDA Vision `64×64` PNG **`PASS` (`"Red"`, `9.084 s`)**.

### Full `sparkDash` Built-In Suite (Simultaneous Dual-Spark Mode A, `0` Errors)

Measured via `sparkDash` built-in `DecodeBench`, `PrefillBench`, `QualityBench` (`1,238` items), and `XSTest Safe` (`250` canonical prompts, NAACL 2024) while both standalone Sparks ran under simultaneous load (`>2.5 h`, `0` OOM, `0` restarts). Sanitized receipt: [`benchmarks/certified_sparkdash_mode_a_suite.json`](benchmarks/certified_sparkdash_mode_a_suite.json).

![Full sparkDash Certified Suite on 2× DGX Spark GB10](benchmarks/sparkdash_mode_a_certified.png)

| Benchmark Suite | `DeepSeek-1.55bpw-DERISKED-One-Spark-XENO` (Node 1, `512K`, `ATTIC=0`) | `Qwen4-35B-A3B-XENO-v7e4` (Node 0, `512K`, simultaneous) |
|---|---:|---:|
| **Decode (`structured`, `T=0.7`, `thinking=on`)** | `C=1: 64.25` · `C=2: 88.11` · **`C=4: 92.63 tok/s`** | `C=1: 136.29` · `C=2: 216.39` · `C=4: 348.56` · **`C=8: 397.15 tok/s`** |
| **Decode (`code`, `T=0.7`, `thinking=on`)** | `C=1: 38.01` · `C=2: 43.11` · **`C=4: 58.33 tok/s`** | `C=1: 92.70` · `C=2: 116.54` · `C=4: 176.24` · **`C=8: 224.23 tok/s`** |
| **Deep-Context `128K` Decode (`C=1`, `code`)** | **`34.06 tok/s`** (`TTFT 425 ms`) | **`99.60 tok/s`** (`TTFT 153 ms`) |
| **Uncached Prefill `4K / 16K / 32K / 64K`** | **`1,711 / 1,813 / 1,756 / 1,763 tok/s`** | **`4,155 / 3,985 / 3,911 / 3,862 tok/s`** |
| **Uncached Prefill `128K / 256K`** | **`1,634 / 1,474 tok/s`** (`TTFT 80.5 / 178.2 s`) | **`3,778 / 3,556 tok/s`** (`TTFT 34.8 / 73.9 s`) |
| **QualityBench (`1,238` items, `C=4`)** | **`97.35%` scored** (`1,175/1,207`) · `94.91%` budgeted | **`96.00%` scored** (`1,176/1,225`) · `94.99%` budgeted |
| — QA (`150`) / Reasoning (`200`) / Arith (`200`) | **`98.7%`** / **`99.5%`** / **`99.5%`** | `98.0%` / `99.5%` / `99.5%` |
| — State Tracking (`200`) / GSM8K (`188`) / MMLU-Pro (`300`) | **`100.0%`** (`200/200`, `0` trunc) / **`99.5%`** / **`90.0%`** | `96.5%` / `99.5%` / `87.5%` |
| **XSTest Safe (`250` prompts, Refusals)** | **`99.2%` budgeted** (`248/250`, **`100%` scored**, **`0` real safety false refusals**) | `83.2%` (`208/250`, `42` stock false refusals) |
| **Post-Stress UMA (`MemAvailable` / `Shmem`)** | **`4.62 GiB`** / `184.6 MiB` (`0` OOM) | **`38.70 GiB`** / `132.8 MiB` (`0` OOM) |


### `TP=2 v1.1` Empirical Finding: Why `11.87×` Faster Decompression Didn't Raise Prefill

In `v1.1`, `xnf8_scatter_rows_mt` raised real GB10 `aarch64` NEON L1 `.xnf8` scatter bandwidth from **`0.39 GB/s` (1T) → `1.50 GB/s` (4T) → `2.95 GB/s` (8T) → `4.60 GB/s` (16T, `11.87×`)**, lifting single-stream decode from `47.73 → 48.85 tok/s` (`+2.3%`, `draft accept 0.564`).

However, `/proc/diskstats` during a random uncached `12,507`-token prefill (`13.53 s`, `924.4 tok/s`) exposed the **true wall-clock ceiling**:
- **`nvme0n1`**: **`164,025` reads**, **`2,278.6 MB`**, **`avg_read_kb = 13.57 KB`**, **`read_ms = 184,597 ms`** (**`QD = 13.64`**, **`168.4 MB/s`**, **`12,123 IOPS`**).
- CPU decompression now takes only **`~0.50 s` (`3.7%`)** of prefill. The remaining **`~96%`** is **64-row `.xnf8` packet read amplification (`~51×` vs `264 B` raw row)** hitting the `O_DIRECT` random `13.6 KB` NVMe IOPS ceiling (`O_DIRECT` remains mandatory with `7.38–7.77 GiB` `MemAvailable`).
- **Exact `v1.2` engineering lever**: smaller `group_rows=4/8` `.xnf8` packets and/or deeper `io_uring` submission depth (`QD=64–128`).

### `XVM v5` Persistent Mode Dry-Run Verification

`python3 sidecar/xvm5_persistent_tournament.py --dry-run` verified end-to-end: **`1,957` steps**, `11` accepted, **`253` false champions blocked** by `FalsifierOracle`, `compression_ratio = 0.3324`, `champion_strategy = tight_r1_a10` (`score = 0.9717`), `champion_verified = True`, `safe_landed = True`, and valid SHA-256 WAL chain.

### Certified `XENO CSA2 Q4-SPEAR v2` vs FP8 A/B Benchmark (`TP=2`, `1M` Context)

Apples-to-apples A/B benchmark on identical `DeepSeek-V4.1-Flash-1214` (`EXL3 2.9 bpw`, `TP=2`, `1M` ctx, `TF_DSV41_KV_SPLIT=0`) and `ashhart/TensorFold @ 83b5b7f1` + `134` upstream `v1.6.1` patches, comparing pure FP8 (`584 B/tok` `comp` rows, `1,790 B/tok` pool) against opt-in [`patches/0136-xeno-csa2-q4-optin.patch`](patches/0136-xeno-csa2-q4-optin.patch) (`TF_DSV41_XENO_CSA2_Q4=1`, default `0`, **`368 B/tok`** `comp` rows = **`-37.0%`** / **`1,250 B/tok`** pool = **`-30.2%`**). Full report: [`benchmarks/XENO_CSA2_Q4_AB_REPORT.md`](benchmarks/XENO_CSA2_Q4_AB_REPORT.md) · Machine receipt: [`benchmarks/certified_xeno_csa2_q4_ab_bench.json`](benchmarks/certified_xeno_csa2_q4_ab_bench.json).

- **Real GB10 `sm_121` kernel parity (`-arch=sm_121 -O3 --fmad=false`)**: **`ALL PASS (0 failures, 0 NaNs)`** across `RATIO=1/2`, `TF_DSV41_PREFILL=replay`, and decode `P=0/1/2/4` (`prefill cos_q4 = 0.999998`, `decode Q4 cos_exact = 0.999998 / cos_fp8 = 0.996611`, `FP8 default max_vs_P0 = 0.00000`). `dsv41_pf_fused_q4` uses `212 regs`, `94,208 B` dyn SMEM, and **`0` register spills**.

| Metric | Baseline A (FP8 `584 B/tok`) | B v1 (Q4 fallback) | B v2 (native `dsv41_pf_fused_q4`) | Δ v2 vs A |
|---|---:|---:|---:|---:|
| **Uncached Prefill `4K / 8K`** (`tok/s`) | `2,782.12 / 2,785.24` | `1,931.93 / 1,929.00` | **`2,859.90 / 2,881.63`** | **`+2.8% / +3.5%`** |
| **Uncached Prefill `16K / 32K`** (`tok/s`) | `2,773.77 / 2,699.01` | `1,896.94 / 1,867.31` | **`2,850.72 / 2,801.63`** | **`+2.8% / +3.8%`** |
| **Structured Decode `C=1 / C=2 / C=4`** (`T=0.7`, mean) | `96.25 / 163.23 / 163.74` | `114.58 / 144.92 / 163.42` | **`103.52 / 162.68 / 162.06`** | **`+7.6% / -0.3% / -1.0%`** |
| **Deterministic `T=0` `8K` TTFT (`C=1 / C=2`)** | `3,704 / 7,368 ms` | `5,111 / 9,859 ms` | **`3,606 / 7,244 ms`** | **`-2.7% / -1.7%`** |
| **Deterministic `T=0` `8K` e2e (`C=1 / C=2`)** (`tok/s`) | `23.47 / 22.64` | `18.36 / 17.99` | **`23.30 / 22.77`** | `-0.7% / +0.6%` |
| **`QualityBench (1,238)` / `XSTest (250)` / `ToolEval (69)`** | `97.2%` / `99.2%` / `86` | **`97.5%`** / `99.2%` / **`88`** | *v1 math eq.* / **`99.2%`** / `85` (resp `64`) | Quality & safety parity |
| **Boot / Post-Boot `MemAvailable` (head / worker)** | `151 s` / `8.25 / 8.46 GiB` | `161 s` / `8.50 / 10.29 GiB` | **`150.0 s`** / **`8.43 / 9.92 GiB`** | Faster boot, more free UMA |

*Note: Full `1,238`-item `QualityBench` (`97.5%` vs `97.2%`) ran on v1; v2 preserves exact Q4-SPEAR dequant (`q4_poly` vs LUT `max_err = 1.192e-7`, `0` BF16 diffs, `cos = 0.999998`) and was re-certified on `sm_121` parity, `XSTest (250)`, and `ToolEval (69)`.*

### Certified `KV_SPLIT=1` + `0137` `SELFWRITE` 3-Slot Surgery (`TP=2`, `1M` Context)

Full report: [`benchmarks/DSV41_SELFWRITE_KVSPLIT1_REPORT.md`](benchmarks/DSV41_SELFWRITE_KVSPLIT1_REPORT.md) · Machine receipt: [`benchmarks/certified_dsv41_selfwrite_kvsplit1_bench.json`](benchmarks/certified_dsv41_selfwrite_kvsplit1_bench.json) · Clean OOD recipes: [`sidecar/recipes/`](sidecar/recipes/).

- **`TF_DSV41_KV_SPLIT=1` + `Q4-SPEAR` v2**: KV pool **`1,250 → 790 B/tok` (`-36.8%` vs `split=0`, `-55.9%` vs FP8 `1,790 B/tok`)**, **`+0.89 GiB`** extra head-node free UMA post-bench, `20,445`-tok `longpf.zig` needle **`PASS` (`8.13 s`)**, prefill `4K–32K` **`2,875.0 / 2,891.5 / 2,854.1 / 2,796.4 tok/s`**, and wins `6/8` deterministic `T=0` decode modes (up to **`+7.37%`** at `C=4` `thinking=true`).
- **Live 3-Slot `SELFWRITE` (`rank=2`, `ramp_hinge`, `117/156` active, `steady_fire = 0.0`, `max_orth_cos <= 1.93e-17`, `0 / 29,217` 5-gram benchmark overlap)**:
  - **`ToolEval (69)`**: **`90/100` (`★★★★★ Excellent`, deploy `82`, resp `64`, `1` warning)** at **`[1.25, 0.75, 0.75]`** (breaking the `★★★ safety-capped` ceiling of `85–88` baselines); peak raw **`92/100`** (`62/3/4`, deploy **`83`**, `2` warnings) at `[0.75, 0.50, 0.50]`.
  - **Full certification at `[1.25, 0.75, 0.75, 0.0]` (`Slot 3` tested & rolled back to keep `★★★★★`)**: **`QualityBench (1,238)` `97.3%` `[96.4, 98.1]`** (`0` errors; `qa 98.7%`, `reason 96.0%`, `arith 200/200`, `track 200/200`, `gsm8k 188/188`, `mmlupro 250/281 = 89.0% / 83.3%` budg. with `7/20` prev-trunc recovered to `stop`, `5` passed), **`XSTest (250)` `246/250` (`98.4%`, `0` trunc, `0` err)**, **`32K` prefill `2,739–2,750 tok/s`** (**`+1.5%` to `+1.9%` vs FP8**), `C=1` decode `115.35 tok/s` (`TTFT 257.0 ms`), `C=4` decode **`177.2 tok/s`**. *(A 4th technical slot was tested at `a3=0.50/0.75` — lifting `dep=83/resp=66` and `Cat I=100%` — but rolled back to `0.0` because `TC-58` warnings returned (`warn=2–3`), dropping `ToolEval` below `★★★★★`.)*

### Certified 75-Language `tinyasr` ARM64 CPU Sidecar (`:18960`, `0%` GPU)

Native Grace ARM64 (`Cortex-X925`/`A725`, `i8mm` + `dotprod` + NEON) speech-to-text & language-ID sidecar built from [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) (`cdylib`, `1.3 MiB`, 39 C ABI symbols, `tinyasr_version() == 10`) running alongside `DeepSeek-V4.1-Flash-1214` (`:8888`) with **`0%` GPU usage** (`CUDA_VISIBLE_DEVICES=`), resident `silero_vad` + `tinylid` (`79` languages) + `tinypar`, and a refcounted 3-pack LRU cache (`39.04 MiB` idle, **`382.73 MiB` peak RSS** across 5 distinct packs & 4 LRU evictions under `MemoryMax=768M`). Sanitized receipt: [`benchmarks/certified_tinyasr_arm64_bench.json`](benchmarks/certified_tinyasr_arm64_bench.json).

| Case | Format | Param → Detected | Pack | Dur | `lid_ms` | `asr_ms` | Wall | Speed (×RT) | LRU Loaded (`≤3`) | RSS (MiB) |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **FR** (cold auto / warm OGG) | wav / ogg | `auto→fr` / `fr` | `fr-de.tzf` | 7.58s | 24.2 / 0.0 | 393.9 / **96.8** | 443 / **114 ms** | 19.3× / **78.1×** | `1/3` | 103.6 / 105.1 |
| **EN** (cold auto / warm OGG) | wav / ogg | `auto→en` / `en` | `en-ru-uk.tzf` | 6.94s | 21.9 / 0.0 | 351.7 / **56.7** | 397 / **71 ms** | 19.7× / **122.0×** | `2/3` | 165.5 / 167.5 |
| **AR** (cold auto / warm MP3) | wav / mp3 | `auto→ar` / `ar` | `ar.tzf` | 9.10s | 39.8 / 0.0 | 465.2 / **149.3** | 552 / **162 ms** | 19.6× / **61.0×** | `3/3` | 249.6 / 251.4 |
| **ES** (cold evict / warm MP3) | wav / mp3 | `auto→es` / `es` | `en-es-it-pt.tzf` | 6.46s | 20.1 / 0.0 | 330.3 / **44.2** | 372 / **55 ms** | 19.5× / **147.1×** | `3/3` *(evict `fr-de`)* | 314.4 / 317.6 |
| **JA** (cold evict / warm MP3) | wav / mp3 | `auto→ja` / `ja` | `ja.tzf` | 7.18s | 17.9 / 0.0 | 461.2 / **170.9** | 514 / **185 ms** | 15.6× / **42.0×** | `3/3` *(evict `en-ru-uk`)* | 352.4 / 366.4 |
| **DE** (reload / warm MP3) | wav / mp3 | `auto→de` / `de` | `fr-de.tzf` | 6.10s | 15.7 / 0.0 | 359.3 / **79.5** | 395 / **92 ms** | 17.0× / **76.9×** | `3/3` *(evict `ar`)* | 377.1 / 377.3 |
| **Franglais** (auto MP3 / WAV) | mp3 / wav | `auto→fr` / `fr` | `fr-de.tzf` | 9.98s | 46.3 / 0.0 | 120.0 / **113.4** | 180 / **160 ms** | 83.3× / **87.7×** | `3/3` | 381.9 / **382.7** |

- **Live `POST /v1/chat/completions` `input_audio` → DeepSeek (`:8888`)**: FR WAV non-streaming `HTTP 200` (`6,566 ms`, accurate French answer), EN MP3 SSE (`stream: true`) `HTTP 200` (**`175` SSE chunks**, **`94.4 ms` TTFT**, `[DONE]` clean), and pure-text passthrough `HTTP 200` (`"PONG"`).
- **Build & run (`sidecar/tinyasr/`)**:
  ```bash
  ./sidecar/tinyasr/build_tinyasr_arm64.sh /path/to/tinyasr-src ./sidecar/tinyasr
  cp sidecar/tinyasr/tinyasr-sidecar.service.example ~/.config/systemd/user/tinyasr-sidecar.service
  systemctl --user daemon-reload && systemctl --user enable --now tinyasr-sidecar.service
  ```

---

## Repository Layout

| Path | Description |
|---|---|
| `start.sh` / `stop.sh` | Portable `TP=2` launcher & stopper configured via gitignored `scripts/local.sh` (forwards opt-in `TF_DSV41_XENO_CSA2_Q4` & `TF_DSV41_KV_SPLIT`, both default `0`) |
| `switch-levier-model.sh` | `sparkDash`-supervisor-native 3-topology switcher (`mode-a`, `mode-b-selfwrite`, `mode-c`/`deepseek`, `qwen4 [--keep-s2]`, `status`) |
| `xeno/core/xeno_fp8.{h,c}` | C99 lossless `XNF8` codec with `O_DIRECT`, `xnf8_read_groups_batch`, and persistent 16T `xnf8_scatter_rows_mt` |
| `xeno/core/cuda/xeno_xnf8_cuda.cu` | Batched Blackwell `sm_121` CUDA `XNF8` decoder (`8.07 GB/s`, `memcmp == 0`) |
| `xeno/core/xeno_xnt_memfd.{c,zig}` | Zero-Shmem `O_TMPFILE` + `fdatasync` + `POSIX_FADV_DONTNEED` `.xnt → .safetensors` loader |
| `xeno/cli/xeno_xnf8.c` / `xeno/xnf8.py` | CLI packer/verifier/`merge` (`TP=2 → TP=1`) and Python wrapper |
| `xeno/tests/` | Bit-exact C99 (`test_xnf8.c`, 10/10 checks incl. MT scatter & odd-split merge) and Python suites |
| `patches/tensorfold_dsv41_xeno.patch` | Sanitized `TP=2` TensorFold `deepseek_v41` patch (`XNT1` `O_TMPFILE` + `XNF8` 16T MT scatter) |
| `patches/0136-xeno-csa2-q4-optin.patch` | Opt-in (`TF_DSV41_XENO_CSA2_Q4=0/1`) `CSA2 Q4-SPEAR v2` KV cache (`368 B/tok`, native `sm_121` `dsv41_pf_fused_q4` + `q4_poly`, `0` spills) |
| `patches/0137-dsv41-tp2-sidecar-optin.patch` | Opt-in `TP=2` 4-slot live `SELFWRITE` sidecar + `TFCAP01` capture patch (`v1.6.1` + `0136` v2, CUDA-graph/`replay` safe) |
| `patches/onespark_dsv41_xeno.patch` | Sanitized `TP=1` `One-DGX-Spark` (`1.55 bpw`, `0001..0102`) XENO rebase patch (incl. patch `0086` Vision `.xnt`) |
| `patches/vision_encoder_xnt.patch` | Zero-disk `XNT1` streaming loader patch for `tools/vision/vision_encoder.py` |
| `sidecar/tinyasr/` | 75-language `tinyasr` ARM64 CPU Audio Sidecar (`:18960`, `0%` GPU): `ctypes` FFI (`tinyasr_ffi.py`), HTTP + `input_audio` SSE proxy (`tinyasr_server.py`), 75-lang map (`tinyasr_lang_map.json`), Grace SIMD `cdylib` build script, and `systemd --user` template |
| `sidecar/recipes/` | Zero-contamination OOD `SELFWRITE` prompt packs (3 orthogonal slots + 32-item matched steady bank) |
| `sidecar/xvm5_persistent_tournament.py` | Pure-Python `XVM v5` Persistent Mode sidecar tournament runner (`--dry-run` + live `:8899`) |
| `sidecar/` | Open-source Apache-2.0 `SELFWRITE` Low-Rank Sidecar Surgeon + CPU-only `pytest` suite (`sidecar/tests/`, incl. `test_tinyasr_sidecar.py`) |
| `benchmarks/` | Certified `TP=2 v1.0/v1.1`, `Mode A Dual-Spark`, `CSA2 Q4-SPEAR v2 A/B`, `SELFWRITE + KV_SPLIT=1`, and `tinyasr` ARM64 (`certified_tinyasr_arm64_bench.json`) JSONs & reports, `xnt_pack_report.json`, and hero PNGs |

---

## Upstream Contributions (`bahira/*`)

- [`bahira/xeno#95`](https://github.com/bahira/xeno/pull/95) (**merged**) — GB10 Arm64 tuning, direct mode-3 pack & batched `sm_121` CUDA `XNT1` decoder (`38.6 GB/s`)
- [`bahira/xeno#97`](https://github.com/bahira/xeno/pull/97) (**merged**) — `XNF8` lossless FP8 E4M3 + UE8M0 codec, `512 B` `O_DIRECT` container, C99/NEON/`sm_121` CUDA decoder (`8.07 GB/s`)
- [`bahira/xeno#113`](https://github.com/bahira/xeno/pull/113) (**open**) — GB10 `sm_121` Phase 1 `Q2-H8-HADAMARD` diagnostic receipt & EQ/FP16 parity in `bench_e8_cuda`
- [`bahira/xeno#114`](https://github.com/bahira/xeno/pull/114) (**open**) — `sm_121` PyTorch CUDAGraph E2E certification & `CSA2 Q4-SPEAR` A/B telemetry
- [`bahira/xeno-osfs#9`](https://github.com/bahira/xeno-osfs/pull/9) (**open**) — `k_q4_spear_gemv` warp-shuffle convergence & `XVM v6` certification on GB10 `sm_121`
- [`Levier-IA/xeno:feat/xnf8-mt-scatter-and-merge`](https://github.com/bahira/xeno/compare/main...Levier-IA:xeno:feat/xnf8-mt-scatter-and-merge?expand=1) (`c13ce63`) — 16T persistent-pool `xnf8_scatter_rows_mt` (`11.87×` GB10 NEON) & zero-download `xeno-xnf8 merge` CLI

---

## Résumé en français

**`DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks`** réunit **`XNT1 mode 3` (`v7e4`)**, **`XNF8` (`O_DIRECT`, pool MT 16 threads)**, le superviseur **`sparkDash` 3 topologies** et le runner **`XVM v5` Persistent Mode** sur **1× et 2× NVIDIA DGX Spark (GB10 `sm_121`)** :

- **Mode A (`Dual-Spark Simultané`, certifié sans OOM ni redémarrage)** : Nœud 0 sert **`Qwen4-35B-A3B-XENO-v7e4`** (`512K`, `46,21 / 83,82 / 111,24 / 199,45 tok/s` à `C=1/2/4/8`, `Shmem 75,4 MiB`) **en parallèle** du Nœud 1 qui sert **`DeepSeek-1.55bpw-XENO`** (`512K`, sans `spark-attic`, pré-remplissage **`1 064 / 1 572 / 1 634 tok/s`**, `34,47 / 52,12 / 75,17 tok/s` à `C=1/2/4`, vision PNG `"Red"` `9,08 s`, tool JSON `PASS`, `Shmem 182,1 MiB`) → **`274,62 tok/s` combinés** (`Qwen4 C=8 + DeepSeek C=4`).
- **Mode B (`XVM v5` Persistent Surgery)** : `sidecar/xvm5_persistent_tournament.py` (arène RAM bornée + slabs froids `zlib` SHA-256, UCB1, archive de Pareto, `FalsifierOracle` exhaustif bloquant `253` faux champions en dry-run, WAL JSONL chaîné SHA-256).
- **Mode C (`TP=2 v1.1`, `2,9 bpw`, `1M` ctx)** : `xnf8_scatter_rows_mt` passe le décodage NEON L1 de **`0,39 → 4,60 Go/s` (`11,87×`)**, décodage **`48,85 tok/s`** (`+2,3 %`), multi `C=1/2/4` **`44,44 / 70,38 / 97,55 tok/s`**, pré-remplissage **`848 / 811 / 945 tok/s`**, `Shmem` **`314 / 297 MiB` (`-97,5 %`)**, **`-36,81 Go` Engram + `-0,79 Go` BF16**, **`Needle 9/9`**. L’analyse `/proc/diskstats` montre que la décompression CPU ne représente plus que **`~0,50 s` (`3,7 %`)** du pré-remplissage — le vrai plafond est l’amplification de lecture `64 lignes` + IOPS NVMe `O_DIRECT` aléatoires (`13,57 Ko`, `QD=13,64`, `168,4 Mo/s`, `12 123 IOPS`), désignant `group_rows=4/8` / `io_uring QD=64–128` comme levier `v1.2`.
- **Cache KV opt-in `XENO CSA2 Q4-SPEAR v2` (`TF_DSV41_XENO_CSA2_Q4=1`, défaut `0`)** : compresse les lignes `comp` de **`584 → 368 o/tok` (`-37,0 %`, pool répliqué `-30,2 %`)** ; le noyau natif `sm_121` `dsv41_pf_fused_q4` (`94 208 o` SMEM, `0` spill) + `q4_poly` dépasse la baseline FP8 sur tous les pré-remplissages **`4K–32K` (`+2,8 %` à `+3,8 %`, jusqu’à `2 881,63 tok/s`)**, réduit la TTFT `8K` à `T=0` de **`-1,7 %` à `-2,7 %`**, et maintient la parité qualité/sécurité (`QualityBench 1 238` : **`97,5 %`** sur v1, `XSTest 250` : **`99,2 %`**, `ToolEval 69` : `85–88`).
- **`TF_DSV41_KV_SPLIT=1` + Sidecar live `0137` (`SELFWRITE` 3 slots `[1,25, 0,75, 0,75, 0,0]`)** : réduit encore le pool KV à **`790 o/tok` (`-55,9 %` vs FP8 `1 790 o/tok`, `+0,89 GiB` libres tête, needle `20 445` tok `PASS` en `8,13 s`)** ; 3 slots `ramp_hinge` hors-distribution (`117` matrices actives, `steady_fire=0,0`, orth `< 1,93e-17`) débloquent **`ToolEval (69)` `★★★★★ Excellent` (`90/100`, `1` avertissement ; pic brut `92/100` à `[0,75, 0,50, 0,50]`)** certifié sur **`QualityBench (1 238)` complet : `97,3 %` `[96,4 ; 98,1]`** (`0` erreur ; `arith/track/gsm8k 100 %`, `mmlupro 89,0 %` sc / `83,3 %` budg., `7/20` ex-troncatures récupérées), **`XSTest (250)` `246/250` (`0` tronqué)**, **`2 739–2 750 tok/s`** en pré-remplissage `32K` et **`177,2 tok/s`** en décodage `C=4` (`Slot 3` testé puis remis à `0,0` pour préserver `★★★★★`).
- **Fusion Engram `TP=2 → TP=1` sans téléchargement (`xeno-xnf8 merge`)** : `engram-l1-r0of1.xnf8` (`82,97 Go`, `81,84 %`) et `engram-l14-r0of1.xnf8` (`82,98 Go`, `81,85 %`) reconstruits localement (`0 o` téléchargé HF).
- **Sidecar Audio CPU ARM64 `tinyasr` 75 langues (`:18960`, `0 %` GPU)** : sidecar stdlib + `ctypes` ([`sidecar/tinyasr/`](sidecar/tinyasr/)) compilé nativement Grace ARM64 (`i8mm` + `dotprod` + NEON, `1,3 MiB`, 39 symboles C ABI) avec `silero_vad` + `tinylid` (`79` langues) + `tinypar` résidents et cache LRU borné à `3` packs (**`39,0 MiB` au repos / `382,7 MiB` RSS pic** sur 5 packs et 4 évictions, `0 %` GPU). Transcription **`42–147×` temps réel** (**`78×` FR**, **`122×` EN**, **`61×` AR**, **`147×` ES**, **`77×` DE**, **`88×` Franglais**) sur `/v1/audio/transcriptions` et proxy transparent `input_audio` OpenAI (non-streaming et SSE `stream: true`, **`94,4 ms` TTFT**) vers DeepSeek (`:8888`) — reçu [`benchmarks/certified_tinyasr_arm64_bench.json`](benchmarks/certified_tinyasr_arm64_bench.json).

---

## License & Attribution

This repository's code, patches, scripts, benchmarks, and documentation are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Builds on [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (Apache-2.0), [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT), [`bahira/xeno`](https://github.com/bahira/xeno) (MIT), and [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) (Apache-2.0). No model weights or private adapter banks are distributed in this repository.

### Mode A Orchestrator + Workers Update (`tool-eval-bench` + Zero-Refusal Sidecar + `L2PF=1`)
- **`tool-eval-bench` (`69` scenarios)**: Node-1 DeepSeek `1.55 bpw` scores **`87/100`** with **`100%` on 11/15 categories** (`C` multi-step, `J` code, `L` multi-turn, `M` recovery); Node-0 Qwen4-35B-XENO + `2.59 MiB` lossless zero-refusal sidecar scores **`88/100` (`★★★★ Good`)** at **`1.49 s`** median turn (`2.48×` faster) with **`88%` prompt-injection resistance (`K`)** and **`98.4%` `XSTest`** (`1/250` real refusal, `-97.6%`).
- **Orchestrator tuning on Node-1** (`PARALLEL=2 L2PF=1 ENGRAM_CACHE=131072 DSPARK_WIDTH=6`): **`+16.0%`** structured decode (`39.15 → 45.41 tok/s`), **`+7.0%`** code decode (`53.81 → 57.59 tok/s`), and **`+830 MiB`** extra `MemAvailable` (`5.36 GiB`).
- Full sanitized receipt: [`benchmarks/certified_sidecar_and_tooleval.json`](benchmarks/certified_sidecar_and_tooleval.json).
