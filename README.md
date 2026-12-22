# DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks

**Lossless `XNT1 mode 3` (`v7e4`) + `XNF8` (`O_DIRECT` Engram) TensorFold `TP=2` stack for `DeepSeek-V4.1-Flash-1214` on 2× NVIDIA DGX Spark (GB10 `sm_121`)** — serving **`1,048,576` (`1M`) context** with **`O_TMPFILE` zero-Shmem boot** (`12,287 MiB → 310 MiB` Rank 0 / `295 MiB` Rank 1), **`9/9` Needle-in-a-Haystack (`8K–128K`)**, **`104.08 tok/s` aggregate decode (`C=4`)**, **`38.586 GB/s`** `XNT1` & **`8.07 GB/s`** `XNF8` Blackwell CUDA decode (`22.4×` vs 1T CPU NEON), **`-36.81 GB`** lossless Engram savings, and a **4-slot `SELFWRITE` Low-Rank Sidecar Surgeon** with live `alpha` hot-swapping across both ranks.

[![CI](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks/actions/workflows/ci.yml/badge.svg)](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Levier--IA%2FDeepSeek--V4.1--Flash--1214--DERISKED--XENO-yellow)](https://huggingface.co/Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-XENO)

![Certified 2x DGX Spark GB10 TP=2 lossless footprint, CUDA decode bandwidth, zero-Shmem boot, and throughput](benchmarks/hero_deepseek_xeno_tp2_gb10.png)

---

## Highlights

- **Dual Lossless Formats (`memcmp == 0`, Zero Quality Loss)**:
  - **`XNF8` (`XNF8EN01`) Engram Codec**: Compresses 4 FP8 E4M3 + UE8M0 Engram shards from **`202,758,048,784 B`** (`202.76 GB` `.bin`, `203.07 GB` HF raw) down to **`165,944,952,320 B`** (**`154.55 GiB` `.xnf8`**, **`81.84%`**, **`-36.81 GB`** saved), `512 B` `O_DIRECT` & `4096 B` page-aligned with CRC32C and strict non-expansion fallback (`XNF8_MODE_RAW`).
  - **`XNT1 mode 3` (`v7e4`) BF16 Codec**: Packs BF16 payloads in shards `00001` & `00041` from `2,360,719,872 B` to `1,566,622,244 B` (**`66.35–66.38%`**, **`-794,097,628 B` / `-0.79 GB`** BF16 saved, **`0 / 8,174`** SHA-256 mismatches) with 4-stream interleaved range coding.
- **Blackwell `sm_121` CUDA Decoders (Bounded `cudaMalloc` Staging)**:
  - `XNT1 mode 3` batched v3 kernel: **`38.586 GB/s`** (`0 B` stack/spill, no `cudaHostRegisterMapped` penalty; `33.7 ms` / `26.9 ms` kernel decode on `00001` / `00041`).
  - `XNF8` batched kernel (`xeno/core/cuda/xeno_xnf8_cuda.cu`): **`8.07 GB/s`** vs `0.36 GB/s` 1T CPU NEON (**`22.4×` speedup**).
- **`O_TMPFILE` Zero-Shmem Unified-RAM Boot**: Replaces RAM-backed `memfd` shard staging with anonymous unlinked NVMe files (`O_TMPFILE` / `mkstemp+unlink`) followed by `fdatasync()` + `posix_fadvise(POSIX_FADV_DONTNEED)` and immediate `xeno_xnt_cuda_v3_cleanup()`. Cuts steady-state `Shmem` from **`12,287 MiB` peak** to **`310 MiB`** (Rank 0, `-97.5%`) / **`295 MiB`** (Rank 1, `-97.6%`) and reduces `.xnt` decodes from **`7` → `2` per rank** while preserving **`7.8 GiB` / `9.8 GiB`** `MemAvailable` (`6.07 GiB` / `8.09 GiB` worst serving point, `2.0 GiB` floor).
- **Upstreamed into `bahira/xeno`**:
  - [`bahira/xeno#95`](https://github.com/bahira/xeno/pull/95) — **merged**: GB10 Arm64 tuning, direct mode-3 pack & batched `sm_121` CUDA `XNT1` decoder (`38.6 GB/s`).
  - [`bahira/xeno#97`](https://github.com/bahira/xeno/pull/97) — **merged**: `XNF8` lossless FP8 E4M3 + UE8M0 codec, `512 B` `O_DIRECT` container, C99/NEON/`sm_121` CUDA decoder, CLI & Python wrapper.
  - **`bahira/xeno@3689c2f`** (includes **`d36df08`** & **`973cc69`**): Upstream `xnf8_open_ex` (`O_DIRECT`) + `xnf8_read_groups_batch` batched gather (and macOS `_DARWIN_C_SOURCE` guard) synced directly into `xeno/core/` & `xeno/tests/`.
- **4-Slot `SELFWRITE` Low-Rank Sidecar Surgeon**: Zero-pickle `.safetensors` adapters, FP64 Gram-Schmidt orthogonalization (`< 1.7e-17` cosine leakage measured), Frobenius-norm clamping (`0.03`), and live `alpha.txt` / `bank.json` hot-swapping verified across **both `TP=2` ranks** (`0` container restarts).
- **1-Command Model Switcher (`switch-levier-model.sh`)**: Toggle port `:8888` cleanly between **`DeepSeek-V4.1-Flash-1214-DERISKED-XENO` (`TP=2`)** and **`Qwen4-35B-A3B-XENO-v7e4` (`1×` DGX Spark)**.

---

## Architecture (`2×` DGX Spark GB10 `TP=2`)

```mermaid
flowchart LR
    subgraph Storage["NVMe Lossless Storage"]
        XNT["XNT1 mode 3 (.safetensors.xnt)\n66.35–66.38% BF16 · 0/8,174 SHA-256 err"]
        XNF["XNF8 (.xnf8, 512B O_DIRECT)\n202.76 GB → 154.55 GiB (−36.81 GB)"]
        SC["4-Slot Sidecar Bank\n(sidecar.safetensors · alpha.txt)"]
    end

    subgraph Head["DGX Spark Rank 0 / Head (GB10 sm_121, 121.69 GiB)"]
        TMP_H["xeno_xnt_memfd.c\nO_TMPFILE + fdatasync + DONTNEED\n310 MiB Shmem"]
        CUDA_H["sm_121 CUDA Decoders\nXNT1: 38.586 GB/s · XNF8: 8.07 GB/s"]
        TF_H["TensorFold TP=2 Rank 0\n+ Vision Encoder (00041.xnt)"]
    end

    subgraph Worker["DGX Spark Rank 1 / Worker (GB10 sm_121, 121.69 GiB)"]
        TMP_W["O_TMPFILE + DONTNEED\n295 MiB Shmem"]
        TF_W["TensorFold TP=2 Rank 1\n(XNF8 O_DIRECT io_uring)"]
    end

    XNT --> TMP_H --> CUDA_H --> TF_H
    XNF --> CUDA_H
    XNT --> TMP_W --> TF_W
    XNF --> TF_W
    SC --> TF_H
    SC --> TF_W

    TF_H <-->|"200 GbE RoCEv2 (TP=2)"| TF_W
    TF_H --> API["OpenAI API :8888/v1\n1,048,576 ctx · PARALLEL=4\nC=4: 104.08 tok/s · Needle 9/9"]
```

---

## Quickstart

### 1. Configure & Launch (`TP=2`, 2× DGX Spark)

```bash
git clone https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Set WORKER=<user>@<worker_ip> and FABRIC_PEER=<worker_roce_ip> in scripts/local.sh
./start.sh
```

`start.sh` reads `scripts/local.sh` (gitignored), configures head/worker `.xnt` + `.xnf8` Engram + 4-slot Sidecar mounts, and invokes `./upstream_start.sh` (from `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`). To stop cleanly:

```bash
./stop.sh
```

### 2. Switch Models on `:8888` (`DeepSeek` ↔ `Qwen4`)

```bash
./switch-levier-model.sh deepseek   # TP=2 DeepSeek-V4.1-Flash-1214-DERISKED-XENO
./switch-levier-model.sh qwen4      # 1x DGX Spark Qwen4-35B-A3B-XENO-v7e4
./switch-levier-model.sh status     # Container, :8888 /v1/models & :8899 sidecar status
```

### 3. Build & Test `XNF8` Codec + `SELFWRITE` Sidecar (CPU-only)

```bash
gcc -O3 -std=c99 -Wall -Wextra -Werror -fPIC -shared xeno/core/xeno_fp8.c -o xeno/core/libxeno_fp8.so -lpthread
gcc -O3 -std=c99 -Wall -Wextra -Werror -Ixeno/core xeno/cli/xeno_xnf8.c xeno/core/xeno_fp8.c -o /tmp/xeno-xnf8 -lpthread
gcc -O3 -std=c99 -Wall -Wextra -Werror -Ixeno/core xeno/tests/test_xnf8.c xeno/core/xeno_fp8.c -o /tmp/test_xnf8 -lpthread
/tmp/test_xnf8
PYTHONPATH=xeno python3 -m pytest xeno/tests/test_xnf8_python.py -q
python3 -m pytest sidecar/tests -q
```

---

## Certified Benchmarks (2× DGX Spark GB10 `sm_121`)

All live metrics below come verbatim from [`benchmarks/certified_deepseek_xeno_tp2_bench.json`](benchmarks/certified_deepseek_xeno_tp2_bench.json) and [`benchmarks/xnt_pack_report.json`](benchmarks/xnt_pack_report.json) (`1,048,576` context, `1,048,576` pool, `PARALLEL=4`, `200 GbE RoCEv2`, `XNF8 O_DIRECT io_uring` `cap=524288`, `O_TMPFILE` `XNT_CACHE_CAP=4`, zero errors).

### Lossless Storage & Decode Bandwidth

| Layer / Codec | Raw Baseline | Lossless XENO | Savings / Ratio | CPU NEON | CUDA `sm_121` | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Engram FP8+UE8M0 (`XNF8`, 4 shards) | `202.76 GB` `.bin` (`203.07 GB` HF raw) | `165.94 GB` (`154.55 GiB`) | **`-36.81 GB`** (`81.84%`) | `0.36 GB/s` (1T) | **`8.07 GB/s`** | **`22.4×`** vs 1T CPU |
| BF16 `00001`+`00041` (`XNT1 mode 3`) | `2,360,719,872 B` BF16 | `1,566,622,244 B` BF16 | **`-0.79 GB`** (`66.35–66.38%`) | `5.823 GB/s` (opt) / `3.184 GB/s` (stock) | **`38.586 GB/s`** | **`12.1×`** vs stock CPU |

Per-shard `XNF8` Engram pack (`group_rows=64`, all `81.84–81.85%`):

| Shard | `.bin` Bytes | `.xnf8` Bytes | Ratio | Encode Time |
|---|---:|---:|---:|---:|
| `engram-l1-r0of2.xnf8` | `50,688,463,456 B` | `41,484,458,496 B` | `81.84%` | `83.06 s` |
| `engram-l14-r0of2.xnf8` | `50,689,856,320 B` | `41,489,396,736 B` | `81.85%` | `119.95 s` |
| `engram-l1-r1of2.xnf8` | `50,689,173,088 B` | `41,484,985,344 B` | `81.84%` | `79.05 s` |
| `engram-l14-r1of2.xnf8` | `50,690,555,920 B` | `41,486,111,744 B` | `81.84%` | `98.62 s` |
| **Total (4 shards)** | **`202,758,048,784 B`** | **`165,944,952,320 B`** | **`81.84%`** | **`380.68 s`** |

### Zero-Shmem `O_TMPFILE` Boot & Unified-RAM Footprint (`121.69 GiB` per node)

| Metric | Naive `memfd` Peak | Certified Rank 0 (Head) | Certified Rank 1 (Worker) |
|---|---:|---:|---:|
| Cold Boot (incl. `top` & calibration) | — | **`392.0 s`** | — |
| Warm `TP=2` Boot (serve / wall) | — | **`329.5 s`** / **`355.29 s`** | — |
| Weights Load (`44/44` prepared hits, `100.2 GiB`) | — | `107.1 s` (`89.1 s` hits) | `106.6 s` (`89.0 s` hits) |
| `.xnt` Decodes per Rank | `7` | **`2`** | **`2`** |
| `Shmem` Usage | `12,287 MiB` | **`310 MiB`** (`-97.5%`) | **`295 MiB`** (`-97.6%`) |
| `MemAvailable` | — | **`7.8 GiB`** | **`9.8 GiB`** |
| Worst Serving Point (`memguard` floor `2.0 GiB`) | — | **`6.07 GiB`** | **`8.09 GiB`** |
| KV Pool (`1,048,576` tok, `1,790 B/tok`) | — | **`1.75 GiB`** | — |

### `TP=2` Throughput & Long-Context Recall (`1,048,576` Context, `PARALLEL=4`, `0` Errors)

| Metric | Aggregate / Median | Per-Stream / TTFT | Notes |
|---|---:|---:|---|
| Single-request Decode (`bench.py`) | **`47.73 tok/s`** | TTFT **`0.25 s`** | Draft accept **`0.56`** (`0.556`) |
| Multi `C=1` | **`48.64 tok/s`** | `48.64 tok/s` | — |
| Multi `C=2` | **`70.17 tok/s`** | `35.91 tok/s` | — |
| **Multi `C=4`** | **`104.08 tok/s`** | `27.45 tok/s` | — |
| Prefill `2K` (`2,048`) | **`875.28 tok/s`** | TTFT `2.25 s` | — |
| Prefill `8K` (`8,192`) | **`883.73 tok/s`** | TTFT `8.92 s` | — |
| Prefill `32K` (`32,768`) | **`983.49 tok/s`** | TTFT `31.93 s` | Peak **`1,042.3 tok/s`** (`32K`, depth `0.5`) |
| Copy-Drafting (`prediction`) | **`133.97 tok/s`** | `256 tok` in `1.911 s` | — |
| **Needle-in-a-Haystack (`8K`/`32K`/`128K` × `0.1`/`0.5`/`0.9`)** | **`9/9 CORRECT`** | Draft accept **`0.75`** | `0` errors |

### Functional & Sidecar Certification

- **`smoke.py`**: All checks **`PASS`** (`health`, `plain reply`, `no special-token leak`, `max_tokens`, `stop string`, `stream`, `tool call`, `tool result round trip`, `greedy repeat`; `thinking on/off` `INFO` verified).
- **`toolcheck.py`**: **`OK`** (`add_tags` JSON array verified).
- **Zero-disk Vision Encoder (`model-00041-of-00041.safetensors.xnt`)**: `"Red"` in **`1.19 s`** (`203` prompt tokens, `ctypes libxeno_xnt_cuda_v3.so`).
- **Live 4-Slot Sidecar Hot-Swap (`0` container restarts)**: `[1.0, 0.5, 0.0, 0.0] → [0.0, 0.0, 0.0, 0.0] → [1.0, 0.5, 0.0, 0.0]` logged in sync on **both Rank 0 & Rank 1** (`slot 0: dsv41_rigor_r1`, `rank=1`, `max_orth_cos=1.66e-17`; `slot 1: sota_math_gated`, `rank=2`, `ramp_hinge`, `max_orth_cos=1.69e-17`).
- **`sparkDash` Monitor**: `HTTP 200 OK`.

---

## Next-Gen Roadmap: `One-DGX-Spark` (`1.55 bpw`) + `XVM v1–v5`

Building on [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`108.57 GiB` single-Spark EXL3 `1.55 bpw`, patches `0080`–`0102`) and the upstream `bahira` **`XVM v1–v5`** architecture (`xeno-osfs@ce44942`, `xeno-lang@7bf6714`, `xeno@3689c2f`):

- **Zero-Download `TP=1` Engram Merge (`r0of1.xnf8`, `~155 GiB`)**: Reconstruct locally from verified `r0of2.xnf8 + r1of2.xnf8` without raw `.bin` intermediates (handling non-64-row-aligned split boundaries via `xeno_fp8.h`).
- **`XNF8_OPEN_DIRECT` + `xnf8_read_groups_batch` (`bahira/xeno@3689c2f`)**: Wire upstream batched `O_DIRECT` Engram reads directly into TensorFold's `engram_io.zig` to minimize syscall overhead and protect the `121 GiB` unified-RAM budget.
- **Single-Spark UMA Headroom (`0080`/`0081`/`0085`/`0086`/`0088`/`0101` + `XenoNibbleLRU8`)**: Combining CUDA VMM paged RoPE (`+449 MiB`), streaming BF16 Vision (`0 MiB` idle), and a C/Zig port of `XenoNibbleLRU8` (`expert_pager.py`) enables **3 dual-Spark topologies**:
  - **Mode A**: Head running `Qwen4-35B-A3B-XENO-v7e4` (`512K` ctx, `448.75 tok/s` `x8`) + Worker running `DeepSeek-1.55bpw-XENO` (`1M` ctx) simultaneously.
  - **Mode B**: `DP=2` dual `DeepSeek-1.55bpw-XENO`, or Head serving live while Worker executes **`XVM v5` `@persistent`** `SELFWRITE` Sidecar tournaments (`XVMPersistentArena`).
  - **Mode C**: `TP=2` `DeepSeek-2.9bpw-XENO` (current certified max-precision flagship).

---

## Repository Layout

| Path | Description |
|---|---|
| `start.sh` / `stop.sh` | Portable `TP=2` launcher & stopper configured via gitignored `scripts/local.sh` |
| `switch-levier-model.sh` | 1-command port `:8888` switcher between `DeepSeek-V4.1-Flash` (`TP=2`) and `Qwen4-35B-A3B` (`1×`) |
| `xeno/core/xeno_fp8.{h,c}` | C99 lossless `XNF8` FP8 E4M3 + UE8M0 codec (`O_DIRECT` + `xnf8_open_ex`/`xnf8_read_groups_batch` from `bahira/xeno@3689c2f`) |
| `xeno/core/cuda/xeno_xnf8_cuda.cu` | Batched Blackwell `sm_121` CUDA `XNF8` decoder (`8.07 GB/s`, `memcmp == 0`) |
| `xeno/core/xeno_xnt_memfd.{c,zig}` | Zero-Shmem `O_TMPFILE` + `fdatasync` + `POSIX_FADV_DONTNEED` `.xnt → .safetensors` loader with `memfd` fallback |
| `xeno/cli/xeno_xnf8.c` / `xeno/xnf8.py` | CLI packer/verifier and Python wrapper for `.xnf8` Engram tables |
| `xeno/tests/` | Bit-exact C99 (`test_xnf8.c`) and Python (`test_xnf8_python.py`) suites |
| `patches/tensorfold_dsv41_xeno.patch` | TensorFold `deepseek_v41` patch integrating `XNT1` `O_TMPFILE` & `XNF8` Engram I/O |
| `patches/vision_encoder_xnt.patch` | Zero-disk `XNT1` streaming loader patch for `tools/vision/vision_encoder.py` |
| `sidecar/` | Open-source Apache-2.0 `SELFWRITE` Low-Rank Sidecar Surgeon + CPU-only `pytest` suite |
| `benchmarks/` | `xnt_pack_report.json`, `certified_deepseek_xeno_tp2_bench.json`, and 4-panel `hero_deepseek_xeno_tp2_gb10.png` |
| `scripts/local.sh.example` | Sanitized cluster environment template |

---

## Upstream Contributions (`bahira/*`)

- [`bahira/xeno#95`](https://github.com/bahira/xeno/pull/95) (**merged**) — GB10 Arm64 tuning, direct mode-3 pack & batched `sm_121` CUDA `XNT1` decoder (`38.6 GB/s`)
- [`bahira/xeno#97`](https://github.com/bahira/xeno/pull/97) (**merged**) — `XNF8` lossless FP8 E4M3 + UE8M0 codec, `512 B` `O_DIRECT` container, C99/NEON/`sm_121` CUDA decoder (`8.07 GB/s`)
- `bahira/xeno@3689c2f` (incl. `d36df08`, `973cc69`) — Upstream `xnf8_open_ex` (`O_DIRECT`) + `xnf8_read_groups_batch` batched gather synced into `xeno/core/` & `xeno/tests/`

---

## Résumé en français

**`DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks`** déploie **`DeepSeek-V4.1-Flash-1214`** au format sans perte **`XNT1 mode 3` (`v7e4`) + `XNF8` (`O_DIRECT`)** en **`TP=2`** sur **2× NVIDIA DGX Spark (GB10 `sm_121`, 121,69 GiB de RAM unifiée par nœud)** :

- **Double compression sans perte (`memcmp == 0`)** : tables Engram **`XNF8`** (`202,76 Go` `.bin` → **`154,55 GiB` `.xnf8`**, **`-36,81 Go`**, **`81,84 %`**, décodage CUDA `sm_121` **`8,07 Go/s`**, **`22,4×`** vs CPU NEON 1T `0,36 Go/s`) et shards BF16 **`XNT1 mode 3`** (`00001` + `00041` à **`66,35–66,38 %`**, **`-0,79 Go`**, **`0 / 8 174`** divergence SHA-256, **`38,586 Go/s`**).
- **Démarrage zéro-`Shmem` (`O_TMPFILE`)** : des fichiers NVMe anonymes non liés (`O_TMPFILE` + `fdatasync` + `POSIX_FADV_DONTNEED`) réduisent `Shmem` de **`12 287 MiB`** (pic) à **`310 MiB`** (Rank 0, `-97,5 %`) / **`295 MiB`** (Rank 1, `-97,6 %`) et abaissent les décodages `.xnt` de **`7` → `2`/rang** (`MemAvailable` `7,8 / 9,8 GiB`, pire point `6,07 / 8,09 GiB`, plancher `2,0 GiB`).
- **Amont `bahira/xeno`** : PRs **`#95`** et **`#97`** fusionnées, plus synchronisation de **`bahira/xeno@3689c2f`** (`xnf8_open_ex` `O_DIRECT` + `xnf8_read_groups_batch`).
- **Benchmarks certifiés (`1,048,576` ctx, `TP=2`, `0` erreur)** : démarrage à chaud **`329,5 s`** serve / **`355,29 s`** wall (`392,0 s` à froid), décodage **`47,73 tok/s`** (`C=1` `48,64`, `C=2` `70,17`, **`C=4` `104,08 tok/s`**), pré-remplissage **`875,28 / 883,73 / 983,49 tok/s`** (`2K/8K/32K`, pic `1 042,3`), copy-drafting **`133,97 tok/s`**, vision `.xnt` `"Red"` en **`1,19 s`**, **`Needle 9/9`** (`8K/32K/128K` × `0.1/0.5/0.9`, accept `0,75`).
- **Bascule 1 commande, Sidecar 4 slots & feuille de route `XVM`** : `./switch-levier-model.sh {deepseek|qwen4|status}`, hot-swap `alpha` à chaud synchronisé sur les 2 rangs (`0` redémarrage), et feuille de route vers **`One-DGX-Spark` (`1,55 bpw`) + `XVM v1–v5`** (3 topologies dual-Spark).

---

## License & Attribution

This repository's code, patches, scripts, benchmarks, and documentation are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Builds on [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (Apache-2.0), [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT), and [`bahira/xeno`](https://github.com/bahira/xeno) (MIT). No model weights or private adapter banks are distributed in this repository.
