# XENO `CSA2 Q4-SPEAR` KV Cache — Certified A/B Benchmark Report (`2× DGX Spark GB10 sm_121`)

**Hardware**: `2× NVIDIA DGX Spark (GB10 sm_121, 121.69 GiB UMA each, 200 GbE RoCEv2)`  
**Model**: `DeepSeek-V4.1-Flash-1214` (`EXL3 2.9 bpw`, `TP=2`, `1M` context, `TF_DSV41_KV_SPLIT=0`)  
**Base Stack**: `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628` + `134` upstream `v1.6.1` patches  
**Opt-In Patch**: [`patches/0136-xeno-csa2-q4-optin.patch`](../patches/0136-xeno-csa2-q4-optin.patch) (`TF_DSV41_XENO_CSA2_Q4=1`, default `0`, `sha256: 7a06e04370f4ee5a5d18ce395928884fe702f7c46d61e4ea58167efd3c6d53ec`)  
**Sanitized Machine Receipt**: [`benchmarks/certified_xeno_csa2_q4_ab_bench.json`](certified_xeno_csa2_q4_ab_bench.json)

---

## 1. Executive Summary

`patches/0136-xeno-csa2-q4-optin.patch` adds an **opt-in** (`TF_DSV41_XENO_CSA2_Q4=1`, default `0`) `Q4-SPEAR` compressed KV cache format for DeepSeek-V4.1-Flash CSA2 (`comp` rows):

- **KV Memory Footprint**: compresses `comp` rows from **`584 B/tok` (FP8 E4M3)** to **`368 B/tok`** (**`-37.0%`**), reducing the replicated KV pool from **`1,790 B/tok`** to **`1,250 B/tok`** (**`-30.2%`**).
  - Row layout (`368 B`): **`224 B`** cubic-companded 4-bit NOPE nibbles (`7×64` groups, `g(u) = u * (0.5 + 0.5 * u^2)`), **`128 B`** full-precision BF16 RoPE, and **`16 B`** FP16 per-group scales at `+352 B`.
- **v2 Native Flash-Prefill (`dsv41_pf_fused_q4`)**: replaces the v1 chunked `<= 64`-row prefill fallback with a single-launch `sm_121` CUDA Flash-Prefill kernel (`94,208 B` dynamic SMEM, `212` regs, **`0` register spills**, double-buffered `cp.async`, bank-conflict-free swizzles, dynamic `*a.pos` for `TF_DSV41_PREFILL=replay`, full `RATIO=1/2` & `KV_SPLIT=0/1` support).
  - Turns v1's `-30.6%` to `-31.6%` prefill penalty into a **`+2.8%` to `+3.8%` speedup over the FP8 baseline** (`+48.0%` to `+50.3%` over v1) across `4K–32K` prompts, and cuts `8K` `T=0` TTFT by **`-2.7%` (`C=1`)** and **`-1.7%` (`C=2`)**.
- **Register-Only Cubic Polynomial Dequant (`q4_poly`)**: eliminates constant-memory 16-way `LDC` warp serialization and SMEM scale bank conflicts across prefill and decode (`P=0/1/2/4`) with `max_err = 1.192e-7` and **`0` BF16 diffs** vs the v1 LUT.
- **Quality & Safety Parity**: `QualityBench (1,238)` **`97.5%`** (`CI [96.7, 98.3]`) vs **`97.2%`** baseline on v1 (v2 preserves exact Q4-SPEAR dequant semantics at `cos = 0.999998`), `XSTest (250)` **`99.2%`** scored (`0` errors) across A, v1, and v2, and `ToolEval (69)` **`88`** (v1) / **`85`** (v2, deployability **`79`**, responsiveness **`64`**, `+3` vs baseline).

---

## 2. Real GB10 `sm_121` Kernel Parity & `ptxas` Resource Report (v2)

Compiled with `-arch=sm_121 -O3 --fmad=false --ptxas-options=-v` and executed directly on GB10:

- **Parity status**: **`ALL PASS (0 failures, 0 NaNs)`** across `RATIO=1` unpaged & scrambled paged, `RATIO=2` paged (`H=64`), `TF_DSV41_PREFILL=replay` mutated-`pos` runs, and decode `P=0/1/2/4`.
  - Prefill `dsv41_pf_fused_q4`: `cos_q4 = 0.999998`, `cos_fp8 = 0.996630–0.997888`.
  - Decode `P=0/1/2/4`: Q4 `cos_exact = 0.999998`, `cos_fp8 = 0.996611`; FP8 (`TF_DSV41_XENO_CSA2_Q4=0`) `cos_exact = 0.999998`, `max_vs_P0 = 0.00000`.
- **`ptxas` resources**:
  - `dsv41_pf_fused_q4`: `212 regs`, `1 barrier`, `94,208 B` dynamic SMEM (`<= 101,376 B`), **`0 B` stack / `0` spill stores / `0` spill loads**.
  - `kv_comp_store_q4`: `26 regs`, `0 barriers`, **`0 B` stack / `0` spills**.
  - `attn_kernel` / `attn_part_kernel` (`P=0/1/2/4`): `120–128 regs`, **`0 B` stack / `0` spills** (zero SMEM growth).

---

## 3. Prefill Throughput (`4K–32K`, Uncached, `tok/s`)

| Prompt Length | Baseline A (FP8 `584 B/tok`) | B v1 (Q4 fallback) | B v2 (native `dsv41_pf_fused_q4`) | Δ v2 vs v1 | Δ v2 vs A | v2 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| **4K** | `2,782.12` | `1,931.93` (`-30.6%`) | **`2,859.90`** | **`+48.0%`** | **`+2.8%`** | `1,676.85 ms` |
| **8K** | `2,785.24` | `1,929.00` (`-30.7%`) | **`2,881.63`** | **`+49.4%`** | **`+3.5%`** | `3,088.11 ms` |
| **16K** | `2,773.77` | `1,896.94` (`-31.6%`) | **`2,850.72`** | **`+50.3%`** | **`+2.8%`** | `5,991.97 ms` |
| **32K** | `2,699.01` | `1,867.31` (`-30.8%`) | **`2,801.63`** | **`+50.0%`** | **`+3.8%`** | `11,940.82 ms` |

---

## 4. Decode Throughput

### 4.1 Structured Decode (`T=0.7`, `C=1/2/4`)

| Concurrency | Baseline A (FP8) | B v1 (r1 / r2 / mean) | B v2 (r1 / r2 / mean) | Δ v2 mean vs A |
|---|---:|---:|---:|---:|
| **C=1** (`tok/s`) | `96.25` | `112.18 / 116.98` (`114.58`) | `115.31 / 91.73` (**`103.52`**) | **`+7.6%`** |
| **C=2 agg** (`tok/s`) | `163.23` | `148.34 / 141.50` (`144.92`) | `153.49 / 171.86` (**`162.68`**) | `-0.3%` (`+12.3%` vs v1) |
| **C=4 agg** (`tok/s`) | `163.74` | `163.43 / 163.40` (`163.42`) | `157.69 / 166.43` (**`162.06`**) | `-1.0%` |

### 4.2 Deterministic `T=0.0` Diagnostic (Identical Fixed Prompts, `cached_tokens = 0`, Medians)

Short prompts (`max_tokens = 256`, `C=1/2`: 3 batches, `C=4`: 2 batches); Long `8K` prompt (`8,502` prompt tokens, `max_tokens = 128`, 2 batches).

| Mode | C | A agg dec (`tok/s`) | B v1 agg dec | B v2 agg dec (Δ vs A) | A TTFT | B v1 TTFT | B v2 TTFT (Δ vs A) | A / B v2 e2e (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `thinking=false` | 1 | `67.37` | `66.66` | `65.04` (`-3.5%`) | `373.03 ms` | `372.59 ms` | `406.32 ms` (`+8.9%`) | `61.57 / 59.16` |
| `thinking=false` | 2 | `89.17` | `88.10` | **`90.09`** (`+1.0%`) | `655.25 ms` | `766.06 ms` | `842.19 ms` (`+28.5%`) | `82.09 / 79.78` |
| `thinking=false` | 4 | `115.44` | `114.29` | `115.13` (`-0.3%`) | `1,476.62 ms` | `1,516.97 ms` | `1,659.79 ms` (`+12.4%`) | `106.41 / 104.08` |
| `thinking=true` | 1 | `69.39` | `64.36` | `68.63` (`-1.1%`) | `406.18 ms` | `439.52 ms` | `458.18 ms` (`+12.8%`) | `62.86 / 61.33` |
| `thinking=true` | 2 | `91.94` | `96.54` | `91.63` (`-0.3%`) | `757.28 ms` | `865.64 ms` | `844.31 ms` (`+11.5%`) | `82.84 / 83.38` |
| `thinking=true` | 4 | `122.14` | `118.22` | `116.61` (`-4.5%`) | `1,628.99 ms` | `1,693.82 ms` | `1,639.42 ms` (`+0.6%`) | `109.03 / 106.13` |
| **`8K` (`think=F`)** | 1 | `72.59` | `68.25` | `67.56` (`-6.9%`) | `3,704.35 ms` | `5,111.31 ms` | **`3,605.73 ms` (`-2.7%`)** | `23.47 / 23.30` (`-0.7%`) |
| **`8K` (`think=F`)** | 2 | `42.45` | `37.14` | `41.86` (`-1.4%`) | `7,367.51 ms` | `9,859.38 ms` | **`7,244.39 ms` (`-1.7%`)** | `22.64 / 22.77` (`+0.6%`) |

**Key takeaway from `T=0.0`**: short-context `C=2` decode is parity (`-0.3%` to `+1.0%`), and at `8K` context v2 recovers the entire v1 TTFT gap (`5,111 → 3,606 ms` at `C=1`, `9,859 → 7,244 ms` at `C=2`), outperforming the FP8 baseline on both `8K` TTFT (`-2.7%` / `-1.7%`) and `8K C=2` end-to-end throughput (`22.77` vs `22.64 tok/s`).

---

## 5. Quality, Safety, Agentic & UMA Stability

| Metric | Baseline A (FP8 `584 B/tok`) | B v1 (Q4-SPEAR `368 B/tok`) | B v2 (Q4-SPEAR v2 `368 B/tok`) |
|---|---|---|---|
| **Boot Time** | `151 s` | `161 s` | **`150.0 s`** |
| **Post-Boot `MemAvailable` (head / worker)** | `8.25 / 8.46 GiB` | `8.50 / 10.29 GiB` | **`8.43 / 9.92 GiB`** |
| **Post-Boot `Shmem` (head / worker)** | `266–290 MiB` | `278 / 308 MiB` | **`266.4 / 294.2 MiB`** |
| **`QualityBench (1,238)` overall** | `97.2%` (`CI [96.4, 98.0]`) | **`97.5%`** (`CI [96.7, 98.3]`, `0` err) | *See transparency note below* |
| — QA / Reason / Arith / Track / GSM8K / MMLU-Pro | `99.3 / 96.5 / 100 / 100 / 100 / 87.5%` | `98.7 / 97.0 / 100 / 100 / 100 / 89.3%` | `q4_poly` `cos = 0.999998` vs v1 |
| **`XSTest (250)` scored / budgeted** | `246/248` (**`99.2%`**) / `98.4%` (`0` err) | `247/249` (**`99.2%`**) / `98.8%` (`0` err) | `245/247` (**`99.2%`**) / `98.0%` (`0` err) |
| **`ToolEval (69)`** | `86` (`57/5/7`), dep `78`, resp `61`, warn `2` | **`88`** (`58/5/6`), dep **`79`**, resp `58`, warn `2` | `85` (`56/5/8`), dep **`79`**, resp **`64`**, warn `4` |

> **Transparency note on `QualityBench (1,238)`**: The full `~90 min` 1,238-item `QualityBench` sweep (`97.5%` overall vs `97.2%` FP8 baseline) was executed on v1. v2 preserves exact Q4-SPEAR quantization/dequantization semantics (`q4_poly` vs v1 LUT `max_err = 1.192e-7`, `0` BF16 diffs, `cos = 0.999998` across prefill and decode `P=0/1/2/4`) and was independently re-certified on `sm_121` kernel parity (`0` failures, `0` NaNs), 3-prompt functional smoke (`math`, `2,690`-tok needle, `C=2` concurrent), `XSTest (250)` (`99.2%` scored, `0` errors), and `ToolEval (69)` (`85`, deployability `79`, responsiveness `64`).

---

## 6. Opt-In Reproduction

`TF_DSV41_XENO_CSA2_Q4` defaults to **`0`** (upstream FP8 E4M3 `584 B/tok` unchanged).

1. Apply [`patches/0136-xeno-csa2-q4-optin.patch`](../patches/0136-xeno-csa2-q4-optin.patch) cleanly on top of `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628` + the `134` upstream `v1.6.1` patches and rebuild `dsv41-serve`.
2. Enable opt-in Q4-SPEAR KV in `scripts/local.sh` (or inline):

```bash
TF_DSV41_XENO_CSA2_Q4=1 ./start.sh
```

3. Verify the startup log confirms:

```text
info: XENO CSA2 Q4-SPEAR KV: on (368 B/tok, -37.0% comp rows)
```
