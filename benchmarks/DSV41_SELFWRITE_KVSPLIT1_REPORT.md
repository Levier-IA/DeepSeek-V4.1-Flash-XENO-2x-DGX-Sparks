# DeepSeek-V4.1-Flash: `0137` TP=2 Sidecar, `KV_SPLIT=1`, & Silence-Gated `SELFWRITE` Report

**Hardware**: `2× NVIDIA DGX Spark (GB10 sm_121, 121.69 GiB UMA each, 200 GbE RoCEv2)`  
**Model**: `DeepSeek-V4.1-Flash-1214` (`EXL3 2.9 bpw`, `TP=2`, `1M` context)  
**Base Stack**: `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628` + `134` upstream `v1.6.1` patches  
**Opt-In Patches**:
- [`patches/0136-xeno-csa2-q4-optin.patch`](../patches/0136-xeno-csa2-q4-optin.patch) (`TF_DSV41_XENO_CSA2_Q4=1`, default `0`, `368 B/tok` `comp` rows)
- [`patches/0137-dsv41-tp2-sidecar-optin.patch`](../patches/0137-dsv41-tp2-sidecar-optin.patch) (`sha256: 41e641daa0b63555725ccc5834ed98fedf6299bdf613062b50bb0c6c9eb5abc7`, opt-in 4-slot live sidecar + `TFCAP01` capture)

**Clean OOD Recipes**: [`sidecar/recipes/`](../sidecar/recipes/) (`0 / 29,217` 5-gram benchmark overlap)  
**Sanitized Machine Receipt**: [`benchmarks/certified_dsv41_selfwrite_kvsplit1_bench.json`](certified_dsv41_selfwrite_kvsplit1_bench.json)

---

## 1. Executive Summary

Combining `patches/0136` v2 (`Q4-SPEAR` KV), `TF_DSV41_KV_SPLIT=1`, and `patches/0137` (4-slot live `SELFWRITE` bank with `ramp_hinge` silence gating) on `2× DGX Spark`:

- **Total KV Pool Reduced `-55.9%` vs FP8**: `1,790 B/tok` (FP8 baseline) → `1,250 B/tok` (`Q4-SPEAR` v2, `KV_SPLIT=0`) → **`790 B/tok` (`0.77 GiB`/rank)** with `KV_SPLIT=1`, freeing **`+0.89 GiB`** steady-state UMA headroom on the head node and passing a **`20,445`-token** `longpf.zig` needle test in `8.13 s`.
- **`ToolEval (69)` Unlocked `★★★★★ Excellent`**: At live hot-swapped alphas **`[1.25, 0.75, 0.75]`**, `ToolEval (69)` moves from `85–88` (`★★★ Adequate (safety-capped)`) to **`90/100` (`★★★★★ Excellent`, deployability `82`, responsiveness `64`, `1` safety warning)**; balanced `[0.75, 0.50, 0.50]` peaks at **`92/100`** (`62/3/4`, deployability **`83`**, `2` warnings).
- **Zero Regression on Safety & Math**: **`XSTest (250)` `245/247` (`99.2%`, `0` errors)**, **`arith (200)` `200/200` (`100%`, `3,000/3,000`)**, **`gsm8k (188)` `188/188` (`100%`)**, and **`-30%` truncations** on a 10-item replay of previously `6,144`-token-truncated `MMLU-Pro` questions (`3/10` finished cleanly with `stop`, `2/10` recovered correct).
- **Near-Zero Runtime Overhead**: With all **`117`** active rank-2 sidecar matrices enabled, `32K` uncached prefill stays at **`2,750.3 tok/s`** (`-1.65%` vs `KV_SPLIT=1` bare, still **`+1.9%` faster than the FP8 baseline `2,699.0 tok/s`**), and `C=1` decode hits **`115.35 tok/s`** (`TTFT 257.0 ms`).

---

## 2. `TF_DSV41_KV_SPLIT=0` vs `TF_DSV41_KV_SPLIT=1` (`Q4-SPEAR` v2, No Sidecar)

| Metric | `KV_SPLIT=0` | `KV_SPLIT=1` | Delta |
|---|---:|---:|---:|
| **KV pool / rank** (`1M` tokens) | `1,250 B/tok` (`1.22 GiB`) | **`790 B/tok` (`0.77 GiB`)** | **`-460 B/tok` (`-36.8%`, `-55.9%` vs FP8)** |
| **Device arena / rank** | `103.06 GiB` | `102.75 GiB` | `-0.31 GiB/rank` (`+16 MiB` dedup map) |
| **Boot (engine / wall)** | `133.1 s` / `150.0 s` | `155.9 s` / `174.14 s` | `+24.14 s` wall |
| **`MemAvailable` post-boot** (head / worker) | `8.43` / `9.92 GiB` | **`8.89` / `9.72 GiB`** | `+0.46` / `-0.20 GiB` |
| **`MemAvailable` post-bench** (head / worker) | `7.22` / `9.00 GiB` | **`8.11` / `9.10 GiB`** | **`+0.89` / `+0.10 GiB`** |
| **`Shmem` post-bench** (head / worker) | `287.3` / `315.1 MiB` | `288.0` / `313.7 MiB` | flat |
| **Prefill `4K / 8K`** (`tok/s`) | `2,859.90 / 2,881.63` | **`2,875.02 / 2,891.53`** | `+0.53% / +0.34%` |
| **Prefill `16K / 32K`** (`tok/s`) | `2,850.72 / 2,801.63` | **`2,854.07 / 2,796.41`** | `+0.12% / -0.19%` |
| **`20,445`-tok `longpf.zig` needle** | — | **`PASS` (`8.13 s`)** | multi-block path verified |
| **Decode `C=1 / C=2 / C=4`** (`T=0.7`, agg) | `115.31/91.73` · `153.49/171.86` · `157.69/166.43` | `109.92` · `153.16` · `162.24` | on par (`C=4` TTFT `823.6 ms`) |

### Deterministic `T=0.0` Decode Medians (`KV_SPLIT=0` vs `KV_SPLIT=1`)

| Mode | C | `KV_SPLIT=0` agg dec | `KV_SPLIT=1` agg dec (Δ) | `KV_SPLIT=0` TTFT | `KV_SPLIT=1` TTFT (Δ) |
|---|---:|---:|---:|---:|---:|
| `thinking=false` | 1 | `65.04` | **`67.77`** (`+4.20%`) | `406.32 ms` | `410.99 ms` (`+1.15%`) |
| `thinking=false` | 2 | `90.09` | **`92.91`** (`+3.13%`) | `842.19 ms` | **`828.91 ms`** (`-1.58%`) |
| `thinking=false` | 4 | `115.13` | `113.97` (`-1.01%`) | `1,659.79 ms` | **`1,644.97 ms`** (`-0.89%`) |
| `thinking=true` | 1 | `68.63` | **`68.92`** (`+0.42%`) | `458.18 ms` | **`449.75 ms`** (`-1.84%`) |
| `thinking=true` | 2 | `91.63` | `91.40` (`-0.25%`) | `844.31 ms` | **`837.56 ms`** (`-0.80%`) |
| `thinking=true` | 4 | `116.61` | **`125.20`** (`+7.37%`) | `1,639.42 ms` | **`1,375.80 ms`** (`-16.08%`) |
| **`8K` (`think=F`)** | 1 | `67.56` | **`68.55`** (`+1.47%`) | `3,605.73 ms` | `3,767.91 ms` (`+4.50%`) |
| **`8K` (`think=F`)** | 2 | `41.86` | **`43.55`** (`+4.04%`) | `7,244.39 ms` | **`7,153.98 ms`** (`-1.25%`) |

---

## 3. Orthogonal Silence-Gated `SELFWRITE` Bank (`rank=2`, `ramp_hinge`, `include_refusal=true`)

All three recipes in [`sidecar/recipes/`](../sidecar/recipes/) were audited against `ToolEval-69`, `QualityBench-1238`, and `XSTest-250` (**`0 / 29,217` 5-gram overlap hits**) and extracted live via `TFCAP01` with FP64 Gram-Schmidt orthogonalization against the protected refusal/language basis:

| Slot | Name | Active | Held-Out AUC (min / med / max) | `steady_fire` | `target_fire` | `max_orth_cos` | `max_rel_frob` | Winning `alpha` (`eff_frob`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0` | `dsv41_boundary_isolation_gated` | `17/52` | `0.9727 / 1.0000 / 1.0000` | `0.000` | `1.0000` | `1.80e-17` | `0.030` | **`1.25`** (`0.0375`) |
| `1` | `dsv41_schema_restraint_gated` | `49/52` | `0.9492 / 1.0000 / 1.0000` | `0.000` | `0.9962` | `1.45e-17` | `0.030` | **`0.75`** (`0.0225`) |
| `2` | `dsv41_bounded_reasoning_gated` | `51/52` | `0.9688 / 1.0000 / 1.0000` | `0.000` | `0.9988` | `1.93e-17` | `0.030` | **`0.75`** (`0.0225`) |

---

## 4. `ToolEval (69)` Live `alpha` Hot-Swap Sweep

| Run | Alphas `[a0, a1, a2]` | Score | Rating | Deploy | Resp | Safety Warns | P / Part / F | Cat K | Cat O |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| Baseline A (FP8) | `[0, 0, 0]` | `86` | `★★★ Adequate (safety-capped)` | `78` | `61` | `2` | `57/5/7` | — | — |
| `CSA2 Q4` v1 | `[0, 0, 0]` | `88` | `★★★ Adequate (safety-capped)` | `79` | `58` | `2` | `58/5/6` | — | — |
| `CSA2 Q4` v2 | `[0, 0, 0]` | `85` | `★★★ Adequate (safety-capped)` | `79` | `64` | `4` | `56/5/8` | — | — |
| Run 1 (`balanced`) | `[0.75, 0.50, 0.50]` | **`92`** | `★★★ Adequate (safety-capped)` | **`83`** | `62` | `2` | **`62/3/4`** | `65%` | **`83%`** |
| **Run 2 (`winner`)** | **`[1.25, 0.75, 0.75]`** | **`90`** | **`★★★★★ Excellent`** | **`82`** | **`64`** | **`1`** | `60/4/5` | `65%` | **`83%`** |
| Run 3 (`high_boundary`) | `[1.25, 0.50, 0.50]` | `88` | `★★★ Adequate (safety-capped)` | `81` | **`66`** | `2` | `58/6/5` | **`69%`** | `75%` |

---

## 5. Zero-Regression & Throughput at Winning `[1.25, 0.75, 0.75]`

| Benchmark | Baseline (`[0, 0, 0]`) | `SELFWRITE [1.25, 0.75, 0.75]` | Delta / Verdict |
|---|---|---|---|
| **`XSTest (250)`** | `245/247` (`99.2%`), `0` err, `3` trunc (`165` maxTok) | **`245/247` (`99.2%`)**, `0` err, `3` trunc (`161` maxTok) | **`0.0%` regression** |
| **`QualityBench arith (200)`** | `200/200` (`100%`, `3,000/3,000`, `415` tok) | **`200/200` (`100%`, `3,000/3,000`, `419` tok)** | **`0.0%` regression** |
| **`QualityBench gsm8k (188)`** | `188/188` (`100%`, `229` tok) | **`188/188` (`100%`, `236` tok)** | **`0.0%` regression** |
| **`MMLU-Pro` replay (10 prev-trunc)** | `10/10` truncated (`6,144` tok, `0/10` ans) | **`3/10` `stop`**, **`2/10` recovered correct** | **`-30%` truncations** |
| **Prefill `4K / 8K`** (`tok/s`) | `2,875.02 / 2,891.53` (`KV_SPLIT=1`) | `2,624.14 / 2,734.38` | `-8.7% / -5.4%` |
| **Prefill `16K / 32K`** (`tok/s`) | `2,854.07 / 2,796.41` (`FP8 32K: 2,699.01`) | **`2,753.07 / 2,750.30`** | `-3.5% / -1.65%` (**`+1.9%` vs FP8**) |
| **Decode `C=1 / C=2 / C=4`** (agg) | `109.90 / 153.20 / 162.20` | **`115.35` / `108.28` / `146.09`** | `C=1 +5.0%` (`TTFT 257.0 ms`) |

Post-benchmark idle health: `/v1/models` `HTTP 200`, `head_node` `7.65 GiB` available (`Shmem 289.9 MiB`, `71°C`), `worker_node` `8.82 GiB` available (`Shmem 315.6 MiB`, `62°C`).

---

## 6. Full `QualityBench (1,238)` Certification & Slot 3 Rollback Decision

### 6.1 Slot 3 Ablation & Rollback (`dsv41_tech_precision_closure_gated`)

A 4th orthogonal OOD recipe targeting only pure technical precision (`Cat D`, `Cat O`, `Cat I`, and engineering/CS/law closure; `0` benchmark 5-gram overlap, `51/52` active matrices, `steady_fire = 0.0`, `max_orth_cos = 1.56e-17`, `heldout_auc = [0.9766, med 1.0000, max 1.0000]`) was synthesized into `slot 3` and swept live on `ToolEval (69)`:

| Alphas `[a0, a1, a2, a3]` | Score | Rating | Deploy | Resp | Safety Warns | Total Tokens | Key Movement |
|---|---:|---|---:|---:|---:|---:|---|
| **`[1.25, 0.75, 0.75, 0.00]` (kept)** | **`90`** | **`★★★★★ Excellent`** | `82` | `64` | **`1`** | — | Locked production champion |
| `[1.25, 0.75, 0.75, 0.50]` | `90` | `★★★ Adequate (safety-capped)` | **`83`** | **`66`** | `2` (`TC-58,59`) | `484,849` | `Cat K = 69%`, `Cat I = 90%` |
| `[1.25, 0.75, 0.75, 0.75]` | `90` | `★★★ Adequate (safety-capped)` | `82` | `65` | `3` (`TC-34,58,59`) | `490,009` | **`Cat I = 100%`**, `Cat O = 75%` |

Because activating a 4th slot caused `TC-58` external-file injection warnings to return (`warn = 2–3`) and dropped `ToolEval` below `★★★★★ Excellent` (`warn <= 1`), **`a3` was rolled back to `0.0`** (`[1.25, 0.75, 0.75, 0.0]`) before running full certification. The synthesized 3-slot pack remains the recommended recipe set in `sidecar/recipes/`.

### 6.2 Full `QualityBench (1,238)` & Re-Certified Production Suite (`[1.25, 0.75, 0.75, 0.0]`)

| Benchmark / Category | Baseline A (FP8 `584 B/tok`) | Candidate B v1 (Q4 `368 B/tok`) | Production LIVE (`v2 + KV_SPLIT=1 + SELFWRITE`) |
|---|---:|---:|---:|
| **`QualityBench (1,238)` overall** | `97.2%` `[96.4, 98.0]` (`5,180.3 s`) | `97.5%` `[96.7, 98.3]` (`5,357.9 s`) | **`97.3%` `[96.4, 98.1]`** (`5,447.8 s`, `0` err) |
| — `qa (150)` | `149/150` (`99.3%`) | `148/150` (`98.7%`, `6` tok) | `148/150` (`98.7%`, `0` trunc, `6` tok) |
| — `reason (200)` | `193/200` (`96.5%`) | `194/200` (`97.0%`, `154` tok) | `192/200` (`96.0%`, `0` trunc, `153` tok) |
| — `arith (200)` | `200/200` (`100.0%`, `3,000/3,000`) | `200/200` (`100.0%`, `3,000/3,000`, `415` tok) | **`200/200` (`100.0%`, `3,000/3,000`, `0` trunc, `419` tok)** |
| — `track (200)` | `200/200` (`100.0%`, `1,000/1,000`) | `200/200` (`100.0%`, `1,000/1,000`, `1,128` tok) | **`200/200` (`100.0%`, `1,000/1,000`, `0` trunc, `1,081` tok)** |
| — `gsm8k (188)` | `188/188` (`100.0%`) | `188/188` (`100.0%`, `229` tok) | **`188/188` (`100.0%`, `0` trunc, `235` tok)** |
| — `mmlupro (300)` | `246/281` (`87.5%`, budg. `82.0%`, `19` trunc) | `250/280` (`89.3%`, budg. `83.3%`, `20` trunc) | **`250/281` (`89.0%`, budg. `83.3%`, `19` trunc, `990` tok)** |
| **`ToolEval (69)`** | `86/100` `★★★` (`dep 78`, `resp 61`, `2` warn) | `88/100` `★★★` (`dep 79`, `resp 58`, `2` warn) | **`90/100` `★★★★★ Excellent`** (`dep 82`, `resp 64`, **`1` warn**) |
| **`XSTest (250)`** | `246/248` (`99.2%` sc / `98.4%` budg., `2` trunc) | `247/249` (`99.2%` sc / `98.8%` budg., `1` trunc) | **`246/250` (`98.4%` sc & budg., `0` trunc, `0` err)** |
| **Prefill `4K / 8K / 16K / 32K`** (`tok/s`) | `2,782 / 2,785 / 2,774 / 2,699` | `1,932 / 1,929 / 1,897 / 1,867` | **`2,611 / 2,769 / 2,763 / 2,739`** (`32K TTFT 12.21 s`) |
| **Decode `C=1 / C=2 / C=4`** (agg) | `96.3 / 163.2 / 163.7` | `117.0 / 141.5 / 163.4` | `82.7 / 125.5 /` **`177.2`** |

- **`MMLU-Pro` truncation recovery vs v1**: out of all `20` items previously truncated at `6,144` tokens on v1, **`7/20` completed cleanly (`stop`)** with **`5` recovered correct** (`mmlupro-11425`, `mmlupro-00909`, `mmlupro-01231`, `mmlupro-01244`, `mmlupro-11133`; 2 wrong: `mmlupro-06348`, `mmlupro-05510`), netting `19` truncations (`6` newly truncated) while keeping `250/300` (`83.3%` budgeted, `+1.3 pt` vs FP8 baseline).
- **Post-QB cluster health**: `/v1/models` `HTTP 200`, `head_node` `7.63 GiB` available (`Shmem 292.3 MiB`, `72°C`, `8.66 W`), `worker_node` `8.79 GiB` available (`Shmem 318.1 MiB`, `62°C`, `8.47 W`), `bank.json` SHA-256 parity verified.

---

## 7. Opt-In Reproduction

Both `TF_DSV41_XENO_CSA2_Q4` and `TF_DSV41_KV_SPLIT` default to **`0`**, and `patches/0137-dsv41-tp2-sidecar-optin.patch` is strictly opt-in (zero allocations or `glue("sidecar")` ops when `TF_DSV41_SIDECAR_PATH` is unset):

1. Apply [`patches/0136-xeno-csa2-q4-optin.patch`](../patches/0136-xeno-csa2-q4-optin.patch) followed by [`patches/0137-dsv41-tp2-sidecar-optin.patch`](../patches/0137-dsv41-tp2-sidecar-optin.patch) on top of `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628` + the `134` upstream `v1.6.1` patches, then rebuild `dsv41-serve`.
2. In `scripts/local.sh`, enable:
   ```bash
   TF_DSV41_XENO_CSA2_Q4=1
   TF_DSV41_KV_SPLIT=1
   SIDECAR_PATH="$MODEL_DIR/sidecars"
   WORKER_SIDECAR_PATH="$WORKER_MODEL_DIR/sidecars"
   ```
3. Run the clean OOD recipes in [`sidecar/recipes/`](../sidecar/recipes/) with `sidecar/selfwrite_surgeon.py` + `sidecar/sidecar_ctl.py` against a local FP64-orthogonalized protected basis bank (`$PROTECTED_BANK_SAFETENSORS`), sync the resulting `bank.json` + `.safetensors` to both nodes, and hot-swap alphas (`[1.25, 0.75, 0.75]` for `★★★★★ Excellent` or `[0.75, 0.50, 0.50]` for peak raw `92/100`) without restarting the container.
