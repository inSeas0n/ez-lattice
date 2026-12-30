# EZ-Lattice (`v2.3.0`) Empirical Benchmarks & Honest Regime Boundaries

All measurements below are backed directly by tracked JSON artifacts in [`results/`](../results/) and audited against sealed blind holdout manifests (`results/holdout_manifests/INDEX.json`) by `scripts/verify_all.py`. Hardware: AMD Ryzen 7 9800X3D (AVX-512+GFNI+VBMI, cold-L3) and NVIDIA RTX 4070 Ti SUPER (`sm_89`, peak VRAM strictly `<= 11.44 GiB < 12 GiB` cap).

## 1. Phase 0 — Metadata-Exact Sealed-Holdout Spectral Falsification (`0 B` GPU)

Authoritative artifact: [`results/phase0_falsification.json`](../results/phase0_falsification.json). Every comparison matches **exact end-to-end bytes per vector** (payload + per-block bits + float16 band scales).

| Dataset / Workload | Dim `D` | Eff. Rank `r_eff` | LW `α_LW` | `1.0 bpd` SQNR Gain | `1.0 bpd` MSE Cut | `2.0 bpd` SQNR Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Blind `N(0, I)` Control (768d)** | 768 | 768.0 | `1.0000` | **`+0.00465 dB`** | `0.11%` | `+0.00048 dB` |
| **Blind `N(0, I)` Control (128d)** | 128 | 128.0 | `1.0000` | `-0.00132 dB` | `-0.03%` | `-0.00283 dB` |
| **GIST-1M Global** | 960 | 5.45 | `5.9e-5` | **`+13.65 dB`** (`+43.64` IP) | **`-95.7%`** | **`+13.27 dB`** |
| **GIST-1M IVF-1024 Residual** | 960 | 240.7 | `0.0091` | **`+6.12 dB`** | `-75.6%` | **`+5.42 dB`** |
| **Hippo RAG Global (`embeddinggemma-2`)** | 768 | 13.17 | `1.4e-4` | **`+9.30 dB`** | **`-88.3%`** | **`+11.44 dB`** |
| **Hippo RAG IVF-64 Residual** | 768 | 320.9 | `0.0273` | **`+4.65 dB`** | `-65.7%` | **`+6.51 dB`** |
| **OpenAI-1536d Global** | 1536 | 388.6 | `0.0046` | **`+4.84 dB`** (`+12.01` IP) | **`-67.2%`** | **`+4.09 dB`** |
| **OpenAI-1536d IVF-256 Residual** | 1536 | — | — | **`+3.90 dB`** | — | **`+3.23 dB`** |
| **ColBERT-96d Real Tokens** | 96 | — | — | **`+6.63 dB`** | **`-78.3%`** | **`+4.60 dB`** |
| **Qwen2.5-1.5B Live Post-RoPE Keys** | 128 | 1.0–22.2 | — | **`+4.21` to `+32.97 dB`** | — | `+7.41..+44.87` QW-IP |
| **Qwen2.5-1.5B Live Value Cache** | 128 | 25.2–82.7 | — | **`+0.01` to `+1.60 dB`** | — | `0` regressions (CV gate) |

## 2. Suite A — Bare-Metal CPU ANNS, MaxSim & CapCover (`0 B` GPU, `n_boot = 5,000`)

Authoritative artifact: [`results/suite_a_cpu_results.json`](../results/suite_a_cpu_results.json). All EZ-Lattice, Cone-RaBitQ, E8Q-FS, RaBitQ, and TurboQuant configurations use **`0 B` codebook RAM** and exact matched bytes/vector.

| Dataset & Rate | Bytes | Method | Direct R@10 | Rerank-100 | 8T Cold-L3 QPS | Stage-1 Prune | SW CapCover FPR (FNR) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **GIST-1M `0.50b`** | 62 B | **EZ-Lattice** | **`0.972`** (`+17.0 pp`, `p<1e-4`) | `1.000` | **`3,081.5`** (`2.95×`) | **`99.92%`** (`97.1%` CS) | **`0.31%`** (`0.0000`) |
| | 62 B | Cone-RaBitQ (`G24`) | `0.802` | `1.000` | `1,045.5` | `91.70%` (`0.0%` CS) | `38.9%` exact CS |
| **GIST-1M `0.75b`** | 92 B | **EZ-Lattice** | **`0.983`** (`+12.3 pp`, `p<1e-4`) | `1.000` | **`2,888.8`** (`2.94×`) | **`99.93%`** (`98.5%` CS) | **`0.26%`** (`0.0000`) |
| **GIST-1M `1.00b`** | 122 B | **EZ-Lattice** | **`0.982`** (`+11.0 pp`, `p<1e-4`) | `1.000` | **`2,507.1`** (`1.95×`) | **`99.93%`** (`99.2%` CS) | **`0.25%`** (`0.0000`) |
| | 122 B | E8Q-FS / TurboQuant | `0.881` / `0.889` | `1.000` | `1,045.8` / — | `99.33%` (`0.0%` CS) | — |
| | 122 B | OPQ (`983 KB` RAM) / EZPQ | `0.478` / `0.173` | `0.979` / `0.692` | — | — | — |
| **Hippo-768d `0.50b`** | 50 B | **EZ-Lattice** | **`0.446`** (`+26.7 pp`, `p<1e-4`) | **`0.925`** | **`441.8`** | `6.57%` | **`47.2%`** (`0.0016`) |
| **Hippo-768d `0.75b`** | 74 B | **EZ-Lattice** | **`0.499`** (`+23.8 pp`, `p<1e-4`) | **`0.951`** | **`434.8`** | `11.20%` | **`46.9%`** (`0.0016`) |
| **Hippo-768d `1.00b`** | 98 B | **EZ-Lattice** | **`0.476`** (`+10.8 pp`, `p<1e-4`) | **`0.942`** | `431.5` | `14.67%` | **`48.3%`** (`0.0011`) |
| | 98 B | E8Q-FS / EZPQ / TurboQuant | `0.406` / `0.444` / `0.370` | `0.872` / `0.887` / `0.835` | `412.6` / — / — | `17.75%` | — |
| **OpenAI-1536d `0.50b`** | 98 B | **EZ-Lattice** | **`0.761`** (`+7.5 pp`, `p<1e-4`) | **`1.000`** | **`1,370.4`** (`2.84×`) | **`98.58%`** | **`2.81%`** (`0.0056`) |
| **OpenAI-1536d `0.75b`** | 146 B | **EZ-Lattice** | **`0.805`** (`+5.6 pp`, `p<1e-4`) | `1.000` | **`1,383.4`** (`2.52×`) | **`99.37%`** | **`2.55%`** (`0.0015`) |
| **OpenAI-1536d `1.00b`** | 194 B | **EZ-Lattice** | **`0.828`** (`+2.2 pp`, `p=0.006`) | `1.000` | **`1,591.3`** (`2.00×`) | `98.84%` | **`2.48%`** (`0.0008`) |
| | 194 B | Cone-RaBitQ / E8Q-FS / EZPQ | `0.806` / `0.804` / `0.761` | `1.000` | `794.8` / `626.3` / — | `98.95%` | — |
| **T2I-200K `1.00b` (Biorth.)** | 27 B | **EZ-Lattice (Centered)** | `0.369` (`+0.8 pp`, `p=0.588`) | `0.845` | **`1,278.0`** (`1.19×`) | `28.97%` | **`11.8%`** (`0.0105`) |
| | 27 B | E8Q-FS (Iso) | `0.361` | `0.852` | `1,074.0` | `57.88%` | — |
| **ColBERT-96d SiftMax** | 14 B | **EZ-Lattice** | `1.000` (`exact` & `SW`) | `1.000` | `33.0` (1T, 14.4K tok) | — | — |

## 3. Phase 2A — Zero-`#include` CUDA `sm_89` ANNS & Fused GQA KV Decode

Authoritative artifact: [`results/phase2_cuda_sm89_results.json`](../results/phase2_cuda_sm89_results.json) (RTX 4070 Ti SUPER, peak `10.07 GiB`).

- **100K Cross-ISA Parity:** `0` bit mismatches (`max_abs_diff = 0.0`) across `100,003` vectors × `9` codecs vs. C++20 reference.
- **Cold-L2 1M GPU ANNS:** EZ Primary Slab (`12 × 24d`) hits **`3.312 Bv/s` (`3,312.4 QPS`, `0.302 ms`)** vs. `1.047 Bv/s` (`1,046.7 QPS`, `0.955 ms`) isotropic (**`3.16×`**).
- **Compile-Time-Specialized GQA-Fused Zero-LUT Split-K KV Decode (`11.91×` KV Compression, `43 B` vs. `512 B`):**
  - Exact FP32 parity: **`6.52e-9`** (`28Q/4KV, D=128`) and **`7.68e-9`** (`32Q/32KV, D=64`).
  - Cold-L2 vs. native PyTorch BF16 SDPA (`28Q/4KV, D=128`): **`1.64×`** at `B=32, S=2K` (`170.0` vs. `278.2 us`), **`1.52×`** at `B=8, S=8K` (`204.6` vs. `310.3 us`), **`1.46×`** at `B=1, S=32K` (`128.0` vs. `187.3 us`), **`1.38×`** at `B=32, S=32K` (`2,448.4` vs. `3,371.0 us`).
- **Live End-to-End GPU-Resident Autoregressive Decode (`tok/s`):**
  - `Qwen/Qwen2.5-3B` (`16Q/2KV, D=128`): **`42.1` vs. `30.1 tok/s` (`1.40×`)** at `B=1, S=8K`; **`192.1` vs. `152.7 tok/s` (`1.26×`)** at `B=4, S=8K`; **`363.5` vs. `337.4 tok/s` (`1.08×`, `-2.15 GiB`)** at `B=8, S=8K`; sustains **`524.4 tok/s`** at `B=16, S=16K` (`7.70 GiB`) where BF16 OOMs `12 GiB`.
  - `HuggingFaceTB/SmolLM2-1.7B` (`32Q/32KV, D=64`): **`413.4` vs. `360.5 tok/s` (`1.15×`, `-5.22 GiB`)** at `B=8, S=4K`; sustains **`853.3 tok/s`** at `B=16, S=4K` (`6.01 GiB`) where BF16 OOMs `12 GiB`.

## 4. Suite B — Cross-Architecture Long-Context LLM KV Evaluation (`0` Overlaps)

### A. `Qwen/Qwen2.5-7B-Instruct` (`7:1` GQA, `D=128`, Peak `8.97 GiB` VRAM)

Authoritative artifact: [`results/suite_b_kv_qwen7b_results.json`](../results/suite_b_kv_qwen7b_results.json).

| Method | Eff. Bytes | WT2 512 | WT2 2K | WT2 4K | WT2 8K | Val 2K | 4K–32K NIAH | ARC-C (100 Q) | GSM8K 512-tok (32 Q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP16 | 512.0 B | 7.307 | 5.061 | 5.099 | 5.929 | 4.852 | 100% (12/12) | 93.0% | 75.0% (24/32) |
| **EZ-Lattice `k3v2`** | **81.91 B** | **7.439** | **5.630** | **6.011** | **6.848** | **5.132** | **100% (12/12)** | — | — |
| TurboQuant `k3v2` | 84.00 B | 7.892 | 5.754 | 5.957 | 6.826 | 5.252 | — | — | — |
| **EZ-Lattice `k2v2`** | **67.48 B** | **7.875** | **5.780** | **6.248** | **7.122** | **5.250** | **100% (12/12)** | **89.0%** | **78.1% (25/32)** |
| TurboQuant `k2v2` | 68.00 B | 8.657 | 6.456 | 6.743 | 7.621 | 5.581 | 100% (12/12) | 86.0% | 65.6% (21/32) |
| E8-KV `k2v2` | 68.00 B | 8.660 | 6.501 | 6.770 | 7.680 | 5.540 | 100% (12/12) | 85.0% | 59.4% (19/32) |
| KIVI `k2v2` | 80.00 B | 9.154 | 6.941 | 7.352 | 8.565 | 5.782 | 50% (6/12) | 86.0% | 56.2% (18/32) |
| **EZ-Lattice `1.5b`** | **52.62 B** | **8.623** | **6.864** | **7.304** | **8.267** | 5.793 | — | — | — |
| RaBitQ-KV / SQuat | 68 / 80 B | 10.21 / 14.10 | 11.60 / 13.69 | 13.20 / 14.63 | 16.89 / 18.21 | 8.43 / 8.57 | — | — | — |

- **Alignment & OOD Guard (`n_boot = 5,000`):** Guarded `EZ_Lattice_k2v2` cuts OOD logit KL by **`-59.4%`** vs. unguarded (`0.4092` vs. `1.0072`; combined KL reduction `p = 0.0004`), beats `TurboQuant` (`0.5300`) and `E8_KV` (`0.5969`), achieves highest safety hidden-state cosine (`0.9752`, `p < 1e-4` vs. unguarded `0.9603`), and records **`0 / 256` Theorem T3b violations** (`1.19` vs. `217.44` unguarded max logit error — **`183.2×`** reduction).

### B. `HuggingFaceTB/SmolLM2-1.7B` (`llama`, Zero `k_proj` Bias, `32:32` MHA, `D=64`, Peak `6.57 GiB`)

Authoritative artifact: [`results/suite_b_kv_smollm2_1p7b_results.json`](../results/suite_b_kv_smollm2_1p7b_results.json).

- **`EZ_Lattice_k2v2` (`34.72 B < 36.00 B`):** Beats `E8_KV`, `TurboQuant`, `KIVI`, `SQuat`, and `RaBitQ_KV` across all 5 PPLs (`WT2 512..8K = 10.440 / 8.617 / 9.684 / 11.188`, `Val 2K = 7.214`), achieves highest refusal-direction cosine (**`0.9855`** vs. `0.9648` `E8_KV` / `0.9613` `TurboQuant`, `p < 1e-4` vs. unguarded), lowest safety KL (`0.0367`), and **`0 / 256` Theorem T3b violations** (`0.82` vs. `142.81` unguarded).
- **`EZ_Lattice_k3v2` (`43.11 B < 44.00 B`):** Beats `TurboQuant_k3v2` across all four WT2 lengths (`9.068 / 7.153 / 8.463 / 9.719`) and achieves **`100.0%` (`12/12`) `1K–7.7K` NIAH**.

## 5. `v2.0.0` Native `sm_89` Paged KV Frontier, Fast-Path Live Throughput & Centered-Baseline Ablation

Authoritative artifacts: [`results/v2_phase0_value_shootout.json`](../results/v2_phase0_value_shootout.json), [`results/v2_phase05_rope_pair_gate.json`](../results/v2_phase05_rope_pair_gate.json), [`results/v2_suite_b_native_sm89_results.json`](../results/v2_suite_b_native_sm89_results.json), and [`results/v2_centered_baseline_ablation.json`](../results/v2_centered_baseline_ablation.json). All runs execute with **zero model weight mutation**, `0 B` driver-JIT local spills across all 16 v2 kernels, `0/65,536` packed-INT4 `NV-E8` LUT mismatches, `0/100,000` roundtrip mismatches, `<= 4.77e-7` E2E FP32 attention parity, `<= 5.39e-6` pre-bound fast-path FP32 parity, `0` decontamination overlaps, and peak VRAM `<= 11.44 GiB`.

### A. Cold-L2 Native `sm_89` Paged GQA Decode + Live Fast-Path End-to-End `tok/s`

| Cold-L2 Shape (Eff. Bytes) | BF16 SDPA | `NV-E8` b1 (App.) | `NV-E8` b1 Dec / Tot | `NV-E8` b0 Dec / Tot | `E8Q×2` b1 Dec / Tot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen-7B` `B=32, S=2K` (64 B) | `276.5 us` | `193.5 us` (`30.7 us`) | `1.43×` / `1.23×` | `1.94×` / `1.61×` | `1.52×` / `1.20×` |
| `Qwen-7B` `B=8, S=8K` (64 B) | `279.6 us` | **`191.5 us` (`29.7 us`)** | **`1.46×` / `1.26×`** | `2.05×` / `1.69×` | `1.38×` / `1.13×` |
| `Qwen-7B` `B=1, S=32K` (64 B) | `154.6 us` | `117.8 us` (`30.7 us`) | `1.31×` / `1.04×` | `1.80×` / `1.33×` | `1.28×` / `0.96×` |
| `Qwen-7B` `B=32, S=32K` (64 B) | `3,403.8 us` | `2,454.5 us` (`28.7 us`) | `1.39×` / `1.37×` | `1.94×` / `1.91×` | `1.42×` / `1.40×` |
| `Qwen-3B` `B=8, S=8K` (64 B) | `154.6 us` | `104.4 us` (`31.7 us`) | `1.48×` / `1.14×` | `2.10×` / `1.53×` | `1.39×` / `1.01×` |
| `SmolLM2` `B=8, S=4K` (34 B) | `516.1 us` | **`169.0 us` (`27.6 us`)** | **`3.05×` / `2.62×`** | **`4.00×` / `3.29×`** | `2.83×` / `2.28×` |

| Live End-to-End Model Config (Zero-Copy Pre-Bound Launchers) | BF16 SDPA (VRAM) | **EZ-v2.0 Live (VRAM)** | **Speedup** |
| :--- | :---: | :---: | :---: |
| `Qwen2.5-3B` `B=1, S=8K` (`64 B = 8.00×`, live `P_EZ_K` + `R_m·μ_k` + FWHT) | `36.5 tok/s` (`6.05 GiB`) | **`36.8 tok/s` (`5.81 GiB`)** | **`1.01×`** |
| `Qwen2.5-3B` `B=4, S=8K` | `126.8 tok/s` (`6.90 GiB`) | **`150.5 tok/s` (`6.20 GiB`)** | **`1.19×`** |
| `Qwen2.5-3B` `B=8, S=8K` | `330.3 tok/s` (`8.04 GiB`) | **`367.5 tok/s` (`7.25 GiB`)** | **`1.11×`** |
| `Qwen2.5-3B` `B=16, S=8K` | `564.4 tok/s` (`10.30 GiB`) | **`622.8 tok/s` (`8.63 GiB`)** | **`1.10×`** (`-1.68 GiB`) |
| `Qwen2.5-3B` `B=16, S=16K` | *OOM (`>12 GiB`)* | **`508.9 tok/s` (`11.44 GiB`)** | **Unlocked** |
| `SmolLM2-1.7B` `B=4, S=4K` (`34 B = 7.53×`) | `262.3 tok/s` (`6.25 GiB`) | **`294.8 tok/s` (`3.62 GiB`)** | **`1.12×`** (`-2.63 GiB`) |
| `SmolLM2-1.7B` `B=8, S=4K` | `385.5 tok/s` (`9.29 GiB`) | **`398.4 tok/s` (`7.10 GiB`)** | **`1.03×`** (`-2.20 GiB`) |
| `SmolLM2-1.7B` `B=16, S=4K` | *OOM (`>12 GiB`)* | **`837.0 tok/s` (`10.92 GiB`)** | **Unlocked** |

### B. Deepened Native `sm_89` Suite B & Apples-to-Apples Centered-Baseline (`+R_m·μ_k`) Ablation

Granting both `TurboQuant_k2v2` and `E8-KV` exact closed-form `R_m·μ_k` separation (and giving `E8-KV` our native `sm_89` bijective `NV-E8+UE5M3` codec, `0.0` GPU parity error) isolates the pure anisotropic whole-pair QK allocation gain at `sink=0`:

| Model & Method (`sink=0` unless noted) | Eff. Bytes (Comp.) | WT2 512 | WT2 2K | WT2 4K | WT2 8K | Val 2K | ARC-200 | GSM8K-128 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen-7B` `TurboQuant_k2v2 + R_m·μ_k` | `68.0 B` (`7.53×`) | `8.488` | `6.633` | `6.989` | `7.960` | `5.641` | `85.5%` | `57.8%` |
| `Qwen-7B` `E8-KV + R_m·μ_k` (bijective `NV-E8`) | `66.0 B` (`7.76×`) | `9.093` | `6.415` | `6.728` | `7.646` | `5.462` | `84.5%` | **`61.7%`** |
| **`Qwen-7B` `EZ-v2.0 Native` (`sink=0`)** | **`64.0 B` (`8.00×`)** | **`8.407`** | **`6.109`** | **`6.326`** | **`7.214`** | **`5.317`** | **`86.5%`** | `58.6%` (`61.7%` Suite B) |
| **`Qwen-7B` `EZ-v2.0 Native` (`sink=4`)** | **`64.0 B` (`8.00×`)** | **`8.335`** | **`5.889`** | **`6.193`** | **`7.067`** | — | *FP16: 91.0%* | *FP16: 63.3%* |
| `SmolLM2` `TurboQuant_k2v2 + R_m·μ_k` | `36.0 B` (`7.11×`) | `13.972` | `11.873` | `13.678` | `16.720` | `11.138` | `25.0%` | — |
| `SmolLM2` `E8-KV + R_m·μ_k` (bijective `NV-E8`) | `34.0 B` (`7.53×`) | `14.065` | `10.707` | `12.286` | `14.670` | `9.396` | `28.5%` | — |
| **`SmolLM2` `EZ-v2.0 Native` (`sink=0`)** | **`34.0 B` (`7.53×`)** | **`11.330`** | **`8.478`** | **`9.502`** | **`10.960`** | **`7.177`** | **`29.0%`** | — |
| **`SmolLM2` `EZ-v2.0 Native` (`sink=4`)** | **`34.0 B` (`7.53×`)** | **`9.785`** | **`7.546`** | **`8.741`** | **`10.065`** | — | *FP16: 55.5%* | — |

- **Statistical Parity on Reasoning + 10/10 PPL Dominance:** Exact paired McNemar / 5,000-draw bootstrap 95% CIs confirm statistical parity on `n=128/200` downstream tasks once baselines receive `R_m·μ_k` (`Qwen-7B` GSM8K: `+0.78 pp` vs. TQ `p=1.00`, `-3.12 pp` vs. E8 `p=0.678`; `Qwen-7B` ARC-200: `+1.0 pp` vs. TQ `p=0.832`, `+2.0 pp` vs. E8 `p=0.557`; `SmolLM2` ARC-200: `+4.0 pp` vs. TQ `p=0.389`, `+0.5 pp` vs. E8 `p=1.00`), while `EZ-v2.0` strictly dominates both centered baselines on **10/10** WikiText-2 `sink=0` splits using `2.0–4.0 B` *less* KV memory on `D=128` (`-0.431` to `-0.746` PPL at 8K on `Qwen-7B`; `-3.710` to `-5.760` PPL at 8K on `SmolLM2`).
- **Long-Context RULER & Native Theorem T3b:** On `Qwen-7B` (`sink=0`, 4K–32K), `EZ-v2.0` reaches **`100%` NIAH (`12/12`)**, **`93.8%` RULER-4Needle (`15/16`)**, **`100%` RULER-4Hop-VT (`4/4`)**, `0.9732` refusal cosine, and **`0/256` native `sm_89` T3b violations** (`118.5×` spike cut on `Qwen-7B`, `170.6×` on `SmolLM2`).

## 6. `v2.1.0` Live `sm_89` 4-Language `.ezkv` v1 Interoperability Scorecard

Authoritative artifact: [`results/v2_1_ezkv_sm89_scorecard.json`](../results/v2_1_ezkv_sm89_scorecard.json) (audited by `scripts/verify_all.py`, `mode = "sm89_live"`, `Ollama size_vram = 0`, `0 B` driver-JIT local spills across all kernels, `0.0` fast-vs-slow launcher parity error, `P_EZ_K` orthogonality error `1.79e-7`).

| `.ezkv` v1 Target (Profile 1, `64 B = 8.00×`) | Geometry (`L / Hkv / Hq / D`) | Entry Stride | SHA-256 Prefix | Spills | Launcher Err | CPU FP32 Max Err | Quant Append | GQA Decode (`S=512`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3_0p6b.ezkv`** *(bit-exact SphereLUT)* | `28 / 8 / 32 / 128` | `581 B` | `69b8693c47ed1910` | `0 B` | `0.0` | `3.17e-6` | `41.98 us` | `25.55 us` (`10.26 GB/s`) |
| **`qwen25_7b.ezkv`** | `28 / 4 / 28 / 128` | `581 B` | `1c63ea1e75af3930` | `0 B` | `0.0` | `6.56e-6` | `40.72 us` | `25.54 us` (`5.13 GB/s`) |
| **`qwen3_14b.ezkv`** | `40 / 8 / 32 / 128` | `581 B` | `a18843f96b7da46f` | `0 B` | `0.0` | `9.00e-7` | `52.19 us` | `23.55 us` (`11.13 GB/s`) |

## 7. `v2.3.0` Certified Split-K 4×-ILP Sparse-Page `sm_89` KV Decode (`T7`) & Real-Weight `Qwen2.5-7B-Instruct` `.ezkv` Audit

Authoritative artifacts: [`results/w75_sparse_pageskip_sm89_receipt.json`](../results/w75_sparse_pageskip_sm89_receipt.json) (Cold-L2 `sm_89` serving sweep across `Qwen-7B` & `SmolLM2`, `0 B` PTX spills, `0.0%` dense fallback penalty) and [`results/w76_real_qwen25_7b_pageskip_sm89_receipt.json`](../results/w76_real_qwen25_7b_pageskip_sm89_receipt.json) (genuine post-RoPE activations extracted from cached `Qwen/Qwen2.5-7B-Instruct` on non-repeating `HANDBOOK.md` prose, `S = 4096`, `224` real Q heads across 8 layers `[0,4,8,12,16,20,24,27]`, routed through calibrated `qwen25_7b.ezkv` with exact `R_m·μ_k` bias separation and same-domain quantized `seed_max`, `peak_vram = 149.85 MiB`).

### A. Cold-L2 `sm_89` Sparse-Value Decode Scaling (`64 MiB` L2 Flush, `0 B` Extra KV Metadata)

| Shape / Workload (`skip_tau = 12.0` vs. Dense `0.0`) | Warp Skip | Dense `τ=0` | **Sparse `τ=12`** | **Speedup** | `max_abs_err` | `min_cosine` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen-7B` `B=1, S=32K` (8% active)** | `91.89%` | `221.18 us` | **`120.83 us`** | **`1.831×`** | `1.77e-3` | `0.999999` |
| **`Qwen-7B` `B=8, S=8K` (8% active)** | `91.41%` | `177.15 us` | **`84.99 us`** | **`2.084×`** | `3.13e-3` | `0.999999` |
| **`Qwen-7B` `B=32, S=32K` (8% active)** | `91.89%` | `3,048.45 us` | **`1,264.64 us`** | **`2.411×`** | `3.39e-3` | `0.999994` |
| **`SmolLM2` `B=8, S=4K` (8% active)** | `90.62%` | `276.48 us` | **`118.78 us`** | **`2.328×`** | `2.43e-3` | `1.000000` |
| **`Qwen-7B` `B=8, S=8K` (100% dense control)** | `0.00%` | `162.82 us` | **`162.82 us`** | **`1.000×`** | `0.0` | `1.000000` |

### B. Genuine `Qwen/Qwen2.5-7B-Instruct` `.ezkv` 8-Layer (`224` Real Heads) `S = 4096` Cold-L2 Audit + Live `T7a` Negative Control

| Threshold `τ` (`qwen25_7b.ezkv`, `R_m·μ_k` ON) | Mean Tok Skip | Mean Warp Skip | `B=1` 8-Layer Sum | `B=8` 8-Layer Sum | Worst `max_abs_err` (`224` h) | Worst `min_cosine` (`224` h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` *(dense baseline)* | `0.00%` | `0.00%` | `1,089.6 us` (`1.00×`) | `1,205.3 us` (`1.00×`) | `0.00e+00` | `1.000000` |
| **`14.0`** *(T7a-exact quantized seed)* | `4.52%` | `0.03%` | `1,069.3 us` (`1.02×`) | `1,198.1 us` (`1.01×`) | **`3.75e-04`** | **`1.000000`** |
| **`12.0`** *(recommended)* | `12.65%` | `0.39%` | `1,102.9 us` (`0.99×`) | `1,219.6 us` (`0.99×`) | **`6.11e-03`** | **`0.999981`** |
| `10.0` | `31.48%` | `2.30%` | `1,109.2 us` (`0.98×`) | `1,213.5 us` (`0.99×`) | `7.00e-02` | `0.998725` |
| `8.0` *(Layer 16: `35.35%` warp skip)* | `59.00%` | `11.04%` | `1,037.3 us` (`1.05×`) | **`1,130.9 us` (`1.07×`)** | `3.40e-01` | `0.968757` |
| *Live `T7a` Negative Control (`seed + 20`, `τ=14`)* | — | — | — | — | `7.25e+00` | **`0.000000` (`8/8` layers)** |

- **Empirical Confirmation of `T7a` Precondition (`seedScores ⊆ allScores`):** An uncentered v1 run without `.ezkv` `mu_k_pre` (`|k_bias| = 171..414`) using cross-domain FP16 `seed_max` violated `T7a`, dropping `min_cosine` to `-0.033447` at `τ = 14.0`; switching to calibrated `qwen25_7b.ezkv` + same-domain quantized `seed_max` restored **`worst_min_cosine = 1.000000`** at `τ = 14.0` and **`0.999981`** at `τ = 12.0` across all `224` real heads, while deliberately violating `T7a` (`+20.0`) collapses cosine to `0.0` across `8/8` layers.

## 8. Honest Regime Boundaries (Where EZ-Lattice Does Not Beat Isotropic or Learned PQ)

1. **Isotropic Null Regime (`N(0, I)`):** Spectral splitting provides zero theoretical advantage; Ledoit-Wolf shrinkage (`α_LW = 1.0000`) plus CV collapses cleanly to a uniform lattice (`<= 0.0047 dB` drift).
2. **Honest Kill of `W_O`-Metric Value Splitting & Page-16 Shared Scales (`v2_phase0_value_shootout.json`):** Splitting flat Value channels regresses `W_O`-SQNR by `-1.00 dB` (`10.43 -> 9.43 dB`) and Page-16 shared scales fail under token-norm spikes (`SmolLM2` WT2-8K `10.32 -> 61.88`); uniform on-chip FWHT + bijective `NV-E8` + per-token `UE5M3` wins across all 3 models with zero weight mutation.
3. **Honest Kill of `M2-ZeroByte` K1-Only Early Exit & `M2-PageBall` Cauchy-Schwarz Envelope + Short-Context `G = 7` Union Scaling (`v2.3.0`):** Exact K1-only residual ceiling (`B_K2 = 28.68`) and Page-16 key dispersion radii produce `0.00%` real-model warp/page skip at `τ = 12..14` and were killed before CUDA shipping. On short `S = 4096` `Qwen2.5-7B` (`G = 7` union over 32-token warps), real warp skip stays `0.4%–2.3%` at `τ = 10..12` (so short-context latency stays ~parity `0.99×–1.01×` with `0.0%` dense fallback penalty, while `1.83×–2.41×` Cold-L2 speedups realize at high-sparsity long contexts `S = 8K–32K`).
3. **Near-Isotropic Cross-Modal Embeddings (`Text2Image-200K`, `r_eff = 121–160`):** Centered biorthogonal recall (`0.369` vs. `0.361` isotropic, `p = 0.588`) is statistically tied; uncentered biorthogonal whitening actually *hurts* Top-10 ranking by `-9.6 pp` by amplifying the cross-modal mean offset before centering restores `+10.4 pp`.
4. **High-RAM Learned Centroids (`OPQ` on Hippo-768d / OpenAI-1536d `1.00b`):** When `786 KB–1.57 MB` of learned k-means codebook RAM and multi-second training are acceptable without deterministic covering bounds, `OPQ` retains `+2.35 pp` (OpenAI) to `+18.9 pp` (Hippo) higher direct Recall@10 (though on highly skewed GIST-1M `1.00b`, `OPQ` collapses to `0.478` vs. EZ-Lattice `0.982`).
5. **Small-Dimension Metadata Floor (`D = 64..128` flat Value layers):** Splitting a band adds a `16`-bit scale (`16/D` bpd), requiring `>= 0.75 dB` (`D=128`) or `1.50 dB` (`D=64`) spectral gain to pay back metadata; our CV gate prevents regressions on flat Value layers.
