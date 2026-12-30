<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="EZ-Lattice: Anisotropic SVD and Metadata-Exact Mixed-Lattice Quantization for ANNS and LLM KV Caches" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/ez-lattice/releases"><img src="https://img.shields.io/badge/Version-v2.3.0-1a73e8?style=flat-square" alt="Version v2.3.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25270857"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25270857-1a73e8?style=flat-square" alt="Zenodo Concept DOI"></a>
  <a href="https://github.com/inSeas0n/ez-lattice/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/ez-lattice/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/ez-lattice"><img src="https://img.shields.io/badge/Explorer-jordanendres.com-7472fe?style=flat-square" alt="Interactive Explorer"></a>
  <a href="https://jordanendres.com/papers/ez-lattice.pdf"><img src="https://img.shields.io/badge/Monograph-15pp_PDF-0f9d58?style=flat-square" alt="15-Page Monograph PDF"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) · [`lattice-simd`](https://github.com/inSeas0n/lattice-simd) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [Agent Index](llms.txt) · [All 17 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# EZ-Lattice (`v2.3.0`)

Random-rotation vector quantizers (`RaBitQ`, `TurboQuant`, `E8Q-FS`, `Cone-RaBitQ`) destroy steep spectral anisotropy in neural embeddings and LLM KV caches, sacrificing `4.8` to `33.0 dB` of SQNR.

**EZ-Lattice (`v2.3.0`)** keeps `0 B` codebook RAM and zero weight mutation: it pairs Ledoit–Wolf SVD, Extended-Zador mixed-lattice DP, `64.0 B` (`8.000×`) `.ezkv` v1 KV compression, **certified Split-K 4×-ILP sparse-value `sm_89` KV decode (`1.83×–2.41×` Cold-L2)**, **certified `MaxSim+LITHE` AVX-512 C-API**, and **61 audited Lean 4.37.0 theorems (`+24` neg, `8/8` Palomar `C3/A`)**.

### Key Verified Results (`v2.3.0`)

| Pillar / Suite | Baseline | **EZ-Lattice (`v2.3.0`)** | Measured Gain / Verdict |
| :--- | :--- | :--- | :--- |
| **Lean 4.37.0 + Z3/SymPy** | Formal specs | **61 audited pure-`Init` thms (`105+` pos, `46` `Challenge`) + 24 neg** | **`0 sorryAx` · `8/8` Palomar `C3/A` · `T1–T7` verified** |
| **Sparse-Page `sm_89` KV (`v2.3`)** | Dense EZ-KV (`τ=0`) | **`1.83×–2.41×` Cold-L2 (`B=32 S=32K`) · Real `Qwen2.5-7B` `.ezkv`** | **`0.0%` dense penalty · `cos=1.000000` (`τ=14`, 224 heads) · `0 B` spills** |
| **Certified `MaxSim+LITHE` (`v2.2`)** | Exhaustive f64 / NumPy | **AVX-512 8-query tiled C-API (`maxsim_capcover_v2.hpp`)** | **`98.94%` skip · `2.76×–4.63×` · `0.0` diff · `22/22` ABI probes** |
| **4-Language `.ezkv` v1 (`sm_89`)** | `SphereLUT` / `llama.cpp` | **Python `==` C++20 (`ezkv_v1.hpp`) `==` CUDA `==` Lean + ggml RFC** | **`0` spills · `0.0` fast/slow err · `<=6.56e-6` CPU (3 models)** |
| **Suite A: Cold-L3 CPU ANNS** | `Cone-RaBitQ` / `E8Q` | **GIST `0.972–0.983` R@10 · `3,081.5 QPS` (8T)** | **`+11.0..+17.0 pp` · `2.95×` QPS · `99.93%` S1 prune** |
| **Suite A: Hippo & OpenAI** | `Cone-RaBitQ` / `EZPQ` | **Hippo `+26.7 pp` · OpenAI `1,591 QPS` (`2.84×`)** | **`40×` SW CapCover FPR cut · `0` exact FNR** |
| **Native `sm_89` Paged KV** | BF16 SDPA / `E8Q×2` | **`1.46×–4.00×` Cold-L2 · `6/6` Live Wins (`1.01×–1.19×`)** | **`0 B` spills · `<=4.77e-7` E2E · `509–837 tok/s`** |
| **Native `Qwen2.5-7B` (`64 B`)** | Centered `TQ` / `E8` | **`7.067` WT2-8K (`s4`) · `61.7%` GSM8K · `86.5%` ARC** | **Beats both `5/5` `s0` PPLs · `100%` 32K NIAH/VT** |
| **Native `SmolLM2-1.7B` (`34 B`)** | Centered `TQ` / `E8` | **`10.065` WT2-8K (`s4`) · `10.960` (`s0`) · `29.0%` ARC** | **Beats both `5/5` `s0` PPLs (`-3.7..-5.8`) · `0/256` T3b** |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="EZ-Lattice Suite A ANNS and Suite B Cross-Architecture LLM KV Benchmarks" src="assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```bash
# 1. Master read-only audit (61 Lean thms + 24 neg + Z3/SymPy + v2.1 .ezkv scorecard + SHA256)
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python scripts/verify_all.py --check-clean-git

# 2. C++20 3-ISA 100,003-vector parity + header-only ezkv_v1.hpp RFC 6234 SHA-256 & hard negatives
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DEZ_LATTICE_BUILD_TESTS=ON -DEZ_LATTICE_BUILD_PYTHON=OFF
cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure

# 3. Python + cross-language Python<->C++20 .ezkv parity, lint & typecheck
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync ruff check . && uv run --no-sync pytest -q
```

## Documentation & Provenance

- **Architecture & Formal Proofs:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Ledoit–Wolf + metadata-exact EZ DP, v2.0 Honest-Kill Value ablation, whole-pair RoPE + `R_m·μ_k`, 4-language `.ezkv` v1 wire spec (`ezkv_codec.py`, `ezkv_v1.hpp`, `nvrtc_kv_v2.py`, `EzKvInterop.lean`), Split-Slab C++20 & 16 zero-spill `sm_89` kernels, 61 audited Lean 4.37.0 theorems (`46` in `Challenge.lean`), and 24/24 failing negative controls.
- **Benchmarks & Honest Boundaries:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Phase 0, Suite A CPU, Phase 2A & v2.0 native `sm_89`, `v2.1.0` `.ezkv` live 3-model scorecard, `v2.3.0` sparse-page `sm_89` & real-weight `Qwen2.5-7B-Instruct` `.ezkv` audit, Suite B, and centered-baseline ablations.
- **Monograph & Machine Index:** [`paper/ez_lattice_frontier.tex`](paper/ez_lattice_frontier.tex) · [Monograph PDF](https://jordanendres.com/papers/ez-lattice.pdf) · [Explorer](https://jordanendres.com/ez-lattice) · [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`SHA256SUMS.txt`](SHA256SUMS.txt) · Concept DOI [`10.5281/zenodo.25270857`](https://doi.org/10.5281/zenodo.25270857) (v2.0.0: `10.5281/zenodo.25325788` · v1.0.0: `10.5281/zenodo.25270858`).

<details>
<summary>BibTeX Citation (EZ-Lattice v2.3.0)</summary>

```bibtex
@software{endres2026ezlattice,
  author       = {Jordan D. Endres},
  title        = {EZ-Lattice v2.3.0: Anisotropic Spectral Decomposition, Certified Sparse-Page sm_89 KV Decode (T7), MaxSim+LITHE+KeyWi & 4-Language .ezkv v1},
  year         = {2026},
  month        = dec,
  version      = {2.3.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25270857},
  url          = {https://doi.org/10.5281/zenodo.25270857}
}
```

</details>

## Licensing & Attribution

- **Code** (`src/`, `include/`, `cuda/`, `python/`, `scripts/`, `bench/`, `tests/`): **MIT** ([LICENSE](LICENSE)). **Proofs & Data** (`proofs/`, `results/`): **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)). **Monograph** (`paper/`): **CC-BY-4.0** ([LICENSE-DOCS-CC-BY-4.0](LICENSE-DOCS-CC-BY-4.0)).
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* Developed with AI assistance (**Gemini 4 Neon xHigh**); all mathematical proofs (Lean 4.37.0, 5-kernel Palomar, Z3/SymPy), cross-ISA parity suites, and benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* Independent research by Jordan D. Endres; not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., or Springer Nature / Nature Portfolio.
