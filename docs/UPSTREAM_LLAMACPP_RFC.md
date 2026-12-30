# RFC: Integrating EZ-Lattice `.ezkv` v1 Algebraic KV-Cache Quantization into `llama.cpp` (`ggml-cpu` & `ggml-cuda`)

**Status:** Upstream Integration Proposal (`EZ-Lattice v2.1.0`) · **Target:** `ggml-org/llama.cpp` (`ggml-cpu` / `llama_kv_cache`) · **Dependencies:** Zero (`C++20` standard library only via single header [`include/ez_lattice/ezkv_v1.hpp`](../include/ez_lattice/ezkv_v1.hpp)).

---

## 1. Motivation & Design Constraints

Standard scalar KV-cache quantization (`q4_0` / `q8_0`) treats every coordinate of post-RoPE Key vectors uniformly. In real transformers (`Qwen2.5-7B`, `Qwen3-0.6B/14B`, `SmolLM2-1.7B`), Key spectra exhibit steep anisotropy (`r_eff = 1.0..22.2`) while rotary pairs `(j, j + D/2)` must remain coupled to preserve rotational invariance.

**EZ-Lattice `v2.1.0`** addresses this with zero model-weight mutations and zero external runtime dependencies:

1. **Whole-Pair RoPE-Invariant Key Allocation + Exact `R_m·μ_k` Separation:** Keeps rotary pairs `(r, r + D/2)` intact across mixed-rate algebraic bands (`Profile 1 = 64 B/tok/head = 8.00×` compression vs. FP16 `512 B` at `D=128`: `9 B` top-scalar + `13 B` `NV-E8` + `9 B` `E8Q` Keys, `33 B` on-chip FWHT + `NV-E8` + `UE5M3` Values; `Profile 2 = 96 B/tok/head = 5.33×`). Subtracts calibrated pre-RoPE mean `mu_k_pre` before quantization and restores `<q, R_{t-p} μ_k> = <R_{+p} q, R_t μ_k>` at zero KV-memory cost.
2. **Zero-Weight-Mutation Values:** Uniform on-chip FWHT + shift-covariant bijective `NV-E8` (`65,536` cosets, `0 B` learned codebook RAM) + 1-byte `UE5M3` scale per token.
3. **Zero-Matvec Pythagorean OOD Tail Guard:** Computes dropped-tail energy `‖z_tail‖₂² = ‖x‖₂² - ‖P_EZ x‖₂²` online in `O(D)` without storing `U_tail`; triggers an INT8 fallback whenever `‖z_tail‖₂² > τ_OOD` (`0/256` Theorem T3b ceiling violations on orthogonal spikes).
4. **Fail-Closed `.ezkv` v1 Wire Container:** Single portable binary calibration artifact (`64 B` little-endian header `EZKV1\0\0\0` + tensor-major `[L, Hkv]` payload with stride `4D + D/2 + 5` bytes + trailing `32 B` RFC 6234 `SHA-256`), bit-verified across Python, header-only C++20, CUDA `sm_89`, and Pure-Init Lean 4.37.0 (`EzKvInterop.lean` `T5a/T5b/T5c`, 5/5 Palomar kernels).

---

## 2. Exact Wire & Memory Contract for `llama.cpp`

### 2.1 Binary Calibration Artifact (`.ezkv` v1)

| Region | Size (Bytes) | Layout / Invariants |
| :--- | :---: | :--- |
| Header | `64` | `magic="EZKV1\0\0\0"`, `version=1`, `profile_id in {1,2}`, `num_layers > 0`, `num_kv_heads > 0`, `head_dim = 2p` (`1 <= p <= 256`), `sink_tokens`, `recency_tokens`, `flags`, `model_sha256_prefix[16]`, `reserved[8] == 0` |
| Payload | `L * Hkv * (4D + D/2 + 5)` | Contiguous `[L, Hkv]` arrays: `float32 mu_k_pre[D]` (finite), `uint8 perm_pairs[p]` (strict bijection on `0..p-1`), `uint8 top_pair_count <= p`, `float32 ood_cap_scale >= 0` (finite) |
| Integrity Trailer | `32` | `SHA-256(header || payload)` checked fail-closed before any allocation or kernel dispatch |

### 2.2 Canonical `D = 128` Token Block Budgets (Formally Proven in `EzKvInterop.lean` `T5a`)

| Profile | `profile_id` | Key Bytes (`top` / `NV-E8` / `E8Q`) | Value Bytes (`NV-E8` / `resid`) | Total / Tok / Head | Ratio vs. FP16 (`512 B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ezlattice2_64B`** | `1` | `31 B` (`9` / `13` / `9`) | `33 B` (`33` / `0`) | **`64 B`** | **`8.00×`** |
| **`ezlattice3_96B`** | `2` | `46 B` (`17` / `29` / `0`) | `50 B` (`33` / `17`) | **`96 B`** | **`5.33×`** |

---

## 3. Proposed `llama.cpp` Integration Surface (Opt-In, Zero External Deps)

1. **Build Flag:** Add opt-in CMake option `-DGGML_EZKV=ON` (default `OFF` for zero footprint on existing builds), vendoring only the self-contained header [`include/ez_lattice/ezkv_v1.hpp`](../include/ez_lattice/ezkv_v1.hpp) (~760 LOC, C++20, zero `#include` outside `<algorithm>`, `<array>`, `<cmath>`, `<cstddef>`, `<cstdint>`, `<cstring>`, `<limits>`, `<span>`, `<string>`, `<string_view>`, `<vector>`).
2. **CLI & Metadata Attachment:** Accept `--ezkv-calib <model.ezkv>` (or optional GGUF metadata tensor `ezkv.v1.blob`). On model load, call `ez_lattice::ezkv::parse_ezkv_v1(...)` and assert exact match against `(n_layer, n_head_kv, n_embd_head_k)` and `ezkv_profile_budget(...)`. Reject any corrupt SHA-256, non-bijective `perm_pairs`, non-finite float, or geometry mismatch fail-closed before inference begins.
3. **KV Append Hook (`ggml-cpu` reference path):**
   - For each `(layer, kv_head)` token pre-RoPE key `k_in[0..D-1]`:
     1. Compute centered key `k_c[d] = k_in[d] - mu_k_pre[d]`.
     2. Permute via expanded whole-pair RoPE bijection `dim_perm[2j] = perm_pairs[j]`, `dim_perm[2j+1] = perm_pairs[j] + p`.
     3. Compute Pythagorean tail guard energy `tail_energy = max(0, ‖k_c‖₂² - ‖k_kept‖₂²)` where `k_kept` covers the retained high-energy pairs; flag OOD fallback when `sqrt(tail_energy) > ood_cap_scale`.
     4. Quantize Keys into `31 B` (`Profile 1`) or `46 B` (`Profile 2`) and Values into on-chip FWHT + `NV-E8` + `UE5M3` (`33 B` / `50 B`).
4. **Reference Smoke Adapter & Parity Gate:** See [`examples/ggml_kv_adapter_smoke.cpp`](../examples/ggml_kv_adapter_smoke.cpp) and [`tests/test_upstream_adapter_parity.py`](../tests/test_upstream_adapter_parity.py), which compile cleanly under MSVC `/W4 /std:c++20 /fp:precise` and GCC/Clang `-Wall -Wextra -Wpedantic`, confirming bit-exact `.ezkv` parse, `dim_perm` expansion, centering/OOD parity (`max_abs_err <= 1e-6`), and `3/3` fail-closed negative-control rejections.

---

## 4. Formal Verification & Provenance Receipts

- **Lean 4.37.0 Pure-`Init` Tower (`46` audited theorems, `0` Mathlib, `0` `sorryAx`, `5/5` Palomar kernels):** [`proofs/lean/EzKvInterop.lean`](../proofs/lean/EzKvInterop.lean), [`proofs/lean/FusedBasisSafety.lean`](../proofs/lean/FusedBasisSafety.lean), [`proofs/lean/MetricValueFolding.lean`](../proofs/lean/MetricValueFolding.lean).
- **Cross-Language Parity Suite:** [`tests/test_ezkv_cpp_parity.py`](../tests/test_ezkv_cpp_parity.py) + [`tests/test_upstream_adapter_parity.py`](../tests/test_upstream_adapter_parity.py) + [`tests/test_ezkv_codec.py`](../tests/test_ezkv_codec.py).
- **License & Attribution:** Code MIT, formal proofs/data CC0-1.0, docs CC-BY-4.0. Independent research by Jordan D. Endres (`@inSeas0n`, ORCID `0009-0007-1081-324X`).
