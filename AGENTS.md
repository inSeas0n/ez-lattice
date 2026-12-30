# ez-lattice — Agent Build & Verification Invariants
<!-- governance: audience=agent authority=normative lifecycle=current mutation=human-approved -->

- **Primary Verification:** Run `CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python scripts/verify_all.py --check-clean-git` before committing changes.
- **Lean Kernel Gate (`leanprover/lean4:v4.37.0`):** Pure `Init`-only (`0` Mathlib, `0 sorryAx`, `0 native_decide`, `0 grind`); `>= 61` audited theorems (`46` in `Challenge.lean`) across the 7 core proof modules (including `EzKvInterop.lean`, `MaxSimCertProof.lean`, and `CertifiedPageSkipProof.lean`) and all `24` negative controls in `proofs/lean/neg/` must exit `rc=1`.
- **4-Language `.ezkv` v1 & C++20 3-ISA Parity:** Keep `include/ez_lattice/ezkv_v1.hpp` (RFC 6234 SHA-256, 0 external deps) bit-exact with `src/ez_lattice/ezkv_codec.py`, `src/ez_lattice/nvrtc_kv_v2.py`, and `proofs/lean/EzKvInterop.lean`; pass `cpp_scalar`, `cpp_avx2`, `cpp_avx512` CTest and `tests/test_ezkv_cpp_parity.py`.
- **CUDA Zero-Include Wall:** `cuda/ez_lattice_sm89.cu` must contain zero `#include` directives and preserve `0` bit mismatches against C++20 scalar/AVX2/AVX-512.
- **Archival Checksums & Line Endings:** Keep tracked text files LF-only (`\n`) and regenerate `SHA256SUMS.txt` via `agy-verify.exe publish-audit --write-sha256sums --repo ez-lattice`.
- **Zenodo Archival Safety:** Preserve Concept DOI `10.5281/zenodo.25270857` and archival `v2.0.0` DOI `10.5281/zenodo.25325788`; never re-tag published releases.
- **Machine Index:** See `llms.txt` for epistemic tiers, exact paths, and DOI metadata.
