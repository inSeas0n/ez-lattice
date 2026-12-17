# ez-lattice — Agent Build & Verification Invariants
<!-- governance: audience=agent authority=normative lifecycle=current mutation=human-approved -->

- **Primary Verification:** Run `CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python scripts/verify_all.py --check-clean-git` before committing changes.
- **Lean Kernel Gate (`leanprover/lean4:v4.37.0`):** Pure `Init`-only (`0` Mathlib, `0 sorryAx`, `0 native_decide`, `0 grind`); all `16` negative controls in `proofs/lean/neg/` must exit `rc=1`.
- **CUDA Zero-Include Wall:** `cuda/ez_lattice_sm89.cu` must contain zero `#include` directives and preserve `0` bit mismatches against C++20 scalar/AVX2/AVX-512.
- **Archival Checksums & Line Endings:** Keep tracked text files LF-only (`\n`) and regenerate `SHA256SUMS.txt` via `agy-verify.exe publish-audit --write-sha256sums --repo ez-lattice`.
- **Zenodo Archival Safety:** Commit README/docs/SVG polish to `main` only; never mint a new release tag unless shipping a versioned scientific or code release.
- **Machine Index:** See `llms.txt` for epistemic tiers, exact paths, and DOI metadata.
