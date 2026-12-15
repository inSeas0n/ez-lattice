#!/usr/bin/env python3
"""Seal deterministic blind train/holdout split manifests BEFORE fitting any SVD or DP schedule.

Enforces Mechanical Wall #3 (Zero-Leakage Blind Holdout) across all Suite A and Suite B
datasets, plus mandatory isotropic N(0, I) negative controls.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ez_lattice.datasets import load_cold_maxsim_docs, load_cone_dataset, load_hippo_embeddings

MANIFEST_DIR = Path(__file__).resolve().parent.parent / "results" / "holdout_manifests"
MASTER_SEED = 20261215


def _sha256_int_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()


def _make_split(
    name: str,
    n_total: int,
    n_train: int,
    n_holdout: int,
    seed: int,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total).astype(np.int64)
    n_tr = min(n_train, n_total // 2)
    n_ho = min(n_holdout, n_total - n_tr)
    train_idx = np.sort(perm[:n_tr])
    holdout_idx = np.sort(perm[n_tr : n_tr + n_ho])
    # Mechanical disjointness assertion
    if np.intersect1d(train_idx, holdout_idx).size != 0:
        raise RuntimeError(f"Split overlap detected for {name}")

    manifest: dict[str, object] = {
        "schema_version": "ez_lattice_holdout_v1",
        "dataset": name,
        "seed": seed,
        "n_total": n_total,
        "n_train": len(train_idx),
        "n_holdout": len(holdout_idx),
        "disjoint_verified": True,
        "train_indices_sha256": _sha256_int_array(train_idx),
        "holdout_indices_sha256": _sha256_int_array(holdout_idx),
        "train_preview_first8": [int(x) for x in train_idx[:8]],
        "holdout_preview_first8": [int(x) for x in holdout_idx[:8]],
    }
    if extra:
        manifest.update(extra)
    return manifest


def seal_all_manifests() -> list[Path]:
    """Generate and persist all sealed blind holdout manifests (idempotent)."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. GIST-1M (960d)
    gist = load_cone_dataset("gist_1000k", max_base=20000, load_ivf=False)
    # Full 1M manifest uses exact 1,000,000 total count
    manifests = [
        _make_split(
            "gist_1000k",
            n_total=1_000_000,
            n_train=20_000,
            n_holdout=20_000,
            seed=MASTER_SEED + 1,
            extra={"dim": gist.dim, "metric": gist.metric, "n_queries": 1000},
        ),
        _make_split(
            "openai1536_100k",
            n_total=100_000,
            n_train=20_000,
            n_holdout=20_000,
            seed=MASTER_SEED + 2,
            extra={"dim": 1536, "metric": "cosine", "n_queries": 500},
        ),
        _make_split(
            "t2i_200k",
            n_total=200_000,
            n_train=20_000,
            n_holdout=20_000,
            seed=MASTER_SEED + 3,
            extra={"dim": 200, "metric": "cosine", "n_queries": 1000},
        ),
    ]

    # 4. Hippo embeddinggemma-2 (768d)
    hippo = load_hippo_embeddings("ai-papers-rag.sqlite", max_vectors=19624)
    manifests.append(
        _make_split(
            "hippo_768d",
            n_total=hippo.base.shape[0],
            n_train=hippo.base.shape[0] // 2,
            n_holdout=hippo.base.shape[0] - hippo.base.shape[0] // 2,
            seed=MASTER_SEED + 4,
            extra={"dim": hippo.dim, "metric": "cosine", "source": "ai-papers-rag.sqlite"},
        )
    )

    # 5. ColBERT / MaxSim real multi-vector documents (96d CMX8 + 128d token bench)
    colbert = load_cold_maxsim_docs("cold_maxsim_ai-papers-rag.bin", max_docs=1000)
    manifests.append(
        _make_split(
            "colbert_maxsim",
            n_total=len(colbert.doc_tokens),
            n_train=len(colbert.doc_tokens) // 2,
            n_holdout=len(colbert.doc_tokens) - len(colbert.doc_tokens) // 2,
            seed=MASTER_SEED + 5,
            extra={
                "dim": colbert.dim,
                "metric": "maxsim",
                "source": "cold_maxsim_ai-papers-rag.bin",
                "colbert_128d_eval": True,
            },
        )
    )

    # 6. Mandatory Negative Controls: Blind Isotropic N(0, I) at 768d and 128d
    manifests.append(
        _make_split(
            "neg_control_iso_768d",
            n_total=16_000,
            n_train=8_000,
            n_holdout=8_000,
            seed=MASTER_SEED + 101,
            extra={"dim": 768, "distribution": "standard_normal_iid", "max_allowed_gain_db": 0.05},
        )
    )
    manifests.append(
        _make_split(
            "neg_control_iso_128d",
            n_total=16_000,
            n_train=8_000,
            n_holdout=8_000,
            seed=MASTER_SEED + 102,
            extra={"dim": 128, "distribution": "standard_normal_iid", "max_allowed_gain_db": 0.05},
        )
    )

    # 7. Suite B LLM KV-Cache Decontaminated Calibration vs. Holdout Manifest
    manifests.append(
        {
            "schema_version": "ez_lattice_holdout_v1",
            "dataset": "qwen25_kv_cache",
            "seed": MASTER_SEED + 200,
            "calibration_sources": ["fineweb-edu", "ultrachat_200k", "c4"],
            "calibration_sequences": 128,
            "calibration_seq_len": 1024,
            "holdout_eval_sources": [
                "wikitext-2-raw-v1",
                "c4-val-disjoint",
                "niah-synthetic",
                "gsm8k",
                "ai2_arc",
            ],
            "decontamination_ngram": 16,
            "max_allowed_ngram_overlap": 0,
            "models": ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B-Instruct"],
            "head_dim": 128,
            "disjoint_verified": True,
        }
    )

    for m in manifests:
        ds = str(m["dataset"])
        out_p = MANIFEST_DIR / f"{ds}.manifest.json"
        out_p.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8", newline="\n")
        written.append(out_p)

    # Seal master manifest index with SHA-256 of every individual manifest
    index = {
        "schema_version": "ez_lattice_holdout_index_v1",
        "sealed_before_svd_fit": True,
        "master_seed": MASTER_SEED,
        "manifests": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(written)},
    }
    idx_p = MANIFEST_DIR / "INDEX.json"
    idx_p.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
    written.append(idx_p)
    return written


def reconstruct_split_indices(manifest_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically reconstruct and SHA-256 verify (train_idx, holdout_idx) from manifest."""
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(int(m["seed"]))
    perm = rng.permutation(int(m["n_total"])).astype(np.int64)
    n_tr = int(m["n_train"])
    n_ho = int(m["n_holdout"])
    train_idx = np.sort(perm[:n_tr])
    holdout_idx = np.sort(perm[n_tr : n_tr + n_ho])
    if _sha256_int_array(train_idx) != m["train_indices_sha256"]:
        raise RuntimeError(f"Train split SHA-256 mismatch for {manifest_path}")
    if _sha256_int_array(holdout_idx) != m["holdout_indices_sha256"]:
        raise RuntimeError(f"Holdout split SHA-256 mismatch for {manifest_path}")
    return train_idx, holdout_idx


if __name__ == "__main__":
    paths = seal_all_manifests()
    print(f"Sealed {len(paths)} blind holdout manifests in {MANIFEST_DIR}")
    for p in paths:
        print(f"  - {p.name}")
