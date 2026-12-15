"""Strictly read-only dataset loaders for EZ-Lattice benchmarks.

Never modifies any external repository, SQLite WAL file, or HuggingFace cache.
SQLite files are copied into a TemporaryDirectory before `?mode=ro` access so
Windows `-shm` mtimes on external Hippo indexes are never touched.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONE_DATA_ROOT = Path(r"C:\Antigravity\Cone-RaBitQ\data")
HIPPO_LOCAL_ROOT = Path(os.environ.get("LOCALAPPDATA", "")) / "hippo"


@dataclass
class ANNSBundle:
    """In-memory ANNS dataset slice with optional IVF centroids/assignments & queries."""

    name: str
    metric: str
    dim: int
    base: np.ndarray  # (N, D) float32
    queries: np.ndarray | None = None  # (Nq, D) float32
    centroids: np.ndarray | None = None  # (K, D) float32
    assign: np.ndarray | None = None  # (N,) uint32
    gt: np.ndarray | None = None  # (Nq, Kgt) uint32


def load_cone_dataset(
    name: str,
    max_base: int | None = None,
    load_ivf: bool = True,
) -> ANNSBundle:
    """Read-only mmap loader for gist_1000k, openai1536_100k, or t2i_200k."""
    d_dir = CONE_DATA_ROOT / name
    meta = json.loads((d_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = int(meta["n_points"])
    n_q = int(meta["n_queries"])
    dim = int(meta["dim"])
    n_c = int(meta["n_clusters"])
    gt_k = int(meta["gt_k"])

    base_mm = np.memmap(d_dir / "base.f32", dtype=np.float32, mode="r", shape=(n_total, dim))
    n_use = n_total if max_base is None else min(n_total, max_base)
    base = np.array(base_mm[:n_use], dtype=np.float32, copy=True)

    queries = np.array(
        np.memmap(d_dir / "query.f32", dtype=np.float32, mode="r", shape=(n_q, dim)),
        dtype=np.float32,
        copy=True,
    )
    gt = np.array(
        np.memmap(d_dir / "gt.u32", dtype=np.uint32, mode="r", shape=(n_q, gt_k)),
        dtype=np.uint32,
        copy=True,
    )
    centroids = None
    assign = None
    if load_ivf:
        centroids = np.array(
            np.memmap(d_dir / "centroids.f32", dtype=np.float32, mode="r", shape=(n_c, dim)),
            dtype=np.float32,
            copy=True,
        )
        assign_mm = np.memmap(d_dir / "assign.u32", dtype=np.uint32, mode="r", shape=(n_total,))
        assign = np.array(assign_mm[:n_use], dtype=np.uint32, copy=True)

    return ANNSBundle(
        name=name,
        metric=str(meta["metric"]),
        dim=dim,
        base=base,
        queries=queries,
        centroids=centroids,
        assign=assign,
        gt=gt,
    )


def load_hippo_embeddings(
    index_name: str = "ai-papers-rag.sqlite",
    max_vectors: int = 19624,
) -> ANNSBundle:
    """Zero-write read-only snapshot loader for local Hippo embeddinggemma-2 768d vectors."""
    src = HIPPO_LOCAL_ROOT / "indexes" / index_name
    if not src.exists():
        raise FileNotFoundError(f"Hippo index not found: {src}")

    with tempfile.TemporaryDirectory(prefix="ez_hippo_ro_") as td:
        dst = Path(td) / "index.sqlite"
        shutil.copy2(src, dst)
        for suffix in ("-wal", "-shm"):
            side = Path(f"{src}{suffix}")
            if side.exists():
                shutil.copy2(side, Path(f"{dst}{suffix}"))
        with contextlib.closing(sqlite3.connect(f"file:{dst}?mode=ro", uri=True)) as con:
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
            dim = int(meta.get("dimensions", "768"))
            dtype_str = meta.get("vector_dtype", "float16")
            dt = np.float16 if dtype_str == "float16" else np.float32
            rows = con.execute(
                "SELECT vector FROM chunks ORDER BY id ASC LIMIT ?", (int(max_vectors),)
            ).fetchall()
    vecs = np.vstack([np.frombuffer(r[0], dtype=dt).astype(np.float32) for r in rows])
    if vecs.shape[1] != dim:
        raise RuntimeError(f"Expected dim {dim}, got {vecs.shape[1]}")

    # Optionally load cached real Hippo queries (zero-write snapshot)
    q_arr: np.ndarray | None = None
    q_src = HIPPO_LOCAL_ROOT / "cache" / "query-embed-v1.sqlite"
    if q_src.exists():
        with tempfile.TemporaryDirectory(prefix="ez_hippo_q_") as td:
            q_dst = Path(td) / "q.sqlite"
            shutil.copy2(q_src, q_dst)
            for suffix in ("-wal", "-shm"):
                side = Path(f"{q_src}{suffix}")
                if side.exists():
                    shutil.copy2(side, Path(f"{q_dst}{suffix}"))
            with contextlib.closing(sqlite3.connect(f"file:{q_dst}?mode=ro", uri=True)) as qcon:
                tbls = [
                    r[0]
                    for r in qcon.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                ]
                for tbl in tbls:
                    cols = [c[1] for c in qcon.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                    vec_col = next((c for c in cols if "vec" in c or "emb" in c), None)
                    if (
                        vec_col is not None
                        and tbl.replace("_", "").isalnum()
                        and vec_col.replace("_", "").isalnum()
                    ):
                        qrows = qcon.execute(
                            f'SELECT "{vec_col}" FROM "{tbl}" LIMIT 1000'  # noqa: S608
                        ).fetchall()
                        parsed = []
                        for (blob,) in qrows:
                            if isinstance(blob, (bytes, bytearray)):
                                if len(blob) == dim * 2:
                                    parsed.append(
                                        np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                                    )
                                elif len(blob) == dim * 4:
                                    parsed.append(np.frombuffer(blob, dtype=np.float32).copy())
                        if parsed:
                            q_arr = np.vstack(parsed)
                            break

    return ANNSBundle(
        name=f"hippo_{index_name.removesuffix('.sqlite')}",
        metric="cosine",
        dim=dim,
        base=vecs,
        queries=q_arr,
    )


@dataclass
class MultiVectorDocSet:
    """Real multi-vector ColBERT/MaxSim document token embeddings."""

    name: str
    dim: int
    doc_keys: list[str]
    doc_tokens: list[np.ndarray]  # Each element shape (n_tok, dim) float32


def load_cold_maxsim_docs(
    filename: str = "cold_maxsim_ai-papers-rag.bin",
    max_docs: int = 1200,
) -> MultiVectorDocSet:
    """Read-only loader for real CMX8 multi-vector ColBERT token embeddings on disk."""
    path = HIPPO_LOCAL_ROOT / "indexes" / filename
    if not path.exists():
        raise FileNotFoundError(f"CMX8 file not found: {path}")

    doc_keys: list[str] = []
    doc_tokens: list[np.ndarray] = []
    with path.open("rb") as f:
        hdr = f.read(48)
        magic, version, dims, doc_count, _page_sz, _flags, toc_off, _toc_b, _data_off = (
            struct.unpack("<4sIIIIIQQQ", hdr)
        )
        if magic != b"CMX8" or version != 1:
            raise ValueError(f"Unexpected CMX8 header: magic={magic!r}, version={version}")
        f.seek(toc_off)
        n_read = min(doc_count, max_docs)
        entries: list[tuple[int, int, int, int, str]] = []
        for _ in range(n_read):
            p_off, p_bytes, n_tok, d_e, k_len, k_pad = struct.unpack("<QQIIII", f.read(32))
            k_raw = f.read(k_pad)
            key = k_raw[:k_len].decode("utf-8", errors="replace")
            entries.append((p_off, p_bytes, n_tok, d_e, key))
        for p_off, _p_bytes, n_tok, d_e, key in entries:
            if n_tok <= 0:
                continue
            f.seek(p_off)
            rec_magic, r_tok, r_dim, _q_pad = struct.unpack("<4sIII", f.read(16))
            if rec_magic != b"CMX8" or r_tok != n_tok or r_dim != d_e:
                continue
            scales = np.frombuffer(f.read(4 * n_tok), dtype=np.float32).copy()
            q_i8 = np.frombuffer(f.read(n_tok * d_e), dtype=np.int8).reshape(n_tok, d_e)
            toks = (q_i8.astype(np.float32) / 127.0) * scales[:, None]
            # L2-normalize tokens (standard ColBERT convention)
            norms = np.linalg.norm(toks, axis=1, keepdims=True)
            toks = toks / np.maximum(norms, 1e-8)
            doc_keys.append(key)
            doc_tokens.append(toks)

    return MultiVectorDocSet(
        name=filename.removesuffix(".bin"),
        dim=int(dims),
        doc_keys=doc_keys,
        doc_tokens=doc_tokens,
    )


def compute_ivf_residuals(
    base: np.ndarray,
    centroids: np.ndarray | None,
    assign: np.ndarray | None,
    n_clusters: int = 64,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (residuals, centroids, assign); computes deterministic spherical k-means if needed."""
    if centroids is not None and assign is not None:
        return (base - centroids[assign]).astype(np.float32), centroids, assign

    rng = np.random.default_rng(seed)
    n, _d = base.shape
    k = min(n_clusters, max(2, n // 32))
    init_idx = rng.choice(n, size=k, replace=False)
    c = base[init_idx].astype(np.float64).copy()
    x64 = base.astype(np.float64)
    a = np.zeros(n, dtype=np.uint32)
    for _ in range(10):
        # Fast chunked L2 assignment
        c_norm2 = np.sum(c * c, axis=1)[None, :]
        dots = x64 @ c.T
        a = np.argmin(c_norm2 - 2.0 * dots, axis=1).astype(np.uint32)
        for j in range(k):
            mask = a == j
            if np.any(mask):
                c[j] = np.mean(x64[mask], axis=0)
    c32 = c.astype(np.float32)
    return (base - c32[a]).astype(np.float32), c32, a
