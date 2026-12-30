"""Zero-copy Python ctypes bridge for EZ-Lattice v2.2 Certified MaxSim + LITHE + KeyWi24 C ABI."""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

EZ_MAXSIM_V2_ABI_VERSION = 1

HEAD_DIM = 128
HALF_DIM = 64
PAIRS12 = 12
META_BYTES_24 = 17
NO_CENTROID = 0xFFFF

DEFAULT_SIGN_IN_MASK = 0x5A3C96F12D4B8E17
DEFAULT_SIGN_OUT_MASK = 0xC3A51E8769D24B0F

EZ_MAXSIM_OK = 0
EZ_MAXSIM_ERR_NULL_PTR = -1
EZ_MAXSIM_ERR_INVALID_DIM = -2
EZ_MAXSIM_ERR_INVALID_TOPK = -3
EZ_MAXSIM_ERR_INVALID_OFFSETS = -4
EZ_MAXSIM_ERR_INVALID_PAIRS = -5
EZ_MAXSIM_ERR_INVALID_GAMMA = -6
EZ_MAXSIM_ERR_CENTROID_MISMATCH = -7
EZ_MAXSIM_ERR_CENTROID_OOB = -8
EZ_MAXSIM_ERR_OVERFLOW = -9
EZ_MAXSIM_ERR_INTERNAL = -10
EZ_MAXSIM_ERR_OVERLAP = -11

ERROR_MESSAGES: dict[int, str] = {
    EZ_MAXSIM_OK: "OK",
    EZ_MAXSIM_ERR_NULL_PTR: "Null required pointer passed to C ABI",
    EZ_MAXSIM_ERR_INVALID_DIM: "Invalid zero dimension (n_q, n_docs, n_vecs, or total_tokens == 0)",
    EZ_MAXSIM_ERR_INVALID_TOPK: "Invalid top_k (must satisfy 1 <= top_k <= n_docs)",
    EZ_MAXSIM_ERR_INVALID_OFFSETS: "Invalid doc_offsets (must start at 0 and be strictly increasing)",
    EZ_MAXSIM_ERR_INVALID_PAIRS: "Invalid pair_idx12 (entries must be 12 unique values in 0..63)",
    EZ_MAXSIM_ERR_INVALID_GAMMA: "Invalid gamma_d_guard (must be finite and >= 0.0)",
    EZ_MAXSIM_ERR_CENTROID_MISMATCH: "Mismatched centroids / n_centroids / doc_centroid_ids",
    EZ_MAXSIM_ERR_CENTROID_OOB: "Out-of-range centroid id in doc_centroid_ids",
    EZ_MAXSIM_ERR_OVERFLOW: "Size or index overflow in C ABI arguments",
    EZ_MAXSIM_ERR_INTERNAL: "Internal C ABI error",
    EZ_MAXSIM_ERR_OVERLAP: "Aliased or partially overlapping output buffer passed to C ABI",
}


class MaxSimV2ABIError(RuntimeError):
    """Error returned by the EZ-Lattice MaxSim v2 C ABI."""

    def __init__(self, operation: str, code: int, detail: str | None = None) -> None:
        msg = detail or ERROR_MESSAGES.get(code, f"Unknown error code {code}")
        super().__init__(f"{operation} failed (code={code}): {msg}")
        self.operation = operation
        self.code = code


class EzMaxSimV2Stats(ctypes.Structure):
    """ctypes mirror of C ABI `EzMaxSimV2Stats` (72 bytes, natural 8-byte alignment)."""

    _fields_ = (
        ("n_docs", ctypes.c_uint64),
        ("n_docs_coarse_exited", ctypes.c_uint64),
        ("n_docs_keywi_exited", ctypes.c_uint64),
        ("n_docs_mid_exited", ctypes.c_uint64),
        ("n_docs_fully_scored", ctypes.c_uint64),
        ("total_token_pairs", ctypes.c_uint64),
        ("tokens_evaluated", ctypes.c_uint64),
        ("tokens_pruned", ctypes.c_uint64),
        ("had_fail_closed", ctypes.c_int32),
        ("used_avx512", ctypes.c_int32),
    )

    @property
    def token_skip_rate(self) -> float:
        total = int(self.total_token_pairs)
        return (int(self.tokens_pruned) / total) if total > 0 else 0.0

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "n_docs": int(self.n_docs),
            "n_docs_coarse_exited": int(self.n_docs_coarse_exited),
            "n_docs_keywi_exited": int(self.n_docs_keywi_exited),
            "n_docs_mid_exited": int(self.n_docs_mid_exited),
            "n_docs_fully_scored": int(self.n_docs_fully_scored),
            "total_token_pairs": int(self.total_token_pairs),
            "tokens_evaluated": int(self.tokens_evaluated),
            "tokens_pruned": int(self.tokens_pruned),
            "token_skip_rate": self.token_skip_rate,
            "had_fail_closed": bool(self.had_fail_closed),
            "used_avx512": bool(self.used_avx512),
        }


if ctypes.sizeof(EzMaxSimV2Stats) != 72:
    raise RuntimeError(f"EzMaxSimV2Stats ABI size mismatch: {ctypes.sizeof(EzMaxSimV2Stats)} != 72")


def default_dll_path(*, scalar: bool = False) -> Path:
    """Return the default build path for the AVX-512 (or scalar) MaxSim v2 shared library."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    stem = "ez_lattice_maxsim_v2_scalar" if scalar else "ez_lattice_maxsim_v2_avx512"
    return repo_root / "build" / f"{stem}{ext}"


def _require_array(
    arr: Any,
    *,
    name: str,
    dtype: np.dtype[Any],
    ndim: int,
    last_dim: int | None = None,
    writable: bool = False,
) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got ndim={arr.ndim} (shape={arr.shape})")
    if last_dim is not None and arr.shape[-1] != last_dim:
        raise ValueError(f"{name} must have shape[-1]={last_dim}, got shape={arr.shape}")
    if not arr.flags["C_CONTIGUOUS"]:
        raise ValueError(f"{name} must be C-contiguous (zero-copy FFI rejects strided arrays)")
    if writable and not arr.flags["WRITEABLE"]:
        raise ValueError(f"{name} must be writeable")
    return arr


def _validate_pair_idx12(pair_idx12: np.ndarray) -> np.ndarray:
    arr = _require_array(pair_idx12, name="pair_idx12", dtype=np.dtype(np.uint8), ndim=1)
    if arr.shape != (PAIRS12,):
        raise ValueError(f"pair_idx12 must have shape ({PAIRS12},), got {arr.shape}")
    if np.any(arr >= HALF_DIM):
        raise ValueError(
            f"pair_idx12 entries must be in 0..{HALF_DIM - 1}, got max={int(arr.max())}"
        )
    if np.unique(arr).size != PAIRS12:
        raise ValueError("pair_idx12 entries must be 12 unique indices")
    return arr


def _validate_doc_offsets(doc_offsets: np.ndarray, total_tokens: int) -> int:
    arr = _require_array(doc_offsets, name="doc_offsets", dtype=np.dtype(np.uint64), ndim=1)
    if arr.shape[0] < 2:
        raise ValueError(f"doc_offsets must have length >= 2 (n_docs >= 1), got {arr.shape}")
    if int(arr[0]) != 0:
        raise ValueError(f"doc_offsets[0] must be 0, got {int(arr[0])}")
    if not bool(np.all(arr[1:] > arr[:-1])):
        raise ValueError("doc_offsets must be strictly increasing with no empty documents")
    if int(arr[-1]) != total_tokens:
        raise ValueError(
            f"doc_offsets[-1] ({int(arr[-1])}) must equal doc_tokens.shape[0] ({total_tokens})"
        )
    return int(arr.shape[0] - 1)


def _check_u64_mask(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or value > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{name} must fit in uint64, got {value}")
    return value


def _validate_gamma_d_guard(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(
            f"gamma_d_guard must be a real finite number (not bool/str), got {type(value).__name__}"
        )
    gamma_val = float(value)
    if not math.isfinite(gamma_val) or gamma_val < 0.0:
        raise ValueError(f"gamma_d_guard must be finite and >= 0.0, got {value!r}")
    c_val = float(ctypes.c_float(gamma_val).value)
    if not math.isfinite(c_val) or c_val < 0.0:
        raise ValueError(f"gamma_d_guard overflows float32 range, got {value!r}")
    return c_val


class MaxSimV2Bridge:
    """Zero-copy ctypes wrapper around `ez_lattice_maxsim_v2_{avx512,scalar}.dll`."""

    def __init__(self, dll_path: str | Path | None = None) -> None:
        path = Path(dll_path) if dll_path is not None else default_dll_path(scalar=False)
        if not path.is_file():
            raise FileNotFoundError(f"MaxSim v2 DLL not found: {path}")
        self.dll_path = path
        self.lib = ctypes.CDLL(str(path))
        self._bind_signatures()

        version = int(self.lib.ez_maxsim_v2_abi_version())
        if version != EZ_MAXSIM_V2_ABI_VERSION:
            raise MaxSimV2ABIError(
                "ez_maxsim_v2_abi_version",
                EZ_MAXSIM_ERR_INTERNAL,
                f"Expected ABI version {EZ_MAXSIM_V2_ABI_VERSION}, got {version}",
            )
        self.abi_version = version
        self.has_avx512 = bool(int(self.lib.ez_maxsim_v2_has_avx512()))

    def _bind_signatures(self) -> None:
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_stats_p = ctypes.POINTER(EzMaxSimV2Stats)

        self.lib.ez_maxsim_v2_abi_version.argtypes = []
        self.lib.ez_maxsim_v2_abi_version.restype = ctypes.c_int32

        self.lib.ez_maxsim_v2_has_avx512.argtypes = []
        self.lib.ez_maxsim_v2_has_avx512.restype = ctypes.c_int32

        self.lib.ez_maxsim_v2_fwht128_lithe_f32.argtypes = [
            c_f32_p,
            c_f32_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int32,
        ]
        self.lib.ez_maxsim_v2_fwht128_lithe_f32.restype = ctypes.c_int32

        self.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24.argtypes = [
            c_f32_p,
            c_f32_p,
            ctypes.c_uint64,
            c_u8_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            c_u8_p,
            c_f32_p,
            ctypes.c_int32,
        ]
        self.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24.restype = ctypes.c_int32

        self.lib.ez_maxsim_v2_rank_topk_lithe.argtypes = [
            c_f32_p,
            ctypes.c_uint64,
            c_f32_p,
            c_u8_p,
            c_u64_p,
            ctypes.c_uint64,
            c_u8_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            c_f32_p,
            ctypes.c_uint64,
            c_u16_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            c_u32_p,
            c_f64_p,
            c_stats_p,
        ]
        self.lib.ez_maxsim_v2_rank_topk_lithe.restype = ctypes.c_int32

        self.lib.ez_maxsim_v2_rank_topk_exhaustive_f64.argtypes = [
            c_f32_p,
            ctypes.c_uint64,
            c_f32_p,
            c_u64_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int32,
            c_u32_p,
            c_f64_p,
        ]
        self.lib.ez_maxsim_v2_rank_topk_exhaustive_f64.restype = ctypes.c_int32

    def fwht128_lithe(
        self,
        vecs: np.ndarray,
        *,
        sign_in_mask: int = DEFAULT_SIGN_IN_MASK,
        sign_out_mask: int = DEFAULT_SIGN_OUT_MASK,
        out: np.ndarray | None = None,
        force_scalar: bool = False,
    ) -> np.ndarray:
        """Apply zero-basis 128-point LITHE Twin-Hadamard FWHT zero-copy to `(N, 128)` float32."""
        in_arr = _require_array(
            vecs, name="vecs", dtype=np.dtype(np.float32), ndim=2, last_dim=HEAD_DIM
        )
        n_vecs = int(in_arr.shape[0])
        if n_vecs <= 0:
            raise ValueError("vecs must have shape[0] >= 1")
        s_in = _check_u64_mask(sign_in_mask, "sign_in_mask")
        s_out = _check_u64_mask(sign_out_mask, "sign_out_mask")

        if out is None:
            out_arr = np.empty_like(in_arr)
        else:
            out_arr = _require_array(
                out,
                name="out",
                dtype=np.dtype(np.float32),
                ndim=2,
                last_dim=HEAD_DIM,
                writable=True,
            )
            if out_arr.shape != in_arr.shape:
                raise ValueError(f"out shape {out_arr.shape} must match vecs shape {in_arr.shape}")
            exact_inplace = (
                in_arr.ctypes.data == out_arr.ctypes.data and in_arr.nbytes == out_arr.nbytes
            )
            if not exact_inplace and np.shares_memory(in_arr, out_arr):
                raise ValueError(
                    "out partially overlaps vecs; pass disjoint buffers or exact in-place out=vecs"
                )

        rc = int(
            self.lib.ez_maxsim_v2_fwht128_lithe_f32(
                in_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint64(n_vecs),
                ctypes.c_uint64(s_in),
                ctypes.c_uint64(s_out),
                ctypes.c_int32(1 if force_scalar else 0),
            )
        )
        if rc != EZ_MAXSIM_OK:
            raise MaxSimV2ABIError("ez_maxsim_v2_fwht128_lithe_f32", rc)
        return out_arr

    def quantize_corpus_keywi24(
        self,
        doc_tokens: np.ndarray,
        pair_idx12: np.ndarray,
        *,
        approx_tokens: np.ndarray | None = None,
        sign_in_mask: int = DEFAULT_SIGN_IN_MASK,
        sign_out_mask: int = DEFAULT_SIGN_OUT_MASK,
        out_metas: np.ndarray | None = None,
        force_scalar: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Quantize `(T, 128)` float32 document tokens into 17-byte `KeyWiMeta24` certificates."""
        tok_arr = _require_array(
            doc_tokens, name="doc_tokens", dtype=np.dtype(np.float32), ndim=2, last_dim=HEAD_DIM
        )
        total_tokens = int(tok_arr.shape[0])
        if total_tokens <= 0:
            raise ValueError("doc_tokens must have shape[0] >= 1")
        pairs_arr = _validate_pair_idx12(pair_idx12)
        s_in = _check_u64_mask(sign_in_mask, "sign_in_mask")
        s_out = _check_u64_mask(sign_out_mask, "sign_out_mask")

        if approx_tokens is not None:
            approx_arr: np.ndarray | None = _require_array(
                approx_tokens,
                name="approx_tokens",
                dtype=np.dtype(np.float32),
                ndim=2,
                last_dim=HEAD_DIM,
            )
            if approx_arr.shape != tok_arr.shape:
                raise ValueError(
                    f"approx_tokens shape {approx_arr.shape} must match doc_tokens {tok_arr.shape}"
                )
            approx_ptr = approx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            approx_arr = None
            approx_ptr = ctypes.POINTER(ctypes.c_float)()

        if out_metas is None:
            metas_arr = np.empty((total_tokens, META_BYTES_24), dtype=np.uint8)
        else:
            metas_arr = _require_array(
                out_metas,
                name="out_metas",
                dtype=np.dtype(np.uint8),
                ndim=2,
                last_dim=META_BYTES_24,
                writable=True,
            )
            if metas_arr.shape != (total_tokens, META_BYTES_24):
                raise ValueError(
                    f"out_metas shape {metas_arr.shape} must be ({total_tokens}, {META_BYTES_24})"
                )
            for in_name, in_buf in (
                ("doc_tokens", tok_arr),
                ("pair_idx12", pairs_arr),
                ("approx_tokens", approx_arr),
            ):
                if in_buf is not None and np.shares_memory(metas_arr, in_buf):
                    raise ValueError(f"out_metas must not overlap input {in_name}")

        gamma_out = ctypes.c_float(0.0)
        rc = int(
            self.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24(
                tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                approx_ptr,
                ctypes.c_uint64(total_tokens),
                pairs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(s_in),
                ctypes.c_uint64(s_out),
                metas_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(gamma_out),
                ctypes.c_int32(1 if force_scalar else 0),
            )
        )
        if rc != EZ_MAXSIM_OK:
            raise MaxSimV2ABIError("ez_maxsim_v2_quantize_corpus_lithe_keywi24", rc)
        return metas_arr, float(gamma_out.value)

    def rank_topk_lithe(
        self,
        q_tokens: np.ndarray,
        doc_tokens: np.ndarray,
        doc_metas_17b: np.ndarray,
        doc_offsets: np.ndarray,
        pair_idx12: np.ndarray,
        *,
        top_k: int,
        gamma_d_guard: float | int | np.integer[Any] | np.floating[Any] = 1e-14,
        sign_in_mask: int = DEFAULT_SIGN_IN_MASK,
        sign_out_mask: int = DEFAULT_SIGN_OUT_MASK,
        centroids: np.ndarray | None = None,
        doc_centroid_ids: np.ndarray | None = None,
        force_scalar: bool = False,
        out_doc_ids: np.ndarray | None = None,
        out_scores: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, EzMaxSimV2Stats]:
        """Run zero-copy certified Top-k MaxSim ranking and return `(doc_ids, scores, stats)`."""
        q_arr = _require_array(
            q_tokens, name="q_tokens", dtype=np.dtype(np.float32), ndim=2, last_dim=HEAD_DIM
        )
        n_q = int(q_arr.shape[0])
        if n_q <= 0:
            raise ValueError("q_tokens must have shape[0] >= 1")

        tok_arr = _require_array(
            doc_tokens, name="doc_tokens", dtype=np.dtype(np.float32), ndim=2, last_dim=HEAD_DIM
        )
        total_tokens = int(tok_arr.shape[0])
        if total_tokens <= 0:
            raise ValueError("doc_tokens must have shape[0] >= 1")

        meta_arr = _require_array(
            doc_metas_17b,
            name="doc_metas_17b",
            dtype=np.dtype(np.uint8),
            ndim=2,
            last_dim=META_BYTES_24,
        )
        if meta_arr.shape != (total_tokens, META_BYTES_24):
            raise ValueError(
                f"doc_metas_17b shape {meta_arr.shape} must be ({total_tokens}, {META_BYTES_24})"
            )

        n_docs = _validate_doc_offsets(doc_offsets, total_tokens)
        pairs_arr = _validate_pair_idx12(pair_idx12)

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0 or top_k > n_docs:
            raise ValueError(f"top_k must satisfy 1 <= top_k <= n_docs ({n_docs}), got {top_k}")

        gamma_val = _validate_gamma_d_guard(gamma_d_guard)

        s_in = _check_u64_mask(sign_in_mask, "sign_in_mask")
        s_out = _check_u64_mask(sign_out_mask, "sign_out_mask")

        if (centroids is None) != (doc_centroid_ids is None):
            raise ValueError(
                "centroids and doc_centroid_ids must either both be provided or both be None"
            )

        cen_arr: np.ndarray | None = None
        cid_arr: np.ndarray | None = None
        if centroids is not None and doc_centroid_ids is not None:
            cen_arr = _require_array(
                centroids, name="centroids", dtype=np.dtype(np.float32), ndim=2, last_dim=HEAD_DIM
            )
            n_centroids = int(cen_arr.shape[0])
            if n_centroids <= 0 or n_centroids > NO_CENTROID:
                raise ValueError(
                    f"centroids.shape[0] must be in 1..{NO_CENTROID}, got {n_centroids}"
                )
            cid_arr = _require_array(
                doc_centroid_ids, name="doc_centroid_ids", dtype=np.dtype(np.uint16), ndim=1
            )
            if cid_arr.shape != (total_tokens,):
                raise ValueError(
                    f"doc_centroid_ids shape {cid_arr.shape} must match ({total_tokens},)"
                )
            bad_cids = (cid_arr != NO_CENTROID) & (cid_arr >= n_centroids)
            if bool(np.any(bad_cids)):
                raise ValueError(
                    f"doc_centroid_ids contains out-of-range id >= {n_centroids} (and != 0xFFFF)"
                )
            cen_ptr = cen_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            cid_ptr = cid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        else:
            n_centroids = 0
            cen_ptr = ctypes.POINTER(ctypes.c_float)()
            cid_ptr = ctypes.POINTER(ctypes.c_uint16)()

        if out_doc_ids is None:
            ids_arr = np.empty((top_k,), dtype=np.uint32)
        else:
            ids_arr = _require_array(
                out_doc_ids, name="out_doc_ids", dtype=np.dtype(np.uint32), ndim=1, writable=True
            )
            if ids_arr.shape != (top_k,):
                raise ValueError(f"out_doc_ids shape {ids_arr.shape} must be ({top_k},)")

        if out_scores is None:
            scores_arr = np.empty((top_k,), dtype=np.float64)
        else:
            scores_arr = _require_array(
                out_scores, name="out_scores", dtype=np.dtype(np.float64), ndim=1, writable=True
            )
            if scores_arr.shape != (top_k,):
                raise ValueError(f"out_scores shape {scores_arr.shape} must be ({top_k},)")

        if np.shares_memory(ids_arr, scores_arr):
            raise ValueError("out_doc_ids and out_scores must not overlap")
        if out_doc_ids is not None or out_scores is not None:
            input_bufs: tuple[tuple[str, np.ndarray | None], ...] = (
                ("q_tokens", q_arr),
                ("doc_tokens", tok_arr),
                ("doc_metas_17b", meta_arr),
                ("doc_offsets", doc_offsets),
                ("pair_idx12", pairs_arr),
                ("centroids", cen_arr),
                ("doc_centroid_ids", cid_arr),
            )
            for out_name, out_buf in (("out_doc_ids", ids_arr), ("out_scores", scores_arr)):
                for in_name, in_buf in input_bufs:
                    if in_buf is not None and np.shares_memory(out_buf, in_buf):
                        raise ValueError(f"{out_name} must not overlap input {in_name}")

        stats = EzMaxSimV2Stats()
        rc = int(
            self.lib.ez_maxsim_v2_rank_topk_lithe(
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint64(n_q),
                tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                meta_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                doc_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_uint64(n_docs),
                pairs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(s_in),
                ctypes.c_uint64(s_out),
                ctypes.c_float(gamma_val),
                cen_ptr,
                ctypes.c_uint64(n_centroids),
                cid_ptr,
                ctypes.c_uint64(top_k),
                ctypes.c_int32(1 if force_scalar else 0),
                ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                scores_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(stats),
            )
        )
        if rc != EZ_MAXSIM_OK:
            raise MaxSimV2ABIError("ez_maxsim_v2_rank_topk_lithe", rc)
        return ids_arr, scores_arr, stats

    def rank_topk_exhaustive_f64(
        self,
        q_tokens: np.ndarray,
        doc_tokens: np.ndarray,
        doc_offsets: np.ndarray,
        *,
        top_k: int,
        force_scalar: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run exhaustive exact float64-accumulated MaxSim Top-k via the same C ABI DLL."""
        q_arr = _require_array(
            q_tokens, name="q_tokens", dtype=np.dtype(np.float32), ndim=2, last_dim=HEAD_DIM
        )
        n_q = int(q_arr.shape[0])
        if n_q <= 0:
            raise ValueError("q_tokens must have shape[0] >= 1")

        tok_arr = _require_array(
            doc_tokens, name="doc_tokens", dtype=np.dtype(np.float32), ndim=2, last_dim=HEAD_DIM
        )
        total_tokens = int(tok_arr.shape[0])
        if total_tokens <= 0:
            raise ValueError("doc_tokens must have shape[0] >= 1")

        n_docs = _validate_doc_offsets(doc_offsets, total_tokens)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0 or top_k > n_docs:
            raise ValueError(f"top_k must satisfy 1 <= top_k <= n_docs ({n_docs}), got {top_k}")

        ids_arr = np.empty((top_k,), dtype=np.uint32)
        scores_arr = np.empty((top_k,), dtype=np.float64)
        rc = int(
            self.lib.ez_maxsim_v2_rank_topk_exhaustive_f64(
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint64(n_q),
                tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                doc_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_uint64(n_docs),
                ctypes.c_uint64(top_k),
                ctypes.c_int32(1 if force_scalar else 0),
                ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                scores_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if rc != EZ_MAXSIM_OK:
            raise MaxSimV2ABIError("ez_maxsim_v2_rank_topk_exhaustive_f64", rc)
        return ids_arr, scores_arr


__all__ = [
    "DEFAULT_SIGN_IN_MASK",
    "DEFAULT_SIGN_OUT_MASK",
    "ERROR_MESSAGES",
    "EZ_MAXSIM_ERR_CENTROID_MISMATCH",
    "EZ_MAXSIM_ERR_CENTROID_OOB",
    "EZ_MAXSIM_ERR_INTERNAL",
    "EZ_MAXSIM_ERR_INVALID_DIM",
    "EZ_MAXSIM_ERR_INVALID_GAMMA",
    "EZ_MAXSIM_ERR_INVALID_OFFSETS",
    "EZ_MAXSIM_ERR_INVALID_PAIRS",
    "EZ_MAXSIM_ERR_INVALID_TOPK",
    "EZ_MAXSIM_ERR_NULL_PTR",
    "EZ_MAXSIM_ERR_OVERFLOW",
    "EZ_MAXSIM_ERR_OVERLAP",
    "EZ_MAXSIM_OK",
    "EZ_MAXSIM_V2_ABI_VERSION",
    "HALF_DIM",
    "HEAD_DIM",
    "META_BYTES_24",
    "NO_CENTROID",
    "PAIRS12",
    "EzMaxSimV2Stats",
    "MaxSimV2ABIError",
    "MaxSimV2Bridge",
    "default_dll_path",
]
