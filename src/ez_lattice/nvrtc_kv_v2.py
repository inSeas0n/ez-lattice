"""EZ-Lattice v2.1 NVRTC-to-PyTorch bridge for zero-#include sm_89 paged KV lifecycle."""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .ezkv_codec import (
    EZKV_SHA256_SIZE,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    load_ezkv_artifact,
)
from .kv_v2 import (
    DEFAULT_NV_E8_BETA,
    PAGE_SIZE_V2,
    KvV2Calibration,
    ValueFoldBasis,
    compute_v2_kv_bytes_per_tok,
)
from .planner import orthogonal_band_equalizer

if TYPE_CHECKING:
    from collections.abc import Callable

CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4

SUPPORTED_NVRTC_HEAD_DIMS: tuple[int, ...] = (64, 128)
_UINT32_MAX: int = 0xFFFFFFFF
_FLOAT32_MAX: float = float(np.finfo(np.float32).max)

# Canonical (profile_id, head_dim) -> (k_top_r, k_top_bits, k_2b_blk, k_e8q_blk, k_tail_dim, v_resid_e8q_blk)
_EZKV_PROFILE_SCHEDULES: dict[tuple[int, int], tuple[int, int, int, int, int, int]] = {
    (PROFILE_EZLATTICE2_64B, 128): (16, 4, 6, 8, 0, 0),
    (PROFILE_EZLATTICE3_96B, 128): (16, 8, 14, 0, 0, 16),
    (PROFILE_EZLATTICE2_64B, 64): (8, 4, 3, 4, 0, 0),
    (PROFILE_EZLATTICE3_96B, 64): (8, 8, 7, 0, 0, 8),
}

type EzKvSource = str | Path | bytes | bytearray | memoryview | EzKvArtifact | KvV2Calibration


def _require_strict_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int (not bool/float), got {type(value).__name__}")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name}={ival} must be >= {min_value}")
    if max_value is not None and ival > max_value:
        raise ValueError(f"{name}={ival} must be <= {max_value}")
    return ival


def _require_positive_finite_float(
    name: str,
    value: Any,
    *,
    require_reciprocal_f32: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a positive finite number, got {type(value).__name__}")
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} cannot be represented as finite float: {exc}") from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name}={fval!r} must be finite and > 0")
    with np.errstate(over="ignore", under="ignore"):
        f32 = float(np.float32(fval))
    if not math.isfinite(f32) or f32 <= 0.0:
        raise ValueError(f"{name}={fval!r} is not representable as a positive finite float32")
    if require_reciprocal_f32:
        try:
            inv = 1.0 / fval
        except (ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"1/{name} overflowed for {name}={fval!r}") from exc
        if not math.isfinite(inv) or inv <= 0.0:
            raise ValueError(f"1/{name} is not positive finite for {name}={fval!r}")
        with np.errstate(over="ignore", under="ignore"):
            inv32 = float(np.float32(inv))
        if not math.isfinite(inv32) or inv32 <= 0.0:
            raise ValueError(
                f"1/{name} is not representable as a positive finite float32 for {name}={fval!r}"
            )
    return fval


def _validate_page_table_shape(page_table: Any) -> int:
    pt_shape = getattr(page_table, "shape", None)
    if pt_shape is None:
        raise ValueError("page_table must expose a 2D .shape [B >= 1, max_pages >= 1]")
    try:
        dims = tuple(pt_shape)
    except TypeError as exc:
        raise ValueError(f"page_table.shape must be a 2D sequence, got {pt_shape!r}") from exc
    if len(dims) != 2 or int(dims[0]) < 1 or int(dims[1]) < 1:
        raise ValueError(f"page_table must have 2D shape [B >= 1, max_pages >= 1], got {dims}")
    return int(dims[1])


def _coerce_and_validate_ezkv_artifact(
    artifact_or_path: EzKvSource,
    *,
    expected_model_sha256: str | bytes | None = None,
) -> EzKvArtifact:
    """Load/validate an `.ezkv` artifact fail-closed at 0 B GPU."""
    if isinstance(artifact_or_path, EzKvArtifact):
        artifact_or_path.validate()
        if expected_model_sha256 is not None:
            return load_ezkv_artifact(
                artifact_or_path.to_bytes(), expected_model_sha256=expected_model_sha256
            )
        return artifact_or_path
    if isinstance(artifact_or_path, KvV2Calibration):
        art = artifact_or_path.to_ezkv()
        if expected_model_sha256 is not None:
            return load_ezkv_artifact(art.to_bytes(), expected_model_sha256=expected_model_sha256)
        return art
    if isinstance(artifact_or_path, (str, Path, bytes, bytearray, memoryview)):
        return load_ezkv_artifact(artifact_or_path, expected_model_sha256=expected_model_sha256)
    raise ValueError(f"Unsupported .ezkv source type: {type(artifact_or_path).__name__}")


def _upload_host_array(
    arr: np.ndarray,
    *,
    upload_fn: Callable[[np.ndarray], Any] | None,
    device: Any | None,
    fallback_tensors: tuple[Any, ...],
) -> Any:
    """Upload a C-contiguous host numpy array via `upload_fn` or lazy `torch` without top-level CUDA."""
    contig = np.ascontiguousarray(arr)
    if upload_fn is not None:
        return upload_fn(contig)
    target_device = device
    if target_device is None:
        for tensor in fallback_tensors:
            dev = getattr(tensor, "device", None)
            if dev is not None:
                target_device = dev
                break
    if target_device is None:
        raise ValueError(
            "Cannot upload packed .ezkv host arrays without upload_fn, device, or tensors with .device"
        )
    import torch

    return torch.from_numpy(contig.copy()).to(device=target_device).contiguous()


@dataclass(frozen=True)
class KVv2ScheduleSpec:
    """Exact compile/runtime band schedule for v2.1 paged sm_89 KV lifecycle.

    Keys use mixed-lattice bands (top-r INT4/INT8 + 2-bit algebraic lattice + 1-bit E8Q +
    optional OOD tail guard) with exact closed-form R_m*mu_k separation (0 extra KV bytes).
    Values use uniform isotropic on-chip FWHT + 2-bit lattice + 1-byte UE5M3 per-token scale
    (plus optional 1-bit residual E8Q stage in Profile 2 / 96 B).
    """

    head_dim: int
    k_top_r: int
    k_top_bits: int
    k_2b_blk: int
    k_e8q_blk: int
    k_tail_dim: int = 0
    scale_mode: int = 1  # 0=fp16, 1=ue5m3
    codec_mode: int = 0  # 0=NV-E8 (256 KiB L2 LUT), 1=E8Q x 2 (9 KiB SMEM)
    v_apply_fwht: bool = True
    beta: float = DEFAULT_NV_E8_BETA
    v_resid_e8q_blk: int = 0
    num_kv_heads: int | None = None
    max_seq_len: int | None = None
    page_size: int = PAGE_SIZE_V2
    profile_id: int | None = None
    sink_tokens: int = 0
    recency_tokens: int = 0

    @property
    def max_pages(self) -> int | None:
        if self.max_seq_len is None:
            return None
        return (self.max_seq_len + self.page_size - 1) // self.page_size

    def exact_bytes(self, ood_rate: float = 0.005) -> dict[str, float]:
        mode_str = {0: "fp16", 1: "ue5m3", 2: "page16_fp16"}[self.scale_mode]
        return compute_v2_kv_bytes_per_tok(
            head_dim=self.head_dim,
            k_top_r=self.k_top_r,
            k_top_bits=self.k_top_bits,
            k_nve8_dim=self.k_2b_blk * 8,
            k_e8q_dim=self.k_e8q_blk * 8,
            k_nr16_dim=0,
            v_top_r=0,
            v_top_bits=4,
            v_nve8_dim=self.head_dim,
            v_e8q_dim=0,
            scale_mode=mode_str,
            ood_trigger_rate=ood_rate if self.k_tail_dim > 0 else 0.0,
            page_size=self.page_size,
            v_resid_e8q_dim=self.v_resid_e8q_blk * 8,
        )


def ezkv_to_kv_v2_schedule_spec(
    artifact_or_path: EzKvSource,
    *,
    max_seq_len: int = 4096,
    page_size: int = PAGE_SIZE_V2,
    scale_mode: int = 1,
    codec_mode: int = 0,
    v_apply_fwht: bool = True,
    beta: float = DEFAULT_NV_E8_BETA,
    expected_model_sha256: str | bytes | None = None,
) -> KVv2ScheduleSpec:
    """Validate an `.ezkv` artifact (0 B GPU) and build its exact `KVv2ScheduleSpec`.

    Fails closed with `ValueError` on corrupt artifacts, odd/unsupported `head_dim`,
    out-of-range `uint8` bounds, non-finite floats, invalid `max_seq_len`/`page_size`,
    or `bool`/`float` coercion traps.
    """
    artifact = _coerce_and_validate_ezkv_artifact(
        artifact_or_path, expected_model_sha256=expected_model_sha256
    )
    max_seq_len_i = _require_strict_int(
        "max_seq_len", max_seq_len, min_value=1, max_value=_UINT32_MAX
    )
    page_size_i = _require_strict_int("page_size", page_size, min_value=1, max_value=_UINT32_MAX)
    if page_size_i != PAGE_SIZE_V2:
        raise ValueError(
            f"Unsupported page_size={page_size_i}: sm_89 v2.1 paged KV kernels require "
            f"page_size == {PAGE_SIZE_V2}"
        )
    scale_mode_i = _require_strict_int("scale_mode", scale_mode, min_value=0, max_value=1)
    codec_mode_i = _require_strict_int("codec_mode", codec_mode, min_value=0, max_value=1)
    if not isinstance(v_apply_fwht, bool):
        raise ValueError(f"v_apply_fwht must be a bool, got {type(v_apply_fwht).__name__}")
    beta_f = _require_positive_finite_float("beta", beta, require_reciprocal_f32=True)

    hd = artifact.head_dim
    if hd not in SUPPORTED_NVRTC_HEAD_DIMS:
        raise ValueError(
            f"Unsupported .ezkv head_dim={hd} for sm_89 NVRTC kernels; "
            f"supported: {SUPPORTED_NVRTC_HEAD_DIMS}"
        )

    sched = _EZKV_PROFILE_SCHEDULES.get((artifact.profile_id, hd))
    if sched is None:
        raise ValueError(
            f"Unsupported (.ezkv profile_id={artifact.profile_id}, head_dim={hd}) combination"
        )
    k_top_r, k_top_bits, k_2b_blk, k_e8q_blk, k_tail_dim, v_resid_e8q_blk = sched

    spec = KVv2ScheduleSpec(
        head_dim=hd,
        k_top_r=k_top_r,
        k_top_bits=k_top_bits,
        k_2b_blk=k_2b_blk,
        k_e8q_blk=k_e8q_blk,
        k_tail_dim=k_tail_dim,
        scale_mode=scale_mode_i,
        codec_mode=codec_mode_i,
        v_apply_fwht=v_apply_fwht,
        beta=beta_f,
        v_resid_e8q_blk=v_resid_e8q_blk,
        num_kv_heads=artifact.num_kv_heads,
        max_seq_len=max_seq_len_i,
        page_size=page_size_i,
        profile_id=artifact.profile_id,
        sink_tokens=artifact.sink_tokens,
        recency_tokens=artifact.recency_tokens,
    )
    if hd == 128 and scale_mode_i == 1:
        expected_total = float(artifact.profile_budget()["total_bytes"])
        actual_total = float(spec.exact_bytes(ood_rate=0.0)["total_bytes_per_tok_head"])
        if abs(actual_total - expected_total) > 1e-9:
            raise ValueError(
                f"Schedule byte budget mismatch for profile_id={artifact.profile_id}: "
                f"spec={actual_total} != ezkv={expected_total}"
            )
    return spec


def pack_ezkv_device_buffers(
    artifact_or_path: EzKvSource,
    *,
    layer_idx: int,
    expected_model_sha256: str | bytes | None = None,
) -> dict[str, np.ndarray]:
    """Pack C-contiguous, dtype-pinned per-layer host numpy buffers from an `.ezkv` artifact.

    Returns a `dict[str, np.ndarray]` strictly at 0 B GPU with:
      - `mu_k_pre`: `[Hkv, D]` `float32`
      - `dim_perm`: `[Hkv, D]` `int32` (whole-pair RoPE-safe coordinate bijection)
      - `top_pair_count`: `[Hkv]` `int32`
      - `ood_cap_scale`: `[Hkv]` `float32`
      - `per_head_byte_stride`: `[1]` `int64` (exact KV cache bytes per head-token)
      - `ezkv_entry_byte_stride`: `[1]` `int64` (exact `.ezkv` binary entry bytes per `(layer, head)`)
      - `sha256_digest`: `[32]` `uint8` (exact SHA-256 provenance digest of `.ezkv` header+payload)
    """
    artifact = _coerce_and_validate_ezkv_artifact(
        artifact_or_path, expected_model_sha256=expected_model_sha256
    )
    if artifact.head_dim not in SUPPORTED_NVRTC_HEAD_DIMS:
        raise ValueError(
            f"Unsupported .ezkv head_dim={artifact.head_dim} for sm_89 NVRTC kernels; "
            f"supported: {SUPPORTED_NVRTC_HEAD_DIMS}"
        )
    layer_i = _require_strict_int(
        "layer_idx", layer_idx, min_value=0, max_value=artifact.num_layers - 1
    )

    mu_k_pre = np.ascontiguousarray(artifact.mu_k_pre[layer_i], dtype=np.float32)
    if not np.all(np.isfinite(mu_k_pre)):
        raise ValueError(f"Non-finite mu_k_pre detected at layer_idx={layer_i}")

    dim_perm = np.ascontiguousarray(artifact.expand_dim_permutation(layer_i), dtype=np.int32)
    top_pair_count = np.ascontiguousarray(artifact.top_pair_count[layer_i], dtype=np.int32)
    ood_cap_scale = np.ascontiguousarray(artifact.ood_cap_scale[layer_i], dtype=np.float32)
    if not np.all(np.isfinite(ood_cap_scale)) or np.any(ood_cap_scale < 0.0):
        raise ValueError(f"Invalid ood_cap_scale detected at layer_idx={layer_i}")

    spec = ezkv_to_kv_v2_schedule_spec(artifact)
    per_head_bytes = round(spec.exact_bytes(ood_rate=0.0)["total_bytes_per_tok_head"])
    digest_bytes = artifact.to_bytes()[-EZKV_SHA256_SIZE:]

    return {
        "mu_k_pre": mu_k_pre,
        "dim_perm": dim_perm,
        "top_pair_count": top_pair_count,
        "ood_cap_scale": ood_cap_scale,
        "per_head_byte_stride": np.ascontiguousarray(np.array([per_head_bytes], dtype=np.int64)),
        "ezkv_entry_byte_stride": np.ascontiguousarray(
            np.array([artifact.header.entry_size], dtype=np.int64)
        ),
        "sha256_digest": np.ascontiguousarray(np.frombuffer(digest_bytes, dtype=np.uint8).copy()),
    }


def build_p_ez_k_from_dim_perm(dim_perm: np.ndarray, spec: KVv2ScheduleSpec) -> np.ndarray:
    """Build orthogonal whole-pair RoPE-invariant `[Hkv, HD, HD]` `float32` `P_EZ_K` on CPU."""
    perm = np.asarray(dim_perm)
    hd = spec.head_dim
    if hd < 2 or hd % 2 != 0:
        raise ValueError(f"spec.head_dim must be even and >= 2 for whole-pair RoPE, got {hd}")
    if perm.ndim != 2 or perm.shape[1] != hd:
        raise ValueError(f"dim_perm must have shape (Hkv, {hd}), got {perm.shape}")
    if perm.dtype.kind not in ("i", "u"):
        raise ValueError(f"dim_perm must have integer dtype, got {perm.dtype}")

    n_kv = int(perm.shape[0])
    if n_kv <= 0:
        raise ValueError(f"dim_perm must have at least 1 KV head, got {n_kv}")
    half = hd // 2
    ref = np.arange(hd, dtype=np.int64)
    ref_step = np.full(half, half, dtype=np.int64)
    perm_i64 = perm.astype(np.int64, copy=False)
    for hi in range(n_kv):
        row = perm_i64[hi]
        if not np.array_equal(np.sort(row), ref):
            raise ValueError(f"dim_perm[{hi}] is not a strict bijection on 0..{hd - 1}")
        evens = row[0::2]
        odds = row[1::2]
        if int(evens.min()) < 0 or int(evens.max()) >= half:
            raise ValueError(
                f"dim_perm[{hi}] splits RoPE half-pairs: even-slot indices must lie in [0, {half - 1}]"
            )
        if not np.array_equal(odds - evens, ref_step):
            raise ValueError(
                f"dim_perm[{hi}] violates whole-pair RoPE pairing: expected (j, j + {half}) pairs"
            )

    h_k = np.eye(hd, dtype=np.float64)
    o2 = spec.k_top_r
    e2 = o2 + spec.k_2b_blk * 8
    if spec.k_2b_blk > 0:
        h_k[o2:e2, o2:e2] = orthogonal_band_equalizer(spec.k_2b_blk * 8)
    e3 = e2 + spec.k_e8q_blk * 8
    if spec.k_e8q_blk > 0:
        h_k[e2:e3, e2:e3] = orthogonal_band_equalizer(spec.k_e8q_blk * 8)

    p_ez_k = np.zeros((n_kv, hd, hd), dtype=np.float32)
    rows = np.arange(hd)
    for hi in range(n_kv):
        pi_mat = np.zeros((hd, hd), dtype=np.float64)
        pi_mat[rows, perm_i64[hi]] = 1.0
        p_ez_k[hi] = (h_k @ pi_mat).astype(np.float32)
    return np.ascontiguousarray(p_ez_k, dtype=np.float32)


def _dummy_ptr(t: Any | None) -> int:
    return 0 if t is None else int(t.data_ptr())


class QuantAppendLauncherV2:
    """Pre-bound zero-allocation ctypes launch descriptor for k_ez_kv_quant_append_v2."""

    __slots__ = (
        "_args",
        "_arr",
        "_cu_launch",
        "_ezkv_packed",
        "_ezkv_spec",
        "_fn",
        "_k_ptr",
        "_n_kv_heads",
        "_owned_refs",
        "_s_new",
        "_start_pos",
        "_v_ptr",
    )

    def __init__(
        self,
        bridge: NvrtcKVv2Bridge,
        p_ez_k: Any | None,
        tau_ood_sq: Any | None,
        e8_cb_f32: Any,
        page_table: Any,
        bufs: dict[str, Any],
        spec: KVv2ScheduleSpec,
        n_kv_heads: int,
        mu_k_pre: Any | None = None,
        rope_cos: Any | None = None,
        rope_sin: Any | None = None,
        pos_offsets: Any | None = None,
    ) -> None:
        self._cu_launch = bridge.cuda.cuLaunchKernel
        self._fn = bridge.fn_quant_append
        self._n_kv_heads = int(n_kv_heads)
        self._ezkv_spec: KVv2ScheduleSpec = spec
        self._ezkv_packed: dict[str, np.ndarray] | None = None
        self._owned_refs: tuple[Any, ...] = ()
        max_pages = int(page_table.shape[1])

        self._k_ptr = ctypes.c_uint64(0)
        self._v_ptr = ctypes.c_uint64(0)
        self._s_new = ctypes.c_uint32(1)
        self._start_pos = ctypes.c_uint32(0)

        self._args: list[Any] = [
            self._k_ptr,
            self._v_ptr,
            ctypes.c_uint64(_dummy_ptr(p_ez_k)),
            ctypes.c_uint64(_dummy_ptr(mu_k_pre)),
            ctypes.c_uint64(_dummy_ptr(rope_cos)),
            ctypes.c_uint64(_dummy_ptr(rope_sin)),
            ctypes.c_uint64(_dummy_ptr(pos_offsets)),
            ctypes.c_uint64(_dummy_ptr(tau_ood_sq)),
            ctypes.c_uint64(e8_cb_f32.data_ptr()),
            ctypes.c_uint64(page_table.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_ood_flag"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_fb_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_u8"])),
            self._s_new,
            self._start_pos,
            ctypes.c_uint32(max_pages),
            ctypes.c_uint32(self._n_kv_heads),
            ctypes.c_uint32(spec.head_dim),
            ctypes.c_uint32(spec.k_top_r),
            ctypes.c_uint32(spec.k_top_bits),
            ctypes.c_uint32(spec.k_2b_blk),
            ctypes.c_uint32(spec.k_e8q_blk),
            ctypes.c_uint32(spec.k_tail_dim),
            ctypes.c_uint32(spec.scale_mode),
            ctypes.c_uint32(spec.codec_mode),
            ctypes.c_uint32(1 if spec.v_apply_fwht else 0),
            ctypes.c_float(1.0 / spec.beta),
        ]
        self._arr = (ctypes.c_void_p * len(self._args))(*[ctypes.addressof(a) for a in self._args])

    def launch(
        self,
        k_ptr: int,
        v_ptr: int,
        s_new: int,
        start_pos: int,
        b_sz: int,
        stream_ptr: int = 0,
    ) -> None:
        self._k_ptr.value = k_ptr
        self._v_ptr.value = v_ptr
        self._s_new.value = s_new
        self._start_pos.value = start_pos
        rc = self._cu_launch(
            self._fn,
            s_new,
            self._n_kv_heads,
            b_sz,
            128,
            1,
            1,
            0,
            stream_ptr,
            self._arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(quant_append_v2) failed rc={rc}")

    @property
    def schedule_spec(self) -> KVv2ScheduleSpec:
        return self._ezkv_spec

    @property
    def ezkv_buffers(self) -> dict[str, np.ndarray] | None:
        return self._ezkv_packed

    @classmethod
    def from_ezkv(
        cls,
        bridge: NvrtcKVv2Bridge,
        artifact_or_path: EzKvSource,
        *,
        layer_idx: int,
        e8_cb_f32: Any,
        page_table: Any,
        bufs: dict[str, Any],
        max_seq_len: int | None = None,
        page_size: int = PAGE_SIZE_V2,
        scale_mode: int = 1,
        codec_mode: int = 0,
        v_apply_fwht: bool = True,
        beta: float = DEFAULT_NV_E8_BETA,
        expected_model_sha256: str | bytes | None = None,
        p_ez_k: Any | None = None,
        mu_k_pre: Any | None = None,
        tau_ood_sq: Any | None = None,
        rope_cos: Any | None = None,
        rope_sin: Any | None = None,
        pos_offsets: Any | None = None,
        upload_fn: Callable[[np.ndarray], Any] | None = None,
        device: Any | None = None,
    ) -> QuantAppendLauncherV2:
        """Build a pre-bound `QuantAppendLauncherV2` directly from a validated `.ezkv` artifact."""
        art = _coerce_and_validate_ezkv_artifact(
            artifact_or_path, expected_model_sha256=expected_model_sha256
        )
        page_size_i = _require_strict_int(
            "page_size", page_size, min_value=1, max_value=_UINT32_MAX
        )
        pt_max_pages = _validate_page_table_shape(page_table)
        resolved_max_seq = pt_max_pages * page_size_i if max_seq_len is None else max_seq_len
        spec = ezkv_to_kv_v2_schedule_spec(
            art,
            max_seq_len=resolved_max_seq,
            page_size=page_size_i,
            scale_mode=scale_mode,
            codec_mode=codec_mode,
            v_apply_fwht=v_apply_fwht,
            beta=beta,
        )
        if spec.v_resid_e8q_blk > 0:
            raise ValueError(
                f"Unsupported sm_89 profile_id={spec.profile_id} "
                f"(v_resid_e8q_blk={spec.v_resid_e8q_blk}): v_resid_e8q_not_yet_in_sm89_kernel"
            )
        if spec.max_pages is not None and pt_max_pages < spec.max_pages:
            raise ValueError(
                f"page_table max_pages={pt_max_pages} insufficient for "
                f"max_seq_len={spec.max_seq_len} (requires >= {spec.max_pages})"
            )
        packed = pack_ezkv_device_buffers(art, layer_idx=layer_idx)

        owned: list[Any] = []
        fallbacks = (e8_cb_f32, page_table)
        if mu_k_pre is None:
            mu_k_pre = _upload_host_array(
                packed["mu_k_pre"], upload_fn=upload_fn, device=device, fallback_tensors=fallbacks
            )
            owned.append(mu_k_pre)
        if p_ez_k is None:
            p_ez_k_np = build_p_ez_k_from_dim_perm(packed["dim_perm"], spec)
            p_ez_k = _upload_host_array(
                p_ez_k_np, upload_fn=upload_fn, device=device, fallback_tensors=fallbacks
            )
            owned.append(p_ez_k)
        if tau_ood_sq is None and spec.k_tail_dim > 0:
            ood_sq = np.minimum(
                packed["ood_cap_scale"].astype(np.float64) ** 2, _FLOAT32_MAX
            ).astype(np.float32)
            tau_ood_sq = _upload_host_array(
                ood_sq, upload_fn=upload_fn, device=device, fallback_tensors=fallbacks
            )
            owned.append(tau_ood_sq)

        launcher = cls(
            bridge,
            p_ez_k=p_ez_k,
            tau_ood_sq=tau_ood_sq,
            e8_cb_f32=e8_cb_f32,
            page_table=page_table,
            bufs=bufs,
            spec=spec,
            n_kv_heads=art.num_kv_heads,
            mu_k_pre=mu_k_pre,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            pos_offsets=pos_offsets,
        )
        launcher._ezkv_packed = packed
        launcher._owned_refs = tuple(owned)
        return launcher


class GqaDecodeLauncherV2:
    """Pre-bound zero-allocation ctypes launch descriptor for v2 Split-K GQA decode + reduce."""

    __slots__ = (
        "_args1",
        "_args2",
        "_arr1",
        "_arr2",
        "_cu_launch",
        "_ezkv_packed",
        "_ezkv_spec",
        "_fn1",
        "_fn2",
        "_head_dim",
        "_inv_sqrt_d",
        "_n_kv_heads",
        "_n_q_heads",
        "_n_splits1",
        "_n_splits2",
        "_owned_refs",
        "_q_ez_ptr",
        "_q_raw_ptr",
        "_seed_max_ptr",
        "_seq_len",
        "_skip_tau",
    )

    def __init__(
        self,
        bridge: NvrtcKVv2Bridge,
        page_table: Any,
        bufs: dict[str, Any],
        e8_cb_f32: Any,
        partial_max: Any,
        partial_sum: Any,
        partial_out: Any,
        out_f32: Any,
        spec: KVv2ScheduleSpec,
        n_q_heads: int,
        n_kv_heads: int,
        inv_sqrt_d: float,
        start_offsets: Any | None = None,
        mu_k_pre: Any | None = None,
        page_cos: Any | None = None,
        page_sin: Any | None = None,
        slot_cos: Any | None = None,
        slot_sin: Any | None = None,
        nv_e8_lut_u32: Any | None = None,
        seed_max: Any | None = None,
        skip_tau: float = 0.0,
    ) -> None:
        g = n_q_heads // n_kv_heads
        fn1 = bridge.fn_decode_map.get((spec.codec_mode, g, spec.head_dim))
        if fn1 is None:
            raise ValueError(
                f"Unsupported (codec={spec.codec_mode}, G={g}, HD={spec.head_dim}) in v2 decode map"
            )
        if spec.codec_mode == 0 and nv_e8_lut_u32 is None:
            if bridge._nv_e8_lut_u32 is None:
                raise RuntimeError("Call get_nv_e8_lut_u32(torch, device) before CODEC=0 decode")
            nv_e8_lut_u32 = bridge._nv_e8_lut_u32

        self._cu_launch = bridge.cuda.cuLaunchKernel
        self._fn1 = fn1
        self._fn2 = bridge.fn_reduce_v2
        self._n_q_heads = int(n_q_heads)
        self._n_kv_heads = int(n_kv_heads)
        self._head_dim = int(spec.head_dim)
        self._ezkv_spec: KVv2ScheduleSpec = spec
        self._ezkv_packed: dict[str, np.ndarray] | None = None
        self._owned_refs: tuple[Any, ...] = ()
        max_pages = int(page_table.shape[1])

        self._q_ez_ptr = ctypes.c_uint64(0)
        self._q_raw_ptr = ctypes.c_uint64(0)
        self._seq_len = ctypes.c_uint32(0)
        self._n_splits1 = ctypes.c_uint32(1)
        self._inv_sqrt_d = ctypes.c_float(inv_sqrt_d)
        self._seed_max_ptr = ctypes.c_uint64(_dummy_ptr(seed_max))
        self._skip_tau = ctypes.c_float(float(skip_tau))
        self._n_splits2 = ctypes.c_uint32(1)

        p_max_ptr = int(partial_max.data_ptr())
        p_sum_ptr = int(partial_sum.data_ptr())
        p_out_ptr = int(partial_out.data_ptr())
        out_ptr = int(out_f32.data_ptr())

        self._args1: list[Any] = [
            self._q_ez_ptr,
            self._q_raw_ptr,
            ctypes.c_uint64(_dummy_ptr(mu_k_pre)),
            ctypes.c_uint64(_dummy_ptr(page_cos)),
            ctypes.c_uint64(_dummy_ptr(page_sin)),
            ctypes.c_uint64(_dummy_ptr(slot_cos)),
            ctypes.c_uint64(_dummy_ptr(slot_sin)),
            ctypes.c_uint64(page_table.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(start_offsets)),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_ood_flag"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_fb_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(nv_e8_lut_u32)),
            ctypes.c_uint64(e8_cb_f32.data_ptr()),
            ctypes.c_uint64(p_max_ptr),
            ctypes.c_uint64(p_sum_ptr),
            ctypes.c_uint64(p_out_ptr),
            self._seq_len,
            ctypes.c_uint32(max_pages),
            ctypes.c_uint32(self._n_q_heads),
            ctypes.c_uint32(self._n_kv_heads),
            ctypes.c_uint32(spec.k_top_r),
            ctypes.c_uint32(spec.k_top_bits),
            ctypes.c_uint32(spec.k_2b_blk),
            ctypes.c_uint32(spec.k_e8q_blk),
            ctypes.c_uint32(spec.k_tail_dim),
            ctypes.c_uint32(spec.scale_mode),
            self._n_splits1,
            self._inv_sqrt_d,
            self._seed_max_ptr,
            self._skip_tau,
        ]
        self._arr1 = (ctypes.c_void_p * len(self._args1))(
            *[ctypes.addressof(a) for a in self._args1]
        )

        self._args2: list[Any] = [
            ctypes.c_uint64(p_max_ptr),
            ctypes.c_uint64(p_sum_ptr),
            ctypes.c_uint64(p_out_ptr),
            ctypes.c_uint64(out_ptr),
            ctypes.c_uint32(self._n_q_heads),
            ctypes.c_uint32(self._head_dim),
            self._n_splits2,
            ctypes.c_uint32(1 if spec.v_apply_fwht else 0),
        ]
        self._arr2 = (ctypes.c_void_p * len(self._args2))(
            *[ctypes.addressof(a) for a in self._args2]
        )

    def launch(
        self,
        q_ez_ptr: int,
        q_raw_ptr: int,
        seq_len: int,
        n_splits: int,
        b_sz: int,
        stream_ptr: int = 0,
        inv_sqrt_d: float | None = None,
        run_reduce: bool = True,
        seed_max_ptr: int | None = None,
        skip_tau: float | None = None,
    ) -> None:
        self._q_ez_ptr.value = q_ez_ptr
        self._q_raw_ptr.value = q_raw_ptr
        self._seq_len.value = seq_len
        self._n_splits1.value = n_splits
        if inv_sqrt_d is not None:
            self._inv_sqrt_d.value = inv_sqrt_d
        if seed_max_ptr is not None:
            self._seed_max_ptr.value = seed_max_ptr
        if skip_tau is not None:
            self._skip_tau.value = float(skip_tau)
        rc = self._cu_launch(
            self._fn1,
            n_splits,
            self._n_kv_heads,
            b_sz,
            128,
            1,
            1,
            0,
            stream_ptr,
            self._arr1,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(gqa_decode_v2) failed rc={rc}")
        if run_reduce:
            self._n_splits2.value = n_splits
            rc2 = self._cu_launch(
                self._fn2,
                self._n_q_heads,
                b_sz,
                1,
                self._head_dim,
                1,
                1,
                0,
                stream_ptr,
                self._arr2,
                None,
            )
            if rc2 != 0:
                raise RuntimeError(f"cuLaunchKernel(gqa_reduce_v2) failed rc={rc2}")

    @property
    def schedule_spec(self) -> KVv2ScheduleSpec:
        return self._ezkv_spec

    @property
    def ezkv_buffers(self) -> dict[str, np.ndarray] | None:
        return self._ezkv_packed

    @classmethod
    def from_ezkv(
        cls,
        bridge: NvrtcKVv2Bridge,
        artifact_or_path: EzKvSource,
        *,
        layer_idx: int,
        page_table: Any,
        bufs: dict[str, Any],
        e8_cb_f32: Any,
        partial_max: Any,
        partial_sum: Any,
        partial_out: Any,
        out_f32: Any,
        n_q_heads: int,
        inv_sqrt_d: float | None = None,
        max_seq_len: int | None = None,
        page_size: int = PAGE_SIZE_V2,
        scale_mode: int = 1,
        codec_mode: int = 0,
        v_apply_fwht: bool = True,
        beta: float = DEFAULT_NV_E8_BETA,
        expected_model_sha256: str | bytes | None = None,
        start_offsets: Any | None = None,
        mu_k_pre: Any | None = None,
        page_cos: Any | None = None,
        page_sin: Any | None = None,
        slot_cos: Any | None = None,
        slot_sin: Any | None = None,
        nv_e8_lut_u32: Any | None = None,
        upload_fn: Callable[[np.ndarray], Any] | None = None,
        device: Any | None = None,
        seed_max: Any | None = None,
        skip_tau: float = 0.0,
    ) -> GqaDecodeLauncherV2:
        """Build a pre-bound `GqaDecodeLauncherV2` directly from a validated `.ezkv` artifact."""
        art = _coerce_and_validate_ezkv_artifact(
            artifact_or_path, expected_model_sha256=expected_model_sha256
        )
        page_size_i = _require_strict_int(
            "page_size", page_size, min_value=1, max_value=_UINT32_MAX
        )
        pt_max_pages = _validate_page_table_shape(page_table)
        resolved_max_seq = pt_max_pages * page_size_i if max_seq_len is None else max_seq_len
        spec = ezkv_to_kv_v2_schedule_spec(
            art,
            max_seq_len=resolved_max_seq,
            page_size=page_size_i,
            scale_mode=scale_mode,
            codec_mode=codec_mode,
            v_apply_fwht=v_apply_fwht,
            beta=beta,
        )
        if spec.v_resid_e8q_blk > 0:
            raise ValueError(
                f"Unsupported sm_89 profile_id={spec.profile_id} "
                f"(v_resid_e8q_blk={spec.v_resid_e8q_blk}): v_resid_e8q_not_yet_in_sm89_kernel"
            )
        if spec.max_pages is not None and pt_max_pages < spec.max_pages:
            raise ValueError(
                f"page_table max_pages={pt_max_pages} insufficient for "
                f"max_seq_len={spec.max_seq_len} (requires >= {spec.max_pages})"
            )
        n_q_i = _require_strict_int("n_q_heads", n_q_heads, min_value=1, max_value=_UINT32_MAX)
        if n_q_i % art.num_kv_heads != 0:
            raise ValueError(
                f"n_q_heads={n_q_i} must be an exact multiple of num_kv_heads={art.num_kv_heads}"
            )
        resolved_inv_sqrt_d = (
            1.0 / math.sqrt(float(spec.head_dim))
            if inv_sqrt_d is None
            else _require_positive_finite_float("inv_sqrt_d", inv_sqrt_d)
        )
        packed = pack_ezkv_device_buffers(art, layer_idx=layer_idx)

        owned: list[Any] = []
        if mu_k_pre is None:
            mu_k_pre = _upload_host_array(
                packed["mu_k_pre"],
                upload_fn=upload_fn,
                device=device,
                fallback_tensors=(e8_cb_f32, page_table, out_f32),
            )
            owned.append(mu_k_pre)

        launcher = cls(
            bridge,
            page_table=page_table,
            bufs=bufs,
            e8_cb_f32=e8_cb_f32,
            partial_max=partial_max,
            partial_sum=partial_sum,
            partial_out=partial_out,
            out_f32=out_f32,
            spec=spec,
            n_q_heads=n_q_i,
            n_kv_heads=art.num_kv_heads,
            inv_sqrt_d=resolved_inv_sqrt_d,
            start_offsets=start_offsets,
            mu_k_pre=mu_k_pre,
            page_cos=page_cos,
            page_sin=page_sin,
            slot_cos=slot_cos,
            slot_sin=slot_sin,
            nv_e8_lut_u32=nv_e8_lut_u32,
            seed_max=seed_max,
            skip_tau=skip_tau,
        )
        launcher._ezkv_packed = packed
        launcher._owned_refs = tuple(owned)
        return launcher


class NvrtcKVv2Bridge:
    """Zero-nvcc dynamic NVRTC bridge for EZ-Lattice v2.1 paged sm_89 KV kernels."""

    def __init__(self, cu_source: str | None = None, arch: str = "compute_89") -> None:
        if cu_source is None:
            cu_path = Path(__file__).resolve().parent.parent.parent / "cuda" / "ez_lattice_sm89.cu"
            cu_source = cu_path.read_text(encoding="utf-8")

        win_dll: Any = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise RuntimeError("Windows WinDLL driver required for local NVRTC sm_89 execution")

        local_app = os.environ.get("LOCALAPPDATA", "")
        cuda_dir = Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v13"
        nvrtc_path = cuda_dir / "nvrtc64_130_0.dll"
        builtins_path = cuda_dir / "nvrtc-builtins64_130.dll"
        if not nvrtc_path.exists():
            raise FileNotFoundError(f"NVRTC DLL not found: {nvrtc_path}")

        os.environ["PATH"] = f"{cuda_dir};{os.environ.get('PATH', '')}"
        kernel32 = win_dll("kernel32.dll")
        kernel32.SetDllDirectoryW.argtypes = [ctypes.c_wchar_p]
        kernel32.SetDllDirectoryW.restype = ctypes.c_int
        kernel32.SetDllDirectoryW(str(cuda_dir))
        if builtins_path.exists():
            self._builtins = win_dll(str(builtins_path))
        self.nvrtc = win_dll(str(nvrtc_path))
        self.cuda = win_dll("nvcuda.dll")

        c_vp = ctypes.c_void_p
        c_sz = ctypes.c_size_t
        c_u32 = ctypes.c_uint32
        c_i32 = ctypes.c_int

        self.nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_vp),
            ctypes.c_char_p,
            ctypes.c_char_p,
            c_i32,
            c_vp,
            c_vp,
        ]
        self.nvrtc.nvrtcCreateProgram.restype = c_i32
        self.nvrtc.nvrtcCompileProgram.argtypes = [c_vp, c_i32, ctypes.POINTER(ctypes.c_char_p)]
        self.nvrtc.nvrtcCompileProgram.restype = c_i32
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.nvrtc.nvrtcGetProgramLogSize.restype = c_i32
        self.nvrtc.nvrtcGetProgramLog.argtypes = [c_vp, ctypes.c_char_p]
        self.nvrtc.nvrtcGetProgramLog.restype = c_i32
        self.nvrtc.nvrtcGetPTXSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.nvrtc.nvrtcGetPTXSize.restype = c_i32
        self.nvrtc.nvrtcGetPTX.argtypes = [c_vp, ctypes.c_char_p]
        self.nvrtc.nvrtcGetPTX.restype = c_i32
        self.nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        self.nvrtc.nvrtcDestroyProgram.restype = c_i32

        self.cuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(c_vp)]
        self.cuda.cuCtxGetCurrent.restype = c_i32
        self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), ctypes.c_char_p]
        self.cuda.cuModuleLoadData.restype = c_i32
        self.cuda.cuModuleUnload.argtypes = [c_vp]
        self.cuda.cuModuleUnload.restype = c_i32
        self.cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, ctypes.c_char_p]
        self.cuda.cuModuleGetFunction.restype = c_i32
        self.cuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(c_i32), c_i32, c_vp]
        self.cuda.cuFuncGetAttribute.restype = c_i32
        self.cuda.cuLaunchKernel.argtypes = [
            c_vp,
            c_u32,
            c_u32,
            c_u32,
            c_u32,
            c_u32,
            c_u32,
            c_u32,
            c_vp,
            ctypes.POINTER(c_vp),
            c_vp,
        ]
        self.cuda.cuLaunchKernel.restype = c_i32

        cur_ctx = ctypes.c_void_p(0)
        rc_ctx = self.cuda.cuCtxGetCurrent(ctypes.byref(cur_ctx))
        if rc_ctx != 0 or not cur_ctx.value:
            raise RuntimeError(f"PyTorch CUDA primary context not active (rc={rc_ctx})")

        prog = ctypes.c_void_p(0)
        rc = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), cu_source.encode("utf-8"), b"ez_lattice_sm89.cu", 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed rc={rc}")
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode())
        rc_c = self.nvrtc.nvrtcCompileProgram(prog, 1, opts)
        log_sz = ctypes.c_size_t(0)
        self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
        self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
        if rc_c != 0:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(
                f"NVRTC compile failed rc={rc_c}:\n{log_buf.value.decode('utf-8', errors='replace')}"
            )
        ptx_sz = ctypes.c_size_t(0)
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.mod = ctypes.c_void_p(0)
        rc_m = self.cuda.cuModuleLoadData(ctypes.byref(self.mod), ptx_buf.raw)
        if rc_m != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc_m}")

        self.kernel_attrs: dict[str, dict[str, int]] = {}

        def _get(name: bytes) -> ctypes.c_void_p:
            fn = ctypes.c_void_p(0)
            rc_k = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name)
            if rc_k != 0:
                raise RuntimeError(f"cuModuleGetFunction({name.decode()}) failed rc={rc_k}")
            attrs: dict[str, int] = {}
            for key, code in (
                ("num_regs", CU_FUNC_ATTRIBUTE_NUM_REGS),
                ("local_bytes", CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
                ("shared_bytes", CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
            ):
                val = ctypes.c_int(0)
                if self.cuda.cuFuncGetAttribute(ctypes.byref(val), code, fn) == 0:
                    attrs[key] = int(val.value)
            self.kernel_attrs[name.decode()] = attrs
            return fn

        self.fn_nv_e8_rt = _get(b"k_ez_nv_e8_roundtrip_v2")
        self.fn_build_nve8_lut = _get(b"k_ez_build_nve8_lut_v2")
        self.fn_quant_append = _get(b"k_ez_kv_quant_append_v2")
        self.fn_reduce_v2 = _get(b"k_ez_kv_gqa_splitk_reduce_v2")

        # (codec_mode, G, HD) -> CUfunction
        self.fn_decode_map: dict[tuple[int, int, int], ctypes.c_void_p] = {
            (0, 1, 64): _get(b"k_ez_kv_gqa_v2_nve8_g1_d64"),
            (0, 4, 64): _get(b"k_ez_kv_gqa_v2_nve8_g4_d64"),
            (0, 1, 128): _get(b"k_ez_kv_gqa_v2_nve8_g1_d128"),
            (0, 4, 128): _get(b"k_ez_kv_gqa_v2_nve8_g4_d128"),
            (0, 7, 128): _get(b"k_ez_kv_gqa_v2_nve8_g7_d128"),
            (0, 8, 128): _get(b"k_ez_kv_gqa_v2_nve8_g8_d128"),
            (1, 1, 64): _get(b"k_ez_kv_gqa_v2_e8x2_g1_d64"),
            (1, 4, 64): _get(b"k_ez_kv_gqa_v2_e8x2_g4_d64"),
            (1, 1, 128): _get(b"k_ez_kv_gqa_v2_e8x2_g1_d128"),
            (1, 4, 128): _get(b"k_ez_kv_gqa_v2_e8x2_g4_d128"),
            (1, 7, 128): _get(b"k_ez_kv_gqa_v2_e8x2_g7_d128"),
            (1, 8, 128): _get(b"k_ez_kv_gqa_v2_e8x2_g8_d128"),
        }
        self._nv_e8_lut_u32: Any | None = None

    def get_nv_e8_lut_u32(self, torch_mod: Any, device: Any, stream_ptr: int = 0) -> Any:
        """Lazily build the exact 256 KiB packed-int4 NV-E8 decode LUT on-GPU once."""
        if self._nv_e8_lut_u32 is None or self._nv_e8_lut_u32.device != device:
            lut = torch_mod.empty(65536, dtype=torch_mod.uint32, device=device)
            args = [ctypes.c_uint64(lut.data_ptr())]
            # 65,536 codes * 8 lanes = 524,288 threads -> 4,096 blocks x 128 threads
            self._launch(self.fn_build_nve8_lut, (4096, 1, 1), (128, 1, 1), args, stream_ptr)
            self._nv_e8_lut_u32 = lut
        return self._nv_e8_lut_u32

    def _launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        stream_ptr: int,
    ) -> None:
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = self.cuda.cuLaunchKernel(
            fn,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            0,
            ctypes.c_void_p(stream_ptr),
            arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed rc={rc}")

    def launch_nv_e8_roundtrip(
        self,
        in_blk: Any,
        out_codes: Any,
        out_pts: Any,
        beta: float = DEFAULT_NV_E8_BETA,
        stream_ptr: int = 0,
    ) -> None:
        n_blocks = int(in_blk.shape[0])
        threads = 256
        grid_x = (n_blocks * 8 + threads - 1) // threads
        args = [
            ctypes.c_uint64(in_blk.data_ptr()),
            ctypes.c_uint64(out_codes.data_ptr()),
            ctypes.c_uint64(out_pts.data_ptr()),
            ctypes.c_uint32(n_blocks),
            ctypes.c_float(1.0 / beta),
        ]
        self._launch(self.fn_nv_e8_rt, (grid_x, 1, 1), (threads, 1, 1), args, stream_ptr)

    def launch_quant_append_v2(
        self,
        k_in_bf16: Any,
        v_in_bf16: Any,
        p_ez_k: Any | None,
        tau_ood_sq: Any | None,
        e8_cb_f32: Any,
        page_table: Any,
        bufs: dict[str, Any],
        spec: KVv2ScheduleSpec,
        start_pos: int,
        stream_ptr: int = 0,
        mu_k_pre: Any | None = None,
        rope_cos: Any | None = None,
        rope_sin: Any | None = None,
        pos_offsets: Any | None = None,
    ) -> None:
        b_sz, n_kv_heads, s_new, hd = [int(x) for x in k_in_bf16.shape]
        max_pages = int(page_table.shape[1])
        args = [
            ctypes.c_uint64(k_in_bf16.data_ptr()),
            ctypes.c_uint64(v_in_bf16.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(p_ez_k)),
            ctypes.c_uint64(_dummy_ptr(mu_k_pre)),
            ctypes.c_uint64(_dummy_ptr(rope_cos)),
            ctypes.c_uint64(_dummy_ptr(rope_sin)),
            ctypes.c_uint64(_dummy_ptr(pos_offsets)),
            ctypes.c_uint64(_dummy_ptr(tau_ood_sq)),
            ctypes.c_uint64(e8_cb_f32.data_ptr()),
            ctypes.c_uint64(page_table.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_ood_flag"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_fb_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_u8"])),
            ctypes.c_uint32(s_new),
            ctypes.c_uint32(start_pos),
            ctypes.c_uint32(max_pages),
            ctypes.c_uint32(n_kv_heads),
            ctypes.c_uint32(hd),
            ctypes.c_uint32(spec.k_top_r),
            ctypes.c_uint32(spec.k_top_bits),
            ctypes.c_uint32(spec.k_2b_blk),
            ctypes.c_uint32(spec.k_e8q_blk),
            ctypes.c_uint32(spec.k_tail_dim),
            ctypes.c_uint32(spec.scale_mode),
            ctypes.c_uint32(spec.codec_mode),
            ctypes.c_uint32(1 if spec.v_apply_fwht else 0),
            ctypes.c_float(1.0 / spec.beta),
        ]
        self._launch(self.fn_quant_append, (s_new, n_kv_heads, b_sz), (128, 1, 1), args, stream_ptr)

    def launch_gqa_decode_v2(
        self,
        q_ez_bf16: Any,
        page_table: Any,
        bufs: dict[str, Any],
        e8_cb_f32: Any,
        partial_max: Any,
        partial_sum: Any,
        partial_out: Any,
        out_f32: Any,
        spec: KVv2ScheduleSpec,
        seq_len: int,
        n_q_heads: int,
        n_kv_heads: int,
        n_splits: int,
        inv_sqrt_d: float,
        stream_ptr: int = 0,
        start_offsets: Any | None = None,
        q_raw_bf16: Any | None = None,
        mu_k_pre: Any | None = None,
        page_cos: Any | None = None,
        page_sin: Any | None = None,
        slot_cos: Any | None = None,
        slot_sin: Any | None = None,
        nv_e8_lut_u32: Any | None = None,
        run_reduce: bool = True,
        seed_max: Any | None = None,
        skip_tau: float = 0.0,
    ) -> None:
        b_sz = int(q_ez_bf16.shape[0])
        max_pages = int(page_table.shape[1])
        g = n_q_heads // n_kv_heads
        fn1 = self.fn_decode_map.get((spec.codec_mode, g, spec.head_dim))
        if fn1 is None:
            raise ValueError(
                f"Unsupported (codec={spec.codec_mode}, G={g}, HD={spec.head_dim}) in v2 decode map"
            )
        if spec.codec_mode == 0 and nv_e8_lut_u32 is None:
            if self._nv_e8_lut_u32 is None:
                raise RuntimeError("Call get_nv_e8_lut_u32(torch, device) before CODEC=0 decode")
            nv_e8_lut_u32 = self._nv_e8_lut_u32

        args1 = [
            ctypes.c_uint64(q_ez_bf16.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(q_raw_bf16)),
            ctypes.c_uint64(_dummy_ptr(mu_k_pre)),
            ctypes.c_uint64(_dummy_ptr(page_cos)),
            ctypes.c_uint64(_dummy_ptr(page_sin)),
            ctypes.c_uint64(_dummy_ptr(slot_cos)),
            ctypes.c_uint64(_dummy_ptr(slot_sin)),
            ctypes.c_uint64(page_table.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(start_offsets)),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_2b_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_ood_flag"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_fb_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_2b_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(nv_e8_lut_u32)),
            ctypes.c_uint64(e8_cb_f32.data_ptr()),
            ctypes.c_uint64(partial_max.data_ptr()),
            ctypes.c_uint64(partial_sum.data_ptr()),
            ctypes.c_uint64(partial_out.data_ptr()),
            ctypes.c_uint32(seq_len),
            ctypes.c_uint32(max_pages),
            ctypes.c_uint32(n_q_heads),
            ctypes.c_uint32(n_kv_heads),
            ctypes.c_uint32(spec.k_top_r),
            ctypes.c_uint32(spec.k_top_bits),
            ctypes.c_uint32(spec.k_2b_blk),
            ctypes.c_uint32(spec.k_e8q_blk),
            ctypes.c_uint32(spec.k_tail_dim),
            ctypes.c_uint32(spec.scale_mode),
            ctypes.c_uint32(n_splits),
            ctypes.c_float(inv_sqrt_d),
            ctypes.c_uint64(_dummy_ptr(seed_max)),
            ctypes.c_float(float(skip_tau)),
        ]
        self._launch(fn1, (n_splits, n_kv_heads, b_sz), (128, 1, 1), args1, stream_ptr)

        if run_reduce:
            args2 = [
                ctypes.c_uint64(partial_max.data_ptr()),
                ctypes.c_uint64(partial_sum.data_ptr()),
                ctypes.c_uint64(partial_out.data_ptr()),
                ctypes.c_uint64(out_f32.data_ptr()),
                ctypes.c_uint32(n_q_heads),
                ctypes.c_uint32(spec.head_dim),
                ctypes.c_uint32(n_splits),
                ctypes.c_uint32(1 if spec.v_apply_fwht else 0),
            ]
            self._launch(
                self.fn_reduce_v2, (n_q_heads, b_sz, 1), (spec.head_dim, 1, 1), args2, stream_ptr
            )

    def create_quant_append_launcher(
        self,
        p_ez_k: Any | None,
        tau_ood_sq: Any | None,
        e8_cb_f32: Any,
        page_table: Any,
        bufs: dict[str, Any],
        spec: KVv2ScheduleSpec,
        n_kv_heads: int,
        mu_k_pre: Any | None = None,
        rope_cos: Any | None = None,
        rope_sin: Any | None = None,
        pos_offsets: Any | None = None,
    ) -> QuantAppendLauncherV2:
        """Create a pre-bound zero-allocation launcher for k_ez_kv_quant_append_v2."""
        return QuantAppendLauncherV2(
            self,
            p_ez_k=p_ez_k,
            tau_ood_sq=tau_ood_sq,
            e8_cb_f32=e8_cb_f32,
            page_table=page_table,
            bufs=bufs,
            spec=spec,
            n_kv_heads=n_kv_heads,
            mu_k_pre=mu_k_pre,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            pos_offsets=pos_offsets,
        )

    def create_gqa_decode_launcher(
        self,
        page_table: Any,
        bufs: dict[str, Any],
        e8_cb_f32: Any,
        partial_max: Any,
        partial_sum: Any,
        partial_out: Any,
        out_f32: Any,
        spec: KVv2ScheduleSpec,
        n_q_heads: int,
        n_kv_heads: int,
        inv_sqrt_d: float,
        start_offsets: Any | None = None,
        mu_k_pre: Any | None = None,
        page_cos: Any | None = None,
        page_sin: Any | None = None,
        slot_cos: Any | None = None,
        slot_sin: Any | None = None,
        nv_e8_lut_u32: Any | None = None,
        seed_max: Any | None = None,
        skip_tau: float = 0.0,
    ) -> GqaDecodeLauncherV2:
        """Create a pre-bound zero-allocation launcher for v2 Split-K GQA decode + reduce."""
        return GqaDecodeLauncherV2(
            self,
            page_table=page_table,
            bufs=bufs,
            e8_cb_f32=e8_cb_f32,
            partial_max=partial_max,
            partial_sum=partial_sum,
            partial_out=partial_out,
            out_f32=out_f32,
            spec=spec,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            inv_sqrt_d=inv_sqrt_d,
            start_offsets=start_offsets,
            mu_k_pre=mu_k_pre,
            page_cos=page_cos,
            page_sin=page_sin,
            slot_cos=slot_cos,
            slot_sin=slot_sin,
            nv_e8_lut_u32=nv_e8_lut_u32,
            seed_max=seed_max,
            skip_tau=skip_tau,
        )

    def close(self) -> None:
        if getattr(self, "mod", None) and self.mod.value:
            self.cuda.cuModuleUnload(self.mod)
            self.mod = ctypes.c_void_p(0)


def alloc_paged_kv_buffers_v2(
    torch_mod: Any,
    num_pages: int,
    n_kv_heads: int,
    spec: KVv2ScheduleSpec,
    device: Any,
) -> dict[str, Any]:
    """Allocate exact physical paged GPU KV buffers [num_pages, Hkv, 16, ...] matching billed bytes."""
    p = PAGE_SIZE_V2

    def z_i8(cols: int) -> Any:
        return (
            torch_mod.zeros((num_pages, n_kv_heads, p, cols), dtype=torch_mod.int8, device=device)
            if cols > 0
            else None
        )

    def z_u8(cols: int) -> Any:
        return (
            torch_mod.zeros((num_pages, n_kv_heads, p, cols), dtype=torch_mod.uint8, device=device)
            if cols > 0
            else None
        )

    def z_u16(cols: int) -> Any:
        return (
            torch_mod.zeros((num_pages, n_kv_heads, p, cols), dtype=torch_mod.uint16, device=device)
            if cols > 0
            else None
        )

    sc_shape = (num_pages, n_kv_heads) if spec.scale_mode == 2 else (num_pages, n_kv_heads, p)

    def z_sc16(active: bool) -> Any:
        return (
            torch_mod.zeros(sc_shape, dtype=torch_mod.uint16, device=device)
            if (active and spec.scale_mode != 1)
            else None
        )

    def z_sc8(active: bool) -> Any:
        return (
            torch_mod.zeros(sc_shape, dtype=torch_mod.uint8, device=device)
            if (active and spec.scale_mode == 1)
            else None
        )

    k_top_bytes = (spec.k_top_r // 2) if spec.k_top_bits == 4 else spec.k_top_r
    v_2b_blk = spec.head_dim // 8
    return {
        "k_top_i8": z_i8(k_top_bytes),
        "k_top_sc_f16": z_sc16(spec.k_top_r > 0),
        "k_top_sc_u8": z_sc8(spec.k_top_r > 0),
        "k_2b_u16": z_u16(spec.k_2b_blk),
        "k_2b_sc_f16": z_sc16(spec.k_2b_blk > 0),
        "k_2b_sc_u8": z_sc8(spec.k_2b_blk > 0),
        "k_e8q_u8": z_u8(spec.k_e8q_blk),
        "k_e8q_sc_f16": z_sc16(spec.k_e8q_blk > 0),
        "k_e8q_sc_u8": z_sc8(spec.k_e8q_blk > 0),
        "k_ood_flag": (
            torch_mod.zeros((num_pages, n_kv_heads, p), dtype=torch_mod.uint8, device=device)
            if spec.k_tail_dim > 0
            else None
        ),
        "k_tail_fb_i8": z_i8(spec.k_tail_dim),
        "k_tail_sc_f16": (
            torch_mod.zeros((num_pages, n_kv_heads, p), dtype=torch_mod.uint16, device=device)
            if spec.k_tail_dim > 0
            else None
        ),
        "v_2b_u16": z_u16(v_2b_blk),
        "v_2b_sc_f16": z_sc16(True),
        "v_2b_sc_u8": z_sc8(True),
    }


def apply_offline_value_folding_to_model(
    torch_mod: Any,
    model: Any,
    layer_folds: list[list[ValueFoldBasis]],
) -> list[tuple[Any, Any | None, Any]]:
    """Fold W_{V,h}' = A_h W_{V,h}, b_{V,h}' = A_h b_{V,h}, W_{O,q}' = W_{O,q} A_h^{-1} offline.

    Kept for Phase-0 W_O-metric Honest-Kill reproducibility (`bench/v2_phase0_value_shootout.py`).
    Production v2.1 runs on-chip FWHT inside `k_ez_kv_quant_append_v2` / `splitk_reduce_v2` with
    ZERO weight mutation.
    """
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    hd = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q))
    gqa = n_q // n_kv
    saved: list[tuple[Any, Any | None, Any]] = []

    with torch_mod.no_grad():
        for li, folds_h in enumerate(layer_folds):
            attn = model.model.layers[li].self_attn
            vw_orig = attn.v_proj.weight.detach().clone().cpu()
            vb_orig = (
                attn.v_proj.bias.detach().clone().cpu()
                if getattr(attn.v_proj, "bias", None) is not None
                else None
            )
            ow_orig = attn.o_proj.weight.detach().clone().cpu()
            saved.append((vw_orig, vb_orig, ow_orig))

            v_dev = attn.v_proj.weight.device
            o_dev = attn.o_proj.weight.device
            dt = attn.v_proj.weight.dtype
            vw_new = attn.v_proj.weight.detach().float().clone()
            vb_new = (
                attn.v_proj.bias.detach().float().clone()
                if getattr(attn.v_proj, "bias", None) is not None
                else None
            )
            ow_new = attn.o_proj.weight.detach().float().clone()

            for hi in range(n_kv):
                a_f = torch_mod.from_numpy(folds_h[hi].a_fold.astype(np.float32)).to(v_dev)
                a_i = torch_mod.from_numpy(folds_h[hi].a_inv.astype(np.float32)).to(o_dev)
                r0, r1 = hi * hd, (hi + 1) * hd
                vw_new[r0:r1, :] = a_f @ vw_new[r0:r1, :]
                if vb_new is not None:
                    vb_new[r0:r1] = a_f @ vb_new[r0:r1]
                for g in range(gqa):
                    qh = hi * gqa + g
                    c0, c1 = qh * hd, (qh + 1) * hd
                    ow_new[:, c0:c1] = ow_new[:, c0:c1] @ a_i

            attn.v_proj.weight.copy_(vw_new.to(dt))
            if vb_new is not None and attn.v_proj.bias is not None:
                attn.v_proj.bias.copy_(vb_new.to(dt))
            attn.o_proj.weight.copy_(ow_new.to(dt))
    return saved


def restore_offline_value_folding(
    torch_mod: Any,
    model: Any,
    saved: list[tuple[Any, Any | None, Any]],
) -> None:
    """Restore original uncompressed v_proj / o_proj weights losslessly."""
    with torch_mod.no_grad():
        for li, (vw_orig, vb_orig, ow_orig) in enumerate(saved):
            attn = model.model.layers[li].self_attn
            attn.v_proj.weight.copy_(vw_orig.to(attn.v_proj.weight.device))
            if vb_orig is not None and attn.v_proj.bias is not None:
                attn.v_proj.bias.copy_(vb_orig.to(attn.v_proj.bias.device))
            attn.o_proj.weight.copy_(ow_orig.to(attn.o_proj.weight.device))
