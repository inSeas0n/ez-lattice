"""CLI readiness & sm_89 benchmark harness for `.ezkv` -> NVRTC v2.1 paged KV kernels.

Supports:
  - `--dry-run`: strictly 0 B GPU validation of `.ezkv` -> `KVv2ScheduleSpec` +
    `pack_ezkv_device_buffers` + `build_p_ez_k_from_dim_perm`, emitting a JSON readiness report.
  - Live `sm_89` mode (default without `--dry-run`): explicitly gates on
    `CUDA_VISIBLE_DEVICES != '-1'` and Ollama `/api/ps` `size_vram == 0` before touching CUDA.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from ez_lattice.ezkv_codec import (
    EZKV_SHA256_SIZE,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    build_identity_ezkv_artifact,
    load_ezkv_artifact,
)
from ez_lattice.kv_v2 import PAGE_SIZE_V2, decode_nv_e8_u16_np, decode_ue5m3_scale_np
from ez_lattice.nvrtc_kv_v2 import (
    GqaDecodeLauncherV2,
    KVv2ScheduleSpec,
    NvrtcKVv2Bridge,
    QuantAppendLauncherV2,
    alloc_paged_kv_buffers_v2,
    build_p_ez_k_from_dim_perm,
    ezkv_to_kv_v2_schedule_spec,
    pack_ezkv_device_buffers,
)
from ez_lattice.planner import orthogonal_band_equalizer

_DEFAULT_SIBLING_V2_3_DIR = Path(__file__).resolve().parents[2] / "SphereLUT" / "results" / "v2_3"
_DEFAULT_SIBLING_FILES = ("qwen3_0p6b.ezkv", "qwen25_7b.ezkv", "qwen3_14b.ezkv")
_OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"


def check_ollama_vram_zero(timeout_s: float = 2.0) -> dict[str, Any]:
    """Query local Ollama `/api/ps` with loopback proxy bypass and report GPU VRAM usage."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(_OLLAMA_PS_URL, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", [])
        total_vram = sum(int(m.get("size_vram", 0)) for m in models)
        return {
            "ollama_reachable": True,
            "models_loaded": len(models),
            "size_vram": total_vram,
            "vram_zero": total_vram == 0,
        }
    except Exception as exc:
        return {
            "ollama_reachable": False,
            "models_loaded": 0,
            "size_vram": 0,
            "vram_zero": True,
            "note": f"{type(exc).__name__}: {exc}",
        }


def _discover_targets(ezkv_args: list[str] | None) -> list[tuple[str, EzKvArtifact]]:
    """Resolve explicit `.ezkv` paths, sibling SphereLUT artifacts, or synthetic fallback."""
    if ezkv_args:
        targets: list[tuple[str, EzKvArtifact]] = []
        for raw_path in ezkv_args:
            p = Path(raw_path)
            targets.append((p.name, load_ezkv_artifact(p)))
        return targets

    v23_dir = Path(os.environ.get("EZLATTICE_SPHERELUT_V2_3_DIR", str(_DEFAULT_SIBLING_V2_3_DIR)))
    discovered: list[tuple[str, EzKvArtifact]] = []
    for fname in _DEFAULT_SIBLING_FILES:
        candidate = v23_dir / fname
        if candidate.is_file():
            discovered.append((fname, load_ezkv_artifact(candidate)))
    if discovered:
        return discovered

    return [
        (
            "synthetic_profile1_64B_d128",
            build_identity_ezkv_artifact(
                num_layers=4,
                num_kv_heads=4,
                head_dim=128,
                profile_id=PROFILE_EZLATTICE2_64B,
            ),
        ),
        (
            "synthetic_profile2_96B_d128",
            build_identity_ezkv_artifact(
                num_layers=4,
                num_kv_heads=4,
                head_dim=128,
                profile_id=PROFILE_EZLATTICE3_96B,
            ),
        ),
    ]


def _select_gqa_q_heads(num_kv_heads: int, head_dim: int, override: int | None) -> int:
    if override is not None:
        return override
    if head_dim == 128:
        if num_kv_heads == 4:
            return 28  # G=7 (Qwen2.5-7B)
        return 4 * num_kv_heads  # G=4 (Qwen3-0.6B / Qwen3-14B)
    return 4 * num_kv_heads  # G=4 for head_dim=64


def validate_target_dry_run(
    label: str,
    artifact: EzKvArtifact,
    *,
    max_seq_len: int,
    page_size: int,
) -> dict[str, Any]:
    """Validate `.ezkv` -> `KVv2ScheduleSpec` + packed buffers + `P_EZ_K` strictly at 0 B GPU."""
    spec = ezkv_to_kv_v2_schedule_spec(artifact, max_seq_len=max_seq_len, page_size=page_size)
    budget = spec.exact_bytes(ood_rate=0.0)
    expected_sha = artifact.to_bytes()[-EZKV_SHA256_SIZE:]

    half = spec.head_dim // 2
    ref_dims = np.arange(spec.head_dim, dtype=np.int32)
    ref_step = np.full(half, half, dtype=np.int32)

    layer0_packed: dict[str, np.ndarray] | None = None
    for li in range(artifact.num_layers):
        packed = pack_ezkv_device_buffers(artifact, layer_idx=li)
        if li == 0:
            layer0_packed = packed
        for arr in packed.values():
            if not arr.flags.c_contiguous:
                raise RuntimeError(f"Non-contiguous packed array for {label} layer {li}")
        if packed["sha256_digest"].tobytes() != expected_sha:
            raise RuntimeError(f"SHA-256 provenance mismatch for {label} layer {li}")
        for hi in range(artifact.num_kv_heads):
            row = packed["dim_perm"][hi]
            if not np.array_equal(np.sort(row), ref_dims):
                raise RuntimeError(f"Non-bijective dim_perm for {label} layer {li} head {hi}")
            if not np.array_equal(row[1::2] - row[0::2], ref_step):
                raise RuntimeError(f"Split RoPE pair in dim_perm for {label} layer {li} head {hi}")

    assert layer0_packed is not None
    p_ez_k = build_p_ez_k_from_dim_perm(layer0_packed["dim_perm"], spec)
    eye = np.eye(spec.head_dim, dtype=np.float32)
    max_orth_err = max(
        float(np.max(np.abs(p_ez_k[hi].T @ p_ez_k[hi] - eye)))
        for hi in range(artifact.num_kv_heads)
    )
    if max_orth_err >= 1e-5:
        raise RuntimeError(f"P_EZ_K orthogonality failed for {label}: err={max_orth_err}")

    ready_for_sm89 = spec.v_resid_e8q_blk == 0
    row: dict[str, Any] = {
        "label": label,
        "profile_id": spec.profile_id,
        "num_layers": artifact.num_layers,
        "num_kv_heads": artifact.num_kv_heads,
        "head_dim": spec.head_dim,
        "max_seq_len": spec.max_seq_len,
        "page_size": spec.page_size,
        "max_pages": spec.max_pages,
        "k_bytes": budget["k_bytes"],
        "v_bytes": budget["v_bytes"],
        "total_bytes_per_tok_head": budget["total_bytes_per_tok_head"],
        "compression_vs_fp16": budget["compression_vs_fp16"],
        "per_head_byte_stride": int(layer0_packed["per_head_byte_stride"][0]),
        "ezkv_entry_byte_stride": int(layer0_packed["ezkv_entry_byte_stride"][0]),
        "layers_verified": artifact.num_layers,
        "p_ez_k_max_orth_err": round(max_orth_err, 9),
        "sha256_prefix": expected_sha.hex()[:16],
        "ready_for_sm89": ready_for_sm89,
    }
    if not ready_for_sm89:
        row["sm89_unsupported_reason"] = "v_resid_e8q_not_yet_in_sm89_kernel"
    return row


def _cpu_fp32_decode_reference(
    torch_mod: Any,
    bufs: dict[str, Any],
    page_table: Any,
    spec: KVv2ScheduleSpec,
    e8_cb_np: np.ndarray,
    q_ez_f32: np.ndarray,
    q_raw_f32: np.ndarray,
    mu_k_pre_np: np.ndarray,
    rcos_np: np.ndarray,
    rsin_np: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Exact CPU NumPy FP32 paged-KV dequant + RoPE-mean Split-K GQA attention reference."""
    pt_np = page_table.cpu().numpy()
    batch_size, max_pages = pt_np.shape
    n_q = q_ez_f32.shape[1]
    n_kv = mu_k_pre_np.shape[0]
    g = n_q // n_kv
    hd = spec.head_dim
    half = hd // 2
    p = spec.page_size
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(hd)))

    def _u16_np(t: Any) -> np.ndarray:
        return t.view(torch_mod.int16).cpu().numpy().view(np.uint16)

    def _decode_scale(key_prefix: str, pgs: np.ndarray) -> np.ndarray:
        if spec.scale_mode == 1:
            raw = bufs[f"{key_prefix}_u8"].cpu().numpy()[pgs]
            return (
                decode_ue5m3_scale_np(raw)
                .transpose(1, 0, 2)
                .reshape(n_kv, max_pages * p)[:, :seq_len]
            )
        raw16 = bufs[f"{key_prefix}_f16"].view(torch_mod.float16).cpu().numpy()[pgs]
        return raw16.astype(np.float32).transpose(1, 0, 2).reshape(n_kv, max_pages * p)[:, :seq_len]

    h_fwht = orthogonal_band_equalizer(hd).astype(np.float32) if spec.v_apply_fwht else None
    out_ref = np.zeros((batch_size, n_q, hd), dtype=np.float32)

    k_top_all = bufs["k_top_i8"].view(torch_mod.uint8).cpu().numpy() if spec.k_top_r > 0 else None
    k_2b_all = _u16_np(bufs["k_2b_u16"]) if spec.k_2b_blk > 0 else None
    k_e8q_all = bufs["k_e8q_u8"].cpu().numpy() if spec.k_e8q_blk > 0 else None
    v_2b_all = _u16_np(bufs["v_2b_u16"])
    k_ood_all = bufs["k_ood_flag"].cpu().numpy() if spec.k_tail_dim > 0 else None
    k_fb_all = bufs["k_tail_fb_i8"].cpu().numpy() if spec.k_tail_dim > 0 else None
    k_fsc_all = (
        bufs["k_tail_sc_f16"].view(torch_mod.float16).cpu().numpy().astype(np.float32)
        if spec.k_tail_dim > 0
        else None
    )

    ca = rcos_np[:seq_len]
    sa = rsin_np[:seq_len]

    for bi in range(batch_size):
        pgs = pt_np[bi]
        k_z = np.zeros((n_kv, seq_len, hd), dtype=np.float32)
        if k_top_all is not None:
            pk = k_top_all[pgs].transpose(1, 0, 2, 3).reshape(n_kv, max_pages * p, -1)[:, :seq_len]
            sc_k1 = _decode_scale("k_top_sc", pgs)
            if spec.k_top_bits == 4:
                q4 = np.empty((n_kv, seq_len, spec.k_top_r), dtype=np.float32)
                q4[..., 0::2] = (pk & 0xF).astype(np.int32) - 8
                q4[..., 1::2] = ((pk >> 4) & 0xF).astype(np.int32) - 8
                k_z[..., : spec.k_top_r] = q4 * (sc_k1[..., None] / np.float32(7.0))
            else:
                q8 = pk.view(np.int8).astype(np.float32)
                k_z[..., : spec.k_top_r] = q8 * (sc_k1[..., None] / np.float32(127.0))

        o2 = spec.k_top_r
        e2 = o2 + spec.k_2b_blk * 8
        if k_2b_all is not None:
            c2 = (
                k_2b_all[pgs]
                .transpose(1, 0, 2, 3)
                .reshape(n_kv, max_pages * p, spec.k_2b_blk)[:, :seq_len]
            )
            sc_k2 = _decode_scale("k_2b_sc", pgs)
            if spec.codec_mode == 0:
                pts = decode_nv_e8_u16_np(c2.reshape(-1)).reshape(n_kv, seq_len, -1)
            else:
                c2i = c2.astype(np.int64)
                pts = (e8_cb_np[c2i & 0xFF] + np.float32(0.55) * e8_cb_np[c2i >> 8]).reshape(
                    n_kv, seq_len, -1
                )
            k_z[..., o2:e2] = pts * sc_k2[..., None]

        e3 = e2 + spec.k_e8q_blk * 8
        if k_e8q_all is not None:
            c3 = (
                k_e8q_all[pgs]
                .transpose(1, 0, 2, 3)
                .reshape(n_kv, max_pages * p, spec.k_e8q_blk)[:, :seq_len]
                .astype(np.int64)
            )
            sc_k3 = _decode_scale("k_e8q_sc", pgs)
            k_z[..., e2:e3] = e8_cb_np[c3].reshape(n_kv, seq_len, -1) * sc_k3[..., None]

        if (
            spec.k_tail_dim > 0
            and k_ood_all is not None
            and k_fb_all is not None
            and k_fsc_all is not None
        ):
            om = (k_ood_all[pgs].transpose(1, 0, 2).reshape(n_kv, max_pages * p)[:, :seq_len]) != 0
            fb = (
                k_fb_all[pgs]
                .transpose(1, 0, 2, 3)
                .reshape(n_kv, max_pages * p, spec.k_tail_dim)[:, :seq_len]
                .astype(np.float32)
            )
            fsc = k_fsc_all[pgs].transpose(1, 0, 2).reshape(n_kv, max_pages * p)[:, :seq_len]
            k_z[..., e3:] = np.where(
                om[..., None], fb * (fsc[..., None] / np.float32(127.0)), np.float32(0.0)
            )

        vc = v_2b_all[pgs].transpose(1, 0, 2, 3).reshape(n_kv, max_pages * p, hd // 8)[:, :seq_len]
        vsc = _decode_scale("v_2b_sc", pgs)
        if spec.codec_mode == 0:
            v_pts = decode_nv_e8_u16_np(vc.reshape(-1)).reshape(n_kv, seq_len, hd)
        else:
            vci = vc.astype(np.int64)
            v_pts = (e8_cb_np[vci & 0xFF] + np.float32(0.55) * e8_cb_np[vci >> 8]).reshape(
                n_kv, seq_len, hd
            )
        vz = v_pts * vsc[..., None]
        v_amb = vz @ h_fwht if h_fwht is not None else vz

        for kvh in range(n_kv):
            ma = mu_k_pre_np[kvh, :half]
            mb = mu_k_pre_np[kvh, half:]
            rm_mu = np.concatenate([ma * ca - mb * sa, mb * ca + ma * sa], axis=-1)
            for gi in range(g):
                qh = kvh * g + gi
                dots = (k_z[kvh] @ q_ez_f32[bi, qh]) + (rm_mu @ q_raw_f32[bi, qh])
                logits = dots * inv_sqrt_d
                logits = logits - np.max(logits)
                exps = np.exp(logits).astype(np.float32)
                w = exps / np.sum(exps, dtype=np.float32)
                out_ref[bi, qh] = w @ v_amb[kvh]
    return out_ref


def run_live_sm89_benchmark(
    targets: list[tuple[str, EzKvArtifact]],
    *,
    max_seq_len: int,
    page_size: int,
    seq_len: int,
    batch_size: int,
    n_q_heads_override: int | None,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    """Run live sm_89 append + Split-K GQA decode parity & latency benchmark."""
    # Pre-validate schedules at 0 B GPU so unsupported profiles fail closed before CUDA init.
    for label, artifact in targets:
        pre_spec = ezkv_to_kv_v2_schedule_spec(
            artifact, max_seq_len=max_seq_len, page_size=page_size
        )
        if pre_spec.v_resid_e8q_blk > 0:
            raise ValueError(
                f"Target {label!r} uses profile_id={pre_spec.profile_id} "
                f"(v_resid_e8q_blk={pre_spec.v_resid_e8q_blk}): v_resid_e8q_not_yet_in_sm89_kernel"
            )
        if seq_len > max_seq_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_seq_len={max_seq_len}")

    import torch

    from ez_lattice.lattices import get_e8_spherical_256

    if not torch.cuda.is_available():
        raise RuntimeError("Live sm_89 mode requested, but torch.cuda.is_available() is False")

    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)
    bridge = NvrtcKVv2Bridge()
    results: list[dict[str, Any]] = []
    try:
        max_local = max(int(a.get("local_bytes", -1)) for a in bridge.kernel_attrs.values())
        if max_local != 0:
            raise RuntimeError(f"sm_89 zero-spill gate failed: max local_bytes={max_local}")
        lut_u32 = bridge.get_nv_e8_lut_u32(torch, dev)
        e8_cb_np = get_e8_spherical_256().astype(np.float32)
        e8_cb_t = torch.from_numpy(e8_cb_np).to(dev).contiguous()

        for label, artifact in targets:
            row = validate_target_dry_run(
                label, artifact, max_seq_len=max_seq_len, page_size=page_size
            )
            spec = ezkv_to_kv_v2_schedule_spec(
                artifact, max_seq_len=max_seq_len, page_size=page_size
            )
            if spec.v_resid_e8q_blk > 0:
                raise ValueError(
                    f"Target {label!r} uses profile_id={spec.profile_id} "
                    f"(v_resid_e8q_blk={spec.v_resid_e8q_blk}): v_resid_e8q_not_yet_in_sm89_kernel"
                )
            packed = pack_ezkv_device_buffers(artifact, layer_idx=0)
            p_ez_k_np = build_p_ez_k_from_dim_perm(packed["dim_perm"], spec)
            p_ez_k_t = torch.from_numpy(p_ez_k_np).to(dev).contiguous()
            mu_k_t = torch.from_numpy(packed["mu_k_pre"]).to(dev).contiguous()

            hd = spec.head_dim
            n_kv = artifact.num_kv_heads
            n_q = _select_gqa_q_heads(n_kv, hd, n_q_heads_override)
            g = n_q // n_kv
            max_pages = spec.max_pages or ((max_seq_len + page_size - 1) // page_size)
            num_pages = batch_size * max_pages
            n_splits = max(1, min(16, (seq_len + 63) // 64))

            pt = torch.arange(num_pages, dtype=torch.int32, device=dev).reshape(
                batch_size, max_pages
            )
            bufs = alloc_paged_kv_buffers_v2(torch, num_pages, n_kv, spec, dev)
            inv_freq = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
            pos = np.arange(max_seq_len + 16, dtype=np.float64)[:, None] * inv_freq[None, :]
            rcos_np = np.cos(pos).astype(np.float32)
            rsin_np = np.sin(pos).astype(np.float32)
            rcos = torch.from_numpy(rcos_np).to(dev).contiguous()
            rsin = torch.from_numpy(rsin_np).to(dev).contiguous()
            p_idx = np.arange(max_pages, dtype=np.float64)[:, None] * page_size * inv_freq[None, :]
            pcos = torch.from_numpy(np.cos(p_idx).astype(np.float32)).to(dev).contiguous()
            psin = torch.from_numpy(np.sin(p_idx).astype(np.float32)).to(dev).contiguous()
            sl_idx = np.arange(page_size, dtype=np.float64)[:, None] * inv_freq[None, :]
            scos_t = torch.from_numpy(np.cos(sl_idx).T.astype(np.float32)).to(dev).contiguous()
            ssin_t = torch.from_numpy(np.sin(sl_idx).T.astype(np.float32)).to(dev).contiguous()

            p_max = torch.empty((batch_size, n_q, n_splits), dtype=torch.float32, device=dev)
            p_sum = torch.empty((batch_size, n_q, n_splits), dtype=torch.float32, device=dev)
            p_out = torch.empty((batch_size, n_q, n_splits, hd), dtype=torch.float32, device=dev)
            out_f32 = torch.empty((batch_size, n_q, hd), dtype=torch.float32, device=dev)

            app = QuantAppendLauncherV2.from_ezkv(
                bridge,
                artifact,
                layer_idx=0,
                e8_cb_f32=e8_cb_t,
                page_table=pt,
                bufs=bufs,
                max_seq_len=max_seq_len,
                page_size=page_size,
                rope_cos=rcos,
                rope_sin=rsin,
            )
            dec = GqaDecodeLauncherV2.from_ezkv(
                bridge,
                artifact,
                layer_idx=0,
                page_table=pt,
                bufs=bufs,
                e8_cb_f32=e8_cb_t,
                partial_max=p_max,
                partial_sum=p_sum,
                partial_out=p_out,
                out_f32=out_f32,
                n_q_heads=n_q,
                max_seq_len=max_seq_len,
                page_size=page_size,
                page_cos=pcos,
                page_sin=psin,
                slot_cos=scos_t,
                slot_sin=ssin_t,
                nv_e8_lut_u32=lut_u32,
            )

            rng = np.random.default_rng(20261227)
            k_prefill = (
                torch.from_numpy(
                    rng.standard_normal((batch_size, n_kv, seq_len, hd)).astype(np.float32)
                )
                .to(dev, dtype=torch.bfloat16)
                .contiguous()
            )
            v_prefill = (
                torch.from_numpy(
                    rng.standard_normal((batch_size, n_kv, seq_len, hd)).astype(np.float32)
                )
                .to(dev, dtype=torch.bfloat16)
                .contiguous()
            )
            k_one = k_prefill[:, :, :1, :].contiguous()
            v_one = v_prefill[:, :, :1, :].contiguous()
            q_raw = (
                torch.from_numpy(rng.standard_normal((batch_size, n_q, hd)).astype(np.float32))
                .to(dev, dtype=torch.bfloat16)
                .contiguous()
            )
            q_ez = (
                torch.einsum(
                    "bhgd,hkd->bhgk",
                    q_raw.view(batch_size, n_kv, g, hd).float(),
                    p_ez_k_t,
                )
                .reshape(batch_size, n_q, hd)
                .to(torch.bfloat16)
                .contiguous()
            )

            stream = int(torch.cuda.current_stream(dev).cuda_stream)
            app.launch(
                k_prefill.data_ptr(),
                v_prefill.data_ptr(),
                s_new=seq_len,
                start_pos=0,
                b_sz=batch_size,
                stream_ptr=stream,
            )
            dec.launch(
                q_ez.data_ptr(),
                q_raw.data_ptr(),
                seq_len=seq_len,
                n_splits=n_splits,
                b_sz=batch_size,
                stream_ptr=stream,
            )
            torch.cuda.synchronize()
            if not bool(torch.isfinite(out_f32).all().item()):
                raise RuntimeError(f"Non-finite decode output on sm_89 for {label}")

            # 1. Exact fast-launcher vs slow reference API parity on sm_89
            bufs_ref = alloc_paged_kv_buffers_v2(torch, num_pages, n_kv, spec, dev)
            p_max_r = torch.empty_like(p_max)
            p_sum_r = torch.empty_like(p_sum)
            p_out_r = torch.empty_like(p_out)
            out_ref_slow = torch.empty_like(out_f32)
            bridge.launch_quant_append_v2(
                k_prefill,
                v_prefill,
                p_ez_k_t,
                None,
                e8_cb_t,
                pt,
                bufs_ref,
                spec,
                start_pos=0,
                stream_ptr=stream,
                mu_k_pre=mu_k_t,
                rope_cos=rcos,
                rope_sin=rsin,
            )
            bridge.launch_gqa_decode_v2(
                q_ez,
                pt,
                bufs_ref,
                e8_cb_t,
                p_max_r,
                p_sum_r,
                p_out_r,
                out_ref_slow,
                spec,
                seq_len=seq_len,
                n_q_heads=n_q,
                n_kv_heads=n_kv,
                n_splits=n_splits,
                inv_sqrt_d=1.0 / math.sqrt(float(hd)),
                stream_ptr=stream,
                q_raw_bf16=q_raw,
                mu_k_pre=mu_k_t,
                page_cos=pcos,
                page_sin=psin,
                slot_cos=scos_t,
                slot_sin=ssin_t,
                nv_e8_lut_u32=lut_u32,
            )
            torch.cuda.synchronize()
            launcher_parity_err = float((out_f32 - out_ref_slow).abs().max().item())
            if launcher_parity_err > 1e-5:
                raise RuntimeError(
                    f"Fast-vs-slow launcher parity failed for {label}: err={launcher_parity_err}"
                )
            del bufs_ref, p_max_r, p_sum_r, p_out_r, out_ref_slow

            # 2. Exact CPU NumPy FP32 paged-KV attention parity against sm_89 decode output
            out_cpu_ref = _cpu_fp32_decode_reference(
                torch,
                bufs,
                pt,
                spec,
                e8_cb_np,
                q_ez.float().cpu().numpy(),
                q_raw.float().cpu().numpy(),
                packed["mu_k_pre"],
                rcos_np,
                rsin_np,
                seq_len,
            )
            cpu_parity_err = float(np.max(np.abs(out_f32.cpu().numpy() - out_cpu_ref)))
            if cpu_parity_err > 1e-5:
                raise RuntimeError(
                    f"CPU-vs-GPU FP32 attention parity failed for {label}: err={cpu_parity_err}"
                )

            for _ in range(warmup):
                app.launch(
                    k_one.data_ptr(),
                    v_one.data_ptr(),
                    s_new=1,
                    start_pos=seq_len - 1,
                    b_sz=batch_size,
                    stream_ptr=stream,
                )
                dec.launch(
                    q_ez.data_ptr(),
                    q_raw.data_ptr(),
                    seq_len=seq_len,
                    n_splits=n_splits,
                    b_sz=batch_size,
                    stream_ptr=stream,
                )
            torch.cuda.synchronize()

            app_us_list: list[float] = []
            dec_us_list: list[float] = []
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            for _ in range(iters):
                e0.record()
                app.launch(
                    k_one.data_ptr(),
                    v_one.data_ptr(),
                    s_new=1,
                    start_pos=seq_len - 1,
                    b_sz=batch_size,
                    stream_ptr=stream,
                )
                e1.record()
                torch.cuda.synchronize()
                app_us_list.append(float(e0.elapsed_time(e1)) * 1000.0)

                e0.record()
                dec.launch(
                    q_ez.data_ptr(),
                    q_raw.data_ptr(),
                    seq_len=seq_len,
                    n_splits=n_splits,
                    b_sz=batch_size,
                    stream_ptr=stream,
                )
                e1.record()
                torch.cuda.synchronize()
                dec_us_list.append(float(e0.elapsed_time(e1)) * 1000.0)

            if not bool(torch.isfinite(out_f32).all().item()):
                raise RuntimeError(f"Non-finite decode output on sm_89 for {label}")

            dec_med_us = float(np.median(dec_us_list))
            app_med_us = float(np.median(app_us_list))
            kv_bytes_read = float(batch_size * n_kv * seq_len * row["per_head_byte_stride"])
            eff_gb_s = (kv_bytes_read / (dec_med_us * 1e-6)) / 1e9 if dec_med_us > 0.0 else 0.0

            row.update(
                {
                    "n_q_heads": n_q,
                    "seq_len": seq_len,
                    "batch_size": batch_size,
                    "n_splits": n_splits,
                    "max_local_spill_bytes": max_local,
                    "launcher_parity_max_abs_err": round(launcher_parity_err, 12),
                    "cpu_fp32_parity_max_abs_err": round(cpu_parity_err, 12),
                    "quant_append_median_us": round(app_med_us, 3),
                    "gqa_decode_median_us": round(dec_med_us, 3),
                    "effective_kv_bw_gb_s": round(eff_gb_s, 3),
                    "output_finite": True,
                }
            )
            results.append(row)
    finally:
        bridge.close()
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EZ-Lattice `.ezkv` -> NVRTC sm_89 readiness & benchmark harness"
    )
    parser.add_argument(
        "--ezkv",
        nargs="*",
        default=None,
        help="Optional `.ezkv` artifact path(s). Defaults to sibling SphereLUT v2_3 or synthetic.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="0 B GPU readiness validation only (validates schedule spec + packed host buffers).",
    )
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--page-size", type=int, default=PAGE_SIZE_V2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-q-heads", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output report path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    ollama = check_ollama_vram_zero()
    targets = _discover_targets(args.ezkv)

    if args.dry_run:
        rows = [
            validate_target_dry_run(
                label, art, max_seq_len=args.max_seq_len, page_size=args.page_size
            )
            for label, art in targets
        ]
        report: dict[str, Any] = {
            "ok": True,
            "mode": "dry_run",
            "gpu_bytes_allocated": 0,
            "cuda_visible_devices": cvd,
            "ollama": ollama,
            "targets": rows,
        }
    else:
        if cvd is not None and cvd.strip() in ("", "-1", "none", "None"):
            print(
                json.dumps(
                    {
                        "ok": False,
                        "mode": "sm89_live",
                        "error": f"Refusing live GPU run while CUDA_VISIBLE_DEVICES={cvd!r}",
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2
        if not ollama["vram_zero"]:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "mode": "sm89_live",
                        "error": (
                            f"Refusing live GPU run while Ollama size_vram={ollama['size_vram']} != 0"
                        ),
                        "ollama": ollama,
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2
        rows = run_live_sm89_benchmark(
            targets,
            max_seq_len=args.max_seq_len,
            page_size=args.page_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            n_q_heads_override=args.n_q_heads,
            warmup=args.warmup,
            iters=args.iters,
        )
        report = {
            "ok": True,
            "mode": "sm89_live",
            "cuda_visible_devices": cvd,
            "ollama": ollama,
            "targets": rows,
        }

    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8", newline="\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
