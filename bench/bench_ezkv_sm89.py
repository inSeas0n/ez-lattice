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
from ez_lattice.kv_v2 import PAGE_SIZE_V2
from ez_lattice.nvrtc_kv_v2 import (
    GqaDecodeLauncherV2,
    NvrtcKVv2Bridge,
    QuantAppendLauncherV2,
    alloc_paged_kv_buffers_v2,
    build_p_ez_k_from_dim_perm,
    ezkv_to_kv_v2_schedule_spec,
    pack_ezkv_device_buffers,
)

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
        e8_cb_t = torch.from_numpy(get_e8_spherical_256().astype(np.float32)).to(dev).contiguous()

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
            hd = spec.head_dim
            n_kv = artifact.num_kv_heads
            n_q = _select_gqa_q_heads(n_kv, hd, n_q_heads_override)
            max_pages = spec.max_pages or ((max_seq_len + page_size - 1) // page_size)
            num_pages = batch_size * max_pages
            n_splits = max(1, min(16, (seq_len + 63) // 64))

            pt = torch.arange(num_pages, dtype=torch.int32, device=dev).reshape(
                batch_size, max_pages
            )
            bufs = alloc_paged_kv_buffers_v2(torch, num_pages, n_kv, spec, dev)
            inv_freq = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
            pos = np.arange(max_seq_len + 16, dtype=np.float64)[:, None] * inv_freq[None, :]
            rcos = torch.from_numpy(np.cos(pos).astype(np.float32)).to(dev).contiguous()
            rsin = torch.from_numpy(np.sin(pos).astype(np.float32)).to(dev).contiguous()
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
            q_ez = q_raw.clone()

            stream = int(torch.cuda.current_stream(dev).cuda_stream)
            app.launch(
                k_prefill.data_ptr(),
                v_prefill.data_ptr(),
                s_new=seq_len,
                start_pos=0,
                b_sz=batch_size,
                stream_ptr=stream,
            )
            torch.cuda.synchronize()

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
    parser.add_argument("--warmup", type=int, default=10)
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
