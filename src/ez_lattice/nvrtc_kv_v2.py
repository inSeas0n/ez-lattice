"""EZ-Lattice v2.0 NVRTC-to-PyTorch bridge for zero-#include sm_89 paged KV lifecycle."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .kv_v2 import DEFAULT_NV_E8_BETA, PAGE_SIZE_V2, ValueFoldBasis, compute_v2_kv_bytes_per_tok


@dataclass(frozen=True)
class KVv2ScheduleSpec:
    """Exact compile/runtime band schedule for paged sm_89 KV lifecycle (all multiples of 8)."""

    head_dim: int
    k_top_r: int
    k_top_bits: int
    k_nve8_blk: int
    k_e8q_blk: int
    k_tail_dim: int
    v_top_r: int
    v_top_bits: int
    v_nve8_blk: int
    v_e8q_blk: int
    scale_mode: int = 1  # 0=fp16, 1=ue5m3, 2=page16_fp16
    beta: float = DEFAULT_NV_E8_BETA

    def exact_bytes(self, ood_rate: float = 0.005) -> dict[str, float]:
        mode_str = {0: "fp16", 1: "ue5m3", 2: "page16_fp16"}[self.scale_mode]
        return compute_v2_kv_bytes_per_tok(
            head_dim=self.head_dim,
            k_top_r=self.k_top_r,
            k_top_bits=self.k_top_bits,
            k_nve8_dim=self.k_nve8_blk * 8,
            k_e8q_dim=self.k_e8q_blk * 8,
            k_nr16_dim=0,
            v_top_r=self.v_top_r,
            v_top_bits=self.v_top_bits,
            v_nve8_dim=self.v_nve8_blk * 8,
            v_e8q_dim=self.v_e8q_blk * 8,
            scale_mode=mode_str,
            ood_trigger_rate=ood_rate,
            page_size=PAGE_SIZE_V2,
        )


def _dummy_ptr(t: Any | None) -> int:
    return 0 if t is None else int(t.data_ptr())


class NvrtcKVv2Bridge:
    """Zero-nvcc dynamic NVRTC bridge for EZ-Lattice v2.0 paged sm_89 KV kernels."""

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

        def _get(name: bytes) -> ctypes.c_void_p:
            fn = ctypes.c_void_p(0)
            rc_k = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name)
            if rc_k != 0:
                raise RuntimeError(f"cuModuleGetFunction({name.decode()}) failed rc={rc_k}")
            return fn

        self.fn_nv_e8_rt = _get(b"k_ez_nv_e8_roundtrip_v2")
        self.fn_quant_append = _get(b"k_ez_kv_quant_append_v2")
        self.fn_reduce = _get(b"k_ez_kv_gqa_splitk_reduce")
        self.fn_decode_map: dict[tuple[int, int], ctypes.c_void_p] = {
            (1, 64): _get(b"k_ez_kv_gqa_v2_g1_d64"),
            (4, 64): _get(b"k_ez_kv_gqa_v2_g4_d64"),
            (1, 128): _get(b"k_ez_kv_gqa_v2_g1_d128"),
            (4, 128): _get(b"k_ez_kv_gqa_v2_g4_d128"),
            (7, 128): _get(b"k_ez_kv_gqa_v2_g7_d128"),
            (8, 128): _get(b"k_ez_kv_gqa_v2_g8_d128"),
        }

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
    ) -> None:
        b_sz, n_kv_heads, s_new, hd = [int(x) for x in k_in_bf16.shape]
        max_pages = int(page_table.shape[1])
        args = [
            ctypes.c_uint64(k_in_bf16.data_ptr()),
            ctypes.c_uint64(v_in_bf16.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(p_ez_k)),
            ctypes.c_uint64(_dummy_ptr(tau_ood_sq)),
            ctypes.c_uint64(e8_cb_f32.data_ptr()),
            ctypes.c_uint64(page_table.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_nve8_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_nve8_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_nve8_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_ood_flag"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_fb_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_nve8_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_nve8_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_nve8_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_e8q_sc_u8"])),
            ctypes.c_uint32(s_new),
            ctypes.c_uint32(start_pos),
            ctypes.c_uint32(max_pages),
            ctypes.c_uint32(n_kv_heads),
            ctypes.c_uint32(hd),
            ctypes.c_uint32(spec.k_top_r),
            ctypes.c_uint32(spec.k_top_bits),
            ctypes.c_uint32(spec.k_nve8_blk),
            ctypes.c_uint32(spec.k_e8q_blk),
            ctypes.c_uint32(spec.k_tail_dim),
            ctypes.c_uint32(spec.v_top_r),
            ctypes.c_uint32(spec.v_top_bits),
            ctypes.c_uint32(spec.v_nve8_blk),
            ctypes.c_uint32(spec.v_e8q_blk),
            ctypes.c_uint32(spec.scale_mode),
            ctypes.c_float(1.0 / spec.beta),
        ]
        self._launch(self.fn_quant_append, (s_new, n_kv_heads, b_sz), (128, 1, 1), args, stream_ptr)

    def launch_gqa_decode_v2(
        self,
        q_bf16: Any,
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
    ) -> None:
        b_sz = int(q_bf16.shape[0])
        max_pages = int(page_table.shape[1])
        g = n_q_heads // n_kv_heads
        fn1 = self.fn_decode_map.get((g, spec.head_dim))
        if fn1 is None:
            raise ValueError(f"Unsupported (G={g}, HD={spec.head_dim}) in v2 decode map")

        args1 = [
            ctypes.c_uint64(q_bf16.data_ptr()),
            ctypes.c_uint64(page_table.data_ptr()),
            ctypes.c_uint64(_dummy_ptr(start_offsets)),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_nve8_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_nve8_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_nve8_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_e8q_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_ood_flag"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_fb_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["k_tail_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_top_i8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_top_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_top_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_nve8_u16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_nve8_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_nve8_sc_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_e8q_u8"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_e8q_sc_f16"])),
            ctypes.c_uint64(_dummy_ptr(bufs["v_e8q_sc_u8"])),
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
            ctypes.c_uint32(spec.k_nve8_blk),
            ctypes.c_uint32(spec.k_e8q_blk),
            ctypes.c_uint32(spec.k_tail_dim),
            ctypes.c_uint32(spec.v_top_r),
            ctypes.c_uint32(spec.v_top_bits),
            ctypes.c_uint32(spec.v_nve8_blk),
            ctypes.c_uint32(spec.v_e8q_blk),
            ctypes.c_uint32(spec.scale_mode),
            ctypes.c_uint32(n_splits),
            ctypes.c_float(inv_sqrt_d),
        ]
        self._launch(fn1, (n_splits, n_kv_heads, b_sz), (128, 1, 1), args1, stream_ptr)

        args2 = [
            ctypes.c_uint64(partial_max.data_ptr()),
            ctypes.c_uint64(partial_sum.data_ptr()),
            ctypes.c_uint64(partial_out.data_ptr()),
            ctypes.c_uint64(out_f32.data_ptr()),
            ctypes.c_uint32(n_q_heads),
            ctypes.c_uint32(spec.head_dim),
            ctypes.c_uint32(n_splits),
        ]
        self._launch(self.fn_reduce, (n_q_heads, b_sz, 1), (spec.head_dim, 1, 1), args2, stream_ptr)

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
    v_top_bytes = (spec.v_top_r // 2) if spec.v_top_bits == 4 else spec.v_top_r
    return {
        "k_top_i8": z_i8(k_top_bytes),
        "k_top_sc_f16": z_sc16(spec.k_top_r > 0),
        "k_top_sc_u8": z_sc8(spec.k_top_r > 0),
        "k_nve8_u16": z_u16(spec.k_nve8_blk),
        "k_nve8_sc_f16": z_sc16(spec.k_nve8_blk > 0),
        "k_nve8_sc_u8": z_sc8(spec.k_nve8_blk > 0),
        "k_e8q_u8": z_u8(spec.k_e8q_blk),
        "k_e8q_sc_f16": z_sc16(spec.k_e8q_blk > 0),
        "k_e8q_sc_u8": z_sc8(spec.k_e8q_blk > 0),
        "k_ood_flag": torch_mod.zeros((num_pages, n_kv_heads, p), dtype=torch_mod.uint8, device=device) if spec.k_tail_dim > 0 else None,
        "k_tail_fb_i8": z_i8(spec.k_tail_dim),
        "k_tail_sc_f16": torch_mod.zeros((num_pages, n_kv_heads, p), dtype=torch_mod.uint16, device=device) if spec.k_tail_dim > 0 else None,
        "v_top_i8": z_i8(v_top_bytes),
        "v_top_sc_f16": z_sc16(spec.v_top_r > 0),
        "v_top_sc_u8": z_sc8(spec.v_top_r > 0),
        "v_nve8_u16": z_u16(spec.v_nve8_blk),
        "v_nve8_sc_f16": z_sc16(spec.v_nve8_blk > 0),
        "v_nve8_sc_u8": z_sc8(spec.v_nve8_blk > 0),
        "v_e8q_u8": z_u8(spec.v_e8q_blk),
        "v_e8q_sc_f16": z_sc16(spec.v_e8q_blk > 0),
        "v_e8q_sc_u8": z_sc8(spec.v_e8q_blk > 0),
    }


def apply_offline_value_folding_to_model(
    torch_mod: Any,
    model: Any,
    layer_folds: list[list[ValueFoldBasis]],
) -> list[tuple[Any, Any | None, Any]]:
    """Fold W_{V,h}' = A_h W_{V,h}, b_{V,h}' = A_h b_{V,h}, W_{O,q}' = W_{O,q} A_h^{-1} offline.

    Returns saved original weights [(v_w, v_b, o_w), ...] on CPU for lossless restoration.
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
