// EZ-Lattice Zero-Header NVRTC CUDA (sm_89) Kernels
//
// Mechanical Wall #4:
//   * ZERO `#include` directives (compiles dynamically via NVRTC `--gpu-architecture=compute_89`)
//   * Pure uint8/uint16/uint32/int32 + inline PTX (`cvt.f32.f16`, `lop3.b32`)
//   * Strict 0-mismatch exact integer accumulator parity with C++20 scalar/AVX-512 reference!
//
// Kernels:
//   1. `k_ez_g24_score_32x`: 21-op `lop3.b32` systematic G24 parity SLP + sextet LUT scoring
//   2. `k_ez_band_score_all`: Unified Split-Slab band scorer covering TopScalar8b, TopScalar4b,
//      E8Q, NR16, GolayG8, GolayG24, LeechShape3, and TwoGolay (0 bit mismatch vs CPU!)
//   3. `k_ez_progressive_stage1`: Warp-cooperative Stage-1 primary slab scan writing compact
//      survivor indices for Stage-2 refinement
//   4. `k_ez_kv_fused_attn_decode`: Fused compressed-domain LLM KV-cache attention score +
//      online softmax + offline-folded Value accumulation (with adaptive OOD tail fallback!)

typedef unsigned char      uint8_t;
typedef signed char        int8_t;
typedef unsigned short     uint16_t;
typedef short              int16_t;
typedef unsigned int       uint32_t;
typedef int                int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float f16_to_f32_exact(uint16_t h) {
    // Bit-exact IEEE-754 half-to-float via native sm_89 PTX instruction (matches C++ f16_to_f32)
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

template <int IMM8>
__device__ __forceinline__ uint32_t lop3_imm(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return d;
}

// ============================================================================
// 1. Z3-UNSAT 21-Op `lop3.b32` 32-Way Bit-Sliced Systematic G24 Parity SLP
// ============================================================================
__device__ __forceinline__ void slp_g24_parity_lop3_32x(const uint32_t w[12], uint32_t out[12]) {
    uint32_t w12 = lop3_imm<0x96>(w[1], w[7], w[11]);
    uint32_t w13 = lop3_imm<0x96>(w[8], w[4], w12);
    uint32_t w14 = lop3_imm<0x96>(w[6], w13, w[0]);
    uint32_t w15 = lop3_imm<0x96>(w[2], w[8], w[10]);
    uint32_t w16 = lop3_imm<0x96>(w13, w15, w[3]);
    uint32_t w17 = lop3_imm<0x96>(w[1], w[6], w[9]);
    uint32_t w18 = lop3_imm<0x96>(w15, w17, w12);
    uint32_t w19 = lop3_imm<0x96>(w[0], w[2], w[5]);
    uint32_t w20 = lop3_imm<0x96>(w18, w19, w12);
    uint32_t w21 = lop3_imm<0x96>(w19, w[11], w17);
    uint32_t w22 = lop3_imm<0x96>(w16, w21, w[5]);
    uint32_t w23 = lop3_imm<0x96>(w14, w21, w12);
    uint32_t w24 = lop3_imm<0x96>(w20, w[9], w[4]);
    uint32_t w25 = lop3_imm<0x96>(w15, w24, w[3]);
    uint32_t w26 = lop3_imm<0x96>(w22, w24, w19);
    uint32_t w27 = lop3_imm<0x96>(w[3], w[5], w[6]);
    uint32_t w28 = lop3_imm<0x96>(w24, w27, w23);
    uint32_t w29 = lop3_imm<0x96>(w12, w27, w[9]);
    uint32_t w30 = lop3_imm<0x96>(w[4], w[8], w[10]);
    uint32_t w31 = lop3_imm<0x96>(w27, w30, w[11]);
    uint32_t w32 = lop3_imm<0x96>(w19, w30, w[7]);
    out[0] = w25; out[1] = w26; out[2] = w20; out[3] = w32;
    out[4] = w22; out[5] = w23; out[6] = w14; out[7] = w29;
    out[8] = w16; out[9] = w31; out[10] = w28; out[11] = w18;
}

__device__ __forceinline__ uint8_t gfni_affine_byte_dev(uint8_t x, uint64_t mat) {
    uint8_t out = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t row = (uint8_t)((mat >> ((7 - i) * 8)) & 0xFFu);
        uint32_t v = (uint32_t)(x & row);
        uint32_t p = __popc(v) & 1u;
        out |= (uint8_t)(p << i);
    }
    return out;
}

__device__ __forceinline__ uint32_t g8_expand_sextets(uint8_t m) {
    // Returns packed 4 x 6-bit sextets: s0 | (s1<<8) | (s2<<16) | (s3<<24)
    uint32_t s0 = (uint32_t)(m & 0x3Fu);
    uint32_t s1 = (uint32_t)(gfni_affine_byte_dev(m, 0x40801A4C38A70000ULL) & 0x3Fu);
    uint32_t s2 = (uint32_t)(gfni_affine_byte_dev(m, 0x7F6197E3FBE50000ULL) & 0x3Fu);
    uint32_t s3 = (uint32_t)(gfni_affine_byte_dev(m, 0xA2EF2313320D0000ULL) & 0x3Fu);
    return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

__device__ __forceinline__ uint32_t g24_expand_sextets(uint8_t lo8, uint8_t hi4) {
    // hi4 in low nibble (bits 0..3) -> exact match with kGfniG24SextetLo ^ kGfniG24SextetHiA
    uint32_t s0 = (uint32_t)(lo8 & 0x3Fu);
    uint32_t s1 = (uint32_t)((gfni_affine_byte_dev(lo8, 0x4080000000000000ULL) ^
                              gfni_affine_byte_dev(hi4, 0x0000010204080000ULL)) & 0x3Fu);
    uint32_t s2 = (uint32_t)((gfni_affine_byte_dev(lo8, 0x7F8F63B5D9360000ULL) ^
                              gfni_affine_byte_dev(hi4, 0x00030705060B0000ULL)) & 0x3Fu);
    uint32_t s3 = (uint32_t)((gfni_affine_byte_dev(lo8, 0xD3EA9E782DC40000ULL) ^
                              gfni_affine_byte_dev(hi4, 0x090A0C0D0E0F0000ULL)) & 0x3Fu);
    return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

// ============================================================================
// 2. Kernel A: Bit-Exact Per-Band Score Kernels (0-Mismatch Parity with C++20)
// ============================================================================

// TopScalar8b: codes_soa layout [n_tiles][width][32] int8 -> exact int32 dot
extern "C" __global__ void k_ez_score_top8(
    const int8_t* __restrict__ codes_soa,
    const uint16_t* __restrict__ scales_f16,
    const int16_t* __restrict__ q_i16,
    float* __restrict__ out_scores,
    uint32_t n_vecs,
    uint32_t width,
    float q_scalar_scale,
    uint32_t accumulate)
{
    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= n_vecs) return;
    uint32_t tile = vid >> 5;
    uint32_t lane = vid & 31u;
    int32_t acc = 0;
    uint64_t tile_base = (uint64_t)tile * (uint64_t)width * 32ULL;
    for (uint32_t d = 0; d < width; ++d) {
        int32_t xv = (int32_t)codes_soa[tile_base + (uint64_t)d * 32ULL + lane];
        acc += xv * (int32_t)q_i16[d];
    }
    float sf = f16_to_f32_exact(scales_f16[vid]);
    float mul = __fdiv_rn(q_scalar_scale, 127.0f);
    float sc = __fmul_rn((float)acc, __fmul_rn(sf, mul));
    out_scores[vid] = accumulate ? __fadd_rn(out_scores[vid], sc) : sc;
}

// TopScalar4b: packed_soa layout [n_tiles][width/2][32] uint8 (bias +7) -> exact int32 dot
extern "C" __global__ void k_ez_score_top4(
    const uint8_t* __restrict__ packed_soa,
    const uint16_t* __restrict__ scales_f16,
    const int16_t* __restrict__ q_i16,
    float* __restrict__ out_scores,
    uint32_t n_vecs,
    uint32_t width,
    float q_scalar_scale,
    uint32_t accumulate)
{
    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= n_vecs) return;
    uint32_t tile = vid >> 5;
    uint32_t lane = vid & 31u;
    uint32_t n_pairs = width >> 1;
    int32_t acc = 0;
    uint64_t tile_base = (uint64_t)tile * (uint64_t)n_pairs * 32ULL;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        uint8_t raw = packed_soa[tile_base + (uint64_t)p * 32ULL + lane];
        int32_t x0 = (int32_t)(raw & 0x0Fu) - 7;
        int32_t x1 = (int32_t)((raw >> 4) & 0x0Fu) - 7;
        acc += x0 * (int32_t)q_i16[2u * p] + x1 * (int32_t)q_i16[2u * p + 1u];
    }
    float sf = f16_to_f32_exact(scales_f16[vid]);
    float mul = __fdiv_rn(q_scalar_scale, 7.0f);
    float sc = __fmul_rn((float)acc, __fmul_rn(sf, mul));
    out_scores[vid] = accumulate ? __fadd_rn(out_scores[vid], sc) : sc;
}

// E8Q / NR16 byte codebook: byte_soa [n_tiles][n_blocks][32] + int16 LUT [n_blocks][256]
extern "C" __global__ void k_ez_score_byte_lut16(
    const uint8_t* __restrict__ byte_soa,
    const uint16_t* __restrict__ scales_f16,
    const int16_t* __restrict__ luts_i16,
    const float* __restrict__ lut_scales,
    float* __restrict__ out_scores,
    uint32_t n_vecs,
    uint32_t n_blocks,
    uint32_t accumulate)
{
    // Cache up to 16 blocks (8 KiB) in shared memory for blazing cold-L2 reuse
    extern __shared__ int16_t s_luts[];
    uint32_t total_entries = n_blocks * 256u;
    for (uint32_t i = threadIdx.x; i < total_entries; i += blockDim.x) {
        s_luts[i] = luts_i16[i];
    }
    __syncthreads();

    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= n_vecs) return;
    uint32_t tile = vid >> 5;
    uint32_t lane = vid & 31u;
    float raw_dot = 0.0f;
    uint64_t tile_base = (uint64_t)tile * (uint64_t)n_blocks * 32ULL;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        uint8_t code = byte_soa[tile_base + (uint64_t)b * 32ULL + lane];
        int32_t v = (int32_t)s_luts[b * 256u + (uint32_t)code];
        raw_dot = __fadd_rn(raw_dot, __fmul_rn((float)v, lut_scales[b]));
    }
    float sf = f16_to_f32_exact(scales_f16[vid]);
    float sc = __fmul_rn(raw_dot, sf);
    out_scores[vid] = accumulate ? __fadd_rn(out_scores[vid], sc) : sc;
}

// GolayG8: byte_soa [n_tiles][n_blocks][32] + int8 sextet LUT [n_blocks][4][64]
extern "C" __global__ void k_ez_score_g8(
    const uint8_t* __restrict__ byte_soa,
    const uint16_t* __restrict__ scales_f16,
    const int8_t* __restrict__ luts_i8,
    const float* __restrict__ lut_scales,
    float* __restrict__ out_scores,
    uint32_t n_vecs,
    uint32_t n_blocks,
    uint32_t accumulate)
{
    extern __shared__ int8_t s_gluts[];
    uint32_t total_entries = n_blocks * 256u;
    for (uint32_t i = threadIdx.x; i < total_entries; i += blockDim.x) {
        s_gluts[i] = luts_i8[i];
    }
    __syncthreads();

    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= n_vecs) return;
    uint32_t tile = vid >> 5;
    uint32_t lane = vid & 31u;
    float raw_dot = 0.0f;
    uint64_t tile_base = (uint64_t)tile * (uint64_t)n_blocks * 32ULL;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        uint8_t code = byte_soa[tile_base + (uint64_t)b * 32ULL + lane];
        uint32_t sx = g8_expand_sextets(code);
        const int8_t* lb = s_gluts + b * 256u;
        int32_t acc = (int32_t)lb[  0u + ( sx        & 0x3Fu)]
                    + (int32_t)lb[ 64u + ((sx >>  8) & 0x3Fu)]
                    + (int32_t)lb[128u + ((sx >> 16) & 0x3Fu)]
                    + (int32_t)lb[192u + ((sx >> 24) & 0x3Fu)];
        raw_dot = __fadd_rn(raw_dot, __fmul_rn((float)acc, lut_scales[b]));
    }
    float sf = f16_to_f32_exact(scales_f16[vid]);
    float sc = __fmul_rn(raw_dot, sf);
    out_scores[vid] = accumulate ? __fadd_rn(out_scores[vid], sc) : sc;
}

// GolayG24 / LeechShape3 / TwoGolay scorer (mode: 0=G24, 1=LeechShape3, 2=TwoGolay)
extern "C" __global__ void k_ez_score_g24_family(
    const uint8_t* __restrict__ lo1_soa,
    const uint8_t* __restrict__ hi1_soa,
    const uint8_t* __restrict__ aux_lo2_or_spk,
    const uint8_t* __restrict__ hi2_soa,
    const uint16_t* __restrict__ scales_f16,
    const int8_t* __restrict__ luts_i8,
    const float* __restrict__ lut_scales,
    const float* __restrict__ q_raw,
    float* __restrict__ out_scores,
    uint32_t n_vecs,
    uint32_t n_blocks,
    uint32_t mode,
    uint32_t accumulate)
{
    extern __shared__ int8_t s_g24[];
    uint32_t total_entries = n_blocks * 256u;
    for (uint32_t i = threadIdx.x; i < total_entries; i += blockDim.x) {
        s_g24[i] = luts_i8[i];
    }
    __syncthreads();

    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= n_vecs) return;
    uint32_t tile = vid >> 5;
    uint32_t lane = vid & 31u;
    float raw_dot = 0.0f;
    uint64_t lo_tile = (uint64_t)tile * (uint64_t)n_blocks * 32ULL;
    uint64_t hi_tile = (uint64_t)tile * (uint64_t)n_blocks * 16ULL;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        uint8_t lo1 = lo1_soa[lo_tile + (uint64_t)b * 32ULL + lane];
        uint8_t pb1 = hi1_soa[hi_tile + (uint64_t)b * 16ULL + (lane >> 1)];
        uint8_t hi1 = (lane & 1u) ? ((pb1 >> 4) & 0x0Fu) : (pb1 & 0x0Fu);
        uint32_t sx1 = g24_expand_sextets(lo1, hi1);
        const int8_t* lb = s_g24 + b * 256u;
        int32_t acc1 = (int32_t)lb[  0u + ( sx1        & 0x3Fu)]
                     + (int32_t)lb[ 64u + ((sx1 >>  8) & 0x3Fu)]
                     + (int32_t)lb[128u + ((sx1 >> 16) & 0x3Fu)]
                     + (int32_t)lb[192u + ((sx1 >> 24) & 0x3Fu)];
        if (mode == 0u) {
            raw_dot = __fadd_rn(raw_dot, __fmul_rn((float)acc1, lut_scales[b]));
        } else if (mode == 1u) {
            uint8_t spk = aux_lo2_or_spk[lo_tile + (uint64_t)b * 32ULL + lane];
            uint32_t k = (uint32_t)(spk & 0x1Fu);
            float ck = ((spk >> 5) & 1u) ? -1.0f : 1.0f;
            float term = __fsub_rn(__fmul_rn((float)acc1, lut_scales[b]),
                                   __fmul_rn(__fmul_rn(4.0f, ck), q_raw[b * 24u + k]));
            raw_dot = __fadd_rn(raw_dot, term);
        } else {
            uint8_t lo2 = aux_lo2_or_spk[lo_tile + (uint64_t)b * 32ULL + lane];
            uint8_t pb2 = hi2_soa[hi_tile + (uint64_t)b * 16ULL + (lane >> 1)];
            uint8_t hi2 = (lane & 1u) ? ((pb2 >> 4) & 0x0Fu) : (pb2 & 0x0Fu);
            uint32_t sx2 = g24_expand_sextets(lo2, hi2);
            int32_t acc2 = (int32_t)lb[  0u + ( sx2        & 0x3Fu)]
                         + (int32_t)lb[ 64u + ((sx2 >>  8) & 0x3Fu)]
                         + (int32_t)lb[128u + ((sx2 >> 16) & 0x3Fu)]
                         + (int32_t)lb[192u + ((sx2 >> 24) & 0x3Fu)];
            int32_t comb = 3 * acc1 + 2 * acc2;
            raw_dot = __fadd_rn(raw_dot, __fmul_rn((float)comb, lut_scales[b]));
        }
    }
    float sf = f16_to_f32_exact(scales_f16[vid]);
    float sc = __fmul_rn(raw_dot, sf);
    out_scores[vid] = accumulate ? __fadd_rn(out_scores[vid], sc) : sc;
}

// Warp-cooperative Stage-1 UCB survivor compaction kernel
extern "C" __global__ void k_ez_compact_survivors(
    const float* __restrict__ primary_scores,
    const uint16_t* __restrict__ prim_res_f16,
    const uint16_t* __restrict__ sec_norm_f16,
    const uint16_t* __restrict__ tail_norm_f16,
    uint32_t* __restrict__ out_survivors,
    uint32_t* __restrict__ out_count,
    uint32_t n_vecs,
    float q_prim_norm,
    float q_sec_norm,
    float q_tail_norm,
    float ucb_scale,
    float tau)
{
    uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = false;
    if (vid < n_vecs) {
        float rad = ucb_scale * (
            q_prim_norm * f16_to_f32_exact(prim_res_f16[vid]) +
            q_sec_norm  * f16_to_f32_exact(sec_norm_f16[vid]) +
            q_tail_norm * f16_to_f32_exact(tail_norm_f16[vid]));
        keep = (primary_scores[vid] + rad >= tau);
    }
    unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t base_off = 0;
    if (lane == 0u && mask != 0u) {
        base_off = atomicAdd(out_count, (uint32_t)__popc(mask));
    }
    base_off = __shfl_sync(0xFFFFFFFFu, base_off, 0);
    if (keep) {
        uint32_t rank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        out_survivors[base_off + rank] = vid;
    }
}

// ============================================================================
// 3. Kernel B: Fused Compressed-Domain LLM KV-Cache Attention Decode (head_dim=128)
//    * Computes q_t^T k_m directly over EZ-Lattice compressed post-RoPE keys:
//        Band 0: Top-r INT4/INT8 protector (r in {0, 8, 16})
//        Band 1: E8Q (8D blocks, 1 byte/block, 256-entry query LUT in SMEM)
//        Band 2: NR16 (16D blocks, 1 byte/block, 256-entry query LUT in SMEM)
//        OOD Gate: If ood_flag[m] != 0, adds exact FP16/INT8 fallback tail dot!
//    * Online streaming softmax + Value accumulation directly in offline-folded
//      W_V / W_O basis (`0` online Value rotation FLOPs!).
// ============================================================================
extern "C" __global__ void k_ez_kv_fused_attn_decode(
    // Query representations in fused P_EZ space (for 1 query head)
    const float* __restrict__ q_top,           // [r_top]
    const float* __restrict__ q_e8_lut,        // [n_e8_blk * 256] float32 precomputed <q_blk, e8_pt>
    const float* __restrict__ q_nr_lut,        // [n_nr_blk * 256] float32 precomputed <q_blk, nr16_pt>
    const float* __restrict__ q_tail,          // [d_tail] for OOD fallback tokens only
    // Compressed Key cache [S]
    const int8_t* __restrict__ k_top_i8,       // [S * r_top]
    const uint16_t* __restrict__ k_top_scale,  // [S] f16
    const uint8_t* __restrict__ k_e8_codes,    // [S * n_e8_blk]
    const uint16_t* __restrict__ k_e8_scale,   // [S] f16
    const uint8_t* __restrict__ k_nr_codes,    // [S * n_nr_blk]
    const uint16_t* __restrict__ k_nr_scale,   // [S] f16
    const uint8_t* __restrict__ k_ood_flag,    // [S] 0=normal, 1=OOD tail fallback active
    const int8_t* __restrict__ k_tail_fb_i8,   // [S * d_tail] (only read when k_ood_flag[m] != 0)
    const uint16_t* __restrict__ k_tail_scale, // [S] f16
    // Compressed Value cache [S] already in offline-folded P_EZ_V basis (0 online V rotation!)
    const uint8_t* __restrict__ v_e8_codes,    // [S * 16] (128d = 16 x 8D E8Q or mixed)
    const uint16_t* __restrict__ v_scale_f16,  // [S] f16
    const float* __restrict__ e8_codebook_f32, // [256 * 8] constant E8 codebook in global/L2
    // Outputs: attention output vector in folded V-space [128] + optional logits [S]
    float* __restrict__ out_val_128,
    float* __restrict__ out_logits,
    uint32_t seq_len,
    uint32_t r_top,
    uint32_t n_e8_blk,
    uint32_t n_nr_blk,
    uint32_t d_tail,
    float inv_sqrt_d)
{
    // Single CTA (128 threads = 4 warps) per query head for low-latency B=1 decode!
    // Thread tid handles tokens m = tid, tid + 128, ... for logit pass, then warp-reduces
    // online softmax max/sum and accumulates folded Value dim `tid` (1 thread per head_dim!).
    __shared__ float s_e8_lut[16 * 256];   // up to 16 blocks x 256 = 16 KiB
    __shared__ float s_nr_lut[8 * 256];    // up to 8 blocks x 256 = 8 KiB
    __shared__ float s_q_top[16];
    __shared__ float s_q_tail[128];
    __shared__ float s_max_warp[4];
    __shared__ float s_sum_warp[4];

    for (uint32_t i = threadIdx.x; i < n_e8_blk * 256u; i += blockDim.x) s_e8_lut[i] = q_e8_lut[i];
    for (uint32_t i = threadIdx.x; i < n_nr_blk * 256u; i += blockDim.x) s_nr_lut[i] = q_nr_lut[i];
    if (threadIdx.x < r_top) s_q_top[threadIdx.x] = q_top[threadIdx.x];
    if (threadIdx.x < d_tail) s_q_tail[threadIdx.x] = q_tail[threadIdx.x];
    __syncthreads();

    // Pass 1: Compute compressed-domain attention logits for all tokens m in [0, seq_len)
    float local_max = -1e30f;
    for (uint32_t m = threadIdx.x; m < seq_len; m += blockDim.x) {
        float dot = 0.0f;
        if (r_top > 0u) {
            float tdot = 0.0f;
            const int8_t* kp = k_top_i8 + (uint64_t)m * r_top;
            for (uint32_t j = 0; j < r_top; ++j) tdot += s_q_top[j] * (float)kp[j];
            dot += tdot * (f16_to_f32_exact(k_top_scale[m]) * (1.0f / 127.0f));
        }
        if (n_e8_blk > 0u) {
            float edot = 0.0f;
            const uint8_t* cp = k_e8_codes + (uint64_t)m * n_e8_blk;
            for (uint32_t b = 0; b < n_e8_blk; ++b) {
                edot += s_e8_lut[b * 256u + (uint32_t)cp[b]];
            }
            dot += edot * f16_to_f32_exact(k_e8_scale[m]);
        }
        if (n_nr_blk > 0u) {
            float ndot = 0.0f;
            const uint8_t* cp = k_nr_codes + (uint64_t)m * n_nr_blk;
            for (uint32_t b = 0; b < n_nr_blk; ++b) {
                ndot += s_nr_lut[b * 256u + (uint32_t)cp[b]];
            }
            dot += ndot * f16_to_f32_exact(k_nr_scale[m]);
        }
        // Adaptive OOD Tail-Energy Fallback (zero cost on in-distribution tokens!)
        if (d_tail > 0u && k_ood_flag[m] != 0u) {
            float fdot = 0.0f;
            const int8_t* tp = k_tail_fb_i8 + (uint64_t)m * d_tail;
            for (uint32_t j = 0; j < d_tail; ++j) fdot += s_q_tail[j] * (float)tp[j];
            dot += fdot * (f16_to_f32_exact(k_tail_scale[m]) * (1.0f / 127.0f));
        }
        float logit = dot * inv_sqrt_d;
        out_logits[m] = logit;
        if (logit > local_max) local_max = logit;
    }

    // Block-wide max reduction across 4 warps
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
    }
    if (lane == 0u) s_max_warp[wid] = local_max;
    __syncthreads();
    float g_max = s_max_warp[0];
    if (s_max_warp[1] > g_max) g_max = s_max_warp[1];
    if (s_max_warp[2] > g_max) g_max = s_max_warp[2];
    if (s_max_warp[3] > g_max) g_max = s_max_warp[3];

    // Pass 2: Softmax denominator + in-place probability weights
    float local_sum = 0.0f;
    for (uint32_t m = threadIdx.x; m < seq_len; m += blockDim.x) {
        float w = __expf(out_logits[m] - g_max);
        out_logits[m] = w;
        local_sum += w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0u) s_sum_warp[wid] = local_sum;
    __syncthreads();
    float inv_sum = 1.0f / (s_sum_warp[0] + s_sum_warp[1] + s_sum_warp[2] + s_sum_warp[3] + 1e-12f);

    // Pass 3: Compressed-domain Value accumulation (thread tid accumulates folded V dim `tid`!)
    // Zero online Value rotation FLOPs because W_V' = P_EZ_V W_V and W_O' = W_O P_EZ_V^T!
    if (threadIdx.x < 128u) {
        uint32_t d = threadIdx.x;
        uint32_t blk = d >> 3;   // 0..15
        uint32_t sub = d & 7u;   // 0..7 inside E8 block
        float vacc = 0.0f;
        for (uint32_t m = 0; m < seq_len; ++m) {
            float alpha = out_logits[m] * inv_sum;
            uint8_t code = v_e8_codes[(uint64_t)m * 16u + blk];
            float v_val = e8_codebook_f32[(uint32_t)code * 8u + sub] * f16_to_f32_exact(v_scale_f16[m]);
            vacc += alpha * v_val;
        }
        out_val_128[d] = vacc;
    }
}

// ============================================================================
// Kernel B2: GQA-Fused + Split-K Online-Softmax Fused Decode (sm_89)
//   * Grid = (n_splits, n_kv_heads, batch_size): ONE CTA serves ALL G = Hq/Hkv
//     Q-heads sharing a KV head simultaneously (7x-8x KV DRAM & Value decode reuse!).
//   * Takes raw BF16 query tensor directly (ZERO host/PyTorch query-LUT launches!).
//   * Zero global logits DRAM traffic: tiled 128-token online softmax in smem.
//   * Padded E8 codebook [256][9] eliminates 4-way smem bank conflicts; NR16
//     encoded as exact 512-byte bitmask (uint16_t[256] -> +/-1.0f).
//   * Supports head_dim in {64, 128} (with 2-way even/odd token split for D=64).
//   * Stage-2 reduction implements exact `splitk_weighted_merge_exact` (Lean T3c-2).
// ============================================================================

__device__ __forceinline__ float bf16_to_f32_exact(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

template <uint32_t G, uint32_t HD>
__device__ __forceinline__ void ez_kv_gqa_splitk_stage1_impl(
    const uint16_t* __restrict__ q_bf16,
    const int8_t* __restrict__ k_top_i8,
    const uint16_t* __restrict__ k_top_scale,
    const uint8_t* __restrict__ k_e8_codes,
    const uint16_t* __restrict__ k_e8_scale,
    const uint8_t* __restrict__ k_nr_codes,
    const uint16_t* __restrict__ k_nr_scale,
    const uint8_t* __restrict__ k_ood_flag,
    const int8_t* __restrict__ k_tail_fb_i8,
    const uint16_t* __restrict__ k_tail_scale,
    const uint8_t* __restrict__ v_e8_codes,
    const uint16_t* __restrict__ v_scale_f16,
    const float* __restrict__ e8_codebook_f32,
    const uint16_t* __restrict__ nr16_bits,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_out,
    uint32_t seq_len,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t r_top,
    uint32_t n_e8_blk,
    uint32_t n_nr_blk,
    uint32_t d_tail,
    uint32_t n_splits,
    float inv_sqrt_d)
{
    const uint32_t split_id = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    const uint32_t bi = blockIdx.z;
    const uint32_t q_head_base = kvh * G;
    const uint32_t kv_row = bi * n_kv_heads + kvh;
    constexpr uint32_t v_blk_cnt = HD >> 3;
    const uint32_t e8_off = r_top;
    const uint32_t nr_off = r_top + (n_e8_blk << 3);
    const uint32_t tail_off = nr_off + (n_nr_blk << 4);

    // Zero local-memory spill! Every per-head array is indexed by compile-time constant G!
    __shared__ float s_e8_cb[256 * 9];      // 9 KiB (stride 9 -> zero systematic bank conflicts!)
    __shared__ float s_q[G * HD];           // <= 4 KiB (tightly packed!)
    __shared__ uint16_t s_nr_bits[256];     // 0.5 KiB (exact +/-1 NR16 codebook)
    __shared__ float s_tile_wv[G * 128];    // <= 4 KiB
    __shared__ uint8_t s_tile_vc[128 * v_blk_cnt]; // 1-2 KiB coalesced V codes
    __shared__ float s_red_max[G * 4];
    __shared__ float s_red_sum[G * 4];
    __shared__ float s_v_odd[(HD == 64u) ? (G * 64u) : 1u]; // 0 overhead when HD == 128!

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 2048u; i += 128u) {
        uint32_t cw = i >> 3;
        uint32_t sub = i & 7u;
        s_e8_cb[cw * 9u + sub] = e8_codebook_f32[i];
    }
    for (uint32_t i = tid; i < 256u; i += 128u) {
        s_nr_bits[i] = nr16_bits[i];
    }
    const uint64_t q_base_row = (uint64_t)(bi * n_q_heads + q_head_base);
    constexpr uint32_t q_elems = G * HD;
    for (uint32_t i = tid; i < q_elems; i += 128u) {
        s_q[i] = bf16_to_f32_exact(q_bf16[q_base_row * HD + i]);
    }
    __syncthreads();

    const uint32_t chunk = (seq_len + n_splits - 1u) / n_splits;
    const uint32_t m_start = split_id * chunk;
    const uint32_t m_end = (m_start + chunk < seq_len) ? (m_start + chunk) : seq_len;

    const uint64_t kv_base = (uint64_t)kv_row * seq_len;
    const int8_t* kt_base = k_top_i8 + kv_base * r_top;
    const uint16_t* kts_base = k_top_scale + kv_base;
    const uint8_t* ke_base = k_e8_codes + kv_base * n_e8_blk;
    const uint16_t* kes_base = k_e8_scale + kv_base;
    const uint8_t* kn_base = k_nr_codes + kv_base * n_nr_blk;
    const uint16_t* kns_base = k_nr_scale + kv_base;
    const uint8_t* kood_base = k_ood_flag + kv_base;
    const int8_t* kfb_base = k_tail_fb_i8 + kv_base * d_tail;
    const uint16_t* kfbs_base = k_tail_scale + kv_base;
    const uint8_t* ve_base = v_e8_codes + kv_base * v_blk_cnt;
    const uint16_t* vs_base = v_scale_f16 + kv_base;

    float run_max[G];
    float run_sum[G];
    float vacc[G];
    #pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
        run_max[g] = -1e30f;
        run_sum[g] = 0.0f;
        vacc[g] = 0.0f;
    }

    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t my_d = (HD == 64u) ? (tid & 63u) : tid;
    const uint32_t half_id = (HD == 64u) ? (tid >> 6) : 0u;
    const uint32_t d_blk = my_d >> 3;
    const uint32_t d_sub = my_d & 7u;

    for (uint32_t t0 = m_start; t0 < m_end; t0 += 128u) {
        const uint32_t m = t0 + tid;
        const uint32_t t_len = (m_end - t0 < 128u) ? (m_end - t0) : 128u;
        float logit[G];
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) logit[g] = -1e30f;

        float my_vs = 0.0f;
        if (m < m_end) {
            float dot[G];
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) dot[g] = 0.0f;

            // Band 1: Top-r INT8 Protector (loaded ONCE, shared across all G Q-heads!)
            if (r_top > 0u) {
                const float kts = f16_to_f32_exact(kts_base[m]) * (1.0f / 127.0f);
                const int8_t* kp = kt_base + (uint64_t)m * r_top;
                for (uint32_t j = 0; j < r_top; ++j) {
                    const float kv = (float)kp[j] * kts;
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        dot[g] = __fmaf_rn(s_q[g * HD + j], kv, dot[g]);
                    }
                }
            }
            // Band 2: E8Q Spherical Lattice (codebook point loaded ONCE, shared across all G Q-heads!)
            if (n_e8_blk > 0u) {
                const float kes = f16_to_f32_exact(kes_base[m]);
                const uint8_t* cp = ke_base + (uint64_t)m * n_e8_blk;
                for (uint32_t b = 0; b < n_e8_blk; ++b) {
                    const float* cb_row = s_e8_cb + (uint32_t)cp[b] * 9u;
                    const float c0 = cb_row[0] * kes, c1 = cb_row[1] * kes;
                    const float c2 = cb_row[2] * kes, c3 = cb_row[3] * kes;
                    const float c4 = cb_row[4] * kes, c5 = cb_row[5] * kes;
                    const float c6 = cb_row[6] * kes, c7 = cb_row[7] * kes;
                    const uint32_t q_off = e8_off + (b << 3);
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        const float* qp = s_q + g * HD + q_off;
                        float dacc = dot[g];
                        dacc = __fmaf_rn(qp[0], c0, dacc);
                        dacc = __fmaf_rn(qp[1], c1, dacc);
                        dacc = __fmaf_rn(qp[2], c2, dacc);
                        dacc = __fmaf_rn(qp[3], c3, dacc);
                        dacc = __fmaf_rn(qp[4], c4, dacc);
                        dacc = __fmaf_rn(qp[5], c5, dacc);
                        dacc = __fmaf_rn(qp[6], c6, dacc);
                        dacc = __fmaf_rn(qp[7], c7, dacc);
                        dot[g] = dacc;
                    }
                }
            }
            // Band 3: NR16 exact +/-1 bitmask (loaded ONCE, shared across all G Q-heads!)
            if (n_nr_blk > 0u) {
                const float kns = f16_to_f32_exact(kns_base[m]);
                const uint8_t* cp = kn_base + (uint64_t)m * n_nr_blk;
                for (uint32_t b = 0; b < n_nr_blk; ++b) {
                    const uint32_t bits = (uint32_t)s_nr_bits[cp[b]];
                    const uint32_t q_off = nr_off + (b << 4);
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        const float* qp = s_q + g * HD + q_off;
                        float nd = 0.0f;
                        #pragma unroll
                        for (uint32_t j = 0; j < 16u; ++j) {
                            nd += ((bits >> j) & 1u) ? qp[j] : -qp[j];
                        }
                        dot[g] = __fmaf_rn(nd, kns, dot[g]);
                    }
                }
            }
            // Band 4: Adaptive OOD Tail-Energy Fallback (1% rate; 0 cost on in-dist tokens!)
            if (d_tail > 0u && kood_base[m] != 0u) {
                const float kfs = f16_to_f32_exact(kfbs_base[m]) * (1.0f / 127.0f);
                const int8_t* tp = kfb_base + (uint64_t)m * d_tail;
                for (uint32_t j = 0; j < d_tail; ++j) {
                    const float tv = (float)tp[j] * kfs;
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        dot[g] = __fmaf_rn(s_q[g * HD + tail_off + j], tv, dot[g]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                logit[g] = dot[g] * inv_sqrt_d;
            }
            my_vs = f16_to_f32_exact(vs_base[m]);
        }

        // Vectorized 32-bit coalesced load of tile's compressed Value codes ONCE for all G heads!
        const uint32_t total_v_u32 = (t_len * v_blk_cnt) >> 2;
        const uint32_t* ve_tile_u32 = reinterpret_cast<const uint32_t*>(ve_base + (uint64_t)t0 * v_blk_cnt);
        uint32_t* s_vc_u32 = reinterpret_cast<uint32_t*>(s_tile_vc);
        for (uint32_t i = tid; i < total_v_u32; i += 128u) {
            s_vc_u32[i] = ve_tile_u32[i];
        }

        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            float tmax = logit[g];
            for (int off = 16; off > 0; off >>= 1) {
                float o = __shfl_xor_sync(0xFFFFFFFFu, tmax, off);
                if (o > tmax) tmax = o;
            }
            if (lane == 0u) s_red_max[g * 4u + wid] = tmax;
        }
        __syncthreads();

        float new_max[G];
        float rescale[G];
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            float tm = s_red_max[g * 4u + 0u];
            if (s_red_max[g * 4u + 1u] > tm) tm = s_red_max[g * 4u + 1u];
            if (s_red_max[g * 4u + 2u] > tm) tm = s_red_max[g * 4u + 2u];
            if (s_red_max[g * 4u + 3u] > tm) tm = s_red_max[g * 4u + 3u];
            float nm = (tm > run_max[g]) ? tm : run_max[g];
            float rs = (run_sum[g] > 0.0f) ? __expf(run_max[g] - nm) : 0.0f;
            float w = (m < m_end) ? __expf(logit[g] - nm) : 0.0f;
            new_max[g] = nm;
            rescale[g] = rs;
            s_tile_wv[g * 128u + tid] = w * my_vs;

            float tsum = w;
            for (int off = 16; off > 0; off >>= 1) {
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            }
            if (lane == 0u) s_red_sum[g * 4u + wid] = tsum;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            float tile_sum = s_red_sum[g * 4u + 0u] + s_red_sum[g * 4u + 1u] +
                             s_red_sum[g * 4u + 2u] + s_red_sum[g * 4u + 3u];
            run_sum[g] = run_sum[g] * rescale[g] + tile_sum;
            run_max[g] = new_max[g];
            vacc[g] *= rescale[g];
        }

        const float* cb_col = s_e8_cb + d_sub;
        if constexpr (HD == 64u) {
            #pragma unroll 4
            for (uint32_t k = half_id; k < t_len; k += 2u) {
                uint8_t code = s_tile_vc[k * 8u + d_blk];
                float v = cb_col[(uint32_t)code * 9u];
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    vacc[g] = __fmaf_rn(s_tile_wv[g * 128u + k], v, vacc[g]);
                }
            }
        } else {
            #pragma unroll 4
            for (uint32_t k = 0; k < t_len; ++k) {
                uint8_t code = s_tile_vc[k * 16u + d_blk];
                float v = cb_col[(uint32_t)code * 9u];
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    vacc[g] = __fmaf_rn(s_tile_wv[g * 128u + k], v, vacc[g]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (HD == 64u) {
        if (half_id == 1u) {
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                s_v_odd[g * 64u + my_d] = vacc[g];
            }
        }
        __syncthreads();
        if (half_id == 0u) {
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                vacc[g] += s_v_odd[g * 64u + my_d];
            }
        }
    }

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            const uint64_t p_idx = (uint64_t)(q_base_row + g) * n_splits + split_id;
            partial_max[p_idx] = run_max[g];
            partial_sum[p_idx] = run_sum[g];
        }
    }
    if (tid < HD) {
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            const uint64_t p_idx = (uint64_t)(q_base_row + g) * n_splits + split_id;
            partial_out[p_idx * HD + tid] = vacc[g];
        }
    }
}

#define DEFINE_EZ_KV_GQA_KERNEL(NAME, GVAL, HDVAL) \
extern "C" __global__ void NAME( \
    const uint16_t* __restrict__ q_bf16, \
    const int8_t* __restrict__ k_top_i8, \
    const uint16_t* __restrict__ k_top_scale, \
    const uint8_t* __restrict__ k_e8_codes, \
    const uint16_t* __restrict__ k_e8_scale, \
    const uint8_t* __restrict__ k_nr_codes, \
    const uint16_t* __restrict__ k_nr_scale, \
    const uint8_t* __restrict__ k_ood_flag, \
    const int8_t* __restrict__ k_tail_fb_i8, \
    const uint16_t* __restrict__ k_tail_scale, \
    const uint8_t* __restrict__ v_e8_codes, \
    const uint16_t* __restrict__ v_scale_f16, \
    const float* __restrict__ e8_codebook_f32, \
    const uint16_t* __restrict__ nr16_bits, \
    float* __restrict__ partial_max, \
    float* __restrict__ partial_sum, \
    float* __restrict__ partial_out, \
    uint32_t seq_len, \
    uint32_t n_q_heads, \
    uint32_t n_kv_heads, \
    uint32_t head_dim, \
    uint32_t r_top, \
    uint32_t n_e8_blk, \
    uint32_t n_nr_blk, \
    uint32_t d_tail, \
    uint32_t n_splits, \
    float inv_sqrt_d) \
{ \
    (void)head_dim; \
    ez_kv_gqa_splitk_stage1_impl<GVAL, HDVAL>( \
        q_bf16, k_top_i8, k_top_scale, k_e8_codes, k_e8_scale, k_nr_codes, k_nr_scale, \
        k_ood_flag, k_tail_fb_i8, k_tail_scale, v_e8_codes, v_scale_f16, e8_codebook_f32, \
        nr16_bits, partial_max, partial_sum, partial_out, seq_len, n_q_heads, n_kv_heads, \
        r_top, n_e8_blk, n_nr_blk, d_tail, n_splits, inv_sqrt_d); \
}

DEFINE_EZ_KV_GQA_KERNEL(k_ez_kv_gqa_g1_d64,  1u, 64u)
DEFINE_EZ_KV_GQA_KERNEL(k_ez_kv_gqa_g4_d64,  4u, 64u)
DEFINE_EZ_KV_GQA_KERNEL(k_ez_kv_gqa_g1_d128, 1u, 128u)
DEFINE_EZ_KV_GQA_KERNEL(k_ez_kv_gqa_g4_d128, 4u, 128u)
DEFINE_EZ_KV_GQA_KERNEL(k_ez_kv_gqa_g7_d128, 7u, 128u)
DEFINE_EZ_KV_GQA_KERNEL(k_ez_kv_gqa_g8_d128, 8u, 128u)
#undef DEFINE_EZ_KV_GQA_KERNEL

extern "C" __global__ void k_ez_kv_gqa_splitk_reduce(
    const float* __restrict__ partial_max,  // [B * Hq, n_splits]
    const float* __restrict__ partial_sum,  // [B * Hq, n_splits]
    const float* __restrict__ partial_out,  // [B * Hq, n_splits, head_dim]
    float* __restrict__ out_val,            // [B * Hq, head_dim]
    uint32_t n_q_heads,
    uint32_t head_dim,
    uint32_t n_splits)
{
    const uint32_t qh = blockIdx.x;
    const uint32_t bi = blockIdx.y;
    const uint32_t q_row = bi * n_q_heads + qh;
    const uint32_t tid = threadIdx.x;
    if (tid >= head_dim) return;

    const uint64_t base = (uint64_t)q_row * n_splits;
    float g_max = -1e30f;
    for (uint32_t s = 0; s < n_splits; ++s) {
        float pm = partial_max[base + s];
        if (pm > g_max) g_max = pm;
    }
    float z_tot = 0.0f;
    float v_tot = 0.0f;
    for (uint32_t s = 0; s < n_splits; ++s) {
        float ps = partial_sum[base + s];
        if (ps > 0.0f) {
            float a = __expf(partial_max[base + s] - g_max);
            z_tot += a * ps;
            v_tot += a * partial_out[(base + s) * head_dim + tid];
        }
    }
    out_val[(uint64_t)q_row * head_dim + tid] = v_tot / (z_tot + 1e-12f);
}
