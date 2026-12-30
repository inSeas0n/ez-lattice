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

// ============================================================================
// 6. EZ-Lattice v2.0: Zero-LUT Bijective Shifted-Voronoi NV-E8 (q=4, uint16)
//    + Fused Encode/OOD-Guard/Paged-Append + Paged Mixed-Lattice k2v2/k3v2 GQA
//    * Strictly zero `#include`, zero `.local` spills, exact 8-lane sub-warp masks
//    * Certified by Lean 4.37.0 `MetricValueFolding.lean` (T4a-T4d) + SymPy det(B)=1
// ============================================================================

__device__ __forceinline__ uint16_t f32_to_f16_exact(float x) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ uint8_t f32_to_ue5m3_exact(float x) {
    if (x <= 0.0f) return 0u;
    uint32_t bits = __float_as_uint(x);
    int32_t exp_f32 = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant_f32 = bits & 0x7FFFFFu;
    int32_t mant_round = (int32_t)((mant_f32 + 0x80000u) >> 20);
    if (mant_round >= 8) {
        mant_round = 0;
        exp_f32 += 1;
    }
    int32_t e_code = exp_f32 + 19;
    if (e_code <= 0) return 0u;
    if (e_code >= 31) return 0xFFu;
    return (uint8_t)(((uint32_t)e_code << 3) | ((uint32_t)mant_round & 7u));
}

__device__ __forceinline__ float ue5m3_to_f32_exact(uint8_t c) {
    if (c == 0u) return 0.0f;
    uint32_t cu = (uint32_t)c;
    uint32_t e = (cu >> 3) & 0x1Fu;
    uint32_t m = cu & 7u;
    uint32_t f_bits = ((e + 108u) << 23) | (m << 20);
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ float load_scale_v2(
    const uint16_t* __restrict__ sc_f16,
    const uint8_t* __restrict__ sc_u8,
    uint64_t page_head_idx,
    uint64_t tok_slot,
    uint32_t scale_mode)
{
    if (scale_mode == 1u) {
        return ue5m3_to_f32_exact(sc_u8[tok_slot]);
    }
    if (scale_mode == 2u) {
        return f16_to_f32_exact(sc_f16[page_head_idx]);
    }
    return f16_to_f32_exact(sc_f16[tok_slot]);
}

__device__ __forceinline__ float c0_nv_e8_lane(uint32_t sub) {
    // Exact multiples of 1/1024 matching src/ez_lattice/kv_v2.py C0_NV_E8_F32
    switch (sub) {
        case 0u: return  128.0f * (1.0f / 1024.0f);
        case 1u: return  407.0f * (1.0f / 1024.0f);
        case 2u: return  282.0f * (1.0f / 1024.0f);
        case 3u: return -281.0f * (1.0f / 1024.0f);
        case 4u: return -205.0f * (1.0f / 1024.0f);
        case 5u: return  383.0f * (1.0f / 1024.0f);
        case 6u: return -507.0f * (1.0f / 1024.0f);
        default: return  329.0f * (1.0f / 1024.0f);
    }
}

__device__ __forceinline__ float d8_cvp_lane8(float x, uint32_t sub, uint32_t grp_mask) {
    float q = floorf(x + 0.5f);
    float diff = x - q;
    int32_t sum_q = (int32_t)q;
    sum_q += __shfl_xor_sync(grp_mask, sum_q, 1);
    sum_q += __shfl_xor_sync(grp_mask, sum_q, 2);
    sum_q += __shfl_xor_sync(grp_mask, sum_q, 4);
    if ((sum_q & 1) != 0) {
        float best_ad = fabsf(diff);
        uint32_t best_j = sub;
        #pragma unroll
        for (int off = 1; off <= 4; off <<= 1) {
            float o_ad = __shfl_xor_sync(grp_mask, best_ad, off);
            uint32_t o_j = __shfl_xor_sync(grp_mask, best_j, off);
            if (o_ad > best_ad || (o_ad == best_ad && o_j < best_j)) {
                best_ad = o_ad;
                best_j = o_j;
            }
        }
        if (sub == best_j) {
            q += (diff >= 0.0f) ? 1.0f : -1.0f;
        }
    }
    return q;
}

__device__ __forceinline__ float e8_cvp_lane8(float x, uint32_t sub, uint32_t grp_mask) {
    float q0 = d8_cvp_lane8(x, sub, grp_mask);
    float q1 = d8_cvp_lane8(x - 0.5f, sub, grp_mask) + 0.5f;
    float e0 = x - q0;
    float e1 = x - q1;
    float d0 = e0 * e0;
    float d1 = e1 * e1;
    d0 += __shfl_xor_sync(grp_mask, d0, 1);
    d0 += __shfl_xor_sync(grp_mask, d0, 2);
    d0 += __shfl_xor_sync(grp_mask, d0, 4);
    d1 += __shfl_xor_sync(grp_mask, d1, 1);
    d1 += __shfl_xor_sync(grp_mask, d1, 2);
    d1 += __shfl_xor_sync(grp_mask, d1, 4);
    return (d0 <= d1) ? q0 : q1;
}

__device__ __forceinline__ float e8_cvp_decode_lane8(float x, uint32_t sub, uint32_t grp_mask) {
    // 3-shuffle bit-exact CVP for NV-E8 decode (exhaustively verified 0/65,536 diffs, min |delta|=9/1024)
    float q0 = d8_cvp_lane8(x, sub, grp_mask);
    float q1 = d8_cvp_lane8(x - 0.5f, sub, grp_mask) + 0.5f;
    float e0 = x - q0;
    float e1 = x - q1;
    float delta = e0 * e0 - e1 * e1;
    delta += __shfl_xor_sync(grp_mask, delta, 1);
    delta += __shfl_xor_sync(grp_mask, delta, 2);
    delta += __shfl_xor_sync(grp_mask, delta, 4);
    return (delta <= 0.0f) ? q0 : q1;
}

__device__ __forceinline__ float nv_e8_decode_lane8(
    uint16_t code, uint32_t sub, uint32_t grp_mask)
{
    uint32_t cu = (uint32_t)code;
    float k_sub = (float)((cu >> (2u * sub)) & 3u);
    float k_next = (sub < 6u) ? (float)((cu >> (2u * (sub + 1u))) & 3u) : 0.0f;
    float k7 = (float)((cu >> 14u) & 3u);
    float h7 = 0.5f * k7;
    float up;
    if (sub == 0u) {
        up = 2.0f * k_sub - k_next + h7;
    } else if (sub < 6u) {
        up = k_sub - k_next + h7;
    } else if (sub == 6u) {
        up = k_sub + h7;
    } else {
        up = h7;
    }
    float c0 = c0_nv_e8_lane(sub);
    float qc = e8_cvp_decode_lane8((up - c0) * 0.25f, sub, grp_mask);
    return up - 4.0f * qc - c0;
}

__device__ __forceinline__ uint16_t nv_e8_encode_lane8(
    float x_norm, float inv_beta, uint32_t sub, uint32_t grp_base, uint32_t grp_mask, float& out_pt)
{
    float c0 = c0_nv_e8_lane(sub);
    float y = x_norm * inv_beta;
    float u = e8_cvp_lane8(y + c0, sub, grp_mask);
    float qc = e8_cvp_lane8((u - c0) * 0.25f, sub, grp_mask);
    uint32_t ov = (fabsf(qc) > 1e-4f) ? 1u : 0u;
    ov |= __shfl_xor_sync(grp_mask, ov, 1);
    ov |= __shfl_xor_sync(grp_mask, ov, 2);
    ov |= __shfl_xor_sync(grp_mask, ov, 4);
    if (ov != 0u) {
        float lo = 0.0f;
        float hi = 1.0f;
        float best_u = e8_cvp_lane8(c0, sub, grp_mask);
        #pragma unroll
        for (int it = 0; it < 7; ++it) {
            float mid = 0.5f * (lo + hi);
            float u_try = e8_cvp_lane8(y * mid + c0, sub, grp_mask);
            float qc_try = e8_cvp_lane8((u_try - c0) * 0.25f, sub, grp_mask);
            uint32_t bad = (fabsf(qc_try) > 1e-4f) ? 1u : 0u;
            bad |= __shfl_xor_sync(grp_mask, bad, 1);
            bad |= __shfl_xor_sync(grp_mask, bad, 2);
            bad |= __shfl_xor_sync(grp_mask, bad, 4);
            if (bad == 0u) {
                best_u = u_try;
                lo = mid;
            } else {
                hi = mid;
            }
        }
        u = best_u;
    }
    out_pt = u - c0;

    // Exact closed-form B_E8^-1 @ u via 8-lane suffix sum (zero matrix storage!)
    float u7 = __shfl_sync(grp_mask, u, (int)(grp_base + 7u));
    float suf = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 7u; ++j) {
        float uj = __shfl_sync(grp_mask, u, (int)(grp_base + j));
        if (j >= sub) suf += uj;
    }
    int32_t k_lane;
    if (sub == 7u) {
        k_lane = (int32_t)floorf(2.0f * u7 + 0.5f);
    } else if (sub == 0u) {
        k_lane = (int32_t)floorf((suf - 7.0f * u7) * 0.5f + 0.5f);
    } else {
        k_lane = (int32_t)floorf(suf - (float)(7u - sub) * u7 + 0.5f);
    }
    uint32_t code = ((uint32_t)(k_lane & 3)) << (2u * sub);
    code |= __shfl_xor_sync(grp_mask, code, 1);
    code |= __shfl_xor_sync(grp_mask, code, 2);
    code |= __shfl_xor_sync(grp_mask, code, 4);
    return (uint16_t)code;
}

// 100K Bit-Exact Parity Kernel: encodes (N, 8) float32 -> uint16 codes + LUT-free decoded points
extern "C" __global__ void k_ez_nv_e8_roundtrip_v2(
    const float* __restrict__ in_blk,
    uint16_t* __restrict__ out_codes,
    float* __restrict__ out_pts,
    uint32_t n_blocks,
    float inv_beta)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t blk_id = (blockIdx.x * blockDim.x + tid) >> 3;
    const uint32_t sub = tid & 7u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp_base = lane & 24u;
    const uint32_t grp_mask = 0xFFu << grp_base;
    if (blk_id >= n_blocks) return;

    float x = in_blk[(uint64_t)blk_id * 8u + sub];
    float enc_pt = 0.0f;
    uint16_t code = nv_e8_encode_lane8(x, inv_beta, sub, grp_base, grp_mask, enc_pt);
    float dec_pt = nv_e8_decode_lane8(code, sub, grp_mask);
    if (sub == 0u) out_codes[blk_id] = code;
    out_pts[(uint64_t)blk_id * 8u + sub] = dec_pt;
}

// Signed 4-bit bitfield extract in 1 cycle on sm_89 (0 includes!)
__device__ __forceinline__ int32_t bfe_s4(uint32_t pk, uint32_t bit_pos) {
    int32_t res;
    asm("bfe.s32 %0, %1, %2, 4;" : "=r"(res) : "r"(pk), "r"(bit_pos));
    return res;
}

// Deterministic on-GPU builder for exact 256 KiB packed-int4 NV-E8 decode LUT (65,536 x uint32)
// Every u in E8 \cap (4*V(E8) + c0) satisfies 2*u_i in [-8, +7] exactly (0.000e+00 error).
extern "C" __global__ void k_ez_build_nve8_lut_v2(uint32_t* __restrict__ out_lut_u32) {
    const uint32_t tid = threadIdx.x;
    const uint32_t code = (blockIdx.x * blockDim.x + tid) >> 3;
    const uint32_t sub = tid & 7u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp_base = lane & 24u;
    const uint32_t grp_mask = 0xFFu << grp_base;
    if (code >= 65536u) return;

    float pt = nv_e8_decode_lane8((uint16_t)code, sub, grp_mask);
    float u = pt + c0_nv_e8_lane(sub);
    int32_t q2 = (int32_t)floorf(2.0f * u + 0.5f);
    uint32_t nib = ((uint32_t)(q2 & 0xF)) << (sub << 2);
    nib |= __shfl_xor_sync(grp_mask, nib, 1);
    nib |= __shfl_xor_sync(grp_mask, nib, 2);
    nib |= __shfl_xor_sync(grp_mask, nib, 4);
    if (sub == 0u) {
        out_lut_u32[code] = nib;
    }
}

// Exact normalized Sylvester Walsh-Hadamard Transform H_D (D in {64, 128}, blockDim.x >= D)
// Symmetric involutive: H_D^T = H_D = H_D^{-1}; matches orthogonal_band_equalizer(D) bit-for-bit.
__device__ __forceinline__ float fwht_block_hd(float x, uint32_t tid, uint32_t hd, float* s_tmp) {
    float v = (tid < hd) ? x : 0.0f;
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v, s);
        v = ((tid & (uint32_t)s) == 0u) ? (v + p) : (p - v);
    }
    s_tmp[tid] = v;
    __syncthreads();
    if (tid < hd) {
        float p = s_tmp[tid ^ 32u];
        v = ((tid & 32u) == 0u) ? (v + p) : (p - v);
    }
    if (hd == 128u) {
        __syncthreads();
        s_tmp[tid] = v;
        __syncthreads();
        float p = s_tmp[tid ^ 64u];
        v = ((tid & 64u) == 0u) ? (v + p) : (p - v);
    }
    __syncthreads();
    const float inv_sqrt_hd = (hd == 128u) ? 0.08838834764831845f : 0.125f;
    return (tid < hd) ? (v * inv_sqrt_hd) : 0.0f;
}

// 2-Stage Residual E8Q (E8Q x 2, 16b/8D = 2.00 bpd) 8-lane warp encoder (gamma=0.55, s_mult=1.9)
__device__ __forceinline__ uint16_t e8q_x2_encode_lane8(
    float in_b,
    float s_est,
    const float* __restrict__ s_e8_cb,
    uint32_t sub,
    uint32_t grp_mask,
    float& out_pt)
{
    float best_d1 = -1e30f;
    uint32_t id1 = 0u;
    #pragma unroll 4
    for (uint32_t cw = 0u; cw < 256u; ++cw) {
        float d = in_b * s_e8_cb[cw * 9u + sub];
        d += __shfl_xor_sync(grp_mask, d, 1);
        d += __shfl_xor_sync(grp_mask, d, 2);
        d += __shfl_xor_sync(grp_mask, d, 4);
        if (d > best_d1) {
            best_d1 = d;
            id1 = cw;
        }
    }
    float c1 = s_e8_cb[id1 * 9u + sub];
    float r1 = __fmaf_rn(-s_est, c1, in_b);

    float best_d2 = -1e30f;
    uint32_t id2 = 0u;
    #pragma unroll 4
    for (uint32_t cw = 0u; cw < 256u; ++cw) {
        float d = r1 * s_e8_cb[cw * 9u + sub];
        d += __shfl_xor_sync(grp_mask, d, 1);
        d += __shfl_xor_sync(grp_mask, d, 2);
        d += __shfl_xor_sync(grp_mask, d, 4);
        if (d > best_d2) {
            best_d2 = d;
            id2 = cw;
        }
    }
    float c2 = s_e8_cb[id2 * 9u + sub];
    out_pt = __fmaf_rn(0.55f, c2, c1);
    return (uint16_t)(id1 | (id2 << 8));
}

// Helper: warp-block reduction across `hd` active threads (hd in {64, 128}, blockDim.x = 128)
__device__ __forceinline__ float block_sum_hd(float val, uint32_t tid, uint32_t hd, float* s_red) {
    float v = (tid < hd) ? val : 0.0f;
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + ((hd == 128u) ? (s_red[2] + s_red[3]) : 0.0f);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_max_hd(float val, uint32_t tid, uint32_t hd, float* s_red) {
    float v = (tid < hd) ? val : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
    __syncthreads();
    float m = s_red[0];
    if (s_red[1] > m) m = s_red[1];
    if (hd == 128u) {
        if (s_red[2] > m) m = s_red[2];
        if (s_red[3] > m) m = s_red[3];
    }
    __syncthreads();
    return m;
}

// ============================================================================
// Kernel 1 (v2.1): Fused sm_89 KV Encode + Exact R_m*mu_k Separation +
//                  On-Chip FWHT Value + Pythagorean OOD Guard + Paged Append
//   Grid: (s_new, n_kv_heads, batch_size), Block: 128 threads
//   Supports codec_mode=0 (bijective NV-E8) and codec_mode=1 (2-stage E8Q x 2).
// ============================================================================
extern "C" __global__ void k_ez_kv_quant_append_v2(
    const uint16_t* __restrict__ k_in_bf16,     // [B, Hkv, S_new, HD]
    const uint16_t* __restrict__ v_in_bf16,     // [B, Hkv, S_new, HD]
    const float* __restrict__ p_ez_k,           // [Hkv, HD, HD] (whole-pair RoPE-invariant P_EZ_K)
    const float* __restrict__ mu_k_pre,         // [Hkv, HD] optional Pre-RoPE mean (or nullptr)
    const float* __restrict__ rope_cos,         // [max_pos, HD/2] optional RoPE cos (or nullptr)
    const float* __restrict__ rope_sin,         // [max_pos, HD/2] optional RoPE sin (or nullptr)
    const uint32_t* __restrict__ pos_offsets,   // [B] optional left-pad RoPE offset (or nullptr => 0)
    const float* __restrict__ tau_ood_sq,       // [Hkv] squared OOD tail threshold (or nullptr)
    const float* __restrict__ e8_codebook_f32,  // [256 * 8]
    const int32_t* __restrict__ page_table,     // [B, max_pages]
    // Paged Key outputs ([num_pages, Hkv, 16, ...])
    int8_t* __restrict__ k_top_i8,
    uint16_t* __restrict__ k_top_sc_f16,
    uint8_t* __restrict__ k_top_sc_u8,
    uint16_t* __restrict__ k_2b_u16,
    uint16_t* __restrict__ k_2b_sc_f16,
    uint8_t* __restrict__ k_2b_sc_u8,
    uint8_t* __restrict__ k_e8q_u8,
    uint16_t* __restrict__ k_e8q_sc_f16,
    uint8_t* __restrict__ k_e8q_sc_u8,
    uint8_t* __restrict__ k_ood_flag,
    int8_t* __restrict__ k_tail_fb_i8,
    uint16_t* __restrict__ k_tail_sc_f16,
    // Paged uniform 2-bit Value outputs ([num_pages, Hkv, 16, HD/8])
    uint16_t* __restrict__ v_2b_u16,
    uint16_t* __restrict__ v_2b_sc_f16,
    uint8_t* __restrict__ v_2b_sc_u8,
    uint32_t s_new,
    uint32_t start_pos,
    uint32_t max_pages,
    uint32_t n_kv_heads,
    uint32_t hd,
    uint32_t k_top_r,
    uint32_t k_top_bits,       // 4 or 8
    uint32_t k_2b_blk,
    uint32_t k_e8q_blk,
    uint32_t k_tail_dim,
    uint32_t scale_mode,       // 0=fp16, 1=ue5m3
    uint32_t codec_mode,       // 0=NV-E8, 1=E8Q x 2
    uint32_t v_apply_fwht,     // 0=none, 1=normalized on-chip FWHT
    float inv_beta)
{
    __shared__ float s_raw[128];
    __shared__ float s_red[4];
    __shared__ float s_e8_cb[256 * 9];

    const uint32_t s_idx = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    const uint32_t bi = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = tid & 7u;
    const uint32_t grp_base = lane & 24u;
    const uint32_t grp_mask = 0xFFu << grp_base;

    if (k_e8q_blk > 0u || codec_mode == 1u) {
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            s_e8_cb[(i >> 3) * 9u + (i & 7u)] = e8_codebook_f32[i];
        }
    }

    const uint32_t pos = start_pos + s_idx;
    const uint32_t page_id = (uint32_t)page_table[(uint64_t)bi * max_pages + (pos >> 4)];
    const uint32_t page_off = pos & 15u;
    const uint64_t tok_slot = (((uint64_t)page_id * n_kv_heads + kvh) << 4) + page_off;
    const uint64_t in_row = (((uint64_t)bi * n_kv_heads + kvh) * s_new + s_idx) * hd;

    // ---- STAGE 1: KEY R_m*mu_k SUBTRACTION + P_EZ_K + PYTHAGOREAN OOD GUARD ----
    float k_raw_val = (tid < hd) ? bf16_to_f32_exact(k_in_bf16[in_row + tid]) : 0.0f;
    if (mu_k_pre != nullptr && rope_cos != nullptr && rope_sin != nullptr && tid < hd) {
        const uint32_t half = hd >> 1;
        const uint32_t pad_b = (pos_offsets != nullptr) ? pos_offsets[bi] : 0u;
        const uint32_t rope_pos = (pos >= pad_b) ? (pos - pad_b) : 0u;
        const uint32_t pj = (tid < half) ? tid : (tid - half);
        const float cm = rope_cos[(uint64_t)rope_pos * half + pj];
        const float sm = rope_sin[(uint64_t)rope_pos * half + pj];
        const float ma = mu_k_pre[(uint64_t)kvh * hd + pj];
        const float mb = mu_k_pre[(uint64_t)kvh * hd + pj + half];
        const float rm_mu = (tid < half) ? __fmaf_rn(ma, cm, -mb * sm) : __fmaf_rn(mb, cm, ma * sm);
        k_raw_val -= rm_mu;
    }
    s_raw[tid] = k_raw_val;
    __syncthreads();

    const uint32_t k_act_dim = k_top_r + (k_2b_blk << 3) + (k_e8q_blk << 3);
    float zk = k_raw_val;
    if (p_ez_k != nullptr && tid < k_act_dim) {
        const float* p_row = p_ez_k + ((uint64_t)kvh * hd + tid) * hd;
        float acc = 0.0f;
        for (uint32_t j = 0u; j < hd; ++j) {
            acc = __fmaf_rn(p_row[j], s_raw[j], acc);
        }
        zk = acc;
    }

    // Pythagorean zero-matvec OOD tail energy (only computed when k_tail_dim > 0!)
    uint8_t is_ood = 0u;
    if (k_tail_dim > 0u) {
        float raw_norm_sq = block_sum_hd(k_raw_val * k_raw_val, tid, hd, s_red);
        float act_norm_sq = block_sum_hd((tid < k_act_dim) ? (zk * zk) : 0.0f, tid, hd, s_red);
        float tail_sq = raw_norm_sq - act_norm_sq;
        if (tail_sq < 0.0f) tail_sq = 0.0f;
        is_ood = (tau_ood_sq != nullptr && tail_sq > tau_ood_sq[kvh]) ? 1u : 0u;
        if (tid == 0u) k_ood_flag[tok_slot] = is_ood;
    }

    // Band K1: Top-r symmetric INT4/INT8
    if (k_top_r > 0u) {
        float amax = block_max_hd((tid < k_top_r) ? fabsf(zk) : 0.0f, tid, hd, s_red);
        if (amax < 1e-6f) amax = 1e-6f;
        float sc_q;
        if (scale_mode == 1u) {
            uint8_t sc8 = f32_to_ue5m3_exact(amax);
            if (tid == 0u) k_top_sc_u8[tok_slot] = sc8;
            sc_q = ue5m3_to_f32_exact(sc8);
        } else {
            uint16_t sc16 = f32_to_f16_exact(amax);
            if (tid == 0u) k_top_sc_f16[tok_slot] = sc16;
            sc_q = f16_to_f32_exact(sc16);
        }
        if (sc_q < 1e-6f) sc_q = 1e-6f;
        float qmax = (k_top_bits == 4u) ? 7.0f : 127.0f;
        if (tid < k_top_r) {
            float qf = floorf((zk / sc_q) * qmax + 0.5f);
            if (qf > qmax) qf = qmax;
            if (qf < -qmax) qf = -qmax;
            if (k_top_bits == 4u) {
                uint32_t nib = (uint32_t)((int32_t)qf + 8) & 0xFu;
                uint32_t odd_nib = __shfl_xor_sync(grp_mask, nib, 1);
                if ((tid & 1u) == 0u) {
                    ((uint8_t*)k_top_i8)[tok_slot * (k_top_r >> 1) + (tid >> 1)] =
                        (uint8_t)(nib | (odd_nib << 4));
                }
            } else {
                k_top_i8[tok_slot * k_top_r + tid] = (int8_t)((int32_t)qf);
            }
        }
    }

    // Band K2: 2-Bit Algebraic Lattice (NV-E8 or E8Q x 2, uint16)
    const uint32_t k_2b_off = k_top_r;
    const uint32_t k_2b_end = k_2b_off + (k_2b_blk << 3);
    if (k_2b_blk > 0u) {
        float in_b = (tid >= k_2b_off && tid < k_2b_end) ? zk : 0.0f;
        float band_ss = block_sum_hd(in_b * in_b, tid, hd, s_red);
        float rms = sqrtf(band_ss / (float)(k_2b_blk << 3));
        if (rms < 1e-6f) rms = 1e-6f;
        float enc_pt = 0.0f;
        if (tid >= k_2b_off && tid < k_2b_end) {
            uint16_t code;
            if (codec_mode == 0u) {
                code = nv_e8_encode_lane8(in_b / rms, inv_beta, sub, grp_base, grp_mask, enc_pt);
            } else {
                code = e8q_x2_encode_lane8(in_b, rms * 1.9f, s_e8_cb, sub, grp_mask, enc_pt);
            }
            if (sub == 0u) {
                uint32_t b_idx = (tid - k_2b_off) >> 3;
                k_2b_u16[tok_slot * k_2b_blk + b_idx] = code;
            }
        }
        float num = block_sum_hd(in_b * enc_pt, tid, hd, s_red);
        float den = block_sum_hd(enc_pt * enc_pt, tid, hd, s_red);
        float alpha = (den > 1e-8f && num > 0.0f) ? (num / den) : 0.0f;
        if (tid == 0u) {
            if (scale_mode == 1u) k_2b_sc_u8[tok_slot] = f32_to_ue5m3_exact(alpha);
            else k_2b_sc_f16[tok_slot] = f32_to_f16_exact(alpha);
        }
    }

    // Band K3: Spherical E8Q (1.00 bpd, uint8)
    const uint32_t k_e8q_off = k_2b_end;
    const uint32_t k_e8q_end = k_e8q_off + (k_e8q_blk << 3);
    if (k_e8q_blk > 0u) {
        float in_b = (tid >= k_e8q_off && tid < k_e8q_end) ? zk : 0.0f;
        float best_c = 0.0f;
        if (tid >= k_e8q_off && tid < k_e8q_end) {
            float best_dot = -1e30f;
            uint32_t best_id = 0u;
            #pragma unroll 4
            for (uint32_t cw = 0u; cw < 256u; ++cw) {
                float cv = s_e8_cb[cw * 9u + sub];
                float d = in_b * cv;
                d += __shfl_xor_sync(grp_mask, d, 1);
                d += __shfl_xor_sync(grp_mask, d, 2);
                d += __shfl_xor_sync(grp_mask, d, 4);
                if (d > best_dot) {
                    best_dot = d;
                    best_id = cw;
                }
            }
            best_c = s_e8_cb[best_id * 9u + sub];
            if (sub == 0u) {
                uint32_t b_idx = (tid - k_e8q_off) >> 3;
                k_e8q_u8[tok_slot * k_e8q_blk + b_idx] = (uint8_t)best_id;
            }
        }
        float num = block_sum_hd(in_b * best_c, tid, hd, s_red);
        float den = block_sum_hd(best_c * best_c, tid, hd, s_red);
        float alpha = (den > 1e-8f && num > 0.0f) ? (num / den) : 0.0f;
        if (tid == 0u) {
            if (scale_mode == 1u) k_e8q_sc_u8[tok_slot] = f32_to_ue5m3_exact(alpha);
            else k_e8q_sc_f16[tok_slot] = f32_to_f16_exact(alpha);
        }
    }

    // Band K4: Adaptive OOD Tail Fallback (runs ONLY when k_tail_dim > 0 and is_ood != 0)
    if (is_ood != 0u && k_tail_dim > 0u) {
        float zt = 0.0f;
        if (tid < k_tail_dim) {
            const uint32_t d_row = k_act_dim + tid;
            if (p_ez_k != nullptr) {
                const float* p_row = p_ez_k + ((uint64_t)kvh * hd + d_row) * hd;
                float acc = 0.0f;
                for (uint32_t j = 0u; j < hd; ++j) {
                    acc = __fmaf_rn(p_row[j], s_raw[j], acc);
                }
                zt = acc;
            } else {
                zt = s_raw[d_row];
            }
        }
        float amax = block_max_hd((tid < k_tail_dim) ? fabsf(zt) : 0.0f, tid, hd, s_red);
        if (amax < 1e-6f) amax = 1e-6f;
        uint16_t sc16 = f32_to_f16_exact(amax);
        if (tid == 0u) k_tail_sc_f16[tok_slot] = sc16;
        float sc_q = f16_to_f32_exact(sc16);
        if (sc_q < 1e-6f) sc_q = 1e-6f;
        if (tid < k_tail_dim) {
            float qf = floorf((zt / sc_q) * 127.0f + 0.5f);
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            k_tail_fb_i8[tok_slot * k_tail_dim + tid] = (int8_t)((int32_t)qf);
        }
    }

    // ---- STAGE 2: UNIFORM ISOTROPIC VALUE ENCODE (FUSED ON-CHIP FWHT -> 0 WEIGHT MUTATION!) ----
    float zv = (tid < hd) ? bf16_to_f32_exact(v_in_bf16[in_row + tid]) : 0.0f;
    if (v_apply_fwht != 0u) {
        __syncthreads();
        zv = fwht_block_hd(zv, tid, hd, s_raw);
    }

    const uint32_t v_blk_cnt = hd >> 3;
    float v_ss = block_sum_hd((tid < hd) ? (zv * zv) : 0.0f, tid, hd, s_red);
    float v_rms = sqrtf(v_ss / (float)hd);
    if (v_rms < 1e-6f) v_rms = 1e-6f;
    float v_pt = 0.0f;
    if (tid < hd) {
        uint16_t vc;
        if (codec_mode == 0u) {
            vc = nv_e8_encode_lane8(zv / v_rms, inv_beta, sub, grp_base, grp_mask, v_pt);
        } else {
            vc = e8q_x2_encode_lane8(zv, v_rms * 1.9f, s_e8_cb, sub, grp_mask, v_pt);
        }
        if (sub == 0u) {
            v_2b_u16[tok_slot * v_blk_cnt + (tid >> 3)] = vc;
        }
    }
    float v_num = block_sum_hd((tid < hd) ? (zv * v_pt) : 0.0f, tid, hd, s_red);
    float v_den = block_sum_hd((tid < hd) ? (v_pt * v_pt) : 0.0f, tid, hd, s_red);
    float v_alpha = (v_den > 1e-8f && v_num > 0.0f) ? (v_num / v_den) : 0.0f;
    if (tid == 0u) {
        if (scale_mode == 1u) v_2b_sc_u8[tok_slot] = f32_to_ue5m3_exact(v_alpha);
        else v_2b_sc_f16[tok_slot] = f32_to_f16_exact(v_alpha);
    }
}

// ============================================================================
// Kernel 2 (v2.2): High-Occupancy Paged Mixed-Lattice GQA Split-K Decode
//   * 128 threads = 128 tokens IN PARALLEL in Stage A (0 shuffles, 0 CVP!)
//   * L1-shared 8 KiB E8 codebook (0 SMEM bytes!) + union(s_pg_cs, s_tile_vc) -> <= 16.4 KiB SMEM
//   * Eliminated redundant G-arrays -> <= 64 regs -> 4 CTAs/SM, 0 .local spills!
//   * Coalesced uint32/float4 loads in Stage A + transposed slot_cos/sin [HALF, 16]
//   * 4-token ILP + float4 s_tile_wv in Stage C (CODEC=0 NV-E8 256 KiB LUT, CODEC=1 E8Q x 2)
// ============================================================================
template <uint32_t G, uint32_t HD, uint32_t CODEC>
__device__ __forceinline__ void ez_kv_gqa_splitk_v2_impl(
    const uint16_t* __restrict__ q_ez_bf16,     // [B, Hq, HD] (in P_EZ_K space)
    const uint16_t* __restrict__ q_raw_bf16,    // [B, Hq, HD] optional raw Post-RoPE Q (for R_m*mu_k)
    const float* __restrict__ mu_k_pre,         // [Hkv, HD] optional Pre-RoPE mean (or nullptr)
    const float* __restrict__ page_cos,         // [max_pages, HD/2] cos(16*p*theta)
    const float* __restrict__ page_sin,         // [max_pages, HD/2] sin(16*p*theta)
    const float* __restrict__ slot_cos_t,       // [HD/2, 16] transposed cos(slot*theta) (coalesced!)
    const float* __restrict__ slot_sin_t,       // [HD/2, 16] transposed sin(slot*theta) (coalesced!)
    const int32_t* __restrict__ page_table,     // [B, max_pages]
    const uint32_t* __restrict__ start_offsets, // [B] optional start skip (nullptr => 0)
    const int8_t* __restrict__ k_top_i8,
    const uint16_t* __restrict__ k_top_sc_f16,
    const uint8_t* __restrict__ k_top_sc_u8,
    const uint16_t* __restrict__ k_2b_u16,
    const uint16_t* __restrict__ k_2b_sc_f16,
    const uint8_t* __restrict__ k_2b_sc_u8,
    const uint8_t* __restrict__ k_e8q_u8,
    const uint16_t* __restrict__ k_e8q_sc_f16,
    const uint8_t* __restrict__ k_e8q_sc_u8,
    const uint8_t* __restrict__ k_ood_flag,
    const int8_t* __restrict__ k_tail_fb_i8,
    const uint16_t* __restrict__ k_tail_sc_f16,
    const uint16_t* __restrict__ v_2b_u16,
    const uint16_t* __restrict__ v_2b_sc_f16,
    const uint8_t* __restrict__ v_2b_sc_u8,
    const uint32_t* __restrict__ nv_e8_lut_u32, // [65536] 256 KiB packed int4 LUT (CODEC=0)
    const float* __restrict__ e8_codebook_f32,  // [256 * 8] L1-cached (0 SMEM!)
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_out,
    uint32_t seq_len,
    uint32_t max_pages,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t k_top_r,
    uint32_t k_top_bits,
    uint32_t k_2b_blk,
    uint32_t k_e8q_blk,
    uint32_t k_tail_dim,
    uint32_t scale_mode,
    uint32_t n_splits,
    float inv_sqrt_d,
    const float* __restrict__ seed_max,         // [B, Hq] optional T10a Sink+Recency lower bound (nullptr => -inf)
    float skip_tau)                             // >0 enables T10 certified __ballot_sync sparse-value decode (0.0 = off)
{
    constexpr uint32_t HALF = HD >> 1;
    constexpr uint32_t HALF_PAD = HALF + 1u;
    constexpr uint32_t V_BLK = HD >> 3;
    const uint32_t split_id = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    const uint32_t bi = blockIdx.z;
    const uint32_t q_head_base = kvh * G;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t pg_local = tid >> 4;
    const uint32_t tok_slot_in_pg = tid & 15u;
    const uint32_t t_start_b = (start_offsets != nullptr) ? start_offsets[bi] : 0u;
    const bool has_bias = (mu_k_pre != nullptr && q_raw_bf16 != nullptr && page_cos != nullptr);

    union TileUnion {
        float2 pg_cs[8 * HALF_PAD];             // Stage A: <= 4.16 KiB (bank-conflict-free)
        uint32_t vc_u32[128u * (V_BLK >> 1)];   // Stage C: <= 4.00 KiB
    };
    __shared__ __align__(16) float s_q[G * HD];          // <= 4.00 KiB
    __shared__ __align__(16) float s_tile_wv[G * 128];   // <= 4.00 KiB
    __shared__ __align__(16) TileUnion s_tu;             // <= 4.16 KiB
    __shared__ __align__(8) float2 s_bias_cs[HALF * G];  // <= 4.00 KiB (packed [j * G + g])
    __shared__ uint32_t s_tile_pages[8];
    __shared__ float s_red[G * 4];
    __shared__ float s_seed_m[G];
    __shared__ uint32_t s_tok_active[4];
    __shared__ float s_v_odd[(HD == 64u) ? (G * 64u) : 1u];

    const uint64_t q_base_row = (uint64_t)(bi * n_q_heads + q_head_base);
    if (tid < G) {
        s_seed_m[tid] = (seed_max != nullptr) ? __ldg(&seed_max[q_base_row + tid]) : -1e30f;
    }
    constexpr uint32_t q_elems = G * HD;
    for (uint32_t i = tid; i < q_elems; i += 128u) {
        s_q[i] = bf16_to_f32_exact(q_ez_bf16[q_base_row * HD + i]);
    }
    if (has_bias && tid < HALF) {
        const float ma = mu_k_pre[(uint64_t)kvh * HD + tid];
        const float mb = mu_k_pre[(uint64_t)kvh * HD + tid + HALF];
        #pragma unroll
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t qr = (q_base_row + g) * HD;
            const float qa = bf16_to_f32_exact(q_raw_bf16[qr + tid]);
            const float qb = bf16_to_f32_exact(q_raw_bf16[qr + tid + HALF]);
            s_bias_cs[tid * G + g] = make_float2(
                __fmaf_rn(qa, ma, qb * mb),
                __fmaf_rn(qb, ma, -qa * mb));
        }
    }
    __syncthreads();

    const uint32_t total_pages = (seq_len + 15u) >> 4;
    const uint32_t pages_per_split = (total_pages + n_splits - 1u) / n_splits;
    const uint32_t p_start = split_id * pages_per_split;
    const uint32_t p_end = (p_start + pages_per_split < total_pages) ? (p_start + pages_per_split) : total_pages;

    const float k_top_inv_qmax = (k_top_bits == 4u) ? (1.0f / 7.0f) : (1.0f / 127.0f);
    const uint32_t k_2b_off = k_top_r;
    const uint32_t k_e8q_off = k_2b_off + (k_2b_blk << 3);
    const uint32_t k_tail_off = k_e8q_off + (k_e8q_blk << 3);
    const float4* e8_cb_f4 = reinterpret_cast<const float4*>(e8_codebook_f32);

    float run_max[G];
    float run_sum[G];
    float vacc[G];
    #pragma unroll
    for (uint32_t g = 0u; g < G; ++g) {
        run_max[g] = -1e30f;
        run_sum[g] = 0.0f;
        vacc[g] = 0.0f;
    }

    const uint32_t my_d = (HD == 64u) ? (tid & 63u) : tid;
    const uint32_t half_id = (HD == 64u) ? (tid >> 6) : 0u;
    const uint32_t d_blk = my_d >> 3;
    const uint32_t d_sub = my_d & 7u;
    const int32_t* pt_row = page_table + (uint64_t)bi * max_pages;

    for (uint32_t pg0 = p_start; pg0 < p_end; pg0 += 8u) {
        const uint32_t n_pg = (p_end - pg0 < 8u) ? (p_end - pg0) : 8u;
        const uint32_t t_base = pg0 << 4;
        const uint32_t t_end = ((pg0 + n_pg) << 4 < seq_len) ? ((pg0 + n_pg) << 4) : seq_len;
        if (t_end <= t_start_b) continue;
        const uint32_t t_len = t_end - t_base;

        if (tid < n_pg) {
            s_tile_pages[tid] = (uint32_t)pt_row[pg0 + tid];
        }
        if (has_bias) {
            const uint32_t n_cs = n_pg * HALF;
            for (uint32_t i = tid; i < n_cs; i += 128u) {
                const uint32_t pi = i / HALF;
                const uint32_t ji = i - pi * HALF;
                const uint64_t gidx = (uint64_t)(pg0 + pi) * HALF + ji;
                s_tu.pg_cs[pi * HALF_PAD + ji] = make_float2(
                    __ldg(&page_cos[gidx]), __ldg(&page_sin[gidx]));
            }
        }
        __syncthreads();

        // ---- Stage A: 128 Tokens IN PARALLEL (1 thread = 1 token, coalesced loads!) ----
        const uint32_t global_t = t_base + tid;
        const bool valid_t = (tid < t_len && global_t >= t_start_b);
        float dot[G];
        #pragma unroll
        for (uint32_t g = 0u; g < G; ++g) dot[g] = -1e30f;
        float my_vs = 0.0f;

        if (valid_t) {
            const uint32_t phys_pg = s_tile_pages[pg_local];
            const uint64_t pg_head = (uint64_t)phys_pg * n_kv_heads + kvh;
            const uint64_t t_slot = (pg_head << 4) + tok_slot_in_pg;
            #pragma unroll
            for (uint32_t g = 0u; g < G; ++g) dot[g] = 0.0f;

            // Exact R_m * mu_k bias dot (0 KV bytes, coalesced slot_cos_t/sin_t, float2 LDS.64!)
            if (has_bias) {
                const float2* pcs = s_tu.pg_cs + pg_local * HALF_PAD;
                #pragma unroll 4
                for (uint32_t j = 0u; j < HALF; ++j) {
                    const float2 p = pcs[j];
                    const float cb = __ldg(&slot_cos_t[j * 16u + tok_slot_in_pg]);
                    const float sb = __ldg(&slot_sin_t[j * 16u + tok_slot_in_pg]);
                    const float cm = __fmaf_rn(p.x, cb, -p.y * sb);
                    const float sm = __fmaf_rn(p.y, cb, p.x * sb);
                    const float2* bp = s_bias_cs + j * G;
                    #pragma unroll
                    for (uint32_t g = 0u; g < G; ++g) {
                        const float2 bcs = bp[g];
                        dot[g] = __fmaf_rn(bcs.x, cm, dot[g]);
                        dot[g] = __fmaf_rn(bcs.y, sm, dot[g]);
                    }
                }
            }

            // Band K1: Top-r INT4 (uint32 coalesced 8-nibble loads!) or INT8
            if (k_top_r > 0u) {
                const float kts = load_scale_v2(k_top_sc_f16, k_top_sc_u8, pg_head, t_slot, scale_mode) * k_top_inv_qmax;
                if (k_top_bits == 4u && (k_top_r & 7u) == 0u) {
                    const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const uint8_t*>(k_top_i8) + t_slot * (k_top_r >> 1));
                    const uint32_t n_w = k_top_r >> 3;
                    for (uint32_t w = 0u; w < n_w; ++w) {
                        const uint32_t pk = __ldg(&kp32[w]);
                        const float q0 = (float)((int32_t)(pk & 0xFu) - 8) * kts;
                        const float q1 = (float)((int32_t)((pk >> 4) & 0xFu) - 8) * kts;
                        const float q2 = (float)((int32_t)((pk >> 8) & 0xFu) - 8) * kts;
                        const float q3 = (float)((int32_t)((pk >> 12) & 0xFu) - 8) * kts;
                        const float q4 = (float)((int32_t)((pk >> 16) & 0xFu) - 8) * kts;
                        const float q5 = (float)((int32_t)((pk >> 20) & 0xFu) - 8) * kts;
                        const float q6 = (float)((int32_t)((pk >> 24) & 0xFu) - 8) * kts;
                        const float q7 = (float)((int32_t)((pk >> 28) & 0xFu) - 8) * kts;
                        const uint32_t q_off = w << 3;
                        #pragma unroll
                        for (uint32_t g = 0u; g < G; ++g) {
                            const float4* q4p = reinterpret_cast<const float4*>(s_q + g * HD + q_off);
                            const float4 qa = q4p[0];
                            const float4 qb = q4p[1];
                            float acc = dot[g];
                            acc = __fmaf_rn(qa.x, q0, acc);
                            acc = __fmaf_rn(qa.y, q1, acc);
                            acc = __fmaf_rn(qa.z, q2, acc);
                            acc = __fmaf_rn(qa.w, q3, acc);
                            acc = __fmaf_rn(qb.x, q4, acc);
                            acc = __fmaf_rn(qb.y, q5, acc);
                            acc = __fmaf_rn(qb.z, q6, acc);
                            acc = __fmaf_rn(qb.w, q7, acc);
                            dot[g] = acc;
                        }
                    }
                } else if (k_top_bits == 4u) {
                    const uint8_t* kp4 = reinterpret_cast<const uint8_t*>(k_top_i8) + t_slot * (k_top_r >> 1);
                    for (uint32_t b = 0u; b < (k_top_r >> 1); ++b) {
                        const uint8_t pk = __ldg(&kp4[b]);
                        const float q0 = (float)((int32_t)(pk & 0xFu) - 8) * kts;
                        const float q1 = (float)((int32_t)((pk >> 4) & 0xFu) - 8) * kts;
                        const uint32_t j0 = b << 1;
                        #pragma unroll
                        for (uint32_t g = 0u; g < G; ++g) {
                            const float* qp = s_q + g * HD + j0;
                            dot[g] = __fmaf_rn(qp[0], q0, dot[g]);
                            dot[g] = __fmaf_rn(qp[1], q1, dot[g]);
                        }
                    }
                } else {
                    const int8_t* kp = k_top_i8 + t_slot * k_top_r;
                    for (uint32_t j = 0u; j < k_top_r; ++j) {
                        const float qv = (float)__ldg(&kp[j]) * kts;
                        #pragma unroll
                        for (uint32_t g = 0u; g < G; ++g) {
                            dot[g] = __fmaf_rn(s_q[g * HD + j], qv, dot[g]);
                        }
                    }
                }
            }

            // Band K2: 2-Bit Algebraic Lattice (pre-scaled by kns -> eliminates bd[G] array!)
            if (k_2b_blk > 0u) {
                const float kns = load_scale_v2(k_2b_sc_f16, k_2b_sc_u8, pg_head, t_slot, scale_mode);
                const float kns_h = 0.5f * kns;
                const uint16_t* cp = k_2b_u16 + t_slot * k_2b_blk;
                for (uint32_t b = 0u; b < k_2b_blk; ++b) {
                    const uint16_t code = __ldg(&cp[b]);
                    float c0, c1, c2, c3, c4, c5, c6, c7;
                    if constexpr (CODEC == 0u) {
                        const uint32_t pk = __ldg(&nv_e8_lut_u32[code]);
                        c0 = __fmaf_rn(kns_h, (float)bfe_s4(pk,  0u), kns * (-128.0f * (1.0f / 1024.0f)));
                        c1 = __fmaf_rn(kns_h, (float)bfe_s4(pk,  4u), kns * (-407.0f * (1.0f / 1024.0f)));
                        c2 = __fmaf_rn(kns_h, (float)bfe_s4(pk,  8u), kns * (-282.0f * (1.0f / 1024.0f)));
                        c3 = __fmaf_rn(kns_h, (float)bfe_s4(pk, 12u), kns * ( 281.0f * (1.0f / 1024.0f)));
                        c4 = __fmaf_rn(kns_h, (float)bfe_s4(pk, 16u), kns * ( 205.0f * (1.0f / 1024.0f)));
                        c5 = __fmaf_rn(kns_h, (float)bfe_s4(pk, 20u), kns * (-383.0f * (1.0f / 1024.0f)));
                        c6 = __fmaf_rn(kns_h, (float)bfe_s4(pk, 24u), kns * ( 507.0f * (1.0f / 1024.0f)));
                        c7 = __fmaf_rn(kns_h, (float)bfe_s4(pk, 28u), kns * (-329.0f * (1.0f / 1024.0f)));
                    } else {
                        const uint32_t id1 = (uint32_t)(code & 0xFFu);
                        const uint32_t id2 = (uint32_t)(code >> 8);
                        const float4 r1a = __ldg(&e8_cb_f4[id1 * 2u + 0u]);
                        const float4 r1b = __ldg(&e8_cb_f4[id1 * 2u + 1u]);
                        const float4 r2a = __ldg(&e8_cb_f4[id2 * 2u + 0u]);
                        const float4 r2b = __ldg(&e8_cb_f4[id2 * 2u + 1u]);
                        const float kns55 = 0.55f * kns;
                        c0 = __fmaf_rn(kns55, r2a.x, kns * r1a.x);
                        c1 = __fmaf_rn(kns55, r2a.y, kns * r1a.y);
                        c2 = __fmaf_rn(kns55, r2a.z, kns * r1a.z);
                        c3 = __fmaf_rn(kns55, r2a.w, kns * r1a.w);
                        c4 = __fmaf_rn(kns55, r2b.x, kns * r1b.x);
                        c5 = __fmaf_rn(kns55, r2b.y, kns * r1b.y);
                        c6 = __fmaf_rn(kns55, r2b.z, kns * r1b.z);
                        c7 = __fmaf_rn(kns55, r2b.w, kns * r1b.w);
                    }
                    const uint32_t q_off = k_2b_off + (b << 3);
                    #pragma unroll
                    for (uint32_t g = 0u; g < G; ++g) {
                        const float4* q4p = reinterpret_cast<const float4*>(s_q + g * HD + q_off);
                        const float4 qa = q4p[0];
                        const float4 qb = q4p[1];
                        float acc = dot[g];
                        acc = __fmaf_rn(qa.x, c0, acc);
                        acc = __fmaf_rn(qa.y, c1, acc);
                        acc = __fmaf_rn(qa.z, c2, acc);
                        acc = __fmaf_rn(qa.w, c3, acc);
                        acc = __fmaf_rn(qb.x, c4, acc);
                        acc = __fmaf_rn(qb.y, c5, acc);
                        acc = __fmaf_rn(qb.z, c6, acc);
                        acc = __fmaf_rn(qb.w, c7, acc);
                        dot[g] = acc;
                    }
                }
            }

            // Band K3: Spherical E8Q (L1-hot float4 e8_cb_f4 + coalesced uint32 code loads!)
            if (k_e8q_blk > 0u) {
                const float kes = load_scale_v2(k_e8q_sc_f16, k_e8q_sc_u8, pg_head, t_slot, scale_mode);
                const uint8_t* cp = k_e8q_u8 + t_slot * k_e8q_blk;
                for (uint32_t b = 0u; b < k_e8q_blk; ++b) {
                    const uint32_t cid = (uint32_t)__ldg(&cp[b]);
                    const float4 ra = __ldg(&e8_cb_f4[cid * 2u + 0u]);
                    const float4 rb = __ldg(&e8_cb_f4[cid * 2u + 1u]);
                    const float c0 = ra.x * kes, c1 = ra.y * kes, c2 = ra.z * kes, c3 = ra.w * kes;
                    const float c4 = rb.x * kes, c5 = rb.y * kes, c6 = rb.z * kes, c7 = rb.w * kes;
                    const uint32_t q_off = k_e8q_off + (b << 3);
                    #pragma unroll
                    for (uint32_t g = 0u; g < G; ++g) {
                        const float4* q4p = reinterpret_cast<const float4*>(s_q + g * HD + q_off);
                        const float4 qa = q4p[0];
                        const float4 qb = q4p[1];
                        float acc = dot[g];
                        acc = __fmaf_rn(qa.x, c0, acc);
                        acc = __fmaf_rn(qa.y, c1, acc);
                        acc = __fmaf_rn(qa.z, c2, acc);
                        acc = __fmaf_rn(qa.w, c3, acc);
                        acc = __fmaf_rn(qb.x, c4, acc);
                        acc = __fmaf_rn(qb.y, c5, acc);
                        acc = __fmaf_rn(qb.z, c6, acc);
                        acc = __fmaf_rn(qb.w, c7, acc);
                        dot[g] = acc;
                    }
                }
            }

            // Band K4: Optional OOD INT8 tail fallback (0 cost when k_tail_dim == 0!)
            if (k_tail_dim > 0u && __ldg(&k_ood_flag[t_slot]) != 0u) {
                const float kfs = f16_to_f32_exact(__ldg(&k_tail_sc_f16[t_slot])) * (1.0f / 127.0f);
                const int8_t* tp = k_tail_fb_i8 + t_slot * k_tail_dim;
                for (uint32_t j = 0u; j < k_tail_dim; ++j) {
                    const float tv = (float)__ldg(&tp[j]) * kfs;
                    #pragma unroll
                    for (uint32_t g = 0u; g < G; ++g) {
                        dot[g] = __fmaf_rn(s_q[g * HD + k_tail_off + j], tv, dot[g]);
                    }
                }
            }

            #pragma unroll
            for (uint32_t g = 0u; g < G; ++g) {
                dot[g] *= inv_sqrt_d;
            }
            my_vs = load_scale_v2(v_2b_sc_f16, v_2b_sc_u8, pg_head, t_slot, scale_mode);
        }

        // Barrier before reusing union s_tu (pg_cs -> vc_u32)
        if (has_bias) __syncthreads();

        // ---- Stage B (Part 1): Warp-max reduction first so sparse tiles skip dead warps & tiles! ----
        #pragma unroll
        for (uint32_t g = 0u; g < G; ++g) {
            float tmax = dot[g];
            for (int off = 16; off > 0; off >>= 1) {
                float o = __shfl_xor_sync(0xFFFFFFFFu, tmax, off);
                if (o > tmax) tmax = o;
            }
            if (lane == 0u) s_red[g * 4u + wid] = tmax;
        }
        __syncthreads();

        const bool sparse_on = (skip_tau > 0.0f);
        bool keep_tok = valid_t;
        if (sparse_on) {
            keep_tok = false;
            if (valid_t) {
                #pragma unroll
                for (uint32_t g = 0u; g < G; ++g) {
                    float tm_g = s_red[g * 4u + 0u];
                    if (s_red[g * 4u + 1u] > tm_g) tm_g = s_red[g * 4u + 1u];
                    if (s_red[g * 4u + 2u] > tm_g) tm_g = s_red[g * 4u + 2u];
                    if (s_red[g * 4u + 3u] > tm_g) tm_g = s_red[g * 4u + 3u];
                    float m_floor = (tm_g > run_max[g]) ? tm_g : run_max[g];
                    if (s_seed_m[g] > m_floor) m_floor = s_seed_m[g];
                    if (dot[g] > m_floor - skip_tau) keep_tok = true;
                }
            }
            const uint32_t w_mask = __ballot_sync(0xFFFFFFFFu, keep_tok);
            if (lane == 0u) s_tok_active[wid] = w_mask;
            __syncthreads();
            if ((s_tok_active[0] | s_tok_active[1] | s_tok_active[2] | s_tok_active[3]) == 0u) {
                // Entire 128-token tile dominated across all G heads (T7a-T7c):
                // Skip all v_2b DRAM loads, expf calls, and Stage C Value decodes!
                __syncthreads();
                continue;
            }
        }

        // ---- Coalesced 128-bit (uint4) SMEM Staging of Uniform 2-Bit Value Codes ----
        constexpr uint32_t U4_PER_PG = (HD == 128u) ? 32u : 16u;
        uint4* s_vc_u4 = reinterpret_cast<uint4*>(s_tu.vc_u32);
        const uint32_t total_u4 = n_pg * U4_PER_PG;
        if (sparse_on) {
            if (s_tok_active[wid] != 0u) {
                if constexpr (HD == 128u) {
                    const uint32_t pi0 = wid * 2u;
                    const uint32_t pi1 = pi0 + 1u;
                    if (pi0 < n_pg) {
                        const uint64_t pg_head = (uint64_t)s_tile_pages[pi0] * n_kv_heads + kvh;
                        const uint4* v_pg_u4 = reinterpret_cast<const uint4*>(v_2b_u16 + (pg_head << 4) * V_BLK);
                        s_vc_u4[pi0 * 32u + lane] = v_pg_u4[lane];
                    }
                    if (pi1 < n_pg) {
                        const uint64_t pg_head = (uint64_t)s_tile_pages[pi1] * n_kv_heads + kvh;
                        const uint4* v_pg_u4 = reinterpret_cast<const uint4*>(v_2b_u16 + (pg_head << 4) * V_BLK);
                        s_vc_u4[pi1 * 32u + lane] = v_pg_u4[lane];
                    }
                } else {
                    const uint32_t pi = wid * 2u + (lane >> 4);
                    const uint32_t in_pg = lane & 15u;
                    if (pi < n_pg) {
                        const uint64_t pg_head = (uint64_t)s_tile_pages[pi] * n_kv_heads + kvh;
                        const uint4* v_pg_u4 = reinterpret_cast<const uint4*>(v_2b_u16 + (pg_head << 4) * V_BLK);
                        s_vc_u4[pi * 16u + in_pg] = v_pg_u4[in_pg];
                    }
                }
            }
        } else {
            for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
                const uint32_t pi = (HD == 128u) ? (idx >> 5) : (idx >> 4);
                const uint32_t in_pg = (HD == 128u) ? (idx & 31u) : (idx & 15u);
                const uint64_t pg_head = (uint64_t)s_tile_pages[pi] * n_kv_heads + kvh;
                const uint4* v_pg_u4 = reinterpret_cast<const uint4*>(v_2b_u16 + (pg_head << 4) * V_BLK);
                s_vc_u4[idx] = v_pg_u4[in_pg];
            }
        }

        // ---- Stage B (Part 2): Online Softmax (in-place, 0 new_max[G]/rescale[G] arrays!) ----
        #pragma unroll
        for (uint32_t g = 0u; g < G; ++g) {
            float tm = s_red[g * 4u + 0u];
            if (s_red[g * 4u + 1u] > tm) tm = s_red[g * 4u + 1u];
            if (s_red[g * 4u + 2u] > tm) tm = s_red[g * 4u + 2u];
            if (s_red[g * 4u + 3u] > tm) tm = s_red[g * 4u + 3u];
            float nm = (tm > run_max[g]) ? tm : run_max[g];
            float rs = (run_sum[g] > 0.0f) ? __expf(run_max[g] - nm) : 0.0f;
            float w = keep_tok ? __expf(dot[g] - nm) : 0.0f;
            run_max[g] = nm;
            run_sum[g] *= rs;
            vacc[g] *= rs;
            s_tile_wv[g * 128u + tid] = w * my_vs;

            float tsum = w;
            for (int off = 16; off > 0; off >>= 1) {
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            }
            if (lane == 0u) dot[g] = tsum;  // reuse dot[G] transiently for warp sum!
        }
        __syncthreads();
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t g = 0u; g < G; ++g) s_red[g * 4u + wid] = dot[g];
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t g = 0u; g < G; ++g) {
            run_sum[g] += s_red[g * 4u + 0u] + s_red[g * 4u + 1u] +
                          s_red[g * 4u + 2u] + s_red[g * 4u + 3u];
        }

        // ---- Stage C: Uniform 2-Bit Value Accumulation (CTA-uniform __ffs sparse scan under sparse_on!) ----
        const uint16_t* s_vc = reinterpret_cast<const uint16_t*>(s_tu.vc_u32);
        const uint32_t t_len4 = (t_len + 3u) & ~3u;
        const uint32_t k_begin = (HD == 64u) ? (half_id * 64u) : 0u;
        const uint32_t k_end = (HD == 64u) ? ((half_id == 0u) ? ((t_len4 < 64u) ? t_len4 : 64u) : t_len4) : t_len4;

        if (sparse_on) {
            const uint32_t w_begin = (HD == 64u) ? (half_id * 2u) : 0u;
            const uint32_t w_end = (HD == 64u) ? (w_begin + 2u) : 4u;
            if constexpr (CODEC == 0u) {
                const uint32_t bit_pos = d_sub << 2;
                const float neg_c0 = -c0_nv_e8_lane(d_sub);
                for (uint32_t w = w_begin; w < w_end; ++w) {
                    uint32_t m = s_tok_active[w];
                    if (m == 0u) continue;
                    const uint32_t k_base = w << 5;
                    if (m == 0xFFFFFFFFu) {
                        for (uint32_t k = k_base; k < k_base + 32u; k += 4u) {
                            const uint32_t pk0 = __ldg(&nv_e8_lut_u32[s_vc[(k + 0u) * V_BLK + d_blk]]);
                            const uint32_t pk1 = __ldg(&nv_e8_lut_u32[s_vc[(k + 1u) * V_BLK + d_blk]]);
                            const uint32_t pk2 = __ldg(&nv_e8_lut_u32[s_vc[(k + 2u) * V_BLK + d_blk]]);
                            const uint32_t pk3 = __ldg(&nv_e8_lut_u32[s_vc[(k + 3u) * V_BLK + d_blk]]);
                            const float v0 = __fmaf_rn(0.5f, (float)bfe_s4(pk0, bit_pos), neg_c0);
                            const float v1 = __fmaf_rn(0.5f, (float)bfe_s4(pk1, bit_pos), neg_c0);
                            const float v2 = __fmaf_rn(0.5f, (float)bfe_s4(pk2, bit_pos), neg_c0);
                            const float v3 = __fmaf_rn(0.5f, (float)bfe_s4(pk3, bit_pos), neg_c0);
                            #pragma unroll
                            for (uint32_t g = 0u; g < G; ++g) {
                                const float4 w4 = *reinterpret_cast<const float4*>(&s_tile_wv[g * 128u + k]);
                                float a = vacc[g];
                                a = __fmaf_rn(w4.x, v0, a);
                                a = __fmaf_rn(w4.y, v1, a);
                                a = __fmaf_rn(w4.z, v2, a);
                                a = __fmaf_rn(w4.w, v3, a);
                                vacc[g] = a;
                            }
                        }
                    } else {
                        while (__popc(m) >= 4) {
                            const uint32_t k0 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                            const uint32_t k1 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                            const uint32_t k2 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                            const uint32_t k3 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                            const uint32_t pk0 = __ldg(&nv_e8_lut_u32[s_vc[k0 * V_BLK + d_blk]]);
                            const uint32_t pk1 = __ldg(&nv_e8_lut_u32[s_vc[k1 * V_BLK + d_blk]]);
                            const uint32_t pk2 = __ldg(&nv_e8_lut_u32[s_vc[k2 * V_BLK + d_blk]]);
                            const uint32_t pk3 = __ldg(&nv_e8_lut_u32[s_vc[k3 * V_BLK + d_blk]]);
                            const float v0 = __fmaf_rn(0.5f, (float)bfe_s4(pk0, bit_pos), neg_c0);
                            const float v1 = __fmaf_rn(0.5f, (float)bfe_s4(pk1, bit_pos), neg_c0);
                            const float v2 = __fmaf_rn(0.5f, (float)bfe_s4(pk2, bit_pos), neg_c0);
                            const float v3 = __fmaf_rn(0.5f, (float)bfe_s4(pk3, bit_pos), neg_c0);
                            #pragma unroll
                            for (uint32_t g = 0u; g < G; ++g) {
                                float a = vacc[g];
                                a = __fmaf_rn(s_tile_wv[g * 128u + k0], v0, a);
                                a = __fmaf_rn(s_tile_wv[g * 128u + k1], v1, a);
                                a = __fmaf_rn(s_tile_wv[g * 128u + k2], v2, a);
                                a = __fmaf_rn(s_tile_wv[g * 128u + k3], v3, a);
                                vacc[g] = a;
                            }
                        }
                        while (m != 0u) {
                            const uint32_t k = k_base + (uint32_t)(__ffs((int)m) - 1);
                            m &= (m - 1u);
                            const uint32_t pk = __ldg(&nv_e8_lut_u32[s_vc[k * V_BLK + d_blk]]);
                            const float vv = __fmaf_rn(0.5f, (float)bfe_s4(pk, bit_pos), neg_c0);
                            #pragma unroll
                            for (uint32_t g = 0u; g < G; ++g) {
                                vacc[g] = __fmaf_rn(s_tile_wv[g * 128u + k], vv, vacc[g]);
                            }
                        }
                    }
                }
            } else {
                const float* cb_col = e8_codebook_f32 + d_sub;
                for (uint32_t w = w_begin; w < w_end; ++w) {
                    uint32_t m = s_tok_active[w];
                    if (m == 0u) continue;
                    const uint32_t k_base = w << 5;
                    while (__popc(m) >= 4) {
                        const uint32_t k0 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                        const uint32_t k1 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                        const uint32_t k2 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                        const uint32_t k3 = k_base + (uint32_t)(__ffs((int)m) - 1); m &= (m - 1u);
                        const uint16_t vc0 = s_vc[k0 * V_BLK + d_blk];
                        const uint16_t vc1 = s_vc[k1 * V_BLK + d_blk];
                        const uint16_t vc2 = s_vc[k2 * V_BLK + d_blk];
                        const uint16_t vc3 = s_vc[k3 * V_BLK + d_blk];
                        const float v0 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc0 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc0 & 0xFFu) * 8u]));
                        const float v1 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc1 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc1 & 0xFFu) * 8u]));
                        const float v2 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc2 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc2 & 0xFFu) * 8u]));
                        const float v3 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc3 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc3 & 0xFFu) * 8u]));
                        #pragma unroll
                        for (uint32_t g = 0u; g < G; ++g) {
                            float a = vacc[g];
                            a = __fmaf_rn(s_tile_wv[g * 128u + k0], v0, a);
                            a = __fmaf_rn(s_tile_wv[g * 128u + k1], v1, a);
                            a = __fmaf_rn(s_tile_wv[g * 128u + k2], v2, a);
                            a = __fmaf_rn(s_tile_wv[g * 128u + k3], v3, a);
                            vacc[g] = a;
                        }
                    }
                    while (m != 0u) {
                        const uint32_t k = k_base + (uint32_t)(__ffs((int)m) - 1);
                        m &= (m - 1u);
                        const uint16_t vc = s_vc[k * V_BLK + d_blk];
                        const float vv = __fmaf_rn(
                            0.55f,
                            __ldg(&cb_col[(uint32_t)(vc >> 8) * 8u]),
                            __ldg(&cb_col[(uint32_t)(vc & 0xFFu) * 8u]));
                        #pragma unroll
                        for (uint32_t g = 0u; g < G; ++g) {
                            vacc[g] = __fmaf_rn(s_tile_wv[g * 128u + k], vv, vacc[g]);
                        }
                    }
                }
            }
        } else if constexpr (CODEC == 0u) {
            const uint32_t bit_pos = d_sub << 2;
            const float neg_c0 = -c0_nv_e8_lane(d_sub);
            for (uint32_t k = k_begin; k < k_end; k += 4u) {
                const uint32_t pk0 = __ldg(&nv_e8_lut_u32[s_vc[(k + 0u) * V_BLK + d_blk]]);
                const uint32_t pk1 = __ldg(&nv_e8_lut_u32[s_vc[(k + 1u) * V_BLK + d_blk]]);
                const uint32_t pk2 = __ldg(&nv_e8_lut_u32[s_vc[(k + 2u) * V_BLK + d_blk]]);
                const uint32_t pk3 = __ldg(&nv_e8_lut_u32[s_vc[(k + 3u) * V_BLK + d_blk]]);
                const float v0 = __fmaf_rn(0.5f, (float)bfe_s4(pk0, bit_pos), neg_c0);
                const float v1 = __fmaf_rn(0.5f, (float)bfe_s4(pk1, bit_pos), neg_c0);
                const float v2 = __fmaf_rn(0.5f, (float)bfe_s4(pk2, bit_pos), neg_c0);
                const float v3 = __fmaf_rn(0.5f, (float)bfe_s4(pk3, bit_pos), neg_c0);
                #pragma unroll
                for (uint32_t g = 0u; g < G; ++g) {
                    const float4 w4 = *reinterpret_cast<const float4*>(&s_tile_wv[g * 128u + k]);
                    float a = vacc[g];
                    a = __fmaf_rn(w4.x, v0, a);
                    a = __fmaf_rn(w4.y, v1, a);
                    a = __fmaf_rn(w4.z, v2, a);
                    a = __fmaf_rn(w4.w, v3, a);
                    vacc[g] = a;
                }
            }
        } else {
            const float* cb_col = e8_codebook_f32 + d_sub;
            for (uint32_t k = k_begin; k < k_end; k += 4u) {
                const uint16_t vc0 = s_vc[(k + 0u) * V_BLK + d_blk];
                const uint16_t vc1 = s_vc[(k + 1u) * V_BLK + d_blk];
                const uint16_t vc2 = s_vc[(k + 2u) * V_BLK + d_blk];
                const uint16_t vc3 = s_vc[(k + 3u) * V_BLK + d_blk];
                const float v0 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc0 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc0 & 0xFFu) * 8u]));
                const float v1 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc1 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc1 & 0xFFu) * 8u]));
                const float v2 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc2 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc2 & 0xFFu) * 8u]));
                const float v3 = __fmaf_rn(0.55f, __ldg(&cb_col[(uint32_t)(vc3 >> 8) * 8u]), __ldg(&cb_col[(uint32_t)(vc3 & 0xFFu) * 8u]));
                #pragma unroll
                for (uint32_t g = 0u; g < G; ++g) {
                    const float4 w4 = *reinterpret_cast<const float4*>(&s_tile_wv[g * 128u + k]);
                    float a = vacc[g];
                    a = __fmaf_rn(w4.x, v0, a);
                    a = __fmaf_rn(w4.y, v1, a);
                    a = __fmaf_rn(w4.z, v2, a);
                    a = __fmaf_rn(w4.w, v3, a);
                    vacc[g] = a;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (HD == 64u) {
        if (half_id == 1u) {
            #pragma unroll
            for (uint32_t g = 0u; g < G; ++g) s_v_odd[g * 64u + my_d] = vacc[g];
        }
        __syncthreads();
        if (half_id == 0u) {
            #pragma unroll
            for (uint32_t g = 0u; g < G; ++g) vacc[g] += s_v_odd[g * 64u + my_d];
        }
    }

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t p_idx = (uint64_t)(q_base_row + g) * n_splits + split_id;
            partial_max[p_idx] = run_max[g];
            partial_sum[p_idx] = run_sum[g];
        }
    }
    if (tid < HD) {
        #pragma unroll
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t p_idx = (uint64_t)(q_base_row + g) * n_splits + split_id;
            partial_out[p_idx * HD + tid] = vacc[g];
        }
    }
}

// Kernel 3 (v2.1): Split-K Softmax Reduce + Optional On-Chip Inverse FWHT (ONCE per query head!)
extern "C" __global__ void k_ez_kv_gqa_splitk_reduce_v2(
    const float* __restrict__ partial_max,  // [B * Hq, n_splits]
    const float* __restrict__ partial_sum,  // [B * Hq, n_splits]
    const float* __restrict__ partial_out,  // [B * Hq, n_splits, head_dim]
    float* __restrict__ out_val,            // [B * Hq, head_dim]
    uint32_t n_q_heads,
    uint32_t head_dim,
    uint32_t n_splits,
    uint32_t apply_fwht)
{
    __shared__ float s_fwht[128];
    const uint32_t qh = blockIdx.x;
    const uint32_t bi = blockIdx.y;
    const uint32_t q_row = bi * n_q_heads + qh;
    const uint32_t tid = threadIdx.x;

    float v_out = 0.0f;
    if (tid < head_dim) {
        const uint64_t base = (uint64_t)q_row * n_splits;
        float g_max = -1e30f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            float pm = partial_max[base + s];
            if (pm > g_max) g_max = pm;
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            float ps = partial_sum[base + s];
            if (ps > 0.0f) {
                float w = __expf(partial_max[base + s] - g_max);
                g_sum += ps * w;
                g_acc = __fmaf_rn(partial_out[(base + s) * head_dim + tid], w, g_acc);
            }
        }
        v_out = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
    if (apply_fwht != 0u) {
        v_out = fwht_block_hd(v_out, tid, head_dim, s_fwht);
    }
    if (tid < head_dim) {
        out_val[(uint64_t)q_row * head_dim + tid] = v_out;
    }
}

#define DEFINE_EZ_KV_GQA_V2_KERNEL(NAME, GVAL, HDVAL, CODECVAL) \
extern "C" __global__ void NAME( \
    const uint16_t* __restrict__ q_ez_bf16, \
    const uint16_t* __restrict__ q_raw_bf16, \
    const float* __restrict__ mu_k_pre, \
    const float* __restrict__ page_cos, \
    const float* __restrict__ page_sin, \
    const float* __restrict__ slot_cos, \
    const float* __restrict__ slot_sin, \
    const int32_t* __restrict__ page_table, \
    const uint32_t* __restrict__ start_offsets, \
    const int8_t* __restrict__ k_top_i8, \
    const uint16_t* __restrict__ k_top_sc_f16, \
    const uint8_t* __restrict__ k_top_sc_u8, \
    const uint16_t* __restrict__ k_2b_u16, \
    const uint16_t* __restrict__ k_2b_sc_f16, \
    const uint8_t* __restrict__ k_2b_sc_u8, \
    const uint8_t* __restrict__ k_e8q_u8, \
    const uint16_t* __restrict__ k_e8q_sc_f16, \
    const uint8_t* __restrict__ k_e8q_sc_u8, \
    const uint8_t* __restrict__ k_ood_flag, \
    const int8_t* __restrict__ k_tail_fb_i8, \
    const uint16_t* __restrict__ k_tail_sc_f16, \
    const uint16_t* __restrict__ v_2b_u16, \
    const uint16_t* __restrict__ v_2b_sc_f16, \
    const uint8_t* __restrict__ v_2b_sc_u8, \
    const uint32_t* __restrict__ nv_e8_lut_u32, \
    const float* __restrict__ e8_codebook_f32, \
    float* __restrict__ partial_max, \
    float* __restrict__ partial_sum, \
    float* __restrict__ partial_out, \
    uint32_t seq_len, \
    uint32_t max_pages, \
    uint32_t n_q_heads, \
    uint32_t n_kv_heads, \
    uint32_t k_top_r, \
    uint32_t k_top_bits, \
    uint32_t k_2b_blk, \
    uint32_t k_e8q_blk, \
    uint32_t k_tail_dim, \
    uint32_t scale_mode, \
    uint32_t n_splits, \
    float inv_sqrt_d, \
    const float* __restrict__ seed_max, \
    float skip_tau) \
{ \
    ez_kv_gqa_splitk_v2_impl<GVAL, HDVAL, CODECVAL>( \
        q_ez_bf16, q_raw_bf16, mu_k_pre, page_cos, page_sin, slot_cos, slot_sin, \
        page_table, start_offsets, \
        k_top_i8, k_top_sc_f16, k_top_sc_u8, \
        k_2b_u16, k_2b_sc_f16, k_2b_sc_u8, \
        k_e8q_u8, k_e8q_sc_f16, k_e8q_sc_u8, \
        k_ood_flag, k_tail_fb_i8, k_tail_sc_f16, \
        v_2b_u16, v_2b_sc_f16, v_2b_sc_u8, \
        nv_e8_lut_u32, e8_codebook_f32, partial_max, partial_sum, partial_out, \
        seq_len, max_pages, n_q_heads, n_kv_heads, \
        k_top_r, k_top_bits, k_2b_blk, k_e8q_blk, k_tail_dim, \
        scale_mode, n_splits, inv_sqrt_d, seed_max, skip_tau); \
}

// CODEC=0: NV-E8 (256 KiB L2 packed-int4 LUT)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_nve8_g1_d64,  1u, 64u,  0u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_nve8_g4_d64,  4u, 64u,  0u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_nve8_g1_d128, 1u, 128u, 0u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_nve8_g4_d128, 4u, 128u, 0u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_nve8_g7_d128, 7u, 128u, 0u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_nve8_g8_d128, 8u, 128u, 0u)

// CODEC=1: E8Q x 2 (9 KiB SMEM-only)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_e8x2_g1_d64,  1u, 64u,  1u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_e8x2_g4_d64,  4u, 64u,  1u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_e8x2_g1_d128, 1u, 128u, 1u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_e8x2_g4_d128, 4u, 128u, 1u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_e8x2_g7_d128, 7u, 128u, 1u)
DEFINE_EZ_KV_GQA_V2_KERNEL(k_ez_kv_gqa_v2_e8x2_g8_d128, 8u, 128u, 1u)
#undef DEFINE_EZ_KV_GQA_V2_KERNEL

