#pragma once

// EZ-Lattice v2.2 Certified MaxSim + LITHE + KeyWi Late-Interaction Pruning Engine
// Header-only C++20 AVX-512F + Scalar Reference (0 B GPU, MSVC /W4 /WX warning-free).
//
// Formal foundation: Pure-Init Lean 4.37.0 `proofs/lean/MaxSimCertProof.lean` (Theorem T6):
//   - T6a `maxsim_token_prune_sound`: |s - s_hat| <= eps && s_hat + eps <= best => max best s = best
//   - T6b `maxsim_token_list_prune_sound`: running-incumbent list scan is bit-exact invariant
//   - T6c `maxsim_doc_early_exit_sound`: sum_i upper_i <= tau_k => docMaxSim <= tau_k
//   - T6d `maxsim_lithe_invariance_exact`: exact orthogonal Twin-Hadamard preserves dot/argmax/Top-k
//
// Numerical soundness disciplines:
//   1. Zero-basis 128-point LITHE Twin-Hadamard FWHT (`fwht128_lithe_scalar` / `fwht128_lithe_avx512`):
//      `0 B` dense basis DRAM, `orth_defect == 0.0`, exact `0.0` AVX-512 vs scalar diff.
//   2. Packed 17-byte `KeyWiMeta24` (`sizeof == 17`, `alignof == 1`):
//      exact `while`-loop UE5M3/FP16 ceilings, fail-closed `0x7C00u` sentinels on `> 7680` overflow
//      or any `NaN`/`Inf`, mixed-batch isolation, `double`-accumulated query prep (`0.0` AVX-512 vs
//      scalar diff), conservative `kFp32UlpGuard = 1.6e-5f`, F16C guard
//      `defined(__AVX512F__) && (defined(__F16C__) || defined(_MSC_VER))`.
//   3. Certified MaxSim engine (`score_maxsim_certified_doc`, `rank_topk_maxsim_certified`):
//      two-level coarse + KeyWi24 document early exit, per-query-token running exact incumbent
//      pruning (`UB(q_i, d_j) <= best_i`), and progressive mid-document early exit (`0` false prunes,
//      `100.0%` exact Top-k identity vs exhaustive float64 MaxSim; any non-finite forces `UB = +inf`).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#define EZ_LATTICE_MAXSIM_V2_HAS_AVX512 1
#else
#define EZ_LATTICE_MAXSIM_V2_HAS_AVX512 0
#endif

#if defined(__clang__)
#pragma float_control(precise, on, push)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

namespace ez_lattice::maxsim_v2 {

inline constexpr int kHeadDim = 128;
inline constexpr int kHalfDim = 64;
inline constexpr int kDirs24 = 24;
inline constexpr int kPairs12 = 12;
inline constexpr int kCoeffBits = 4;
inline constexpr int kQMax = 7;
inline constexpr int kMetaBytes24 = 17;
// Conservative upper bound >= sqrt(24) (~4.8989795) for ||c||_2 <= sqrt(24) * ||c||_inf
inline constexpr float kSqrtDirs24Ceil = 5.0f;
// Conservative float32 rounding guard >= 2 * Higham gamma_128(f32) (~1.53e-5)
inline constexpr float kFp32UlpGuard = 1.6e-5f;
inline constexpr std::uint16_t kFp16PosInf = 0x7C00u;
inline constexpr std::uint16_t kNoCentroid = 0xFFFFu;

// ============================================================================
// 1. Packed 17-Byte Per-Token Certificate (`KeyWiMeta24`) & Aligned State
// ============================================================================

#if defined(_MSC_VER)
#pragma pack(push, 1)
#endif
struct
#if defined(__GNUC__) || defined(__clang__)
__attribute__((packed))
#endif
KeyWiMeta24 {
    std::uint8_t c_packed[12];     // 24 x 4-bit biased symmetric codes: nibble = q + 7 (q in [-7, +7])
    std::uint8_t scale_c_ue5m3;    // UE5M3 exact while-loop ceiling scale s_c >= ||c||_inf
    std::uint16_t rho_orth_fp16;   // IEEE-754 FP16 ceiling of ||r_orth||_2 (`0x7C00` = fail-closed +inf)
    std::uint16_t delta_l2_fp16;   // IEEE-754 FP16 ceiling of ||c - c_hat||_2 (`0x7C00` = fail-closed +inf)
};
#if defined(_MSC_VER)
#pragma pack(pop)
#endif

static_assert(sizeof(KeyWiMeta24) == kMetaBytes24, "KeyWiMeta24 must be exactly 17 bytes");
static_assert(alignof(KeyWiMeta24) == 1, "KeyWiMeta24 must be 1-byte packed");
static_assert(offsetof(KeyWiMeta24, c_packed) == 0, "c_packed offset mismatch");
static_assert(offsetof(KeyWiMeta24, scale_c_ue5m3) == 12, "scale_c_ue5m3 offset mismatch");
static_assert(offsetof(KeyWiMeta24, rho_orth_fp16) == 13, "rho_orth_fp16 offset mismatch");
static_assert(offsetof(KeyWiMeta24, delta_l2_fp16) == 15, "delta_l2_fp16 offset mismatch");

// Dense 24-direction orthonormal basis (64B-aligned, zero MSVC C4324 padding warnings).
struct alignas(64) KeyWiBasis24 {
    alignas(64) float D_col[kDirs24][kHeadDim]{};       // 12288 B
    alignas(64) double D_col_f64[kDirs24][kHeadDim]{};  // 24576 B
    float orth_defect = 0.0f;
    float gamma_d_guard = 1e-14f;
    std::uint32_t has_f64_basis = 0u;
    std::uint32_t reserved_pad[13]{};
};
static_assert(sizeof(KeyWiBasis24) % 64 == 0, "KeyWiBasis24 must be 64B-multiple");

// Zero-basis LITHE Twin-Hadamard basis (`0 B` dense basis DRAM, exact `orth_defect == 0.0f`).
// Selects 12 paired twin columns `{pair_idx[i], 64 + pair_idx[i]}` of
// T = diag(S_out H_64 S_in, S_out H_64 S_in) / 8.
struct LitheFastBasis24 {
    std::uint64_t sign_in_mask = 0ULL;
    std::uint64_t sign_out_mask = 0ULL;
    std::uint8_t pair_idx[kPairs12]{};
    float orth_defect = 0.0f;
    float gamma_d_guard = 1e-14f;
};

// Prepared per-query-token state (double-accumulated, `u[24..31]` zero-padded, 64B-aligned).
struct alignas(64) KeyWiQueryPrep24 {
    alignas(64) float u[32]{};
    alignas(64) float q_orth[kHeadDim]{};
    float u_l1 = 0.0f;
    float u_l2 = 0.0f;
    float q_orth_l2 = 0.0f;
    float q_l2 = 0.0f;
    std::uint32_t query_finite = 1u;
    std::uint32_t reserved_pad[11]{};
};
static_assert(sizeof(KeyWiQueryPrep24) % 64 == 0, "KeyWiQueryPrep24 must be 64B-multiple");

struct TokenBoundResult24 {
    double approx_dot = 0.0;      // <q, x_hat> (0.0 if no coarse approximation)
    double shift_dot = 0.0;       // <u, c_hat>
    double corrected_dot = 0.0;   // approx_dot + shift_dot
    double eps_round = 0.0;       // min(||u||_1 * delta_inf, ||u||_2 * delta_l2)
    double eps_orth = 0.0;        // ||q_orth||_2 * rho_orth
    double eps_fp = 0.0;          // basis + Higham gamma_128 FP guard
    double eps_total = 0.0;       // eps_round + eps_orth + eps_fp (+inf if fail-closed)
    double ub = 0.0;              // corrected_dot + eps_total (+inf if fail-closed)
    double lb = 0.0;              // corrected_dot - eps_total (-inf if fail-closed)
    bool fail_closed = false;     // true if any sentinel/overflow/NaN/Inf forced exact fallback
};

struct MaxSimDocResult {
    double score = 0.0;                   // Exact float64 MaxSim (or certified upper bound if early_exited)
    double doc_ub = 0.0;                  // Pre-doc certified upper bound sum_i row_ub_i
    bool early_exited = false;            // True iff provably dominated by tau_k (pre-doc or mid-doc)
    bool mid_doc_exited = false;          // True iff exited progressively mid-document
    bool had_fail_closed = false;         // True iff any token/query forced fail-closed exact fallback
    std::size_t tokens_evaluated = 0u;    // Exact 128D dot products performed
    std::size_t tokens_pruned = 0u;       // Token pairs provably skipped (0 false prunes!)
    std::size_t total_pairs = 0u;         // n_q * n_doc_tokens
};

struct MaxSimDocScore {
    double score = 0.0;
    std::uint32_t doc_id = 0u;
};

struct MaxSimRankStats {
    std::size_t n_docs = 0u;
    std::size_t n_docs_coarse_exited = 0u;
    std::size_t n_docs_keywi_exited = 0u;
    std::size_t n_docs_mid_exited = 0u;
    std::size_t n_docs_fully_scored = 0u;
    std::size_t total_token_pairs = 0u;
    std::size_t tokens_evaluated = 0u;
    std::size_t tokens_pruned = 0u;
    bool had_fail_closed = false;

    [[nodiscard]] double token_skip_rate() const noexcept {
        return (total_token_pairs > 0u)
                   ? (static_cast<double>(tokens_pruned) / static_cast<double>(total_token_pairs))
                   : 0.0;
    }
};

// ============================================================================
// 2. Deterministic Pairwise 8-Lane Double Reduction & Fast IEEE-754 Finite Checks
// ============================================================================

[[nodiscard]] inline bool is_finite_f64(double x) noexcept {
    return (std::bit_cast<std::uint64_t>(x) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

[[nodiscard]] inline bool is_finite_f32(float x) noexcept {
    return (std::bit_cast<std::uint32_t>(x) & 0x7F800000u) != 0x7F800000u;
}

[[nodiscard]] inline bool is_nan_f64(double x) noexcept {
    const std::uint64_t b = std::bit_cast<std::uint64_t>(x);
    return ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
           ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL);
}

[[nodiscard]] inline double reduce8_pairwise_scalar(const double acc[8]) noexcept {
    const double s0 = acc[0] + acc[4];
    const double s1 = acc[1] + acc[5];
    const double s2 = acc[2] + acc[6];
    const double s3 = acc[3] + acc[7];
    return (s0 + s2) + (s1 + s3);
}

#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
[[nodiscard]] inline double reduce8_pairwise_avx512(__m512d v) noexcept {
    const __m256d lo4 = _mm512_castpd512_pd256(v);
    const __m256d hi4 = _mm512_extractf64x4_pd(v, 1);
    const __m256d sum4 = _mm256_add_pd(lo4, hi4);
    const __m128d lo2 = _mm256_castpd256_pd128(sum4);
    const __m128d hi2 = _mm256_extractf128_pd(sum4, 1);
    const __m128d sum2 = _mm_add_pd(lo2, hi2);
    const __m128d sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    return _mm_cvtsd_f64(sum1);
}
#endif

// Bit-exact float64-accumulated 128D dot product (0.0 AVX-512 vs scalar diff!).
[[nodiscard]] inline double dot128_f64_scalar(const float* a, const float* b) noexcept {
    double acc0[8]{};
    double acc1[8]{};
    for (int blk = 0; blk < 16; blk += 2) {
        const int off0 = blk * 8;
        const int off1 = (blk + 1) * 8;
        for (int lane = 0; lane < 8; ++lane) {
            acc0[lane] = std::fma(
                static_cast<double>(a[off0 + lane]),
                static_cast<double>(b[off0 + lane]),
                acc0[lane]
            );
            acc1[lane] = std::fma(
                static_cast<double>(a[off1 + lane]),
                static_cast<double>(b[off1 + lane]),
                acc1[lane]
            );
        }
    }
    double sum[8];
    for (int lane = 0; lane < 8; ++lane) {
        sum[lane] = acc0[lane] + acc1[lane];
    }
    return reduce8_pairwise_scalar(sum);
}

[[nodiscard]] inline double dot128_f64_avx512(const float* a, const float* b) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d va0 = _mm512_cvtps_pd(_mm256_loadu_ps(a + blk * 8));
        const __m512d vb0 = _mm512_cvtps_pd(_mm256_loadu_ps(b + blk * 8));
        const __m512d va1 = _mm512_cvtps_pd(_mm256_loadu_ps(a + (blk + 1) * 8));
        const __m512d vb1 = _mm512_cvtps_pd(_mm256_loadu_ps(b + (blk + 1) * 8));
        acc0 = _mm512_fmadd_pd(va0, vb0, acc0);
        acc1 = _mm512_fmadd_pd(va1, vb1, acc1);
    }
    return reduce8_pairwise_avx512(_mm512_add_pd(acc0, acc1));
#else
    return dot128_f64_scalar(a, b);
#endif
}

[[nodiscard]] inline double dot128_f64(const float* a, const float* b, bool force_scalar = false) noexcept {
    if (force_scalar) return dot128_f64_scalar(a, b);
    return dot128_f64_avx512(a, b);
}

namespace detail {

// 64B-aligned pre-converted float64 query vector (`sizeof == 1024 B`, contiguous across `n_q`).
struct alignas(64) AlignedQueryF64 {
    alignas(64) double v[kHeadDim]{};
};
static_assert(
    sizeof(AlignedQueryF64) == static_cast<std::size_t>(kHeadDim) * sizeof(double),
    "AlignedQueryF64 must be tightly packed 1024 bytes"
);

inline void convert_vec128_f32_to_f64(
    const float* src,
    double* dst,
    bool force_scalar = false
) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    if (!force_scalar) {
        for (int blk = 0; blk < 16; ++blk) {
            _mm512_storeu_pd(dst + blk * 8, _mm512_cvtps_pd(_mm256_loadu_ps(src + blk * 8)));
        }
        return;
    }
#else
    (void)force_scalar;
#endif
    for (int j = 0; j < kHeadDim; ++j) {
        dst[j] = static_cast<double>(src[j]);
    }
}

inline void convert_queries_f32_to_f64(
    const float* q_tokens,
    std::size_t n_q,
    double* out_q_f64,
    bool force_scalar = false
) noexcept {
    for (std::size_t qi = 0; qi < n_q; ++qi) {
        convert_vec128_f32_to_f64(
            q_tokens + qi * kHeadDim,
            out_q_f64 + qi * kHeadDim,
            force_scalar
        );
    }
}

// Pre-converted float64-query 128D dot product (`0.0` exact numeric diff vs `dot128_f64`).
[[nodiscard]] inline double dot128_f64_preq_scalar(const double* q_f64, const float* b) noexcept {
    double acc0[8]{};
    double acc1[8]{};
    for (int blk = 0; blk < 16; blk += 2) {
        const int off0 = blk * 8;
        const int off1 = (blk + 1) * 8;
        for (int lane = 0; lane < 8; ++lane) {
            acc0[lane] = std::fma(
                q_f64[off0 + lane],
                static_cast<double>(b[off0 + lane]),
                acc0[lane]
            );
            acc1[lane] = std::fma(
                q_f64[off1 + lane],
                static_cast<double>(b[off1 + lane]),
                acc1[lane]
            );
        }
    }
    double sum[8];
    for (int lane = 0; lane < 8; ++lane) {
        sum[lane] = acc0[lane] + acc1[lane];
    }
    return reduce8_pairwise_scalar(sum);
}

[[nodiscard]] inline double dot128_f64_preq_avx512(const double* q_f64, const float* b) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d va0 = _mm512_loadu_pd(q_f64 + blk * 8);
        const __m512d vb0 = _mm512_cvtps_pd(_mm256_loadu_ps(b + blk * 8));
        const __m512d va1 = _mm512_loadu_pd(q_f64 + (blk + 1) * 8);
        const __m512d vb1 = _mm512_cvtps_pd(_mm256_loadu_ps(b + (blk + 1) * 8));
        acc0 = _mm512_fmadd_pd(va0, vb0, acc0);
        acc1 = _mm512_fmadd_pd(va1, vb1, acc1);
    }
    return reduce8_pairwise_avx512(_mm512_add_pd(acc0, acc1));
#else
    return dot128_f64_preq_scalar(q_f64, b);
#endif
}

[[nodiscard]] inline double dot128_f64_preq(
    const double* q_f64,
    const float* b,
    bool force_scalar = false
) noexcept {
    if (force_scalar) return dot128_f64_preq_scalar(q_f64, b);
    return dot128_f64_preq_avx512(q_f64, b);
}

}  // namespace detail

// ============================================================================
// 3. Exact While-Loop UE5M3 & IEEE-754 FP16 Ceiling Codecs (Fail-Closed)
// ============================================================================

[[nodiscard]] inline std::uint8_t encode_ue5m3_scale(float s) noexcept {
    if (std::isnan(s) || std::isinf(s)) return (std::isnan(s) || s > 0.0f) ? 0xFFu : 0u;
    const float x = (s > 0.0f) ? s : 0.0f;
    if (x <= 0.0f) return 0u;
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    const std::int32_t exp_f32 = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
    const std::uint32_t mant_f32 = bits & 0x7FFFFFu;
    const std::int32_t mant_round = static_cast<std::int32_t>((mant_f32 + 0x80000u) >> 20);
    const bool carry = (mant_round >= 8);
    const std::int32_t exp_adj = exp_f32 + (carry ? 1 : 0);
    const std::int32_t mant_adj = carry ? 0 : mant_round;
    const std::int32_t e_code = exp_adj + 19;
    if (e_code <= 0) return 0u;
    if (e_code > 31) return 0xFFu;
    return static_cast<std::uint8_t>((static_cast<std::uint32_t>(e_code) << 3) | static_cast<std::uint32_t>(mant_adj));
}

[[nodiscard]] inline float decode_ue5m3_scale(std::uint8_t code) noexcept {
    if (code == 0u) return 0.0f;
    const std::uint32_t c = static_cast<std::uint32_t>(code);
    const std::uint32_t e = (c >> 3) & 0x1Fu;
    const std::uint32_t m = c & 0x7u;
    const std::uint32_t f_bits = ((e + 108u) << 23) | (m << 20);
    return std::bit_cast<float>(f_bits);
}

// Exact while-loop UE5M3 ceiling guaranteeing decode_ue5m3_scale(code) >= s for ALL s in (0, 7680.0],
// including the entire sub-threshold range (1.0 .. 2.0) * 2^-19.
[[nodiscard]] inline std::uint8_t encode_ue5m3_ceil(double s) noexcept {
    if (std::isnan(s) || std::isinf(s)) return 0xFFu;
    if (!(s > 0.0)) return 0u;
    std::uint32_t code = encode_ue5m3_scale(static_cast<float>(s));
    double dec = static_cast<double>(decode_ue5m3_scale(static_cast<std::uint8_t>(code)));
    while (dec < s && code < 255u) {
        ++code;
        dec = static_cast<double>(decode_ue5m3_scale(static_cast<std::uint8_t>(code)));
    }
    return static_cast<std::uint8_t>(code);
}

[[nodiscard]] inline float fp16_to_float_scalar(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

[[nodiscard]] inline float fp16_to_float(std::uint16_t h) noexcept {
#if defined(__AVX512F__) && (defined(__F16C__) || defined(_MSC_VER))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return fp16_to_float_scalar(h);
#endif
}

[[nodiscard]] inline std::uint16_t float_to_fp16_nearest_nonneg(float x) noexcept {
    if (std::isnan(x)) return kFp16PosInf;
    if (x <= 0.0f) return 0x0000u;
    if (x > 65504.0f) return kFp16PosInf;
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
    const std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -24) return 0x0000u;
    if (exp < -14) {
        const std::uint32_t sig = 0x00800000u | mant;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        return static_cast<std::uint16_t>(sig >> shift);
    }
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t h_mant = mant >> 13;
    return static_cast<std::uint16_t>((h_exp << 10) | h_mant);
}

// Exact while-loop IEEE-754 binary16 ceiling (fail-closed `0x7C00u` on > 65504 or NaN/+Inf).
[[nodiscard]] inline std::uint16_t float_to_fp16_ceil(double x) noexcept {
    if (std::isnan(x)) return kFp16PosInf;
    if (std::isinf(x)) return (x > 0.0) ? kFp16PosInf : 0x0000u;
    if (!(x > 0.0)) return 0x0000u;
    if (x > 65504.0) return kFp16PosInf;
    std::uint16_t h = float_to_fp16_nearest_nonneg(static_cast<float>(x));
    while (static_cast<double>(fp16_to_float_scalar(h)) < x && h < kFp16PosInf) {
        ++h;
    }
    return h;
}

[[nodiscard]] inline bool is_fp16_nonfinite(std::uint16_t h) noexcept {
    return (h & kFp16PosInf) == kFp16PosInf;
}

// Strict fail-closed metadata predicate: valid non-negative finite FP16 values occupy
// [0x0000, 0x7BFF]; any value >= 0x7C00 (`kFp16PosInf`) is +Inf, +NaN, -0.0, negative finite,
// -Inf, or -NaN, and MUST force exact fallback (`ub = +inf`, `fail_closed = true`).
[[nodiscard]] inline bool is_meta24_fail_closed(const KeyWiMeta24& meta) noexcept {
    return meta.rho_orth_fp16 >= kFp16PosInf || meta.delta_l2_fp16 >= kFp16PosInf;
}

// ============================================================================
// 4. 4-Bit Symmetric Coefficient Pack / Unpack (`m=24`, 12 Bytes)
// ============================================================================

inline void pack_c_hat24_4bit(const std::int8_t q[kDirs24], std::uint8_t out[12]) noexcept {
    for (int b = 0; b < 12; ++b) {
        const int q0 = std::clamp(static_cast<int>(q[2 * b]), -kQMax, kQMax) + kQMax;
        const int q1 = std::clamp(static_cast<int>(q[2 * b + 1]), -kQMax, kQMax) + kQMax;
        out[b] = static_cast<std::uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

inline void unpack_c_hat24_4bit_int(const std::uint8_t in[12], std::int8_t out_q[kDirs24]) noexcept {
    for (int b = 0; b < 12; ++b) {
        const std::uint8_t byte = in[b];
        out_q[2 * b] = static_cast<std::int8_t>(static_cast<int>(byte & 0xFu) - kQMax);
        out_q[2 * b + 1] = static_cast<std::int8_t>(static_cast<int>((byte >> 4) & 0xFu) - kQMax);
    }
}

// ============================================================================
// 5. Zero-Basis LITHE 128-Point Twin-Hadamard FWHT (0.0 AVX-512 vs Scalar Diff)
// ============================================================================

inline void fwht64_block_scalar(double* x) noexcept {
    for (int len = 1; len < kHalfDim; len <<= 1) {
        const int stride = len << 1;
        for (int i = 0; i < kHalfDim; i += stride) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

inline void fwht64_block_scalar(float* x) noexcept {
    for (int len = 1; len < kHalfDim; len <<= 1) {
        const int stride = len << 1;
        for (int i = 0; i < kHalfDim; i += stride) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

inline void fwht64_block_avx512(double* x) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    __m512d v[8];
    for (int k = 0; k < 8; ++k) {
        v[k] = _mm512_loadu_pd(x + k * 8);
    }
    for (int k = 0; k < 8; ++k) {
        const __m512d p = _mm512_permute_pd(v[k], 0x55);
        v[k] = _mm512_mask_mov_pd(_mm512_add_pd(v[k], p), 0xAAu, _mm512_sub_pd(p, v[k]));
    }
    for (int k = 0; k < 8; ++k) {
        const __m512d p = _mm512_permutex_pd(v[k], 0x4E);
        v[k] = _mm512_mask_mov_pd(_mm512_add_pd(v[k], p), 0xCCu, _mm512_sub_pd(p, v[k]));
    }
    for (int k = 0; k < 8; ++k) {
        const __m512d p = _mm512_shuffle_f64x2(v[k], v[k], 0x4E);
        v[k] = _mm512_mask_mov_pd(_mm512_add_pd(v[k], p), 0xF0u, _mm512_sub_pd(p, v[k]));
    }
    for (int k = 0; k < 8; k += 2) {
        const __m512d a = v[k];
        const __m512d b = v[k + 1];
        v[k] = _mm512_add_pd(a, b);
        v[k + 1] = _mm512_sub_pd(a, b);
    }
    for (int base = 0; base < 8; base += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m512d a = v[base + j];
            const __m512d b = v[base + j + 2];
            v[base + j] = _mm512_add_pd(a, b);
            v[base + j + 2] = _mm512_sub_pd(a, b);
        }
    }
    for (int j = 0; j < 4; ++j) {
        const __m512d a = v[j];
        const __m512d b = v[j + 4];
        v[j] = _mm512_add_pd(a, b);
        v[j + 4] = _mm512_sub_pd(a, b);
    }
    for (int k = 0; k < 8; ++k) {
        _mm512_storeu_pd(x + k * 8, v[k]);
    }
#else
    fwht64_block_scalar(x);
#endif
}

inline void fwht64_block_avx512(float* x) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    __m512 v0 = _mm512_loadu_ps(x + 0);
    __m512 v1 = _mm512_loadu_ps(x + 16);
    __m512 v2 = _mm512_loadu_ps(x + 32);
    __m512 v3 = _mm512_loadu_ps(x + 48);

    auto stage_intra = [](__m512& v) noexcept {
        __m512 p = _mm512_permute_ps(v, 0xB1);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xAAAAu, _mm512_sub_ps(p, v));
        p = _mm512_permute_ps(v, 0x4E);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xCCCCu, _mm512_sub_ps(p, v));
        p = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xF0F0u, _mm512_sub_ps(p, v));
        p = _mm512_shuffle_f32x4(v, v, 0x4E);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xFF00u, _mm512_sub_ps(p, v));
    };

    stage_intra(v0);
    stage_intra(v1);
    stage_intra(v2);
    stage_intra(v3);

    {
        const __m512 t0 = _mm512_add_ps(v0, v1);
        const __m512 t1 = _mm512_sub_ps(v0, v1);
        const __m512 t2 = _mm512_add_ps(v2, v3);
        const __m512 t3 = _mm512_sub_ps(v2, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }
    {
        const __m512 t0 = _mm512_add_ps(v0, v2);
        const __m512 t2 = _mm512_sub_ps(v0, v2);
        const __m512 t1 = _mm512_add_ps(v1, v3);
        const __m512 t3 = _mm512_sub_ps(v1, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }

    _mm512_storeu_ps(x + 0, v0);
    _mm512_storeu_ps(x + 16, v1);
    _mm512_storeu_ps(x + 32, v2);
    _mm512_storeu_ps(x + 48, v3);
#else
    fwht64_block_scalar(x);
#endif
}

// Exact 128-dim LITHE Twin-Hadamard transform: y = diag(S_out H_64 S_in, S_out H_64 S_in) x / 8.
// Exact power-of-2 scaling (0.125), 0 B dense DRAM, orth_defect == 0.0, safe in-place.
inline void fwht128_lithe_scalar(
    const double* in,
    double* out,
    std::uint64_t sign_in_mask = 0ULL,
    std::uint64_t sign_out_mask = 0ULL
) noexcept {
    constexpr double kInvSqrt64 = 0.125;
    for (int half = 0; half < 2; ++half) {
        const double* src = in + half * kHalfDim;
        double* dst = out + half * kHalfDim;
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_in_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            dst[j] = neg ? -src[j] : src[j];
        }
        fwht64_block_scalar(dst);
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_out_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            const double scaled = dst[j] * kInvSqrt64;
            dst[j] = neg ? -scaled : scaled;
        }
    }
}

inline void fwht128_lithe_scalar(
    const float* in,
    float* out,
    std::uint64_t sign_in_mask = 0ULL,
    std::uint64_t sign_out_mask = 0ULL
) noexcept {
    constexpr float kInvSqrt64 = 0.125f;
    for (int half = 0; half < 2; ++half) {
        const float* src = in + half * kHalfDim;
        float* dst = out + half * kHalfDim;
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_in_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            dst[j] = neg ? -src[j] : src[j];
        }
        fwht64_block_scalar(dst);
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_out_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            const float scaled = dst[j] * kInvSqrt64;
            dst[j] = neg ? -scaled : scaled;
        }
    }
}

inline void fwht128_lithe_avx512(
    const double* in,
    double* out,
    std::uint64_t sign_in_mask = 0ULL,
    std::uint64_t sign_out_mask = 0ULL
) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    const __m512d vscale = _mm512_set1_pd(0.125);
    const __m512i signbit = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL));
    for (int half = 0; half < 2; ++half) {
        const double* src = in + half * kHalfDim;
        double* dst = out + half * kHalfDim;
        for (int k = 0; k < 8; ++k) {
            const __mmask8 m_in = static_cast<__mmask8>((sign_in_mask >> static_cast<unsigned>(k * 8)) & 0xFFu);
            __m512d v = _mm512_loadu_pd(src + k * 8);
            const __m512d vneg = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), signbit));
            v = _mm512_mask_mov_pd(v, m_in, vneg);
            _mm512_storeu_pd(dst + k * 8, v);
        }
        fwht64_block_avx512(dst);
        for (int k = 0; k < 8; ++k) {
            const __mmask8 m_out = static_cast<__mmask8>((sign_out_mask >> static_cast<unsigned>(k * 8)) & 0xFFu);
            __m512d v = _mm512_mul_pd(_mm512_loadu_pd(dst + k * 8), vscale);
            const __m512d vneg = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), signbit));
            v = _mm512_mask_mov_pd(v, m_out, vneg);
            _mm512_storeu_pd(dst + k * 8, v);
        }
    }
#else
    fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
#endif
}

inline void fwht128_lithe_avx512(
    const float* in,
    float* out,
    std::uint64_t sign_in_mask = 0ULL,
    std::uint64_t sign_out_mask = 0ULL
) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    const __m512 vscale = _mm512_set1_ps(0.125f);
    const __m512i signbit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    for (int half = 0; half < 2; ++half) {
        const float* src = in + half * kHalfDim;
        float* dst = out + half * kHalfDim;
        for (int k = 0; k < 4; ++k) {
            const __mmask16 m_in = static_cast<__mmask16>((sign_in_mask >> static_cast<unsigned>(k * 16)) & 0xFFFFu);
            __m512 v = _mm512_loadu_ps(src + k * 16);
            const __m512 vneg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), signbit));
            v = _mm512_mask_mov_ps(v, m_in, vneg);
            _mm512_storeu_ps(dst + k * 16, v);
        }
        fwht64_block_avx512(dst);
        for (int k = 0; k < 4; ++k) {
            const __mmask16 m_out = static_cast<__mmask16>((sign_out_mask >> static_cast<unsigned>(k * 16)) & 0xFFFFu);
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(dst + k * 16), vscale);
            const __m512 vneg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), signbit));
            v = _mm512_mask_mov_ps(v, m_out, vneg);
            _mm512_storeu_ps(dst + k * 16, v);
        }
    }
#else
    fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
#endif
}

inline void fwht128_lithe(
    const double* in,
    double* out,
    std::uint64_t sign_in_mask = 0ULL,
    std::uint64_t sign_out_mask = 0ULL,
    bool force_scalar = false
) noexcept {
    if (force_scalar) {
        fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
    } else {
        fwht128_lithe_avx512(in, out, sign_in_mask, sign_out_mask);
    }
}

inline void fwht128_lithe(
    const float* in,
    float* out,
    std::uint64_t sign_in_mask = 0ULL,
    std::uint64_t sign_out_mask = 0ULL,
    bool force_scalar = false
) noexcept {
    if (force_scalar) {
        fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
    } else {
        fwht128_lithe_avx512(in, out, sign_in_mask, sign_out_mask);
    }
}

// ============================================================================
// 6. Basis Initialization & Fail-Closed Per-Token Certificate Packing
// ============================================================================

inline void compute_basis24_orth_defect(KeyWiBasis24& basis) noexcept {
    double frob_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        for (int k = 0; k < kDirs24; ++k) {
            double dot = 0.0;
            for (int j = 0; j < kHeadDim; ++j) {
                dot += basis.D_col_f64[i][j] * basis.D_col_f64[k][j];
            }
            const double diff = dot - ((i == k) ? 1.0 : 0.0);
            frob_sq += diff * diff;
        }
    }
    basis.orth_defect = static_cast<float>(std::sqrt(frob_sq) * (1.0 + 1e-6));
}

inline void init_basis24_from_row_major(KeyWiBasis24& basis, const double* D_row_major) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        for (int i = 0; i < kDirs24; ++i) {
            const double v = D_row_major[static_cast<std::size_t>(j) * kDirs24 + static_cast<std::size_t>(i)];
            basis.D_col_f64[i][j] = v;
            basis.D_col[i][j] = static_cast<float>(v);
        }
    }
    basis.has_f64_basis = 1u;
    basis.gamma_d_guard = 1e-14f;
    compute_basis24_orth_defect(basis);
}

inline void init_lithe_fast_basis24(
    LitheFastBasis24& basis,
    const std::uint8_t pair_idx[kPairs12],
    std::uint64_t sign_in_mask = 0ULL,
    std::uint64_t sign_out_mask = 0ULL
) noexcept {
    basis.sign_in_mask = sign_in_mask;
    basis.sign_out_mask = sign_out_mask;
    for (int i = 0; i < kPairs12; ++i) {
        basis.pair_idx[i] = static_cast<std::uint8_t>(pair_idx[i] & 0x3Fu);
    }
    basis.orth_defect = 0.0f;
    basis.gamma_d_guard = 1e-14f;
}

inline void set_meta24_fail_closed(KeyWiMeta24& out_meta, float* out_gamma_d = nullptr) noexcept {
    std::memset(out_meta.c_packed, 0, sizeof(out_meta.c_packed));
    out_meta.scale_c_ue5m3 = 0xFFu;
    out_meta.rho_orth_fp16 = kFp16PosInf;
    out_meta.delta_l2_fp16 = kFp16PosInf;
    if (out_gamma_d != nullptr) {
        *out_gamma_d = std::numeric_limits<float>::infinity();
    }
}

inline void pack_token_meta24_from_decomp(
    const double c[kDirs24],
    double r_orth_sq,
    double dt_r_sq,
    KeyWiMeta24& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double c_amax = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        if (!std::isfinite(c[i])) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        const double a = std::abs(c[i]);
        if (a > c_amax) c_amax = a;
    }
    if (!std::isfinite(c_amax) || !std::isfinite(r_orth_sq) || !std::isfinite(dt_r_sq)) {
        set_meta24_fail_closed(out_meta, out_gamma_d);
        return;
    }

    // Exact while-loop UE5M3 ceiling; fail closed if ||c||_inf exceeds UE5M3 ceiling (7680.0).
    const std::uint8_t sc_code = encode_ue5m3_ceil(c_amax);
    const double sc_dec = static_cast<double>(decode_ue5m3_scale(sc_code));
    if (!std::isfinite(sc_dec) || sc_dec < c_amax) {
        set_meta24_fail_closed(out_meta, out_gamma_d);
        return;
    }
    const double step = (sc_dec > 0.0) ? (sc_dec / static_cast<double>(kQMax)) : 0.0;

    std::int8_t q_c[kDirs24];
    double delta_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        if (step > 0.0) {
            const double qf = std::clamp(std::nearbyint(c[i] / step), -7.0, 7.0);
            q_c[i] = static_cast<std::int8_t>(qf);
            const double d_i = c[i] - qf * step;
            delta_sq += d_i * d_i;
        } else {
            q_c[i] = 0;
            delta_sq += c[i] * c[i];
        }
    }
    if (!std::isfinite(delta_sq)) {
        set_meta24_fail_closed(out_meta, out_gamma_d);
        return;
    }

    const double tok_gamma_d = std::sqrt(dt_r_sq) * (1.0 + 1e-6) + 1e-14;
    if (out_gamma_d != nullptr) {
        *out_gamma_d = static_cast<float>(tok_gamma_d);
    }

    pack_c_hat24_4bit(q_c, out_meta.c_packed);
    out_meta.scale_c_ue5m3 = sc_code;
    out_meta.rho_orth_fp16 = float_to_fp16_ceil(std::sqrt(r_orth_sq) * (1.0 + 1e-6));
    out_meta.delta_l2_fp16 = float_to_fp16_ceil(std::sqrt(delta_sq) * (1.0 + 1e-6));
}

// Pack dense-basis KeyWiMeta24 for `e = x_true - x_hat` (`x_hat == nullptr` means x_hat = 0).
inline void pack_token_meta24(
    const KeyWiBasis24& basis,
    const float* x_true,
    const float* x_hat,
    KeyWiMeta24& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double e[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        const double xt = static_cast<double>(x_true[j]);
        const double xh = (x_hat != nullptr) ? static_cast<double>(x_hat[j]) : 0.0;
        if (!std::isfinite(xt) || !std::isfinite(xh)) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        const double ej = xt - xh;
        if (!std::isfinite(ej)) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        e[j] = ej;
    }

    double c[kDirs24];
    for (int i = 0; i < kDirs24; ++i) {
        double acc = 0.0;
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            acc += col[j] * e[j];
        }
        c[i] = acc;
    }

    double r_orth[kHeadDim];
    double r_orth_sq = 0.0;
    for (int j = 0; j < kHeadDim; ++j) {
        double recon_j = 0.0;
        for (int i = 0; i < kDirs24; ++i) {
            recon_j += basis.D_col_f64[i][j] * c[i];
        }
        const double rj = e[j] - recon_j;
        r_orth[j] = rj;
        r_orth_sq += rj * rj;
    }

    double dt_r_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        double acc = 0.0;
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            acc += col[j] * r_orth[j];
        }
        dt_r_sq += acc * acc;
    }

    pack_token_meta24_from_decomp(c, r_orth_sq, dt_r_sq, out_meta, out_gamma_d);
}

// Zero-basis LITHE token packing (`e = x_true - x_hat`; `x_hat == nullptr` means x_hat = 0).
inline void pack_token_meta24_lithe(
    const LitheFastBasis24& basis,
    const float* x_true,
    const float* x_hat,
    KeyWiMeta24& out_meta,
    float* out_gamma_d = nullptr,
    bool force_scalar = false
) noexcept {
    double e[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        const double xt = static_cast<double>(x_true[j]);
        const double xh = (x_hat != nullptr) ? static_cast<double>(x_hat[j]) : 0.0;
        if (!std::isfinite(xt) || !std::isfinite(xh)) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        const double ej = xt - xh;
        if (!std::isfinite(ej)) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        e[j] = ej;
    }

    // p = T^T e via swapped sign masks: (S_out H S_in)^T = S_in H S_out
    double p[kHeadDim];
    fwht128_lithe(e, p, basis.sign_out_mask, basis.sign_in_mask, force_scalar);

    std::uint64_t sel_mask = 0ULL;
    double c[kDirs24];
    for (int i = 0; i < kPairs12; ++i) {
        const int idx = static_cast<int>(basis.pair_idx[i] & 0x3Fu);
        sel_mask |= (1ULL << static_cast<unsigned>(idx));
        c[i] = p[idx];
        c[kPairs12 + i] = p[kHalfDim + idx];
    }

    // Non-cancelling Pythagorean residual energy over the 104 unselected Twin-Hadamard coords.
    double r_orth_sq = 0.0;
    for (int j = 0; j < kHalfDim; ++j) {
        if (((sel_mask >> static_cast<unsigned>(j)) & 1ULL) == 0ULL) {
            r_orth_sq += p[j] * p[j] + p[kHalfDim + j] * p[kHalfDim + j];
        }
    }
    pack_token_meta24_from_decomp(c, r_orth_sq, 0.0, out_meta, out_gamma_d);
}

// Mixed-batch-safe batch packer: non-finite/overflow tokens fail closed WITHOUT poisoning basis.gamma_d_guard.
inline void pack_tokens_meta24_lithe(
    LitheFastBasis24& basis,
    const float* x_true_batch,
    const float* centroids,
    const std::uint16_t* tok_centroid_ids,
    std::size_t n_tokens,
    KeyWiMeta24* out_metas,
    bool force_scalar = false
) noexcept {
    float max_gd = basis.gamma_d_guard;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const float* xh = nullptr;
        if (centroids != nullptr && tok_centroid_ids != nullptr && tok_centroid_ids[t] != kNoCentroid) {
            xh = centroids + static_cast<std::size_t>(tok_centroid_ids[t]) * kHeadDim;
        }
        float gd = 0.0f;
        pack_token_meta24_lithe(
            basis,
            x_true_batch + t * kHeadDim,
            xh,
            out_metas[t],
            &gd,
            force_scalar
        );
        if (std::isfinite(gd) && gd > max_gd) max_gd = gd;
    }
    basis.gamma_d_guard = max_gd;
}

inline void pack_tokens_meta24(
    KeyWiBasis24& basis,
    const float* x_true_batch,
    const float* centroids,
    const std::uint16_t* tok_centroid_ids,
    std::size_t n_tokens,
    KeyWiMeta24* out_metas
) noexcept {
    float max_gd = basis.gamma_d_guard;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const float* xh = nullptr;
        if (centroids != nullptr && tok_centroid_ids != nullptr && tok_centroid_ids[t] != kNoCentroid) {
            xh = centroids + static_cast<std::size_t>(tok_centroid_ids[t]) * kHeadDim;
        }
        float gd = 0.0f;
        pack_token_meta24(
            basis,
            x_true_batch + t * kHeadDim,
            xh,
            out_metas[t],
            &gd
        );
        if (std::isfinite(gd) && gd > max_gd) max_gd = gd;
    }
    basis.gamma_d_guard = max_gd;
}

// ============================================================================
// 7. Double-Accumulated Query Preparation (`0.0` AVX-512 vs Scalar Diff)
// ============================================================================

inline void prepare_query24_scalar(
    const KeyWiBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
    double q64[kHeadDim];
    double q_sq0[8]{};
    double q_sq1[8]{};
    bool all_fin = true;
    for (int b = 0; b < 16; b += 2) {
        for (int lane = 0; lane < 8; ++lane) {
            const float f0 = q[b * 8 + lane];
            const float f1 = q[(b + 1) * 8 + lane];
            if (!std::isfinite(f0) || !std::isfinite(f1)) all_fin = false;
            const double v0 = static_cast<double>(f0);
            const double v1 = static_cast<double>(f1);
            q64[b * 8 + lane] = v0;
            q64[(b + 1) * 8 + lane] = v1;
            q_sq0[lane] = std::fma(v0, v0, q_sq0[lane]);
            q_sq1[lane] = std::fma(v1, v1, q_sq1[lane]);
        }
    }

    double u_f64[kDirs24];
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        const double* col = basis.D_col_f64[i];
        double acc0[8];
        double acc1[8];
        for (int lane = 0; lane < 8; ++lane) {
            acc0[lane] = col[lane] * q64[lane];
            acc1[lane] = col[8 + lane] * q64[8 + lane];
        }
        for (int b = 2; b < 16; b += 2) {
            for (int lane = 0; lane < 8; ++lane) {
                acc0[lane] = std::fma(col[b * 8 + lane], q64[b * 8 + lane], acc0[lane]);
                acc1[lane] = std::fma(col[(b + 1) * 8 + lane], q64[(b + 1) * 8 + lane], acc1[lane]);
            }
        }
        double acc_sum[8];
        for (int lane = 0; lane < 8; ++lane) {
            acc_sum[lane] = acc0[lane] + acc1[lane];
        }
        const double ui = reduce8_pairwise_scalar(acc_sum);
        u_f64[i] = ui;
        prep.u[i] = static_cast<float>(ui);
        u_l1 += std::abs(ui);
        u_sq += ui * ui;
    }
    for (int i = kDirs24; i < 32; ++i) {
        prep.u[i] = 0.0f;
    }

    // Direct non-cancelling q_orth = q - sum_i u[i] * D_col_f64[i]
    double q_orth64[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        q_orth64[j] = q64[j];
    }
    for (int i = 0; i < kDirs24; ++i) {
        const double neg_ui = -u_f64[i];
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            q_orth64[j] = std::fma(neg_ui, col[j], q_orth64[j]);
        }
    }

    double qo_sq0[8]{};
    double qo_sq1[8]{};
    for (int b = 0; b < 16; b += 2) {
        for (int lane = 0; lane < 8; ++lane) {
            const double v0 = q_orth64[b * 8 + lane];
            const double v1 = q_orth64[(b + 1) * 8 + lane];
            prep.q_orth[b * 8 + lane] = static_cast<float>(v0);
            prep.q_orth[(b + 1) * 8 + lane] = static_cast<float>(v1);
            qo_sq0[lane] = std::fma(v0, v0, qo_sq0[lane]);
            qo_sq1[lane] = std::fma(v1, v1, qo_sq1[lane]);
        }
    }

    double qo_sum[8];
    double q_sum[8];
    for (int lane = 0; lane < 8; ++lane) {
        qo_sum[lane] = qo_sq0[lane] + qo_sq1[lane];
        q_sum[lane] = q_sq0[lane] + q_sq1[lane];
    }

    prep.u_l1 = static_cast<float>(u_l1);
    prep.u_l2 = static_cast<float>(std::sqrt(u_sq));
    prep.q_orth_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_scalar(qo_sum)));
    prep.q_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_scalar(q_sum)));
    prep.query_finite = (all_fin && std::isfinite(prep.u_l1) && std::isfinite(prep.u_l2) &&
                         std::isfinite(prep.q_orth_l2) && std::isfinite(prep.q_l2))
                            ? 1u
                            : 0u;
}

inline void prepare_query24_avx512(
    const KeyWiBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    bool all_fin = true;
    for (int j = 0; j < kHeadDim; ++j) {
        if (!std::isfinite(q[j])) {
            all_fin = false;
            break;
        }
    }

    __m512d vq[16];
    __m512d vq_sq0 = _mm512_setzero_pd();
    __m512d vq_sq1 = _mm512_setzero_pd();
    for (int b = 0; b < 16; b += 2) {
        vq[b] = _mm512_cvtps_pd(_mm256_loadu_ps(q + b * 8));
        vq[b + 1] = _mm512_cvtps_pd(_mm256_loadu_ps(q + (b + 1) * 8));
        vq_sq0 = _mm512_fmadd_pd(vq[b], vq[b], vq_sq0);
        vq_sq1 = _mm512_fmadd_pd(vq[b + 1], vq[b + 1], vq_sq1);
    }

    double u_f64[kDirs24];
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        const double* col = basis.D_col_f64[i];
        __m512d acc0 = _mm512_mul_pd(_mm512_load_pd(col + 0), vq[0]);
        __m512d acc1 = _mm512_mul_pd(_mm512_load_pd(col + 8), vq[1]);
        for (int b = 2; b < 16; b += 2) {
            acc0 = _mm512_fmadd_pd(_mm512_load_pd(col + b * 8), vq[b], acc0);
            acc1 = _mm512_fmadd_pd(_mm512_load_pd(col + (b + 1) * 8), vq[b + 1], acc1);
        }
        const double ui = reduce8_pairwise_avx512(_mm512_add_pd(acc0, acc1));
        u_f64[i] = ui;
        prep.u[i] = static_cast<float>(ui);
        u_l1 += std::abs(ui);
        u_sq += ui * ui;
    }
    for (int i = kDirs24; i < 32; ++i) {
        prep.u[i] = 0.0f;
    }

    __m512d vqo[16];
    for (int b = 0; b < 16; ++b) {
        vqo[b] = vq[b];
    }
    for (int i = 0; i < kDirs24; ++i) {
        const __m512d vui = _mm512_set1_pd(u_f64[i]);
        const double* col = basis.D_col_f64[i];
        for (int b = 0; b < 16; ++b) {
            vqo[b] = _mm512_fnmadd_pd(vui, _mm512_load_pd(col + b * 8), vqo[b]);
        }
    }

    __m512d vqo_sq0 = _mm512_setzero_pd();
    __m512d vqo_sq1 = _mm512_setzero_pd();
    for (int b = 0; b < 16; b += 2) {
        _mm256_store_ps(prep.q_orth + b * 8, _mm512_cvtpd_ps(vqo[b]));
        _mm256_store_ps(prep.q_orth + (b + 1) * 8, _mm512_cvtpd_ps(vqo[b + 1]));
        vqo_sq0 = _mm512_fmadd_pd(vqo[b], vqo[b], vqo_sq0);
        vqo_sq1 = _mm512_fmadd_pd(vqo[b + 1], vqo[b + 1], vqo_sq1);
    }

    prep.u_l1 = static_cast<float>(u_l1);
    prep.u_l2 = static_cast<float>(std::sqrt(u_sq));
    prep.q_orth_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_avx512(_mm512_add_pd(vqo_sq0, vqo_sq1))));
    prep.q_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_avx512(_mm512_add_pd(vq_sq0, vq_sq1))));
    prep.query_finite = (all_fin && std::isfinite(prep.u_l1) && std::isfinite(prep.u_l2) &&
                         std::isfinite(prep.q_orth_l2) && std::isfinite(prep.q_l2))
                            ? 1u
                            : 0u;
#else
    prepare_query24_scalar(basis, q, prep);
#endif
}

inline void prepare_query24_lithe_impl(
    const LitheFastBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep,
    bool use_avx512
) noexcept {
    double q64[kHeadDim];
    double q_sq = 0.0;
    bool all_fin = true;
    for (int j = 0; j < kHeadDim; ++j) {
        if (!std::isfinite(q[j])) all_fin = false;
        const double qj = static_cast<double>(q[j]);
        q64[j] = qj;
        q_sq += qj * qj;
    }

    double p[kHeadDim];
    if (use_avx512) {
        fwht128_lithe_avx512(q64, p, basis.sign_out_mask, basis.sign_in_mask);
    } else {
        fwht128_lithe_scalar(q64, p, basis.sign_out_mask, basis.sign_in_mask);
    }

    std::uint64_t sel_mask = 0ULL;
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kPairs12; ++i) {
        const int idx = static_cast<int>(basis.pair_idx[i] & 0x3Fu);
        sel_mask |= (1ULL << static_cast<unsigned>(idx));
        const double u0 = p[idx];
        const double u1 = p[kHalfDim + idx];
        prep.u[i] = static_cast<float>(u0);
        prep.u[kPairs12 + i] = static_cast<float>(u1);
        u_l1 += std::abs(u0) + std::abs(u1);
        u_sq += u0 * u0 + u1 * u1;
    }
    for (int i = kDirs24; i < 32; ++i) {
        prep.u[i] = 0.0f;
    }

    // Exact non-cancelling Pythagorean residual norm over the 104 unselected Twin-Hadamard coords.
    double p_orth[kHeadDim];
    double qo_sq = 0.0;
    for (int j = 0; j < kHalfDim; ++j) {
        if (((sel_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL) {
            p_orth[j] = 0.0;
            p_orth[kHalfDim + j] = 0.0;
        } else {
            p_orth[j] = p[j];
            p_orth[kHalfDim + j] = p[kHalfDim + j];
            qo_sq += p[j] * p[j] + p[kHalfDim + j] * p[kHalfDim + j];
        }
    }

    double qo64[kHeadDim];
    if (use_avx512) {
        fwht128_lithe_avx512(p_orth, qo64, basis.sign_in_mask, basis.sign_out_mask);
    } else {
        fwht128_lithe_scalar(p_orth, qo64, basis.sign_in_mask, basis.sign_out_mask);
    }
    for (int j = 0; j < kHeadDim; ++j) {
        prep.q_orth[j] = static_cast<float>(qo64[j]);
    }

    prep.u_l1 = static_cast<float>(u_l1);
    prep.u_l2 = static_cast<float>(std::sqrt(u_sq));
    prep.q_orth_l2 = static_cast<float>(std::sqrt(qo_sq));
    prep.q_l2 = static_cast<float>(std::sqrt(q_sq));
    prep.query_finite = (all_fin && std::isfinite(prep.u_l1) && std::isfinite(prep.u_l2) &&
                         std::isfinite(prep.q_orth_l2) && std::isfinite(prep.q_l2))
                            ? 1u
                            : 0u;
}

inline void prepare_query24_lithe_scalar(
    const LitheFastBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
    prepare_query24_lithe_impl(basis, q, prep, false);
}

inline void prepare_query24_lithe_avx512(
    const LitheFastBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
    prepare_query24_lithe_impl(basis, q, prep, true);
}

inline void prepare_query24(
    const KeyWiBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep,
    bool force_scalar = false
) noexcept {
    if (force_scalar) {
        prepare_query24_scalar(basis, q, prep);
    } else {
        prepare_query24_avx512(basis, q, prep);
    }
}

inline void prepare_query24(
    const LitheFastBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep,
    bool force_scalar = false
) noexcept {
    if (force_scalar) {
        prepare_query24_lithe_scalar(basis, q, prep);
    } else {
        prepare_query24_lithe_avx512(basis, q, prep);
    }
}

// ============================================================================
// 8. Per-Token Certified Bound Evaluation (0.0 AVX-512 vs Scalar Diff)
// ============================================================================

[[nodiscard]] inline TokenBoundResult24 bound_token24_core_scalar(
    float basis_orth_defect,
    float basis_gamma_d_guard,
    const KeyWiQueryPrep24& prep,
    double approx_dot,
    double x_hat_l2,
    const KeyWiMeta24& meta
) noexcept {
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    const float rho_orth = fp16_to_float_scalar(meta.rho_orth_fp16);
    const float delta_l2 = fp16_to_float_scalar(meta.delta_l2_fp16);

    // 8-lane pairwise double sum matching AVX-512 exact reduction tree (0.0 diff!)
    double prod_lane[8]{};
    for (int blk = 0; blk < 3; ++blk) {
        for (int pair = 0; pair < 4; ++pair) {
            const std::uint8_t byte = meta.c_packed[blk * 4 + pair];
            const int q0 = static_cast<int>(byte & 0xFu) - kQMax;
            const int q1 = static_cast<int>((byte >> 4) & 0xFu) - kQMax;
            const int lane0 = pair * 2;
            const int lane1 = pair * 2 + 1;
            const int idx0 = blk * 8 + lane0;
            const int idx1 = blk * 8 + lane1;
            prod_lane[lane0] += static_cast<double>(prep.u[idx0] * static_cast<float>(q0));
            prod_lane[lane1] += static_cast<double>(prep.u[idx1] * static_cast<float>(q1));
        }
    }
    const double dot_q = reduce8_pairwise_scalar(prod_lane);
    const double shift_dot = dot_q * static_cast<double>(step);

    const double u_l1_d = static_cast<double>(prep.u_l1);
    const double u_l2_d = static_cast<double>(prep.u_l2);
    const double qo_l2_d = static_cast<double>(prep.q_orth_l2);
    const double q_l2_d = static_cast<double>(prep.q_l2);
    const double sc_d = static_cast<double>(scale_c);
    const double rho_d = static_cast<double>(rho_orth);
    const double dl2_d = static_cast<double>(delta_l2);
    const double orth_d = static_cast<double>(basis_orth_defect);
    const double gd_d = static_cast<double>(basis_gamma_d_guard);

    const double delta_inf = 0.5 * static_cast<double>(step) * (1.0 + 1e-6) + 1e-14;
    const double eps_round = (std::min)(u_l1_d * delta_inf, u_l2_d * dl2_d);
    const double eps_orth = qo_l2_d * rho_d;
    const double e_norm_ub = rho_d + static_cast<double>(kSqrtDirs24Ceil) * (1.0 + orth_d) * sc_d;
    const double eps_fp =
        u_l2_d * (gd_d + orth_d * (static_cast<double>(kSqrtDirs24Ceil) * sc_d)) +
        static_cast<double>(kFp32UlpGuard) * (q_l2_d * e_norm_ub + std::abs(approx_dot) + std::abs(shift_dot)) +
        1e-13 * q_l2_d * x_hat_l2 +
        1e-12;

    TokenBoundResult24 r{};
    r.approx_dot = approx_dot;
    r.shift_dot = shift_dot;
    r.corrected_dot = approx_dot + shift_dot;
    r.eps_round = eps_round;
    r.eps_orth = eps_orth;
    r.eps_fp = eps_fp;
    r.eps_total = eps_round + eps_orth + eps_fp;
    r.ub = r.corrected_dot + r.eps_total;
    r.lb = r.corrected_dot - r.eps_total;

    const bool bad = is_meta24_fail_closed(meta) || prep.query_finite == 0u ||
                     !std::isfinite(prep.u_l1) || !std::isfinite(prep.u_l2) ||
                     !std::isfinite(prep.q_orth_l2) || !std::isfinite(prep.q_l2) ||
                     !std::isfinite(approx_dot) || !std::isfinite(x_hat_l2) ||
                     !std::isfinite(r.eps_total) || !std::isfinite(r.ub) || !std::isfinite(r.lb);
    if (bad) {
        const double inf = std::numeric_limits<double>::infinity();
        r.eps_total = inf;
        r.ub = inf;
        r.lb = -inf;
        r.fail_closed = true;
    }
    return r;
}

[[nodiscard]] inline TokenBoundResult24 bound_token24_core_avx512(
    float basis_orth_defect,
    float basis_gamma_d_guard,
    const KeyWiQueryPrep24& prep,
    double approx_dot,
    double x_hat_l2,
    const KeyWiMeta24& meta
) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    const float rho_orth = fp16_to_float(meta.rho_orth_fp16);
    const float delta_l2 = fp16_to_float(meta.delta_l2_fp16);

    std::uint32_t w0 = 0u;
    std::uint32_t w1 = 0u;
    std::uint32_t w2 = 0u;
    std::memcpy(&w0, meta.c_packed + 0, 4);
    std::memcpy(&w1, meta.c_packed + 4, 4);
    std::memcpy(&w2, meta.c_packed + 8, 4);

    const __m512i vshift16 = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m256i vshift8 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m512i vpacked0 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(w0))),
        _mm256_set1_epi32(static_cast<int>(w1)),
        1
    );
    const __m512i vnib0 = _mm512_and_si512(_mm512_srlv_epi32(vpacked0, vshift16), _mm512_set1_epi32(0xF));
    const __m512 vc_q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib0, _mm512_set1_epi32(kQMax)));

    const __m256i vpacked1 = _mm256_set1_epi32(static_cast<int>(w2));
    const __m256i vnib1 = _mm256_and_si256(_mm256_srlv_epi32(vpacked1, vshift8), _mm256_set1_epi32(0xF));
    const __m256 vc_q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(vnib1, _mm256_set1_epi32(kQMax)));

    const __m512 p0 = _mm512_mul_ps(_mm512_load_ps(prep.u + 0), vc_q0);
    const __m256 p1 = _mm256_mul_ps(_mm256_load_ps(prep.u + 16), vc_q1);

    const __m256 p0_lo = _mm512_castps512_ps256(p0);
    const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
    const __m512d d_sum = _mm512_add_pd(
        _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
        _mm512_cvtps_pd(p1)
    );
    const double dot_q = reduce8_pairwise_avx512(d_sum);
    const double shift_dot = dot_q * static_cast<double>(step);

    const double u_l1_d = static_cast<double>(prep.u_l1);
    const double u_l2_d = static_cast<double>(prep.u_l2);
    const double qo_l2_d = static_cast<double>(prep.q_orth_l2);
    const double q_l2_d = static_cast<double>(prep.q_l2);
    const double sc_d = static_cast<double>(scale_c);
    const double rho_d = static_cast<double>(rho_orth);
    const double dl2_d = static_cast<double>(delta_l2);
    const double orth_d = static_cast<double>(basis_orth_defect);
    const double gd_d = static_cast<double>(basis_gamma_d_guard);

    const double delta_inf = 0.5 * static_cast<double>(step) * (1.0 + 1e-6) + 1e-14;
    const double eps_round = (std::min)(u_l1_d * delta_inf, u_l2_d * dl2_d);
    const double eps_orth = qo_l2_d * rho_d;
    const double e_norm_ub = rho_d + static_cast<double>(kSqrtDirs24Ceil) * (1.0 + orth_d) * sc_d;
    const double eps_fp =
        u_l2_d * (gd_d + orth_d * (static_cast<double>(kSqrtDirs24Ceil) * sc_d)) +
        static_cast<double>(kFp32UlpGuard) * (q_l2_d * e_norm_ub + std::abs(approx_dot) + std::abs(shift_dot)) +
        1e-13 * q_l2_d * x_hat_l2 +
        1e-12;

    TokenBoundResult24 r{};
    r.approx_dot = approx_dot;
    r.shift_dot = shift_dot;
    r.corrected_dot = approx_dot + shift_dot;
    r.eps_round = eps_round;
    r.eps_orth = eps_orth;
    r.eps_fp = eps_fp;
    r.eps_total = eps_round + eps_orth + eps_fp;
    r.ub = r.corrected_dot + r.eps_total;
    r.lb = r.corrected_dot - r.eps_total;

    const bool bad = is_meta24_fail_closed(meta) || prep.query_finite == 0u ||
                     !std::isfinite(prep.u_l1) || !std::isfinite(prep.u_l2) ||
                     !std::isfinite(prep.q_orth_l2) || !std::isfinite(prep.q_l2) ||
                     !std::isfinite(approx_dot) || !std::isfinite(x_hat_l2) ||
                     !std::isfinite(r.eps_total) || !std::isfinite(r.ub) || !std::isfinite(r.lb);
    if (bad) {
        const double inf = std::numeric_limits<double>::infinity();
        r.eps_total = inf;
        r.ub = inf;
        r.lb = -inf;
        r.fail_closed = true;
    }
    return r;
#else
    return bound_token24_core_scalar(
        basis_orth_defect, basis_gamma_d_guard, prep, approx_dot, x_hat_l2, meta
    );
#endif
}

template <typename BasisT>
[[nodiscard]] inline TokenBoundResult24 bound_token24_scalar(
    const BasisT& basis,
    const KeyWiQueryPrep24& prep,
    double approx_dot,
    double x_hat_l2,
    const KeyWiMeta24& meta
) noexcept {
    return bound_token24_core_scalar(
        basis.orth_defect, basis.gamma_d_guard, prep, approx_dot, x_hat_l2, meta
    );
}

template <typename BasisT>
[[nodiscard]] inline TokenBoundResult24 bound_token24_avx512(
    const BasisT& basis,
    const KeyWiQueryPrep24& prep,
    double approx_dot,
    double x_hat_l2,
    const KeyWiMeta24& meta
) noexcept {
    return bound_token24_core_avx512(
        basis.orth_defect, basis.gamma_d_guard, prep, approx_dot, x_hat_l2, meta
    );
}

// ============================================================================
// 9. Document-Level Certified MaxSim Engine (`score_maxsim_certified_doc`)
// ============================================================================

namespace detail {

// Unpacked document token certificate reused across all T_q query tokens (16x fewer nibble unpacks!).
struct alignas(64) UnpackedDocToken24 {
    alignas(64) float cq[24];   // 96 B
    double step = 0.0;
    double scale_c = 0.0;
    double rho_orth = 0.0;
    double delta_l2 = 0.0;
    double delta_inf = 0.0;
    double e_norm_ub = 0.0;
    double x_hat_l2 = 0.0;
    std::uint16_t centroid_id = kNoCentroid;
    std::uint8_t fail_closed = 0u;
    std::uint8_t pad[5]{};
};
static_assert(sizeof(UnpackedDocToken24) % 64 == 0, "UnpackedDocToken24 must be 64B-multiple");

inline void unpack_doc_token24(
    const KeyWiMeta24& meta,
    float basis_orth_defect,
    std::uint16_t cid,
    double x_hat_l2,
    UnpackedDocToken24& dst,
    bool force_scalar
) noexcept {
    const float sc = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float st = (sc > 0.0f) ? (sc / static_cast<float>(kQMax)) : 0.0f;
    const float rho = force_scalar ? fp16_to_float_scalar(meta.rho_orth_fp16) : fp16_to_float(meta.rho_orth_fp16);
    const float dl2 = force_scalar ? fp16_to_float_scalar(meta.delta_l2_fp16) : fp16_to_float(meta.delta_l2_fp16);

#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    if (!force_scalar) {
        std::uint32_t w0 = 0u;
        std::uint32_t w1 = 0u;
        std::uint32_t w2 = 0u;
        std::memcpy(&w0, meta.c_packed + 0, 4);
        std::memcpy(&w1, meta.c_packed + 4, 4);
        std::memcpy(&w2, meta.c_packed + 8, 4);

        const __m512i vshift16 = _mm512_setr_epi32(
            0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
        );
        const __m256i vshift8 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m512i vpacked0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(w0))),
            _mm256_set1_epi32(static_cast<int>(w1)),
            1
        );
        const __m512i vnib0 = _mm512_and_si512(_mm512_srlv_epi32(vpacked0, vshift16), _mm512_set1_epi32(0xF));
        const __m512 vc_q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib0, _mm512_set1_epi32(kQMax)));
        _mm512_store_ps(dst.cq + 0, vc_q0);

        const __m256i vpacked1 = _mm256_set1_epi32(static_cast<int>(w2));
        const __m256i vnib1 = _mm256_and_si256(_mm256_srlv_epi32(vpacked1, vshift8), _mm256_set1_epi32(0xF));
        const __m256 vc_q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(vnib1, _mm256_set1_epi32(kQMax)));
        _mm256_store_ps(dst.cq + 16, vc_q1);
    } else
#endif
    {
        for (int b = 0; b < 12; ++b) {
            const std::uint8_t byte = meta.c_packed[b];
            dst.cq[2 * b] = static_cast<float>(static_cast<int>(byte & 0xFu) - kQMax);
            dst.cq[2 * b + 1] = static_cast<float>(static_cast<int>((byte >> 4) & 0xFu) - kQMax);
        }
    }
    dst.step = static_cast<double>(st);
    dst.scale_c = static_cast<double>(sc);
    dst.rho_orth = static_cast<double>(rho);
    dst.delta_l2 = static_cast<double>(dl2);
    dst.delta_inf = 0.5 * dst.step * (1.0 + 1e-6) + 1e-14;
    dst.e_norm_ub = dst.rho_orth + static_cast<double>(kSqrtDirs24Ceil) * (1.0 + static_cast<double>(basis_orth_defect)) * dst.scale_c;
    dst.x_hat_l2 = x_hat_l2;
    dst.centroid_id = cid;
    dst.fail_closed = (is_meta24_fail_closed(meta) ||
                       !(dst.rho_orth >= 0.0) || !(dst.delta_l2 >= 0.0) ||
                       !std::isfinite(dst.e_norm_ub) || !std::isfinite(x_hat_l2))
                          ? 1u
                          : 0u;
}

inline void unpack_doc_token24_bytes(
    const std::uint8_t* meta_bytes,
    float basis_orth_defect,
    std::uint16_t cid,
    double x_hat_l2,
    UnpackedDocToken24& dst,
    bool force_scalar
) noexcept {
    KeyWiMeta24 meta{};
    std::memcpy(&meta, meta_bytes, kMetaBytes24);
    unpack_doc_token24(meta, basis_orth_defect, cid, x_hat_l2, dst, force_scalar);
}

inline void bound_unpacked_token24(
    const UnpackedDocToken24& tok,
    const KeyWiQueryPrep24& prep,
    double approx_dot,
    double basis_orth_defect,
    double basis_gamma_d_guard,
    bool query_bad,
    bool force_scalar,
    double& out_s_hat,
    double& out_ub,
    bool& out_bad
) noexcept {
    if (query_bad || tok.fail_closed != 0u || !is_finite_f64(approx_dot) ||
        !(tok.rho_orth >= 0.0) || !(tok.delta_l2 >= 0.0)) {
        out_s_hat = approx_dot;
        out_ub = std::numeric_limits<double>::infinity();
        out_bad = true;
        return;
    }

    double dot_q = 0.0;
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    if (!force_scalar) {
        const __m512 p0 = _mm512_mul_ps(_mm512_load_ps(prep.u + 0), _mm512_load_ps(tok.cq + 0));
        const __m256 p1 = _mm256_mul_ps(_mm256_load_ps(prep.u + 16), _mm256_load_ps(tok.cq + 16));
        const __m256 p0_lo = _mm512_castps512_ps256(p0);
        const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
        const __m512d d_sum = _mm512_add_pd(
            _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
            _mm512_cvtps_pd(p1)
        );
        dot_q = reduce8_pairwise_avx512(d_sum);
    } else
#else
    (void)force_scalar;
#endif
    {
        double prod_lane[8]{};
        for (int blk = 0; blk < 3; ++blk) {
            for (int lane = 0; lane < 8; ++lane) {
                const int idx = blk * 8 + lane;
                prod_lane[lane] += static_cast<double>(prep.u[idx] * tok.cq[idx]);
            }
        }
        dot_q = reduce8_pairwise_scalar(prod_lane);
    }

    const double shift_dot = dot_q * tok.step;
    const double s_hat = approx_dot + shift_dot;

    const double u_l1_d = static_cast<double>(prep.u_l1);
    const double u_l2_d = static_cast<double>(prep.u_l2);
    const double qo_l2_d = static_cast<double>(prep.q_orth_l2);
    const double q_l2_d = static_cast<double>(prep.q_l2);

    const double eps_round = (std::min)(u_l1_d * tok.delta_inf, u_l2_d * tok.delta_l2);
    const double eps_orth = qo_l2_d * tok.rho_orth;
    const double eps_fp =
        u_l2_d * (basis_gamma_d_guard + basis_orth_defect * (static_cast<double>(kSqrtDirs24Ceil) * tok.scale_c)) +
        static_cast<double>(kFp32UlpGuard) * (q_l2_d * tok.e_norm_ub + std::abs(approx_dot) + std::abs(shift_dot)) +
        1e-13 * q_l2_d * tok.x_hat_l2 +
        1e-12;
    const double eps_total = eps_round + eps_orth + eps_fp;
    const double ub = s_hat + eps_total;

    if (!is_finite_f64(eps_total) || !is_finite_f64(ub)) {
        out_s_hat = s_hat;
        out_ub = std::numeric_limits<double>::infinity();
        out_bad = true;
    } else {
        out_s_hat = s_hat;
        out_ub = ub;
        out_bad = false;
    }
}

// Pre-gathered scalar norms and fail-closed bitmask for a tile of `1 <= count <= 8` queries.
struct alignas(64) QueryTile8Meta {
    alignas(64) double u_l1[8]{};
    alignas(64) double u_l2[8]{};
    alignas(64) double q_orth_l2[8]{};
    alignas(64) double q_l2[8]{};
    std::uint8_t q_bad_mask = 0u;
    std::uint8_t count = 0u;
    std::uint8_t pad[62]{};
};
static_assert(sizeof(QueryTile8Meta) % 64 == 0, "QueryTile8Meta must be 64B-multiple");

inline void build_query_tile8_meta(
    const KeyWiQueryPrep24* q_preps,
    std::size_t q0,
    std::size_t count,
    bool any_q_bad,
    QueryTile8Meta& dst
) noexcept {
    dst.count = static_cast<std::uint8_t>(count);
    dst.q_bad_mask = 0u;
    for (std::size_t k = 0; k < 8u; ++k) {
        const std::size_t idx = (k < count) ? (q0 + k) : q0;
        const KeyWiQueryPrep24& p = q_preps[idx];
        dst.u_l1[k] = static_cast<double>(p.u_l1);
        dst.u_l2[k] = static_cast<double>(p.u_l2);
        dst.q_orth_l2[k] = static_cast<double>(p.q_orth_l2);
        dst.q_l2[k] = static_cast<double>(p.q_l2);
        if (k < count && (any_q_bad || p.query_finite == 0u)) {
            dst.q_bad_mask = static_cast<std::uint8_t>(dst.q_bad_mask | static_cast<unsigned>(1u << k));
        }
    }
}

// AVX-512 8-query-token register-tiled bounding kernel:
// Loads `tok.cq[0..23]` ONCE into 2 registers (`__m512 vc0`, `__m256 vc1`), dots against up to 8
// `KeyWiQueryPrep24` query tokens (`u_0..u_7`) with bit-exact 8-lane pairwise double reduction,
// evaluates all 8 certified bounds in a single `__m512d` pass (zero FMA contraction, exact `0.0`
// numeric diff vs scalar `bound_unpacked_token24`), and updates `shat_col`, `ub_col`, `bad_col`,
// and `tile_row_ub`. Returns `true` iff any active lane `0..count-1` failed closed.
inline bool bound_doc_token_8q_avx512(
    const UnpackedDocToken24& tok,
    const KeyWiQueryPrep24* q_tile_preps,
    const QueryTile8Meta& tile_meta,
    const double approx_dots[8],
    double basis_orth_defect,
    double basis_gamma_d_guard,
    double* shat_col,
    double* ub_col,
    std::uint8_t* bad_col,
    std::size_t row_stride,
    double tile_row_ub[8]
) noexcept {
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    const std::size_t cnt = tile_meta.count;
    const __mmask8 valid_mask = static_cast<__mmask8>((1u << cnt) - 1u);
    const double pos_inf = std::numeric_limits<double>::infinity();

    if (tok.fail_closed != 0u || !(tok.rho_orth >= 0.0) || !(tok.delta_l2 >= 0.0) ||
        (static_cast<unsigned>(tile_meta.q_bad_mask) & static_cast<unsigned>(valid_mask)) ==
            static_cast<unsigned>(valid_mask)) {
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t off = k * row_stride;
            shat_col[off] = approx_dots[k];
            ub_col[off] = pos_inf;
            bad_col[off] = 1u;
            tile_row_ub[k] = pos_inf;
        }
        return true;
    }

    // Load unpacked doc token c_hat (unscaled 4-bit integers as float32) ONCE into 2 registers.
    const __m512 vc0 = _mm512_load_ps(tok.cq + 0);
    const __m256 vc1 = _mm256_load_ps(tok.cq + 16);

    const float* u0 = q_tile_preps[0].u;
    const float* u1 = (cnt > 1u) ? q_tile_preps[1].u : u0;
    const float* u2 = (cnt > 2u) ? q_tile_preps[2].u : u0;
    const float* u3 = (cnt > 3u) ? q_tile_preps[3].u : u0;
    const float* u4 = (cnt > 4u) ? q_tile_preps[4].u : u0;
    const float* u5 = (cnt > 5u) ? q_tile_preps[5].u : u0;
    const float* u6 = (cnt > 6u) ? q_tile_preps[6].u : u0;
    const float* u7 = (cnt > 7u) ? q_tile_preps[7].u : u0;

    auto dot24_to_s4 = [&](const float* u_ptr) noexcept -> __m256d {
        const __m512 p0 = _mm512_mul_ps(_mm512_load_ps(u_ptr + 0), vc0);
        const __m256 p1 = _mm256_mul_ps(_mm256_load_ps(u_ptr + 16), vc1);
        const __m256 p0_lo = _mm512_castps512_ps256(p0);
        const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
        const __m512d dsum = _mm512_add_pd(
            _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
            _mm512_cvtps_pd(p1)
        );
        return _mm256_add_pd(_mm512_castpd512_pd256(dsum), _mm512_extractf64x4_pd(dsum, 1));
    };

    const __m256d s4_0 = dot24_to_s4(u0);
    const __m256d s4_1 = dot24_to_s4(u1);
    const __m256d s4_2 = dot24_to_s4(u2);
    const __m256d s4_3 = dot24_to_s4(u3);
    const __m256d s4_4 = dot24_to_s4(u4);
    const __m256d s4_5 = dot24_to_s4(u5);
    const __m256d s4_6 = dot24_to_s4(u6);
    const __m256d s4_7 = dot24_to_s4(u7);

    // Exact 8-way horizontal pairwise double reduction matching `reduce8_pairwise_scalar`:
    //   s4_k = [d0+d4, d1+d5, d2+d6, d3+d7]
    //   t_k  = [(d0+d4)+(d2+d6), (d1+d5)+(d3+d7)]
    //   dot  = t0_k + t1_k
    const __m512d a0 = _mm512_insertf64x4(_mm512_castpd256_pd512(s4_0), s4_1, 1);
    const __m512d a1 = _mm512_insertf64x4(_mm512_castpd256_pd512(s4_2), s4_3, 1);
    const __m512d a2 = _mm512_insertf64x4(_mm512_castpd256_pd512(s4_4), s4_5, 1);
    const __m512d a3 = _mm512_insertf64x4(_mm512_castpd256_pd512(s4_6), s4_7, 1);

    const __m512d t_0123 = _mm512_add_pd(
        _mm512_shuffle_f64x2(a0, a1, 0x88),
        _mm512_shuffle_f64x2(a0, a1, 0xDD)
    );
    const __m512d t_4567 = _mm512_add_pd(
        _mm512_shuffle_f64x2(a2, a3, 0x88),
        _mm512_shuffle_f64x2(a2, a3, 0xDD)
    );
    const __m512i idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    const __m512d vdot_q = _mm512_add_pd(
        _mm512_permutex2var_pd(t_0123, idx_even, t_4567),
        _mm512_permutex2var_pd(t_0123, idx_odd, t_4567)
    );

    const __m512i vabs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
    const __m512i vexp_mask = _mm512_set1_epi64(0x7FF0000000000000LL);
    auto nonfinite_mask = [&](__m512d v) noexcept -> __mmask8 {
        return _mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_castpd_si512(v), vexp_mask), vexp_mask);
    };
    auto abs_pd = [&](__m512d v) noexcept -> __m512d {
        return _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), vabs_mask));
    };

    const __m512d vapprox = _mm512_loadu_pd(approx_dots);
    const __mmask8 pre_bad_mask = static_cast<__mmask8>(
        static_cast<unsigned>(tile_meta.q_bad_mask) | static_cast<unsigned>(nonfinite_mask(vapprox))
    );

    const __m512d vshift = _mm512_mul_pd(vdot_q, _mm512_set1_pd(tok.step));
    __m512d vs_hat = _mm512_add_pd(vapprox, vshift);

    const __m512d vu_l1 = _mm512_load_pd(tile_meta.u_l1);
    const __m512d vu_l2 = _mm512_load_pd(tile_meta.u_l2);
    const __m512d vqo_l2 = _mm512_load_pd(tile_meta.q_orth_l2);
    const __m512d vq_l2 = _mm512_load_pd(tile_meta.q_l2);

    const __m512d veps_r1 = _mm512_mul_pd(vu_l1, _mm512_set1_pd(tok.delta_inf));
    const __m512d veps_r2 = _mm512_mul_pd(vu_l2, _mm512_set1_pd(tok.delta_l2));
    // vminpd(r2, r1) computes `(r2 < r1) ? r2 : r1`, matching `(std::min)(r1, r2)` bit-for-bit.
    const __m512d veps_round = _mm512_min_pd(veps_r2, veps_r1);

    const __m512d veps_orth = _mm512_mul_pd(vqo_l2, _mm512_set1_pd(tok.rho_orth));

    const double tok_basis_term =
        basis_gamma_d_guard + basis_orth_defect * (static_cast<double>(kSqrtDirs24Ceil) * tok.scale_c);
    const __m512d vt1 = _mm512_mul_pd(vu_l2, _mm512_set1_pd(tok_basis_term));
    const __m512d vt2_inner = _mm512_add_pd(
        _mm512_add_pd(_mm512_mul_pd(vq_l2, _mm512_set1_pd(tok.e_norm_ub)), abs_pd(vapprox)),
        abs_pd(vshift)
    );
    const __m512d vt2 = _mm512_mul_pd(_mm512_set1_pd(static_cast<double>(kFp32UlpGuard)), vt2_inner);
    const __m512d vt3 = _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(1e-13), vq_l2), _mm512_set1_pd(tok.x_hat_l2));
    const __m512d veps_fp = _mm512_add_pd(
        _mm512_add_pd(_mm512_add_pd(vt1, vt2), vt3),
        _mm512_set1_pd(1e-12)
    );
    const __m512d veps_total = _mm512_add_pd(_mm512_add_pd(veps_round, veps_orth), veps_fp);
    __m512d vub = _mm512_add_pd(vs_hat, veps_total);

    vs_hat = _mm512_mask_mov_pd(vs_hat, pre_bad_mask, vapprox);
    const __mmask8 post_bad_mask = static_cast<__mmask8>(
        static_cast<unsigned>(pre_bad_mask) |
        static_cast<unsigned>(nonfinite_mask(veps_total)) |
        static_cast<unsigned>(nonfinite_mask(vub))
    );
    vub = _mm512_mask_mov_pd(vub, post_bad_mask, _mm512_set1_pd(pos_inf));

    alignas(64) double shat_arr[8];
    alignas(64) double ub_arr[8];
    _mm512_store_pd(shat_arr, vs_hat);
    _mm512_store_pd(ub_arr, vub);

    const __mmask8 active_bad = static_cast<__mmask8>(
        static_cast<unsigned>(post_bad_mask) & static_cast<unsigned>(valid_mask)
    );
    for (std::size_t k = 0; k < cnt; ++k) {
        const std::size_t off = k * row_stride;
        shat_col[off] = shat_arr[k];
        const double u = ub_arr[k];
        ub_col[off] = u;
        bad_col[off] = static_cast<std::uint8_t>((static_cast<unsigned>(post_bad_mask) >> k) & 1u);
        if (u > tile_row_ub[k]) {
            tile_row_ub[k] = u;
        }
    }
    return active_bad != 0u;
#else
    const std::size_t cnt = tile_meta.count;
    bool any_bad = false;
    for (std::size_t k = 0; k < cnt; ++k) {
        const bool q_row_bad = (((static_cast<unsigned>(tile_meta.q_bad_mask) >> k) & 1u) != 0u);
        double s_hat = 0.0;
        double ub = 0.0;
        bool bad = false;
        bound_unpacked_token24(
            tok,
            q_tile_preps[k],
            approx_dots[k],
            basis_orth_defect,
            basis_gamma_d_guard,
            q_row_bad,
            true,
            s_hat,
            ub,
            bad
        );
        const std::size_t off = k * row_stride;
        shat_col[off] = s_hat;
        ub_col[off] = ub;
        bad_col[off] = bad ? 1u : 0u;
        if (bad) any_bad = true;
        if (is_nan_f64(ub)) {
            tile_row_ub[k] = std::numeric_limits<double>::infinity();
        } else if (ub > tile_row_ub[k]) {
            tile_row_ub[k] = ub;
        }
    }
    return any_bad;
#endif
}

#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
// Zero-STLF register-pinned 8-query-token AVX-512 sweep across all `j = 0..n_doc_tokens-1`.
// Keeps all 8 query `u[0..23]` vectors, query norm vectors, and `vrow_ub` pinned in ZMM registers,
// loads each `unpacked[j].cq[0..23]` ONCE into `(vc0, vc1)`, and writes contiguous 512-bit stores
// to `tile_shat[j*8..j*8+7]`, `tile_ub[j*8..j*8+7]`, and bitmask `tile_bad[j]` (`0.0` exact diff).
inline bool bound_doc_tile_8q_avx512(
    const UnpackedDocToken24* unpacked,
    std::size_t n_doc_tokens,
    const KeyWiQueryPrep24* q_tile_preps,
    const QueryTile8Meta& tile_meta,
    const double* centroid_dots,
    const double* centroid_dots_T,
    std::size_t n_centroids,
    std::size_t n_q_pad,
    std::size_t q0,
    bool use_centroids,
    double basis_orth_defect,
    double basis_gamma_d_guard,
    double* tile_shat,
    double* tile_ub,
    std::uint8_t* tile_bad,
    double tile_row_ub[8]
) noexcept {
    const std::size_t cnt = tile_meta.count;
    const __mmask8 valid_mask = static_cast<__mmask8>((1u << cnt) - 1u);
    const double pos_inf = std::numeric_limits<double>::infinity();
    const __m512d vpos_inf = _mm512_set1_pd(pos_inf);
    const __m512d vzero = _mm512_setzero_pd();

    const bool all_q_bad =
        (static_cast<unsigned>(tile_meta.q_bad_mask) & static_cast<unsigned>(valid_mask)) ==
        static_cast<unsigned>(valid_mask);

    const double* cd_rows[8]{};
    const bool use_cd_T = (use_centroids && centroid_dots_T != nullptr);
    const bool use_cd_rm = (use_centroids && !use_cd_T && centroid_dots != nullptr);
    if (use_cd_rm) {
        for (std::size_t k = 0; k < cnt; ++k) {
            cd_rows[k] = centroid_dots + (q0 + k) * n_centroids;
        }
    }

    auto load_approx = [&](std::uint16_t cid) noexcept -> __m512d {
        if (use_cd_T) {
            return (cid < n_centroids)
                       ? _mm512_loadu_pd(centroid_dots_T + static_cast<std::size_t>(cid) * n_q_pad + q0)
                       : vzero;
        }
        if (use_cd_rm && cid < n_centroids) {
            alignas(64) double tmp[8]{};
            for (std::size_t k = 0; k < cnt; ++k) {
                tmp[k] = cd_rows[k][cid];
            }
            return _mm512_load_pd(tmp);
        }
        return vzero;
    };

    if (all_q_bad) {
        for (std::size_t j = 0; j < n_doc_tokens; ++j) {
            _mm512_storeu_pd(tile_shat + j * 8u, load_approx(unpacked[j].centroid_id));
            _mm512_storeu_pd(tile_ub + j * 8u, vpos_inf);
            tile_bad[j] = static_cast<std::uint8_t>(valid_mask);
        }
        for (std::size_t k = 0; k < 8u; ++k) tile_row_ub[k] = pos_inf;
        return true;
    }

    // Pin all 8 query `u[0..23]` vectors + norms + constants in ZMM registers across all `j`!
    const __m512 vu0_0 = _mm512_load_ps(q_tile_preps[0].u + 0);
    const __m256 vu1_0 = _mm256_load_ps(q_tile_preps[0].u + 16);
    const __m512 vu0_1 = (cnt > 1u) ? _mm512_load_ps(q_tile_preps[1].u + 0) : vu0_0;
    const __m256 vu1_1 = (cnt > 1u) ? _mm256_load_ps(q_tile_preps[1].u + 16) : vu1_0;
    const __m512 vu0_2 = (cnt > 2u) ? _mm512_load_ps(q_tile_preps[2].u + 0) : vu0_0;
    const __m256 vu1_2 = (cnt > 2u) ? _mm256_load_ps(q_tile_preps[2].u + 16) : vu1_0;
    const __m512 vu0_3 = (cnt > 3u) ? _mm512_load_ps(q_tile_preps[3].u + 0) : vu0_0;
    const __m256 vu1_3 = (cnt > 3u) ? _mm256_load_ps(q_tile_preps[3].u + 16) : vu1_0;
    const __m512 vu0_4 = (cnt > 4u) ? _mm512_load_ps(q_tile_preps[4].u + 0) : vu0_0;
    const __m256 vu1_4 = (cnt > 4u) ? _mm256_load_ps(q_tile_preps[4].u + 16) : vu1_0;
    const __m512 vu0_5 = (cnt > 5u) ? _mm512_load_ps(q_tile_preps[5].u + 0) : vu0_0;
    const __m256 vu1_5 = (cnt > 5u) ? _mm256_load_ps(q_tile_preps[5].u + 16) : vu1_0;
    const __m512 vu0_6 = (cnt > 6u) ? _mm512_load_ps(q_tile_preps[6].u + 0) : vu0_0;
    const __m256 vu1_6 = (cnt > 6u) ? _mm256_load_ps(q_tile_preps[6].u + 16) : vu1_0;
    const __m512 vu0_7 = (cnt > 7u) ? _mm512_load_ps(q_tile_preps[7].u + 0) : vu0_0;
    const __m256 vu1_7 = (cnt > 7u) ? _mm256_load_ps(q_tile_preps[7].u + 16) : vu1_0;

    const __m512d vu_l1 = _mm512_load_pd(tile_meta.u_l1);
    const __m512d vu_l2 = _mm512_load_pd(tile_meta.u_l2);
    const __m512d vqo_l2 = _mm512_load_pd(tile_meta.q_orth_l2);
    const __m512d vq_l2 = _mm512_load_pd(tile_meta.q_l2);
    const __m512d vq_l2_e13 = _mm512_mul_pd(_mm512_set1_pd(1e-13), vq_l2);

    const __m512i idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i vabs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
    const __m512i vexp_mask = _mm512_set1_epi64(0x7FF0000000000000LL);
    const __m512d vulp = _mm512_set1_pd(static_cast<double>(kFp32UlpGuard));
    const __m512d v1e12 = _mm512_set1_pd(1e-12);

    auto nonfinite_mask = [&](__m512d v) noexcept -> __mmask8 {
        return _mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_castpd_si512(v), vexp_mask), vexp_mask);
    };
    auto abs_pd = [&](__m512d v) noexcept -> __m512d {
        return _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), vabs_mask));
    };

    __m512d vrow_ub = _mm512_set1_pd(-pos_inf);
    bool any_bad = false;

    for (std::size_t j = 0; j < n_doc_tokens; ++j) {
        const UnpackedDocToken24& tok = unpacked[j];
        const __m512d vapprox = load_approx(tok.centroid_id);

        if (tok.fail_closed != 0u || !(tok.rho_orth >= 0.0) || !(tok.delta_l2 >= 0.0)) {
            _mm512_storeu_pd(tile_shat + j * 8u, vapprox);
            _mm512_storeu_pd(tile_ub + j * 8u, vpos_inf);
            tile_bad[j] = static_cast<std::uint8_t>(valid_mask);
            vrow_ub = vpos_inf;
            any_bad = true;
            continue;
        }

        const __m512 vc0 = _mm512_load_ps(tok.cq + 0);
        const __m256 vc1 = _mm256_load_ps(tok.cq + 16);

        auto dot24_s4 = [&](__m512 vu0, __m256 vu1) noexcept -> __m256d {
            const __m512 p0 = _mm512_mul_ps(vu0, vc0);
            const __m256 p1 = _mm256_mul_ps(vu1, vc1);
            const __m256 p0_lo = _mm512_castps512_ps256(p0);
            const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
            const __m512d dsum = _mm512_add_pd(
                _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
                _mm512_cvtps_pd(p1)
            );
            return _mm256_add_pd(_mm512_castpd512_pd256(dsum), _mm512_extractf64x4_pd(dsum, 1));
        };

        const __m512d a0 = _mm512_insertf64x4(
            _mm512_castpd256_pd512(dot24_s4(vu0_0, vu1_0)), dot24_s4(vu0_1, vu1_1), 1
        );
        const __m512d a1 = _mm512_insertf64x4(
            _mm512_castpd256_pd512(dot24_s4(vu0_2, vu1_2)), dot24_s4(vu0_3, vu1_3), 1
        );
        const __m512d t_0123 = _mm512_add_pd(
            _mm512_shuffle_f64x2(a0, a1, 0x88),
            _mm512_shuffle_f64x2(a0, a1, 0xDD)
        );
        const __m512d a2 = _mm512_insertf64x4(
            _mm512_castpd256_pd512(dot24_s4(vu0_4, vu1_4)), dot24_s4(vu0_5, vu1_5), 1
        );
        const __m512d a3 = _mm512_insertf64x4(
            _mm512_castpd256_pd512(dot24_s4(vu0_6, vu1_6)), dot24_s4(vu0_7, vu1_7), 1
        );
        const __m512d t_4567 = _mm512_add_pd(
            _mm512_shuffle_f64x2(a2, a3, 0x88),
            _mm512_shuffle_f64x2(a2, a3, 0xDD)
        );
        const __m512d vdot_q = _mm512_add_pd(
            _mm512_permutex2var_pd(t_0123, idx_even, t_4567),
            _mm512_permutex2var_pd(t_0123, idx_odd, t_4567)
        );

        const __mmask8 pre_bad_mask = static_cast<__mmask8>(
            static_cast<unsigned>(tile_meta.q_bad_mask) | static_cast<unsigned>(nonfinite_mask(vapprox))
        );

        const __m512d vshift = _mm512_mul_pd(vdot_q, _mm512_set1_pd(tok.step));
        __m512d vs_hat = _mm512_add_pd(vapprox, vshift);

        const __m512d veps_r1 = _mm512_mul_pd(vu_l1, _mm512_set1_pd(tok.delta_inf));
        const __m512d veps_r2 = _mm512_mul_pd(vu_l2, _mm512_set1_pd(tok.delta_l2));
        const __m512d veps_round = _mm512_min_pd(veps_r2, veps_r1);
        const __m512d veps_orth = _mm512_mul_pd(vqo_l2, _mm512_set1_pd(tok.rho_orth));

        const double tok_basis_term =
            basis_gamma_d_guard +
            basis_orth_defect * (static_cast<double>(kSqrtDirs24Ceil) * tok.scale_c);
        const __m512d vt1 = _mm512_mul_pd(vu_l2, _mm512_set1_pd(tok_basis_term));
        const __m512d vt2_inner = _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(vq_l2, _mm512_set1_pd(tok.e_norm_ub)), abs_pd(vapprox)),
            abs_pd(vshift)
        );
        const __m512d vt2 = _mm512_mul_pd(vulp, vt2_inner);
        const __m512d vt3 = _mm512_mul_pd(vq_l2_e13, _mm512_set1_pd(tok.x_hat_l2));
        const __m512d veps_fp = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vt1, vt2), vt3), v1e12);
        const __m512d veps_total = _mm512_add_pd(_mm512_add_pd(veps_round, veps_orth), veps_fp);
        __m512d vub = _mm512_add_pd(vs_hat, veps_total);

        vs_hat = _mm512_mask_mov_pd(vs_hat, pre_bad_mask, vapprox);
        const __mmask8 post_bad_mask = static_cast<__mmask8>(
            static_cast<unsigned>(pre_bad_mask) |
            static_cast<unsigned>(nonfinite_mask(veps_total)) |
            static_cast<unsigned>(nonfinite_mask(vub))
        );
        vub = _mm512_mask_mov_pd(vub, post_bad_mask, vpos_inf);

        // Single contiguous 512-bit vector stores: ZERO STLF stalls, ZERO strided scatters!
        _mm512_storeu_pd(tile_shat + j * 8u, vs_hat);
        _mm512_storeu_pd(tile_ub + j * 8u, vub);
        tile_bad[j] = static_cast<std::uint8_t>(post_bad_mask);
        vrow_ub = _mm512_max_pd(vrow_ub, vub);

        if ((static_cast<unsigned>(post_bad_mask) & static_cast<unsigned>(valid_mask)) != 0u) {
            any_bad = true;
        }
    }

    _mm512_storeu_pd(tile_row_ub, vrow_ub);
    return any_bad;
}
#endif

[[nodiscard]] inline bool doc_dominates_can_exit(
    double doc_ub,
    double tau_k,
    std::uint32_t doc_id,
    std::uint32_t worst_kth_doc_id
) noexcept {
    if (!is_finite_f64(doc_ub) || !is_finite_f64(tau_k)) return false;
    return (doc_ub < tau_k) || (doc_ub == tau_k && doc_id > worst_kth_doc_id);
}

// Deterministic Top-k comparator: finite beats NaN, higher score wins, smaller doc_id breaks ties.
[[nodiscard]] inline bool doc_beats(const MaxSimDocScore& a, const MaxSimDocScore& b) noexcept {
    const bool a_nan = std::isnan(a.score);
    const bool b_nan = std::isnan(b.score);
    if (a_nan != b_nan) return !a_nan;
    if (a_nan && b_nan) return a.doc_id < b.doc_id;
    if (a.score != b.score) return a.score > b.score;
    return a.doc_id < b.doc_id;
}

}  // namespace detail

namespace detail {

inline MaxSimDocResult score_maxsim_certified_doc_unpacked(
    double orth_d,
    double gd_d,
    const float* q_tokens,
    const double* q_tokens_f64,
    const KeyWiQueryPrep24* q_preps,
    std::size_t n_q,
    const float* doc_tokens,
    const UnpackedDocToken24* unpacked,
    std::size_t n_doc_tokens,
    bool initial_fail_closed,
    const double* centroid_dots,
    std::size_t n_centroids,
    bool use_centroids,
    bool enable_doc_exit,
    double tau_k,
    std::uint32_t doc_id,
    std::uint32_t worst_kth_doc_id,
    bool force_scalar,
    std::vector<double>& shat_mat,
    std::vector<double>& ub_mat,
    std::vector<std::uint8_t>& bad_mat,
    std::vector<double>& row_ub,
    const double* centroid_dots_T = nullptr,
    std::size_t n_q_pad = 0u
) {
    MaxSimDocResult res{};
    res.total_pairs = n_q * n_doc_tokens;
    res.had_fail_closed = initial_fail_closed;

    row_ub.resize(n_q);

    bool any_q_bad = false;
    for (std::size_t qi = 0; qi < n_q; ++qi) {
        if (q_preps[qi].query_finite == 0u) {
            any_q_bad = true;
            break;
        }
    }
    if (any_q_bad) res.had_fail_closed = true;

    double doc_ub = 0.0;
    bool tiled_layout = false;
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
    if (!force_scalar) {
        tiled_layout = true;
        const std::size_t n_tiles = (n_q + 7u) / 8u;
        shat_mat.resize(n_tiles * n_doc_tokens * 8u);
        ub_mat.resize(n_tiles * n_doc_tokens * 8u);
        bad_mat.resize(n_tiles * n_doc_tokens);

        for (std::size_t tile = 0; tile < n_tiles; ++tile) {
            const std::size_t q0 = tile * 8u;
            const std::size_t q_cnt = (std::min)(std::size_t{8u}, n_q - q0);
            QueryTile8Meta tile_meta{};
            build_query_tile8_meta(q_preps, q0, q_cnt, any_q_bad, tile_meta);

            alignas(64) double tile_row_ub[8];
            const bool tile_bad = bound_doc_tile_8q_avx512(
                unpacked,
                n_doc_tokens,
                q_preps + q0,
                tile_meta,
                centroid_dots,
                centroid_dots_T,
                n_centroids,
                n_q_pad,
                q0,
                use_centroids,
                orth_d,
                gd_d,
                shat_mat.data() + tile * n_doc_tokens * 8u,
                ub_mat.data() + tile * n_doc_tokens * 8u,
                bad_mat.data() + tile * n_doc_tokens,
                tile_row_ub
            );
            if (tile_bad) res.had_fail_closed = true;
            for (std::size_t k = 0; k < q_cnt; ++k) {
                row_ub[q0 + k] = tile_row_ub[k];
                doc_ub += tile_row_ub[k];
            }
        }
    } else
#else
    (void)centroid_dots_T;
    (void)n_q_pad;
#endif
    {
        shat_mat.resize(res.total_pairs);
        ub_mat.resize(res.total_pairs);
        bad_mat.resize(res.total_pairs);
        for (std::size_t qi = 0; qi < n_q; ++qi) {
            const KeyWiQueryPrep24& prep = q_preps[qi];
            const bool q_row_bad = any_q_bad || (prep.query_finite == 0u);
            const double* cd_row = use_centroids ? (centroid_dots + qi * n_centroids) : nullptr;
            const std::size_t row_off = qi * n_doc_tokens;
            double r_ub = -std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < n_doc_tokens; ++j) {
                const std::uint16_t cid = unpacked[j].centroid_id;
                const double approx_dot = (cd_row != nullptr && cid < n_centroids) ? cd_row[cid] : 0.0;
                double s_hat = 0.0;
                double ub = 0.0;
                bool bad = false;
                bound_unpacked_token24(
                    unpacked[j], prep, approx_dot, orth_d, gd_d, q_row_bad, force_scalar, s_hat, ub, bad
                );
                shat_mat[row_off + j] = s_hat;
                ub_mat[row_off + j] = ub;
                bad_mat[row_off + j] = bad ? 1u : 0u;
                if (bad) res.had_fail_closed = true;
                if (is_nan_f64(ub)) {
                    r_ub = std::numeric_limits<double>::infinity();
                } else if (ub > r_ub) {
                    r_ub = ub;
                }
            }
            row_ub[qi] = r_ub;
            doc_ub += r_ub;
        }
    }
    res.doc_ub = doc_ub;

    // Pre-document certified early exit (Theorem T6c-1: zero full-vector token reads!).
    if (enable_doc_exit && !res.had_fail_closed &&
        doc_dominates_can_exit(doc_ub, tau_k, doc_id, worst_kth_doc_id)) {
        res.score = doc_ub;
        res.early_exited = true;
        res.tokens_evaluated = 0u;
        res.tokens_pruned = res.total_pairs;
        return res;
    }

    // Score query tokens with running exact incumbent pruning (T6a/T6b) + mid-doc exit (T6c-2).
    // Uses pre-converted `q_tokens_f64` (or per-row converted `local_q_f64`) via `dot128_f64_preq`
    // to skip redundant `_mm512_cvtps_pd` on every evaluated doc token (`0.0` numeric diff).
    double exact_doc_sum = 0.0;
    alignas(64) double local_q_f64[kHeadDim];
    for (std::size_t qi = 0; qi < n_q; ++qi) {
        const double* qv_f64 = nullptr;
        if (q_tokens_f64 != nullptr) {
            qv_f64 = q_tokens_f64 + qi * kHeadDim;
        } else {
            convert_vec128_f32_to_f64(q_tokens + qi * kHeadDim, local_q_f64, force_scalar);
            qv_f64 = local_q_f64;
        }

        std::size_t j_seed = 0u;
        if (tiled_layout) {
            const std::size_t tile = qi >> 3;
            const std::size_t lane = qi & 7u;
            const double* t_shat = shat_mat.data() + tile * n_doc_tokens * 8u + lane;
            const double* t_ub = ub_mat.data() + tile * n_doc_tokens * 8u + lane;
            const std::uint8_t* t_bad = bad_mat.data() + tile * n_doc_tokens;

            double best_shat = t_shat[0];
            for (std::size_t j = 1u; j < n_doc_tokens; ++j) {
                const double sh = t_shat[j * 8u];
                if (is_finite_f64(sh) && (!is_finite_f64(best_shat) || sh > best_shat)) {
                    best_shat = sh;
                    j_seed = j;
                }
            }

            double best_i = dot128_f64_preq(qv_f64, doc_tokens + j_seed * kHeadDim, force_scalar);
            ++res.tokens_evaluated;

            for (std::size_t j = 0u; j < n_doc_tokens; ++j) {
                if (j == j_seed) continue;
                const double ub = t_ub[j * 8u];
                const bool tok_bad = (((static_cast<unsigned>(t_bad[j]) >> lane) & 1u) != 0u);
                if (!tok_bad && is_finite_f64(ub) && is_finite_f64(best_i) && ub <= best_i) {
                    ++res.tokens_pruned;
                    continue;
                }
                const double exact_s = dot128_f64_preq(qv_f64, doc_tokens + j * kHeadDim, force_scalar);
                ++res.tokens_evaluated;
                if (!is_nan_f64(best_i)) {
                    if (is_nan_f64(exact_s) || exact_s > best_i) {
                        best_i = exact_s;
                    }
                }
            }
            exact_doc_sum += best_i;
        } else {
            const std::size_t row_off = qi * n_doc_tokens;
            double best_shat = shat_mat[row_off];
            for (std::size_t j = 1u; j < n_doc_tokens; ++j) {
                const double sh = shat_mat[row_off + j];
                if (is_finite_f64(sh) && (!is_finite_f64(best_shat) || sh > best_shat)) {
                    best_shat = sh;
                    j_seed = j;
                }
            }

            double best_i = dot128_f64_preq(qv_f64, doc_tokens + j_seed * kHeadDim, force_scalar);
            ++res.tokens_evaluated;

            for (std::size_t j = 0u; j < n_doc_tokens; ++j) {
                if (j == j_seed) continue;
                const double ub = ub_mat[row_off + j];
                const bool tok_bad = (bad_mat[row_off + j] != 0u);
                if (!tok_bad && is_finite_f64(ub) && is_finite_f64(best_i) && ub <= best_i) {
                    ++res.tokens_pruned;
                    continue;
                }
                const double exact_s = dot128_f64_preq(qv_f64, doc_tokens + j * kHeadDim, force_scalar);
                ++res.tokens_evaluated;
                if (!is_nan_f64(best_i)) {
                    if (is_nan_f64(exact_s) || exact_s > best_i) {
                        best_i = exact_s;
                    }
                }
            }
            exact_doc_sum += best_i;
        }

        // Progressive mid-document early exit (Theorem T6c-2, forward-summed, fail-closed on NaN/Inf).
        if (enable_doc_exit && !res.had_fail_closed && (qi + 1u) < n_q) {
            double prog_ub = exact_doc_sum;
            for (std::size_t qj = qi + 1u; qj < n_q; ++qj) {
                prog_ub += row_ub[qj];
            }
            if (std::isfinite(prog_ub) &&
                doc_dominates_can_exit(prog_ub, tau_k, doc_id, worst_kth_doc_id)) {
                res.score = prog_ub;
                res.early_exited = true;
                res.mid_doc_exited = true;
                res.tokens_pruned += (n_q - 1u - qi) * n_doc_tokens;
                return res;
            }
        }
    }

    res.score = exact_doc_sum;
    res.early_exited = false;
    return res;
}

}  // namespace detail

// Certified single-document MaxSim scorer (Theorem T6a + T6b + T6c).
// Supports optional precomputed centroid dot table (`centroid_dots[qi * n_centroids + cid]`)
// and optional pre-converted float64 query buffer (`q_tokens_f64[n_q * 128]`).
template <typename BasisT>
[[nodiscard]] inline MaxSimDocResult score_maxsim_certified_doc(
    const BasisT& basis,
    const float* q_tokens,
    const KeyWiQueryPrep24* q_preps,
    std::size_t n_q,
    const float* doc_tokens,
    const KeyWiMeta24* doc_metas,
    std::size_t n_doc_tokens,
    const double* centroid_dots = nullptr,
    std::size_t n_centroids = 0u,
    const std::uint16_t* doc_centroid_ids = nullptr,
    const double* centroid_l2s = nullptr,
    bool enable_doc_exit = false,
    double tau_k = -std::numeric_limits<double>::infinity(),
    std::uint32_t doc_id = 0u,
    std::uint32_t worst_kth_doc_id = 0u,
    bool force_scalar = false,
    std::vector<detail::UnpackedDocToken24>* scratch_unpacked = nullptr,
    std::vector<double>* scratch_shat = nullptr,
    std::vector<double>* scratch_ub = nullptr,
    std::vector<std::uint8_t>* scratch_bad = nullptr,
    std::vector<double>* scratch_row_ub = nullptr,
    const double* q_tokens_f64 = nullptr
) {
    MaxSimDocResult res{};
    res.total_pairs = n_q * n_doc_tokens;
    if (n_q == 0u || n_doc_tokens == 0u) {
        return res;
    }

    std::vector<detail::UnpackedDocToken24> local_unpacked;
    std::vector<double> local_shat;
    std::vector<double> local_ub;
    std::vector<std::uint8_t> local_bad;
    std::vector<double> local_row_ub;

    auto& unpacked = (scratch_unpacked != nullptr) ? *scratch_unpacked : local_unpacked;
    auto& shat_mat = (scratch_shat != nullptr) ? *scratch_shat : local_shat;
    auto& ub_mat = (scratch_ub != nullptr) ? *scratch_ub : local_ub;
    auto& bad_mat = (scratch_bad != nullptr) ? *scratch_bad : local_bad;
    auto& row_ub = (scratch_row_ub != nullptr) ? *scratch_row_ub : local_row_ub;

    unpacked.resize(n_doc_tokens);
    const bool use_centroids = (centroid_dots != nullptr && doc_centroid_ids != nullptr && n_centroids > 0u);
    bool initial_fail_closed = false;
    for (std::size_t j = 0; j < n_doc_tokens; ++j) {
        const std::uint16_t cid = use_centroids ? doc_centroid_ids[j] : kNoCentroid;
        const double xl2 = (use_centroids && centroid_l2s != nullptr && cid < n_centroids) ? centroid_l2s[cid] : 0.0;
        detail::unpack_doc_token24(doc_metas[j], basis.orth_defect, cid, xl2, unpacked[j], force_scalar);
        if (unpacked[j].fail_closed != 0u) initial_fail_closed = true;
    }

    return detail::score_maxsim_certified_doc_unpacked(
        static_cast<double>(basis.orth_defect),
        static_cast<double>(basis.gamma_d_guard),
        q_tokens,
        q_tokens_f64,
        q_preps,
        n_q,
        doc_tokens,
        unpacked.data(),
        n_doc_tokens,
        initial_fail_closed,
        centroid_dots,
        n_centroids,
        use_centroids,
        enable_doc_exit,
        tau_k,
        doc_id,
        worst_kth_doc_id,
        force_scalar,
        shat_mat,
        ub_mat,
        bad_mat,
        row_ub
    );
}

// Zero-copy byte-packed `doc_metas_17b` variant (100% strict-aliasing compliant via `memcpy`).
template <typename BasisT>
[[nodiscard]] inline MaxSimDocResult score_maxsim_certified_doc_bytes(
    const BasisT& basis,
    const float* q_tokens,
    const double* q_tokens_f64,
    const KeyWiQueryPrep24* q_preps,
    std::size_t n_q,
    const float* doc_tokens,
    const std::uint8_t* doc_metas_17b,
    std::size_t n_doc_tokens,
    const double* centroid_dots,
    std::size_t n_centroids,
    const std::uint16_t* doc_centroid_ids,
    const double* centroid_l2s,
    bool enable_doc_exit,
    double tau_k,
    std::uint32_t doc_id,
    std::uint32_t worst_kth_doc_id,
    bool force_scalar,
    std::vector<detail::UnpackedDocToken24>& scratch_unpacked,
    std::vector<double>& scratch_shat,
    std::vector<double>& scratch_ub,
    std::vector<std::uint8_t>& scratch_bad,
    std::vector<double>& scratch_row_ub,
    const double* centroid_dots_T = nullptr,
    std::size_t n_q_pad = 0u
) {
    MaxSimDocResult res{};
    res.total_pairs = n_q * n_doc_tokens;
    if (n_q == 0u || n_doc_tokens == 0u) {
        return res;
    }

    scratch_unpacked.resize(n_doc_tokens);
    const bool use_centroids =
        ((centroid_dots != nullptr || centroid_dots_T != nullptr) &&
         doc_centroid_ids != nullptr && n_centroids > 0u);
    bool initial_fail_closed = false;
    for (std::size_t j = 0; j < n_doc_tokens; ++j) {
        const std::uint16_t cid = use_centroids ? doc_centroid_ids[j] : kNoCentroid;
        const double xl2 = (use_centroids && centroid_l2s != nullptr && cid < n_centroids) ? centroid_l2s[cid] : 0.0;
        detail::unpack_doc_token24_bytes(
            doc_metas_17b + j * static_cast<std::size_t>(kMetaBytes24),
            basis.orth_defect,
            cid,
            xl2,
            scratch_unpacked[j],
            force_scalar
        );
        if (scratch_unpacked[j].fail_closed != 0u) initial_fail_closed = true;
    }

    return detail::score_maxsim_certified_doc_unpacked(
        static_cast<double>(basis.orth_defect),
        static_cast<double>(basis.gamma_d_guard),
        q_tokens,
        q_tokens_f64,
        q_preps,
        n_q,
        doc_tokens,
        scratch_unpacked.data(),
        n_doc_tokens,
        initial_fail_closed,
        centroid_dots,
        n_centroids,
        use_centroids,
        enable_doc_exit,
        tau_k,
        doc_id,
        worst_kth_doc_id,
        force_scalar,
        scratch_shat,
        scratch_ub,
        scratch_bad,
        scratch_row_ub,
        centroid_dots_T,
        n_q_pad
    );
}

// ============================================================================
// 10. Corpus Index & Top-k Certified MaxSim Engine (`rank_topk_maxsim_certified`)
// ============================================================================

struct MaxSimLitheCorpus {
    LitheFastBasis24 basis{};
    std::vector<float> tokens;                 // [total_tokens * 128]
    std::vector<std::uint32_t> doc_offsets;    // [n_docs + 1]
    std::vector<KeyWiMeta24> metas;            // [total_tokens], 17 B/token
    std::vector<float> tok_e_norm_ub;          // [total_tokens], tight FP16 ceiling of ||e||_2 (+inf if fail-closed)
    std::vector<std::uint8_t> doc_has_fail_closed;  // [n_docs], 1 if any token in doc is fail-closed
    std::vector<float> centroids;              // [n_centroids * 128] (optional, empty if none)
    std::vector<double> centroid_l2s;          // [n_centroids]
    std::vector<std::uint16_t> tok_cids;       // [total_tokens] (`kNoCentroid` if none)
    std::size_t n_centroids = 0u;

    [[nodiscard]] std::size_t n_docs() const noexcept {
        return doc_offsets.empty() ? 0u : (doc_offsets.size() - 1u);
    }

    [[nodiscard]] std::size_t total_tokens() const noexcept {
        return metas.size();
    }

    // Build zero-basis LITHE + KeyWi24 corpus index from raw tokens + optional coarse centroids.
    // Selects the top-12 highest-energy Twin-Hadamard pairs adaptively on finite residuals.
    void build(
        const float* all_tokens,
        std::size_t n_toks,
        const std::vector<std::uint32_t>& offsets,
        const float* in_centroids = nullptr,
        std::size_t in_n_centroids = 0u,
        const std::uint16_t* in_tok_cids = nullptr,
        std::uint64_t sign_in_mask = 0x5A3C96F12D4B8E17ULL,
        std::uint64_t sign_out_mask = 0xC3A51E8769D24B0FULL,
        bool force_scalar = false
    ) {
        tokens.assign(all_tokens, all_tokens + n_toks * kHeadDim);
        doc_offsets = offsets;
        n_centroids = in_n_centroids;
        if (in_centroids != nullptr && in_n_centroids > 0u && in_tok_cids != nullptr) {
            centroids.assign(in_centroids, in_centroids + in_n_centroids * kHeadDim);
            tok_cids.assign(in_tok_cids, in_tok_cids + n_toks);
            centroid_l2s.resize(in_n_centroids);
            for (std::size_t c = 0; c < in_n_centroids; ++c) {
                const float* cv = centroids.data() + c * kHeadDim;
                double sq = 0.0;
                for (int j = 0; j < kHeadDim; ++j) {
                    const double v = static_cast<double>(cv[j]);
                    sq += v * v;
                }
                centroid_l2s[c] = std::sqrt(sq);
            }
        } else {
            centroids.clear();
            centroid_l2s.clear();
            tok_cids.assign(n_toks, kNoCentroid);
            n_centroids = 0u;
        }

        // Select top-12 highest-energy Twin-Hadamard pairs on finite token residuals.
        double pair_energy[kHalfDim]{};
        double e_buf[kHeadDim];
        double p_buf[kHeadDim];
        for (std::size_t t = 0; t < n_toks; ++t) {
            const float* xt = tokens.data() + t * kHeadDim;
            const std::uint16_t cid = tok_cids[t];
            const float* xh = (n_centroids > 0u && cid < n_centroids) ? (centroids.data() + static_cast<std::size_t>(cid) * kHeadDim) : nullptr;
            bool fin = true;
            for (int j = 0; j < kHeadDim; ++j) {
                const double v = static_cast<double>(xt[j]) - ((xh != nullptr) ? static_cast<double>(xh[j]) : 0.0);
                if (!std::isfinite(v)) {
                    fin = false;
                    break;
                }
                e_buf[j] = v;
            }
            if (!fin) continue;
            fwht128_lithe(e_buf, p_buf, sign_out_mask, sign_in_mask, force_scalar);
            for (int j = 0; j < kHalfDim; ++j) {
                pair_energy[j] += p_buf[j] * p_buf[j] + p_buf[kHalfDim + j] * p_buf[kHalfDim + j];
            }
        }

        std::uint8_t order[kHalfDim];
        for (int j = 0; j < kHalfDim; ++j) order[j] = static_cast<std::uint8_t>(j);
        std::sort(order, order + kHalfDim, [&](std::uint8_t a, std::uint8_t b) {
            if (pair_energy[a] != pair_energy[b]) return pair_energy[a] > pair_energy[b];
            return a < b;
        });
        std::uint8_t top12[kPairs12];
        for (int i = 0; i < kPairs12; ++i) top12[i] = order[i];

        init_lithe_fast_basis24(basis, top12, sign_in_mask, sign_out_mask);
        metas.resize(n_toks);
        pack_tokens_meta24_lithe(
            basis,
            tokens.data(),
            (n_centroids > 0u) ? centroids.data() : nullptr,
            (n_centroids > 0u) ? tok_cids.data() : nullptr,
            n_toks,
            metas.data(),
            force_scalar
        );

        tok_e_norm_ub.resize(n_toks);
        for (std::size_t t = 0; t < n_toks; ++t) {
            if (is_meta24_fail_closed(metas[t])) {
                tok_e_norm_ub[t] = std::numeric_limits<float>::infinity();
                continue;
            }
            const float* xt = tokens.data() + t * kHeadDim;
            const std::uint16_t cid = tok_cids[t];
            const float* xh = (n_centroids > 0u && cid < n_centroids)
                                  ? (centroids.data() + static_cast<std::size_t>(cid) * kHeadDim)
                                  : nullptr;
            double e_sq = 0.0;
            bool fin = true;
            for (int j = 0; j < kHeadDim; ++j) {
                const double d = static_cast<double>(xt[j]) - ((xh != nullptr) ? static_cast<double>(xh[j]) : 0.0);
                if (!is_finite_f64(d)) {
                    fin = false;
                    break;
                }
                e_sq += d * d;
            }
            if (!fin || !is_finite_f64(e_sq)) {
                tok_e_norm_ub[t] = std::numeric_limits<float>::infinity();
            } else {
                const std::uint16_t h16 = float_to_fp16_ceil(std::sqrt(e_sq) * (1.0 + 1e-6));
                tok_e_norm_ub[t] = force_scalar ? fp16_to_float_scalar(h16) : fp16_to_float(h16);
            }
        }

        const std::size_t nd = n_docs();
        doc_has_fail_closed.assign(nd, 0u);
        for (std::size_t d = 0; d < nd; ++d) {
            const std::uint32_t s = doc_offsets[d];
            const std::uint32_t e = doc_offsets[d + 1u];
            for (std::uint32_t t = s; t < e; ++t) {
                if (is_meta24_fail_closed(metas[t]) || !is_finite_f32(tok_e_norm_ub[t])) {
                    doc_has_fail_closed[d] = 1u;
                    break;
                }
            }
        }
    }
};

// Exhaustive exact float64-accumulated MaxSim Top-k reference (`0.0` AVX-512 vs scalar diff).
[[nodiscard]] inline std::vector<MaxSimDocScore> rank_topk_maxsim_exhaustive_f64(
    const float* q_tokens,
    std::size_t n_q,
    const float* all_tokens,
    const std::vector<std::uint32_t>& doc_offsets,
    std::size_t top_k,
    bool force_scalar = false
) {
    const std::size_t n_docs = doc_offsets.empty() ? 0u : (doc_offsets.size() - 1u);
    if (n_docs == 0u || n_q == 0u || top_k == 0u) return {};
    const std::size_t k_eff = (std::min)(top_k, n_docs);

    std::vector<MaxSimDocScore> all(n_docs);
    for (std::size_t d = 0; d < n_docs; ++d) {
        const std::uint32_t s = doc_offsets[d];
        const std::uint32_t e = doc_offsets[d + 1u];
        double total = 0.0;
        if (s < e) {
            for (std::size_t qi = 0; qi < n_q; ++qi) {
                const float* qv = q_tokens + qi * kHeadDim;
                double best_i = dot128_f64(qv, all_tokens + static_cast<std::size_t>(s) * kHeadDim, force_scalar);
                for (std::uint32_t t = s + 1u; t < e; ++t) {
                    const double v = dot128_f64(qv, all_tokens + static_cast<std::size_t>(t) * kHeadDim, force_scalar);
                    if (!std::isnan(best_i) && (std::isnan(v) || v > best_i)) {
                        best_i = v;
                    }
                }
                total += best_i;
            }
        }
        all[d] = MaxSimDocScore{total, static_cast<std::uint32_t>(d)};
    }

    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k_eff), all.end(), detail::doc_beats);
    all.resize(k_eff);
    return all;
}

// Certified Top-k MaxSim ranking engine (exact 100.0% identity vs rank_topk_maxsim_exhaustive_f64!).
// Uses coarse centroid+radius screening -> KeyWi24 LITHE pre-doc exit -> per-token incumbent
// pruning -> progressive mid-doc early exit, strictly fail-closed on every non-finite/overflow.
[[nodiscard]] inline std::vector<MaxSimDocScore> rank_topk_maxsim_certified(
    const MaxSimLitheCorpus& corpus,
    const float* q_tokens,
    std::size_t n_q,
    std::size_t top_k,
    MaxSimRankStats* out_stats = nullptr,
    bool force_scalar = false
) {
    const std::size_t n_docs = corpus.n_docs();
    MaxSimRankStats stats{};
    stats.n_docs = n_docs;
    if (n_docs == 0u || n_q == 0u || top_k == 0u) {
        if (out_stats != nullptr) *out_stats = stats;
        return {};
    }
    const std::size_t k_eff = (std::min)(top_k, n_docs);

    // 1. Prepare all query tokens once via zero-basis LITHE FWHT-128 (`0.0` AVX-512 vs scalar diff),
    //    and pre-convert `q_tokens` (`[n_q, 128]` f32) ONCE into 64B-aligned `q_f64` for exact dots!
    std::vector<KeyWiQueryPrep24> q_preps(n_q);
    bool any_query_bad = false;
    for (std::size_t qi = 0; qi < n_q; ++qi) {
        prepare_query24(corpus.basis, q_tokens + qi * kHeadDim, q_preps[qi], force_scalar);
        if (q_preps[qi].query_finite == 0u) any_query_bad = true;
    }
    if (any_query_bad) stats.had_fail_closed = true;

    std::vector<detail::AlignedQueryF64> q_f64_buf(n_q);
    double* const q_f64_ptr = q_f64_buf[0].v;
    detail::convert_queries_f32_to_f64(q_tokens, n_q, q_f64_ptr, force_scalar);

    // 2. Precompute exact float64 centroid dot table `centroid_dots[qi * n_centroids + cid]` (once per query).
    const std::size_t nc = corpus.n_centroids;
    const bool has_centroids = (nc > 0u);
    std::vector<double> centroid_dots;
    if (has_centroids) {
        centroid_dots.resize(n_q * nc);
        for (std::size_t qi = 0; qi < n_q; ++qi) {
            const double* qv_f64 = q_f64_ptr + qi * kHeadDim;
            for (std::size_t c = 0; c < nc; ++c) {
                centroid_dots[qi * nc + c] =
                    detail::dot128_f64_preq(qv_f64, corpus.centroids.data() + c * kHeadDim, force_scalar);
            }
        }
    }

    // 3. Schedule documents by descending cheap centroid MaxSim priority so tau_k rises immediately!
    std::vector<std::uint32_t> doc_order(n_docs);
    std::iota(doc_order.begin(), doc_order.end(), 0u);
    if (has_centroids && !any_query_bad) {
        std::vector<double> sched_score(n_docs, 0.0);
        for (std::size_t d = 0; d < n_docs; ++d) {
            const std::uint32_t s = corpus.doc_offsets[d];
            const std::uint32_t e = corpus.doc_offsets[d + 1u];
            if (s >= e) continue;
            double sum = 0.0;
            for (std::size_t qi = 0; qi < n_q; ++qi) {
                const double* cd = centroid_dots.data() + qi * nc;
                double rmax = -std::numeric_limits<double>::infinity();
                for (std::uint32_t t = s; t < e; ++t) {
                    const std::uint16_t cid = corpus.tok_cids[t];
                    const double v = (cid < nc) ? cd[cid] : 0.0;
                    if (v > rmax) rmax = v;
                }
                sum += rmax;
            }
            sched_score[d] = sum;
        }
        std::sort(doc_order.begin(), doc_order.end(), [&](std::uint32_t a, std::uint32_t b) {
            const bool a_fin = std::isfinite(sched_score[a]);
            const bool b_fin = std::isfinite(sched_score[b]);
            if (a_fin != b_fin) return a_fin;
            if (sched_score[a] != sched_score[b]) return sched_score[a] > sched_score[b];
            return a < b;
        });
    }

    // 4. Maintain exact Top-k heap (heap front = WORST doc in Top-k using `detail::doc_beats`).
    // In `std::push_heap`/`pop_heap` with comparator `comp(parent, child)`, the LARGEST element
    // (where `comp` is false for all others) sits at `front()`. Using `doc_beats` puts the WORST
    // Top-k document at `heap.front()`!
    std::vector<MaxSimDocScore> heap;
    heap.reserve(k_eff + 1u);

    std::vector<detail::UnpackedDocToken24> scratch_unpacked;
    std::vector<double> scratch_shat;
    std::vector<double> scratch_ub;
    std::vector<std::uint8_t> scratch_bad;
    std::vector<double> scratch_row_ub;

    for (std::uint32_t did : doc_order) {
        const std::uint32_t s = corpus.doc_offsets[did];
        const std::uint32_t e = corpus.doc_offsets[did + 1u];
        const std::size_t n_doc_toks = static_cast<std::size_t>(e - s);
        const std::size_t doc_pairs = n_q * n_doc_toks;
        stats.total_token_pairs += doc_pairs;

        const bool have_tau = (heap.size() == k_eff) && std::isfinite(heap.front().score);
        const double tau_k = have_tau ? heap.front().score : -std::numeric_limits<double>::infinity();
        const std::uint32_t worst_id = have_tau ? heap.front().doc_id : 0u;

        // Level-1 ultra-cheap coarse centroid + tight exact ||e||_2 Cauchy-Schwarz pre-filter!
        if (have_tau && has_centroids && !any_query_bad && n_doc_toks > 0u &&
            corpus.doc_has_fail_closed[did] == 0u) {
            double coarse_doc_ub = 0.0;
            bool coarse_bad = false;
            for (std::size_t qi = 0; qi < n_q && !coarse_bad; ++qi) {
                const double q_l2_g = static_cast<double>(q_preps[qi].q_l2) * (1.0 + 1e-6);
                const double q_l2_mul = q_l2_g * (1.0 + static_cast<double>(kFp32UlpGuard));
                const double* cd = centroid_dots.data() + qi * nc;
                double r_ub = -std::numeric_limits<double>::infinity();
                for (std::uint32_t t = s; t < e; ++t) {
                    const std::uint16_t cid = corpus.tok_cids[t];
                    const double approx_d = (cid < nc) ? cd[cid] : 0.0;
                    const double xl2 = (cid < nc) ? corpus.centroid_l2s[cid] : 0.0;
                    if (!is_finite_f64(approx_d) || !is_finite_f64(xl2)) {
                        coarse_bad = true;
                        break;
                    }
                    const double e_ub = static_cast<double>(corpus.tok_e_norm_ub[t]);
                    const double u = approx_d + q_l2_mul * e_ub +
                                     static_cast<double>(kFp32UlpGuard) * std::abs(approx_d) +
                                     1e-13 * q_l2_g * xl2 + 1e-12;
                    if (!is_finite_f64(u)) {
                        coarse_bad = true;
                        break;
                    }
                    if (u > r_ub) r_ub = u;
                }
                if (coarse_bad || !is_finite_f64(r_ub)) {
                    coarse_bad = true;
                } else {
                    coarse_doc_ub += r_ub;
                }
            }
            if (!coarse_bad && detail::doc_dominates_can_exit(coarse_doc_ub, tau_k, did, worst_id)) {
                ++stats.n_docs_coarse_exited;
                stats.tokens_pruned += doc_pairs;
                continue;
            }
        }

        // Level-2 KeyWi24 LITHE certified document scorer (pre-doc exit + token incumbent prune + mid-doc exit).
        const MaxSimDocResult d_res = score_maxsim_certified_doc(
            corpus.basis,
            q_tokens,
            q_preps.data(),
            n_q,
            corpus.tokens.data() + static_cast<std::size_t>(s) * kHeadDim,
            corpus.metas.data() + s,
            n_doc_toks,
            has_centroids ? centroid_dots.data() : nullptr,
            nc,
            has_centroids ? (corpus.tok_cids.data() + s) : nullptr,
            has_centroids ? corpus.centroid_l2s.data() : nullptr,
            have_tau,
            tau_k,
            did,
            worst_id,
            force_scalar,
            &scratch_unpacked,
            &scratch_shat,
            &scratch_ub,
            &scratch_bad,
            &scratch_row_ub,
            q_f64_ptr
        );

        if (d_res.had_fail_closed) stats.had_fail_closed = true;
        stats.tokens_evaluated += d_res.tokens_evaluated;
        stats.tokens_pruned += d_res.tokens_pruned;

        if (d_res.early_exited) {
            if (d_res.mid_doc_exited) {
                ++stats.n_docs_mid_exited;
            } else {
                ++stats.n_docs_keywi_exited;
            }
            continue;
        }

        ++stats.n_docs_fully_scored;
        const MaxSimDocScore cand{d_res.score, did};
        if (heap.size() < k_eff) {
            heap.push_back(cand);
            if (heap.size() == k_eff) {
                std::make_heap(heap.begin(), heap.end(), detail::doc_beats);
            }
        } else if (detail::doc_beats(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), detail::doc_beats);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), detail::doc_beats);
        }
    }

    std::sort(heap.begin(), heap.end(), detail::doc_beats);
    if (out_stats != nullptr) *out_stats = stats;
    return heap;
}

// Zero-copy exhaustive exact float64-accumulated MaxSim Top-k over raw 64-bit offsets.
[[nodiscard]] inline std::vector<MaxSimDocScore> rank_topk_maxsim_exhaustive_f64_view(
    const float* q_tokens,
    std::size_t n_q,
    const float* all_tokens,
    const std::uint64_t* doc_offsets,
    std::size_t n_docs,
    std::size_t top_k,
    bool force_scalar = false
) {
    if (n_docs == 0u || n_q == 0u || top_k == 0u) return {};
    const std::size_t k_eff = (std::min)(top_k, n_docs);

    std::vector<MaxSimDocScore> all(n_docs);
    for (std::size_t d = 0; d < n_docs; ++d) {
        const std::size_t s = static_cast<std::size_t>(doc_offsets[d]);
        const std::size_t e = static_cast<std::size_t>(doc_offsets[d + 1u]);
        double total = 0.0;
        if (s < e) {
            for (std::size_t qi = 0; qi < n_q; ++qi) {
                const float* qv = q_tokens + qi * kHeadDim;
                double best_i = dot128_f64(qv, all_tokens + s * kHeadDim, force_scalar);
                for (std::size_t t = s + 1u; t < e; ++t) {
                    const double v = dot128_f64(qv, all_tokens + t * kHeadDim, force_scalar);
                    if (!std::isnan(best_i) && (std::isnan(v) || v > best_i)) {
                        best_i = v;
                    }
                }
                total += best_i;
            }
        }
        all[d] = MaxSimDocScore{total, static_cast<std::uint32_t>(d)};
    }

    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k_eff), all.end(), detail::doc_beats);
    all.resize(k_eff);
    return all;
}

// Zero-copy certified Top-k MaxSim ranking engine over caller-owned buffers (used by C ABI DLL).
// Does NOT copy `doc_tokens` or `doc_metas_17b`; pre-converts `q_tokens` once into 64B-aligned `q_f64`
// and dispatches the AVX-512 8-query register-tiled bounding kernel (`!force_scalar`) with exact `0.0`
// float64 parity vs scalar (`force_scalar == true`) and `100.0%` Top-k identity vs exhaustive f64.
[[nodiscard]] inline std::vector<MaxSimDocScore> rank_topk_maxsim_certified_view(
    const LitheFastBasis24& basis,
    const float* q_tokens,
    std::size_t n_q,
    const float* doc_tokens,
    const std::uint8_t* doc_metas_17b,
    const std::uint64_t* doc_offsets,
    std::size_t n_docs,
    const float* centroids,
    std::size_t n_centroids,
    const std::uint16_t* doc_centroid_ids,
    std::size_t top_k,
    MaxSimRankStats* out_stats = nullptr,
    bool force_scalar = false
) {
    MaxSimRankStats stats{};
    stats.n_docs = n_docs;
    if (n_docs == 0u || n_q == 0u || top_k == 0u) {
        if (out_stats != nullptr) *out_stats = stats;
        return {};
    }
    const std::size_t k_eff = (std::min)(top_k, n_docs);

    // 1. Prepare all query tokens once via zero-basis LITHE FWHT-128 & pre-convert q_tokens -> q_f64.
    std::vector<KeyWiQueryPrep24> q_preps(n_q);
    bool any_query_bad = false;
    for (std::size_t qi = 0; qi < n_q; ++qi) {
        prepare_query24(basis, q_tokens + qi * kHeadDim, q_preps[qi], force_scalar);
        if (q_preps[qi].query_finite == 0u) any_query_bad = true;
    }
    if (any_query_bad) stats.had_fail_closed = true;

    std::vector<detail::AlignedQueryF64> q_f64_buf(n_q);
    double* const q_f64_ptr = q_f64_buf[0].v;
    detail::convert_queries_f32_to_f64(q_tokens, n_q, q_f64_ptr, force_scalar);

    // 2. Precompute centroid norms & exact float64 centroid dot table once per query (if centroids supplied).
    //    Store transposed `centroid_dots_T[cid * n_q_pad + qi]` for single-instruction AVX-512 tile loads
    //    and vectorized scheduling (plus row-major `centroid_dots` when `force_scalar` is active).
    const bool has_centroids = (centroids != nullptr && doc_centroid_ids != nullptr && n_centroids > 0u);
    const std::size_t n_q_pad = (n_q + 7u) & ~std::size_t{7u};
    std::vector<double> centroid_l2s;
    std::vector<double> centroid_dots;
    std::vector<double> centroid_dots_T;
    if (has_centroids) {
        centroid_l2s.resize(n_centroids);
        for (std::size_t c = 0; c < n_centroids; ++c) {
            const float* cv = centroids + c * kHeadDim;
            double sq = 0.0;
            for (int j = 0; j < kHeadDim; ++j) {
                const double v = static_cast<double>(cv[j]);
                sq += v * v;
            }
            centroid_l2s[c] = std::sqrt(sq);
        }
        centroid_dots.resize(n_q * n_centroids);
        centroid_dots_T.assign(n_centroids * n_q_pad, 0.0);
        for (std::size_t qi = 0; qi < n_q; ++qi) {
            const double* qv_f64 = q_f64_ptr + qi * kHeadDim;
            for (std::size_t c = 0; c < n_centroids; ++c) {
                const double d = detail::dot128_f64_preq(qv_f64, centroids + c * kHeadDim, force_scalar);
                centroid_dots[qi * n_centroids + c] = d;
                centroid_dots_T[c * n_q_pad + qi] = d;
            }
        }
    }

    // 3. Schedule documents by descending cheap centroid MaxSim priority so tau_k rises immediately!
    std::vector<std::uint32_t> doc_order(n_docs);
    std::iota(doc_order.begin(), doc_order.end(), 0u);
    if (has_centroids && !any_query_bad) {
        std::vector<double> sched_score(n_docs, 0.0);
        for (std::size_t d = 0; d < n_docs; ++d) {
            const std::size_t s = static_cast<std::size_t>(doc_offsets[d]);
            const std::size_t e = static_cast<std::size_t>(doc_offsets[d + 1u]);
            if (s >= e) continue;
            double sum = 0.0;
#if EZ_LATTICE_MAXSIM_V2_HAS_AVX512
            if (!force_scalar) {
                const __m512d vneg_inf = _mm512_set1_pd(-std::numeric_limits<double>::infinity());
                const __m512d vzero = _mm512_setzero_pd();
                for (std::size_t q0 = 0; q0 < n_q; q0 += 8u) {
                    const std::size_t q_cnt = (std::min)(std::size_t{8u}, n_q - q0);
                    __m512d vmax = vneg_inf;
                    for (std::size_t t = s; t < e; ++t) {
                        const std::uint16_t cid = doc_centroid_ids[t];
                        const __m512d v = (cid < n_centroids)
                                              ? _mm512_loadu_pd(centroid_dots_T.data() + static_cast<std::size_t>(cid) * n_q_pad + q0)
                                              : vzero;
                        vmax = _mm512_max_pd(v, vmax);
                    }
                    alignas(64) double rmax_arr[8];
                    _mm512_store_pd(rmax_arr, vmax);
                    for (std::size_t k = 0; k < q_cnt; ++k) {
                        sum += rmax_arr[k];
                    }
                }
            } else
#endif
            {
                for (std::size_t qi = 0; qi < n_q; ++qi) {
                    const double* cd = centroid_dots.data() + qi * n_centroids;
                    double rmax = -std::numeric_limits<double>::infinity();
                    for (std::size_t t = s; t < e; ++t) {
                        const std::uint16_t cid = doc_centroid_ids[t];
                        const double v = (cid < n_centroids) ? cd[cid] : 0.0;
                        if (v > rmax) rmax = v;
                    }
                    sum += rmax;
                }
            }
            sched_score[d] = sum;
        }
        std::sort(doc_order.begin(), doc_order.end(), [&](std::uint32_t a, std::uint32_t b) {
            const bool a_fin = std::isfinite(sched_score[a]);
            const bool b_fin = std::isfinite(sched_score[b]);
            if (a_fin != b_fin) return a_fin;
            if (sched_score[a] != sched_score[b]) return sched_score[a] > sched_score[b];
            return a < b;
        });
    }

    // 4. Exact Top-k heap (front = worst doc in Top-k under `detail::doc_beats`).
    std::vector<MaxSimDocScore> heap;
    heap.reserve(k_eff + 1u);

    std::vector<detail::UnpackedDocToken24> scratch_unpacked;
    std::vector<double> scratch_shat;
    std::vector<double> scratch_ub;
    std::vector<std::uint8_t> scratch_bad;
    std::vector<double> scratch_row_ub;

    for (std::uint32_t did : doc_order) {
        const std::size_t s = static_cast<std::size_t>(doc_offsets[did]);
        const std::size_t e = static_cast<std::size_t>(doc_offsets[did + 1u]);
        const std::size_t n_doc_toks = e - s;
        const std::size_t doc_pairs = n_q * n_doc_toks;
        stats.total_token_pairs += doc_pairs;

        const bool have_tau = (heap.size() == k_eff) && std::isfinite(heap.front().score);
        const double tau_k = have_tau ? heap.front().score : -std::numeric_limits<double>::infinity();
        const std::uint32_t worst_id = have_tau ? heap.front().doc_id : 0u;

        // Certified document scorer (register-pinned AVX-512 8-query tiled KeyWi24 pre-doc exit
        // + per-token incumbent pruning + progressive mid-doc exit, zero full-vector reads on exit).
        const MaxSimDocResult d_res = score_maxsim_certified_doc_bytes(
            basis,
            q_tokens,
            q_f64_ptr,
            q_preps.data(),
            n_q,
            doc_tokens + s * kHeadDim,
            doc_metas_17b + s * static_cast<std::size_t>(kMetaBytes24),
            n_doc_toks,
            has_centroids ? centroid_dots.data() : nullptr,
            n_centroids,
            has_centroids ? (doc_centroid_ids + s) : nullptr,
            has_centroids ? centroid_l2s.data() : nullptr,
            have_tau,
            tau_k,
            did,
            worst_id,
            force_scalar,
            scratch_unpacked,
            scratch_shat,
            scratch_ub,
            scratch_bad,
            scratch_row_ub,
            has_centroids ? centroid_dots_T.data() : nullptr,
            n_q_pad
        );

        if (d_res.had_fail_closed) stats.had_fail_closed = true;
        stats.tokens_evaluated += d_res.tokens_evaluated;
        stats.tokens_pruned += d_res.tokens_pruned;

        if (d_res.early_exited) {
            if (d_res.mid_doc_exited) {
                ++stats.n_docs_mid_exited;
            } else {
                ++stats.n_docs_keywi_exited;
            }
            continue;
        }

        ++stats.n_docs_fully_scored;
        const MaxSimDocScore cand{d_res.score, did};
        if (heap.size() < k_eff) {
            heap.push_back(cand);
            if (heap.size() == k_eff) {
                std::make_heap(heap.begin(), heap.end(), detail::doc_beats);
            }
        } else if (detail::doc_beats(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), detail::doc_beats);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), detail::doc_beats);
        }
    }

    std::sort(heap.begin(), heap.end(), detail::doc_beats);
    if (out_stats != nullptr) *out_stats = stats;
    return heap;
}

}  // namespace ez_lattice::maxsim_v2

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma float_control(pop)
#endif
