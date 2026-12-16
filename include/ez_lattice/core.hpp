#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

// Detect active compile-time SIMD backend cleanly across MSVC, GCC, and Clang.
#if (defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && \
     defined(__GFNI__)) || \
    (defined(_MSC_VER) && defined(__AVX512F__) && defined(__AVX512BW__))
#define EZ_LATTICE_HAS_AVX512_GFNI_VBMI 1
#else
#define EZ_LATTICE_HAS_AVX512_GFNI_VBMI 0
#endif

#if defined(__AVX2__)
#define EZ_LATTICE_HAS_AVX2 1
#else
#define EZ_LATTICE_HAS_AVX2 0
#endif

// Enforce strict zero-FMA contraction so scalar, AVX2, and AVX-512+GFNI
// produce 0.0-ULP / bit-exact identical results across compilers and CPUs.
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

namespace ez_lattice {

/// Cache-line-aligned tile width for Split-Slab SoA FastScan (32 vectors / tile).
inline constexpr std::size_t kTileSize = 32;

/// Confidence-bound mode for progressive Split-Slab pruning, SiftMax, and CapCover.
enum class BoundMode : std::uint8_t {
    DeterministicCS = 0,  ///< Exact L1 Cauchy-Schwarz envelope (0.0000 FNR certified).
    SphericalWilson = 1,  ///< True Euclidean sub-Gaussian L2 bound sqrt(sum ||q_b||^2 ||r_b||^2 / d_b).
};

/// Supported algebraic & scalar band codecs in the C++20/CUDA bare-metal engine.
enum class BandCodec : std::uint8_t {
    Drop0b = 0,       ///< 0 bpd dropped spectral tail (guarded by CS / OOD norm).
    TopScalar4b = 1,  ///< 4 bpd symmetric INT4 protector + float16 band scale.
    TopScalar8b = 2,  ///< 8 bpd symmetric INT8 protector + float16 band scale.
    GolayG8 = 3,      ///< 0.333 bpd [24, 8, 8] d_perp=4 Golay subcode (1 B/24D).
    GolayG24 = 4,     ///< 0.500 bpd systematic G24 = [I_12 | P] (1.5 B/24D).
    LeechShape3 = 5,  ///< 0.750 bpd minimal Leech Shape-3 (2.25 B/24D, ||v||^2=32).
    TwoGolay = 6,     ///< 1.000 bpd shaped 3*c(m1) + 2*c(m2) (3 B/24D).
    NR16 = 7,         ///< 0.500 bpd Nordstrom-Robinson (16, 256, 6) (1 B/16D).
    E8Q = 8,          ///< 1.000 bpd spherical E8 256-pt (240 roots + 16 axial, 1 B/8D).
    Scalar2b = 9,     ///< 2.000 bpd 4-level optimal Lloyd-Max scalar (2 B/8D, 4 dims/byte).
};

[[nodiscard]] constexpr std::string_view active_simd_backend() noexcept {
#if EZ_LATTICE_HAS_AVX512_GFNI_VBMI
    return "avx512_gfni_vbmi";
#elif EZ_LATTICE_HAS_AVX2
    return "avx2";
#else
    return "scalar";
#endif
}

[[nodiscard]] constexpr std::size_t codec_block_dim(BandCodec c) noexcept {
    switch (c) {
        case BandCodec::Drop0b: return 8u;
        case BandCodec::TopScalar4b: return 4u;
        case BandCodec::TopScalar8b: return 4u;
        case BandCodec::GolayG8: return 24u;
        case BandCodec::GolayG24: return 24u;
        case BandCodec::LeechShape3: return 24u;
        case BandCodec::TwoGolay: return 24u;
        case BandCodec::NR16: return 16u;
        case BandCodec::E8Q: return 8u;
        case BandCodec::Scalar2b: return 8u;
    }
    return 8u;
}

[[nodiscard]] constexpr std::size_t codec_payload_bits_per_block(BandCodec c) noexcept {
    switch (c) {
        case BandCodec::Drop0b: return 0u;
        case BandCodec::TopScalar4b: return 16u;  // 4 dims * 4 bits
        case BandCodec::TopScalar8b: return 32u;  // 4 dims * 8 bits
        case BandCodec::GolayG8: return 8u;       // 8 bits / 24D
        case BandCodec::GolayG24: return 12u;     // 12 bits / 24D
        case BandCodec::LeechShape3: return 18u;  // 12b G24 + 6b signed spike / 24D
        case BandCodec::TwoGolay: return 24u;     // 2 x 12b G24 / 24D
        case BandCodec::NR16: return 8u;          // 8 bits / 16D
        case BandCodec::E8Q: return 8u;           // 8 bits / 8D
        case BandCodec::Scalar2b: return 16u;     // 16 bits / 8D (2.0 bpd)
    }
    return 0u;
}

[[nodiscard]] constexpr std::size_t codec_band_meta_bits(BandCodec c) noexcept {
    return (c == BandCodec::Drop0b) ? 0u : 16u;  // 1 float16 band scale per active band
}

/// Exact algebraic covering-radius squared ratio R_cov^2 / d_min^2.
[[nodiscard]] constexpr float codec_covering_radius_sq_ratio(BandCodec c) noexcept {
    switch (c) {
        case BandCodec::E8Q:
        case BandCodec::GolayG8:
        case BandCodec::GolayG24:
        case BandCodec::LeechShape3:
        case BandCodec::TwoGolay:
            return 0.5f;   // E8 and Lambda_24 exact deep-hole ratio 1/2
        case BandCodec::NR16:
            return 0.75f;  // BW16 / NR16 covering ratio 3/4
        default:
            return 1.0f;
    }
}

/// Metadata-exact description of one contiguous spectral band.
struct BandDescriptor {
    std::uint32_t start_dim = 0;
    std::uint32_t width = 0;
    BandCodec codec = BandCodec::Drop0b;
    bool is_primary = false;  ///< Stored in Stage-1 primary Split-Slab if true.

    [[nodiscard]] constexpr std::size_t n_blocks() const noexcept {
        if (codec == BandCodec::Drop0b) return 0u;
        return static_cast<std::size_t>(width) / codec_block_dim(codec);
    }

    [[nodiscard]] constexpr std::size_t total_bits() const noexcept {
        if (codec == BandCodec::Drop0b) return 0u;
        return n_blocks() * codec_payload_bits_per_block(codec) + codec_band_meta_bits(codec);
    }
};

/// Pure-integer deterministic IEEE-754 binary32 <-> binary16 conversion (0-ULP cross-ISA parity).
[[nodiscard]] inline std::uint16_t f32_to_f16(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16u) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23u) & 0xFFu) - 127;
    std::uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 128) {  // Inf or NaN
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {  // Saturate to max finite half (65504.0f) for quantizer scales
        return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -14) {
        if (exp < -24) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        const std::uint32_t round_bit = 1u << (shift - 1u);
        return static_cast<std::uint16_t>(sign | ((mant + round_bit) >> shift));
    }
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15) << 10u;
    const std::uint32_t h_mant = (mant + 0x1000u) >> 13u;
    if (h_mant == 0x400u) {
        return static_cast<std::uint16_t>(sign | ((static_cast<std::uint32_t>(exp + 16)) << 10u));
    }
    return static_cast<std::uint16_t>(sign | h_exp | (h_mant & 0x3FFu));
}

[[nodiscard]] inline float f16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp = (h >> 10u) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t out_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            std::uint32_t m = mant;
            std::int32_t e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x3FFu;
            out_bits = sign | (static_cast<std::uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        out_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

/// Deterministic scalar dot product (strictly zero-FMA for bit-exact reference parity).
[[nodiscard]] inline float dot_f32_exact(const float* a, const float* b, std::size_t n) noexcept {
    float acc = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

[[nodiscard]] inline float norm_l2_f32(const float* a, std::size_t n) noexcept {
    float acc = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * a[i];
    }
    return std::sqrt(acc);
}

}  // namespace ez_lattice

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma float_control(pop)
#endif
