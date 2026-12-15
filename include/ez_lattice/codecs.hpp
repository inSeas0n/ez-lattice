#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ez_lattice/core.hpp"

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

namespace detail {

// Systematic [24, 8, 8] d_perp = 4 Golay subcode & extended Golay G24 = [I_12 | P]
inline constexpr std::uint32_t kG8SysRows[8] = {
    0xBBF801u, 0x7DD902u, 0x8A5A04u, 0x891708u,
    0x615510u, 0x5FBC20u, 0x0BB240u, 0x0FC880u,
};

alignas(64) inline constexpr std::uint64_t kGfniG8Sextet[4] = {
    0x0102040810200000ULL,
    0x40801A4C38A70000ULL,
    0x7F6197E3FBE50000ULL,
    0xA2EF2313320D0000ULL,
};

inline constexpr std::uint32_t kG24SysRows[12] = {
    0x45F001u, 0x1E7002u, 0xD2B004u, 0x793008u,
    0x379010u, 0x6AD020u, 0xAD5040u, 0x9DA080u,
    0xA6E100u, 0xCB6200u, 0xF1C400u, 0xFE0800u,
};

inline constexpr std::uint8_t kG24Pivots[12] = {
    0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16,
};
inline constexpr std::uint8_t kG24NonPivots[12] = {
    7, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23,
};

alignas(64) inline constexpr std::uint64_t kGfniG24SextetLo[4] = {
    0x0102040810200000ULL,
    0x4080000000000000ULL,
    0x7F8F63B5D9360000ULL,
    0xD3EA9E782DC40000ULL,
};
alignas(64) inline constexpr std::uint64_t kGfniG24SextetHiA[4] = {
    0x0000000000000000ULL,
    0x0000010204080000ULL,
    0x00030705060B0000ULL,
    0x090A0C0D0E0F0000ULL,
};
alignas(64) inline constexpr std::uint64_t kGfniG24SextetHiB[4] = {
    0x0000000000000000ULL,
    0x0000102040800000ULL,
    0x0030705060B00000ULL,
    0x90A0C0D0E0F00000ULL,
};

alignas(64) inline constexpr std::uint8_t kH6Words[64][6] = {
    {0, 0, 0, 0, 0, 0}, {0, 0, 1, 2, 2, 1}, {0, 0, 2, 3, 3, 2}, {0, 0, 3, 1, 1, 3},
    {1, 3, 0, 0, 1, 3}, {1, 3, 1, 2, 3, 2}, {1, 3, 2, 3, 2, 1}, {1, 3, 3, 1, 0, 0},
    {2, 1, 0, 0, 2, 1}, {2, 1, 1, 2, 0, 0}, {2, 1, 2, 3, 1, 3}, {2, 1, 3, 1, 3, 2},
    {3, 2, 0, 0, 3, 2}, {3, 2, 1, 2, 1, 3}, {3, 2, 2, 3, 0, 0}, {3, 2, 3, 1, 2, 1},
    {0, 1, 0, 2, 1, 2}, {0, 1, 1, 0, 3, 3}, {0, 1, 2, 1, 2, 0}, {0, 1, 3, 3, 0, 1},
    {1, 2, 0, 2, 0, 1}, {1, 2, 1, 0, 2, 0}, {1, 2, 2, 1, 3, 3}, {1, 2, 3, 3, 1, 2},
    {2, 0, 0, 2, 3, 3}, {2, 0, 1, 0, 1, 2}, {2, 0, 2, 1, 0, 1}, {2, 0, 3, 3, 2, 0},
    {3, 3, 0, 2, 2, 0}, {3, 3, 1, 0, 0, 1}, {3, 3, 2, 1, 1, 2}, {3, 3, 3, 3, 3, 3},
    {0, 2, 0, 3, 2, 3}, {0, 2, 1, 1, 0, 2}, {0, 2, 2, 0, 1, 1}, {0, 2, 3, 2, 3, 0},
    {1, 1, 0, 3, 3, 0}, {1, 1, 1, 1, 1, 1}, {1, 1, 2, 0, 0, 2}, {1, 1, 3, 2, 2, 3},
    {2, 3, 0, 3, 0, 2}, {2, 3, 1, 1, 2, 3}, {2, 3, 2, 0, 3, 0}, {2, 3, 3, 2, 1, 1},
    {3, 0, 0, 3, 1, 1}, {3, 0, 1, 1, 3, 0}, {3, 0, 2, 0, 2, 3}, {3, 0, 3, 2, 0, 2},
    {0, 3, 0, 1, 3, 1}, {0, 3, 1, 3, 1, 0}, {0, 3, 2, 2, 0, 3}, {0, 3, 3, 0, 2, 2},
    {1, 0, 0, 1, 2, 2}, {1, 0, 1, 3, 0, 3}, {1, 0, 2, 2, 1, 0}, {1, 0, 3, 0, 3, 1},
    {2, 2, 0, 1, 1, 0}, {2, 2, 1, 3, 3, 1}, {2, 2, 2, 2, 2, 2}, {2, 2, 3, 0, 0, 3},
    {3, 1, 0, 1, 0, 3}, {3, 1, 1, 3, 2, 2}, {3, 1, 2, 2, 3, 1}, {3, 1, 3, 0, 1, 0},
};

alignas(64) inline constexpr std::uint8_t kMogColMasks[2][8] = {
    {0, 15, 12, 3, 10, 5, 6, 9},
    {14, 1, 2, 13, 4, 11, 8, 7},
};

// Exact Z4-octacode O_8 generator matrix -> Nordstrom-Robinson (16, 256, 6)
inline constexpr std::uint8_t kOctacodeGen[4][8] = {
    {1, 0, 0, 0, 3, 1, 2, 1},
    {0, 1, 0, 0, 1, 2, 3, 1},
    {0, 0, 1, 0, 3, 3, 3, 2},
    {0, 0, 0, 1, 2, 3, 1, 1},
};

[[nodiscard]] inline std::uint32_t popcount24(std::uint32_t x) noexcept {
    x &= 0xFFFFFFu;
    std::uint32_t c = 0;
    while (x) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

/// Scalar reference for x86 GFNI `vgf2p8affineqb` on a single byte `x` with 64-bit matrix `A`.
[[nodiscard]] inline std::uint8_t gfni_affine_byte_scalar(
    std::uint8_t x,
    std::uint64_t mat) noexcept {
    std::uint8_t out = 0;
    for (int i = 0; i < 8; ++i) {
        const std::uint8_t row = static_cast<std::uint8_t>((mat >> ((7 - i) * 8)) & 0xFFu);
        std::uint8_t v = static_cast<std::uint8_t>(x & row);
        v ^= static_cast<std::uint8_t>(v >> 4u);
        v ^= static_cast<std::uint8_t>(v >> 2u);
        v ^= static_cast<std::uint8_t>(v >> 1u);
        out |= static_cast<std::uint8_t>((v & 1u) << i);
    }
    return out;
}

}  // namespace detail

/// Thread-safe singleton algebraic tables generated in <0.2 ms (zero static float files).
struct AlgebraicTables {
    alignas(64) std::array<std::uint32_t, 256> g8_bits{};
    alignas(64) std::array<std::array<float, 24>, 256> g8_pm{};
    alignas(64) std::array<std::uint32_t, 4096> g24_bits{};
    alignas(64) std::array<std::uint8_t, 4096> g24_wt{};
    alignas(64) std::array<std::uint16_t, 256> nr16_bits{};
    alignas(64) std::array<std::array<float, 16>, 256> nr16_pm{};
    alignas(64) std::array<std::array<float, 8>, 256> e8_pts{};

    AlgebraicTables() noexcept {
        // 1. Golay [24, 8, 8]
        for (std::size_t m = 0; m < 256u; ++m) {
            std::uint32_t cw = 0;
            for (std::size_t r = 0; r < 8u; ++r) {
                if ((m >> r) & 1u) cw ^= detail::kG8SysRows[r];
            }
            g8_bits[m] = cw;
            for (std::size_t j = 0; j < 24u; ++j) {
                g8_pm[m][j] = ((cw >> j) & 1u) ? -1.0f : 1.0f;
            }
        }
        // 2. Golay G24 = [I_12 | P]
        for (std::size_t m = 0; m < 4096u; ++m) {
            std::uint32_t cw = 0;
            for (std::size_t r = 0; r < 12u; ++r) {
                if ((m >> r) & 1u) cw ^= detail::kG24SysRows[r];
            }
            g24_bits[m] = cw;
            g24_wt[m] = static_cast<std::uint8_t>(detail::popcount24(cw));
        }
        // 3. Nordstrom-Robinson (16, 256, 6) via Z4-octacode Gray image
        constexpr std::uint8_t kGray[4][2] = {{0, 0}, {0, 1}, {1, 1}, {1, 0}};
        std::size_t idx = 0;
        for (int u0 = 0; u0 < 4; ++u0) {
            for (int u1 = 0; u1 < 4; ++u1) {
                for (int u2 = 0; u2 < 4; ++u2) {
                    for (int u3 = 0; u3 < 4; ++u3) {
                        std::uint16_t mask = 0;
                        for (int col = 0; col < 8; ++col) {
                            const int sym = (u0 * detail::kOctacodeGen[0][col] +
                                             u1 * detail::kOctacodeGen[1][col] +
                                             u2 * detail::kOctacodeGen[2][col] +
                                             u3 * detail::kOctacodeGen[3][col]) & 3;
                            const std::uint8_t b0 = kGray[sym][0];
                            const std::uint8_t b1 = kGray[sym][1];
                            if (b0) mask |= static_cast<std::uint16_t>(1u << (2 * col));
                            if (b1) mask |= static_cast<std::uint16_t>(1u << (2 * col + 1));
                            nr16_pm[idx][2 * col] = b0 ? -1.0f : 1.0f;
                            nr16_pm[idx][2 * col + 1] = b1 ? -1.0f : 1.0f;
                        }
                        nr16_bits[idx] = mask;
                        ++idx;
                    }
                }
            }
        }
        // 4. E8 Spherical 256-point codebook (240 roots + 16 axial on sqrt(2) S^7)
        std::size_t ei = 0;
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (float si : {-1.0f, 1.0f}) {
                    for (float sj : {-1.0f, 1.0f}) {
                        e8_pts[ei].fill(0.0f);
                        e8_pts[ei][static_cast<std::size_t>(i)] = si;
                        e8_pts[ei][static_cast<std::size_t>(j)] = sj;
                        ++ei;
                    }
                }
            }
        }
        for (std::uint32_t mask = 0; mask < 256u; ++mask) {
            if ((detail::popcount24(mask) & 1u) == 0u) {
                for (int k = 0; k < 8; ++k) {
                    e8_pts[ei][static_cast<std::size_t>(k)] = ((mask >> k) & 1u) ? -0.5f : 0.5f;
                }
                ++ei;
            }
        }
        const float s2 = std::sqrt(2.0f);
        for (int i = 0; i < 8; ++i) {
            for (float sgn : {-s2, s2}) {
                e8_pts[ei].fill(0.0f);
                e8_pts[ei][static_cast<std::size_t>(i)] = sgn;
                ++ei;
            }
        }
    }
};

[[nodiscard]] inline const AlgebraicTables& algebraic_tables() noexcept {
    static const AlgebraicTables kTables{};
    return kTables;
}

// ============================================================================
// 1. Exact Algebraic Block Encoders (Scalar Reference, Bit-Exact with Python)
// ============================================================================

[[nodiscard]] inline std::uint8_t encode_e8q_block(const float x[8]) noexcept {
    const auto& tb = algebraic_tables();
    float best = -1e30f;
    std::uint8_t best_m = 0;
    for (std::size_t m = 0; m < 256u; ++m) {
        const auto& p = tb.e8_pts[m];
        float d = 0.0f;
        for (std::size_t j = 0; j < 8u; ++j) d += x[j] * p[j];
        if (d > best) {
            best = d;
            best_m = static_cast<std::uint8_t>(m);
        }
    }
    return best_m;
}

[[nodiscard]] inline std::uint8_t encode_nr16_block(const float x[16]) noexcept {
    const auto& tb = algebraic_tables();
    float best = -1e30f;
    std::uint8_t best_m = 0;
    for (std::size_t m = 0; m < 256u; ++m) {
        const auto& c = tb.nr16_pm[m];
        float d = 0.0f;
        for (std::size_t j = 0; j < 16u; ++j) d += x[j] * c[j];
        if (d > best) {
            best = d;
            best_m = static_cast<std::uint8_t>(m);
        }
    }
    return best_m;
}

[[nodiscard]] inline std::uint8_t encode_g8_block(const float x[24]) noexcept {
    const auto& tb = algebraic_tables();
    float best = -1e30f;
    std::uint8_t best_m = 0;
    for (std::size_t m = 0; m < 256u; ++m) {
        const auto& c = tb.g8_pm[m];
        float d = 0.0f;
        for (std::size_t j = 0; j < 24u; ++j) d += x[j] * c[j];
        if (d > best) {
            best = d;
            best_m = static_cast<std::uint8_t>(m);
        }
    }
    return best_m;
}

/// Exact O(128 * 6) Curtis MOG Hexacode H6 encoder for systematic G24 = [I_12 | P].
[[nodiscard]] inline std::uint16_t encode_g24_block(
    const float x_sys[24],
    float* out_dot = nullptr) noexcept {
    float xm[24];
    for (int k = 0; k < 12; ++k) {
        xm[detail::kG24Pivots[k]] = x_sys[k];
        xm[detail::kG24NonPivots[k]] = x_sys[12 + k];
    }
    float best_score = -1e30f;
    int best_p = 0;
    int best_wi = 0;
    std::uint8_t best_tb[6] = {};

    for (int p = 0; p < 2; ++p) {
        float val[6][4][2];
        for (int c = 0; c < 6; ++c) {
            const float x0 = xm[4 * c + 0];
            const float x1 = xm[4 * c + 1];
            const float x2 = xm[4 * c + 2];
            const float x3 = xm[4 * c + 3];
            for (int s = 0; s < 4; ++s) {
                for (int tb = 0; tb < 2; ++tb) {
                    const std::uint8_t m = detail::kMogColMasks[p][s * 2 + tb];
                    val[c][s][tb] = ((m & 1u) ? -x0 : x0) + ((m & 2u) ? -x1 : x1) +
                                    ((m & 4u) ? -x2 : x2) + ((m & 8u) ? -x3 : x3);
                }
            }
        }
        for (int wi = 0; wi < 64; ++wi) {
            float sum = 0.0f;
            int par = 0;
            float min_pen = 1e30f;
            int min_c = 0;
            std::uint8_t tbs[6];
            for (int c = 0; c < 6; ++c) {
                const int s = detail::kH6Words[wi][c];
                const float v0 = val[c][s][0];
                const float v1 = val[c][s][1];
                if (v1 > v0) {
                    sum += v1;
                    tbs[c] = 1;
                    par ^= 1;
                    const float pen = v1 - v0;
                    if (pen < min_pen) {
                        min_pen = pen;
                        min_c = c;
                    }
                } else {
                    sum += v0;
                    tbs[c] = 0;
                    const float pen = v0 - v1;
                    if (pen < min_pen) {
                        min_pen = pen;
                        min_c = c;
                    }
                }
            }
            if (par != p) {
                sum -= min_pen;
                tbs[min_c] ^= 1u;
            }
            if (sum > best_score) {
                best_score = sum;
                best_p = p;
                best_wi = wi;
                std::memcpy(best_tb, tbs, 6);
            }
        }
    }

    std::uint32_t cw_mog = 0;
    for (int c = 0; c < 6; ++c) {
        const int s = detail::kH6Words[best_wi][c];
        cw_mog |= static_cast<std::uint32_t>(
                      detail::kMogColMasks[best_p][s * 2 + best_tb[c]])
                  << (4 * c);
    }
    std::uint16_t m_sys = 0;
    for (int k = 0; k < 12; ++k) {
        m_sys |= static_cast<std::uint16_t>(((cw_mog >> detail::kG24Pivots[k]) & 1u) << k);
    }
    if (out_dot) *out_dot = best_score;
    return m_sys;
}

/// Minimal Leech Shape-3 encoder: v = c(m) - 4*c(m)_k*e_k (||v||^2 = 32).
[[nodiscard]] inline std::pair<std::uint16_t, std::uint8_t> encode_leech_shape3_block(
    const float x_sys[24]) noexcept {
    int topk[6] = {0, 1, 2, 3, 4, 5};
    float topv[6] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    for (int i = 0; i < 24; ++i) {
        const float ax = std::fabs(x_sys[i]);
        for (int t = 0; t < 6; ++t) {
            if (ax > topv[t]) {
                for (int s = 5; s > t; --s) {
                    topv[s] = topv[s - 1];
                    topk[s] = topk[s - 1];
                }
                topv[t] = ax;
                topk[t] = i;
                break;
            }
        }
    }
    float best_sc = -1e30f;
    std::uint16_t best_m = 0;
    int best_k = 0;
    float xmod[24];
    std::memcpy(xmod, x_sys, sizeof(xmod));
    for (int t = 0; t < 6; ++t) {
        const int k = topk[t];
        const float orig = xmod[k];
        xmod[k] = -3.0f * orig;
        float sc = 0.0f;
        const std::uint16_t m = encode_g24_block(xmod, &sc);
        xmod[k] = orig;
        if (sc > best_sc) {
            best_sc = sc;
            best_m = m;
            best_k = k;
        }
    }
    const std::uint32_t cw = algebraic_tables().g24_bits[best_m];
    const std::uint8_t sbit = static_cast<std::uint8_t>((cw >> best_k) & 1u);
    return {best_m, static_cast<std::uint8_t>(best_k | (sbit << 5))};
}

/// Shaped 2xGolay encoder: v = 3*c(m1) + 2*c(m2).
[[nodiscard]] inline std::pair<std::uint16_t, std::uint16_t> encode_twogolay_block(
    const float x_sys[24]) noexcept {
    const auto& tb = algebraic_tables();
    const float nrm = norm_l2_f32(x_sys, 24u);
    const float alpha = (std::sqrt(78.0f) / 0.826f) / std::max(nrm, 1e-8f);
    std::uint16_t m1 = encode_g24_block(x_sys);
    std::uint16_t m2 = 0;
    float r[24];
    for (int it = 0; it < 2; ++it) {
        const std::uint32_t cw1 = tb.g24_bits[m1];
        for (int j = 0; j < 24; ++j) {
            const float c1 = ((cw1 >> j) & 1u) ? -1.0f : 1.0f;
            r[j] = 2.0f * alpha * x_sys[j] - 3.0f * c1;
        }
        m2 = encode_g24_block(r);
        if (it == 0) {
            const std::uint32_t cw2 = tb.g24_bits[m2];
            for (int j = 0; j < 24; ++j) {
                const float c2 = ((cw2 >> j) & 1u) ? -1.0f : 1.0f;
                r[j] = alpha * x_sys[j] - c2;
            }
            m1 = encode_g24_block(r);
        }
    }
    return {m1, m2};
}

// ============================================================================
// 2. Query LUT Builders (Quantized Integer LUTs for 0-Mismatch Cross-ISA Parity)
// ============================================================================

/// Quantized 64-entry int8 sextet LUT for one 24D Golay block (4 sextets x 64 entries = 256 B).
struct GolaySextetLut {
    alignas(64) std::int8_t lut[4][64];
    float dequant_scale = 1.0f;  ///< Multiply integer accumulator by this to get float dot.
};

/// Build quantized 64-entry int8 sextet LUT for a 24D query slice `q[24]`.
inline void build_golay_sextet_lut(const float q[24], GolaySextetLut& out) noexcept {
    float max_abs = 1e-8f;
    float raw[4][64];
    for (int s = 0; s < 4; ++s) {
        for (int pat = 0; pat < 64; ++pat) {
            float acc = 0.0f;
            for (int b = 0; b < 6; ++b) {
                const float qv = q[s * 6 + b];
                acc += ((pat >> b) & 1) ? -qv : qv;
            }
            raw[s][pat] = acc;
            const float a = std::fabs(acc);
            if (a > max_abs) max_abs = a;
        }
    }
    const float inv = 127.0f / max_abs;
    out.dequant_scale = max_abs / 127.0f;
    for (int s = 0; s < 4; ++s) {
        for (int pat = 0; pat < 64; ++pat) {
            const int qi = static_cast<int>(std::lrintf(raw[s][pat] * inv));
            out.lut[s][pat] = static_cast<std::int8_t>(std::clamp(qi, -127, 127));
        }
    }
}

/// Quantized 256-entry int16 LUT for one 8D E8Q or 16D NR16 block (512 B).
struct ByteCodebookLut16 {
    alignas(64) std::int16_t lut[256];
    float dequant_scale = 1.0f;
};

inline void build_e8q_lut16(const float q[8], ByteCodebookLut16& out) noexcept {
    const auto& tb = algebraic_tables();
    float raw[256];
    float max_abs = 1e-8f;
    for (std::size_t m = 0; m < 256u; ++m) {
        float acc = 0.0f;
        for (std::size_t j = 0; j < 8u; ++j) acc += q[j] * tb.e8_pts[m][j];
        raw[m] = acc;
        const float a = std::fabs(acc);
        if (a > max_abs) max_abs = a;
    }
    const float inv = 16383.0f / max_abs;
    out.dequant_scale = max_abs / 16383.0f;
    for (std::size_t m = 0; m < 256u; ++m) {
        const int qi = static_cast<int>(std::lrintf(raw[m] * inv));
        out.lut[m] = static_cast<std::int16_t>(std::clamp(qi, -16383, 16383));
    }
}

inline void build_nr16_lut16(const float q[16], ByteCodebookLut16& out) noexcept {
    const auto& tb = algebraic_tables();
    float raw[256];
    float max_abs = 1e-8f;
    for (std::size_t m = 0; m < 256u; ++m) {
        float acc = 0.0f;
        for (std::size_t j = 0; j < 16u; ++j) acc += q[j] * tb.nr16_pm[m][j];
        raw[m] = acc;
        const float a = std::fabs(acc);
        if (a > max_abs) max_abs = a;
    }
    const float inv = 16383.0f / max_abs;
    out.dequant_scale = max_abs / 16383.0f;
    for (std::size_t m = 0; m < 256u; ++m) {
        const int qi = static_cast<int>(std::lrintf(raw[m] * inv));
        out.lut[m] = static_cast<std::int16_t>(std::clamp(qi, -16383, 16383));
    }
}

// ============================================================================
// 3. Bit-Exact Cross-ISA FastScan Kernels (Scalar == AVX2 == AVX-512+GFNI+VBMI)
// ============================================================================

/// Score 32 vectors of one 24D Golay-[24,8,8] block using GFNI+VBMI (or exact scalar/AVX2).
/// Produces bit-exact identical int32 outputs across ALL ISAs!
inline void score_g8_block_tile32_scalar(
    const std::uint8_t codes[32],
    const GolaySextetLut& lut,
    std::int32_t out_acc[32]) noexcept {
    for (int v = 0; v < 32; ++v) {
        const std::uint8_t m = codes[v];
        const std::uint8_t s0 = static_cast<std::uint8_t>(m & 0x3Fu);
        const std::uint8_t s1 = static_cast<std::uint8_t>(
            detail::gfni_affine_byte_scalar(m, detail::kGfniG8Sextet[1]) & 0x3Fu);
        const std::uint8_t s2 = static_cast<std::uint8_t>(
            detail::gfni_affine_byte_scalar(m, detail::kGfniG8Sextet[2]) & 0x3Fu);
        const std::uint8_t s3 = static_cast<std::uint8_t>(
            detail::gfni_affine_byte_scalar(m, detail::kGfniG8Sextet[3]) & 0x3Fu);
        out_acc[v] = static_cast<std::int32_t>(lut.lut[0][s0]) +
                     static_cast<std::int32_t>(lut.lut[1][s1]) +
                     static_cast<std::int32_t>(lut.lut[2][s2]) +
                     static_cast<std::int32_t>(lut.lut[3][s3]);
    }
}

inline void score_g8_block_tile32(
    const std::uint8_t codes[32],
    const GolaySextetLut& lut,
    std::int32_t out_acc[32]) noexcept {
#if EZ_LATTICE_HAS_AVX512_GFNI_VBMI
    // Zero-codebook AVX-512+GFNI+VBMI: expand 32 bytes in a single YMM/ZMM register,
    // index 64-entry int8 sextet LUTs directly via VPERMB!
    const __m256i m256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
    const __m512i m512 = _mm512_castsi256_si512(m256);
    const __m512i mask3f = _mm512_set1_epi8(0x3F);

    const __m512i s0 = _mm512_and_si512(m512, mask3f);
    const __m512i s1 = _mm512_and_si512(
        _mm512_gf2p8affine_epi64_epi8(m512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG8Sextet[1])), 0),
        mask3f);
    const __m512i s2 = _mm512_and_si512(
        _mm512_gf2p8affine_epi64_epi8(m512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG8Sextet[2])), 0),
        mask3f);
    const __m512i s3 = _mm512_and_si512(
        _mm512_gf2p8affine_epi64_epi8(m512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG8Sextet[3])), 0),
        mask3f);

    const __m512i t0 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[0]));
    const __m512i t1 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[1]));
    const __m512i t2 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[2]));
    const __m512i t3 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[3]));

    const __m256i v0 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s0, t0));
    const __m256i v1 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s1, t1));
    const __m256i v2 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s2, t2));
    const __m256i v3 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s3, t3));

    // Sign-extend 32 x int8 -> two 16 x int16 -> two 16 x int32 (exact int32 sum, zero overflow!)
    const __m512i w0 = _mm512_cvtepi8_epi16(v0);
    const __m512i w1 = _mm512_cvtepi8_epi16(v1);
    const __m512i w2 = _mm512_cvtepi8_epi16(v2);
    const __m512i w3 = _mm512_cvtepi8_epi16(v3);
    const __m512i sum16 = _mm512_add_epi16(_mm512_add_epi16(w0, w1), _mm512_add_epi16(w2, w3));

    const __m512i lo32 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(sum16));
    const __m512i hi32 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(sum16, 1));
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc), lo32);
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc + 16), hi32);
#else
    score_g8_block_tile32_scalar(codes, lut, out_acc);
#endif
}

/// Score 32 vectors of one 24D G24 block (stored as split lo8[32] + hi4_packed[16]) using
/// AVX-512+GFNI+VBMI `vgf2p8affineqb` + `vpermb`, bit-exact against scalar!
inline void score_g24_block_tile32_scalar(
    const std::uint8_t lo8[32],
    const std::uint8_t hi4_packed[16],
    const GolaySextetLut& lut,
    std::int32_t out_acc[32]) noexcept {
    for (int v = 0; v < 32; ++v) {
        const std::uint8_t lb = lo8[v];
        const std::uint8_t pb = hi4_packed[v >> 1];
        const bool is_hi_nib = (v & 1) != 0;
        const std::uint64_t* hi_tab = is_hi_nib ? detail::kGfniG24SextetHiB : detail::kGfniG24SextetHiA;

        const std::uint8_t s0 = static_cast<std::uint8_t>(lb & 0x3Fu);
        const std::uint8_t s1 = static_cast<std::uint8_t>(
            (detail::gfni_affine_byte_scalar(lb, detail::kGfniG24SextetLo[1]) ^
             detail::gfni_affine_byte_scalar(pb, hi_tab[1])) & 0x3Fu);
        const std::uint8_t s2 = static_cast<std::uint8_t>(
            (detail::gfni_affine_byte_scalar(lb, detail::kGfniG24SextetLo[2]) ^
             detail::gfni_affine_byte_scalar(pb, hi_tab[2])) & 0x3Fu);
        const std::uint8_t s3 = static_cast<std::uint8_t>(
            (detail::gfni_affine_byte_scalar(lb, detail::kGfniG24SextetLo[3]) ^
             detail::gfni_affine_byte_scalar(pb, hi_tab[3])) & 0x3Fu);
        out_acc[v] = static_cast<std::int32_t>(lut.lut[0][s0]) +
                     static_cast<std::int32_t>(lut.lut[1][s1]) +
                     static_cast<std::int32_t>(lut.lut[2][s2]) +
                     static_cast<std::int32_t>(lut.lut[3][s3]);
    }
}

inline void score_g24_block_tile32(
    const std::uint8_t lo8[32],
    const std::uint8_t hi4_packed[16],
    const GolaySextetLut& lut,
    std::int32_t out_acc[32]) noexcept {
#if EZ_LATTICE_HAS_AVX512_GFNI_VBMI
    // Unpack 16 packed nibble bytes into 32 lanes (even lane gets low nibble in bits 0..3,
    // odd lane gets high nibble shifted down to bits 0..3 -> uniform HiA matrix for all 32 lanes!).
    alignas(32) std::uint8_t hi_unpacked[32];
    for (int i = 0; i < 16; ++i) {
        hi_unpacked[2 * i] = static_cast<std::uint8_t>(hi4_packed[i] & 0x0Fu);
        hi_unpacked[2 * i + 1] = static_cast<std::uint8_t>((hi4_packed[i] >> 4u) & 0x0Fu);
    }
    const __m512i lb512 = _mm512_castsi256_si512(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo8)));
    const __m512i hb512 = _mm512_castsi256_si512(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(hi_unpacked)));
    const __m512i mask3f = _mm512_set1_epi8(0x3F);

    const __m512i s0 = _mm512_and_si512(lb512, mask3f);
    const __m512i s1 = _mm512_and_si512(
        _mm512_xor_si512(
            _mm512_gf2p8affine_epi64_epi8(lb512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG24SextetLo[1])), 0),
            _mm512_gf2p8affine_epi64_epi8(hb512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG24SextetHiA[1])), 0)),
        mask3f);
    const __m512i s2 = _mm512_and_si512(
        _mm512_xor_si512(
            _mm512_gf2p8affine_epi64_epi8(lb512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG24SextetLo[2])), 0),
            _mm512_gf2p8affine_epi64_epi8(hb512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG24SextetHiA[2])), 0)),
        mask3f);
    const __m512i s3 = _mm512_and_si512(
        _mm512_xor_si512(
            _mm512_gf2p8affine_epi64_epi8(lb512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG24SextetLo[3])), 0),
            _mm512_gf2p8affine_epi64_epi8(hb512, _mm512_set1_epi64(static_cast<long long>(detail::kGfniG24SextetHiA[3])), 0)),
        mask3f);

    const __m512i t0 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[0]));
    const __m512i t1 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[1]));
    const __m512i t2 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[2]));
    const __m512i t3 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut.lut[3]));

    const __m256i v0 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s0, t0));
    const __m256i v1 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s1, t1));
    const __m256i v2 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s2, t2));
    const __m256i v3 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(s3, t3));

    const __m512i sum16 = _mm512_add_epi16(
        _mm512_add_epi16(_mm512_cvtepi8_epi16(v0), _mm512_cvtepi8_epi16(v1)),
        _mm512_add_epi16(_mm512_cvtepi8_epi16(v2), _mm512_cvtepi8_epi16(v3)));

    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc),
                        _mm512_cvtepi16_epi32(_mm512_castsi512_si256(sum16)));
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc + 16),
                        _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(sum16, 1)));
#else
    score_g24_block_tile32_scalar(lo8, hi4_packed, lut, out_acc);
#endif
}

/// Score 32 vectors of one 8D E8Q or 16D NR16 byte-code block using 256-entry int16 LUT.
/// Bit-exact identical across scalar, AVX2, and AVX-512!
inline void score_byte_lut16_tile32_scalar(
    const std::uint8_t codes[32],
    const ByteCodebookLut16& lut,
    std::int32_t out_acc[32]) noexcept {
    for (int v = 0; v < 32; ++v) {
        out_acc[v] = static_cast<std::int32_t>(lut.lut[codes[v]]);
    }
}

inline void score_byte_lut16_tile32(
    const std::uint8_t codes[32],
    const ByteCodebookLut16& lut,
    std::int32_t out_acc[32]) noexcept {
#if EZ_LATTICE_HAS_AVX512_GFNI_VBMI
    // AVX-512 VBMI2/BW gather-free: 256 int16 entries = 8 ZMMs (or 2x16-way gather via i32).
    // Even simpler & exact: load 16 uint8 indices -> zero-extend to 16 int32 -> gather 16 int32
    // from int16 table (shift-left 16 + arithmetic shift-right 16 to sign-extend int16 exact!).
    alignas(64) std::int32_t lut32[256];
    for (int i = 0; i < 256; i += 16) {
        const __m256i v16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lut.lut + i));
        _mm512_store_si512(reinterpret_cast<void*>(lut32 + i), _mm512_cvtepi16_epi32(v16));
    }
    const __m128i idx_lo8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m128i idx_hi8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16));
    const __m512i idx_lo = _mm512_cvtepu8_epi32(idx_lo8);
    const __m512i idx_hi = _mm512_cvtepu8_epi32(idx_hi8);
    const __m512i g_lo = _mm512_i32gather_epi32(idx_lo, lut32, 4);
    const __m512i g_hi = _mm512_i32gather_epi32(idx_hi, lut32, 4);
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc), g_lo);
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc + 16), g_hi);
#elif EZ_LATTICE_HAS_AVX2
    alignas(32) std::int32_t lut32[256];
    for (int i = 0; i < 256; i += 8) {
        const __m128i v16 = _mm_load_si128(reinterpret_cast<const __m128i*>(lut.lut + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(lut32 + i), _mm256_cvtepi16_epi32(v16));
    }
    for (int off = 0; off < 32; off += 8) {
        const __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + off));
        const __m256i idx = _mm256_cvtepu8_epi32(c8);
        const __m256i g = _mm256_i32gather_epi32(lut32, idx, 4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_acc + off), g);
    }
#else
    score_byte_lut16_tile32_scalar(codes, lut, out_acc);
#endif
}

/// Score 32 vectors of TopScalar8b (width r, SoA layout: `codes[d * 32 + v]` int8)
/// against quantized int16 query `q_i16[r]` -> exact int32 dot product per vector!
inline void score_top_scalar8_tile32_scalar(
    const std::int8_t* codes_soa,
    std::size_t width,
    const std::int16_t* q_i16,
    std::int32_t out_acc[32]) noexcept {
    for (int v = 0; v < 32; ++v) out_acc[v] = 0;
    for (std::size_t d = 0; d < width; ++d) {
        const std::int32_t qv = static_cast<std::int32_t>(q_i16[d]);
        const std::int8_t* row = codes_soa + d * 32u;
        for (int v = 0; v < 32; ++v) {
            out_acc[v] += static_cast<std::int32_t>(row[v]) * qv;
        }
    }
}

inline void score_top_scalar8_tile32(
    const std::int8_t* codes_soa,
    std::size_t width,
    const std::int16_t* q_i16,
    std::int32_t out_acc[32]) noexcept {
#if EZ_LATTICE_HAS_AVX512_GFNI_VBMI
    __m512i acc_lo = _mm512_setzero_si512();
    __m512i acc_hi = _mm512_setzero_si512();
    for (std::size_t d = 0; d < width; ++d) {
        const __m512i qv = _mm512_set1_epi32(static_cast<int>(q_i16[d]));
        const std::int8_t* row = codes_soa + d * 32u;
        const __m512i x_lo = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row)));
        const __m512i x_hi = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16)));
        acc_lo = _mm512_add_epi32(acc_lo, _mm512_mullo_epi32(x_lo, qv));
        acc_hi = _mm512_add_epi32(acc_hi, _mm512_mullo_epi32(x_hi, qv));
    }
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc), acc_lo);
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc + 16), acc_hi);
#elif EZ_LATTICE_HAS_AVX2
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    for (std::size_t d = 0; d < width; ++d) {
        const __m256i qv = _mm256_set1_epi32(static_cast<int>(q_i16[d]));
        const std::int8_t* row = codes_soa + d * 32u;
        acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 0))), qv));
        acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 8))), qv));
        acc2 = _mm256_add_epi32(acc2, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 16))), qv));
        acc3 = _mm256_add_epi32(acc3, _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 24))), qv));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_acc + 0), acc0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_acc + 8), acc1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_acc + 16), acc2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_acc + 24), acc3);
#else
    score_top_scalar8_tile32_scalar(codes_soa, width, q_i16, out_acc);
#endif
}

/// Score 32 vectors of TopScalar4b (width r, packed signed 4-bit [-7..+7] stored as bias+7
/// in pairs of dims: `packed[(d/2)*32 + v]` low nibble = dim 2k, high nibble = dim 2k+1).
inline void score_top_scalar4_tile32_scalar(
    const std::uint8_t* packed_soa,
    std::size_t width,
    const std::int16_t* q_i16,
    std::int32_t out_acc[32]) noexcept {
    for (int v = 0; v < 32; ++v) out_acc[v] = 0;
    const std::size_t n_pairs = width / 2u;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::int32_t q0 = static_cast<std::int32_t>(q_i16[2u * p]);
        const std::int32_t q1 = static_cast<std::int32_t>(q_i16[2u * p + 1u]);
        const std::uint8_t* row = packed_soa + p * 32u;
        for (int v = 0; v < 32; ++v) {
            const std::int32_t x0 = static_cast<std::int32_t>(row[v] & 0x0Fu) - 7;
            const std::int32_t x1 = static_cast<std::int32_t>((row[v] >> 4u) & 0x0Fu) - 7;
            out_acc[v] += x0 * q0 + x1 * q1;
        }
    }
}

inline void score_top_scalar4_tile32(
    const std::uint8_t* packed_soa,
    std::size_t width,
    const std::int16_t* q_i16,
    std::int32_t out_acc[32]) noexcept {
#if EZ_LATTICE_HAS_AVX512_GFNI_VBMI
    __m512i acc_lo = _mm512_setzero_si512();
    __m512i acc_hi = _mm512_setzero_si512();
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i bias7 = _mm512_set1_epi32(7);
    const std::size_t n_pairs = width / 2u;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const __m512i q0 = _mm512_set1_epi32(static_cast<int>(q_i16[2u * p]));
        const __m512i q1 = _mm512_set1_epi32(static_cast<int>(q_i16[2u * p + 1u]));
        const std::uint8_t* row = packed_soa + p * 32u;
        const __m512i raw_lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row)));
        const __m512i raw_hi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16)));
        const __m512i x0_lo = _mm512_sub_epi32(_mm512_and_si512(raw_lo, mask0f), bias7);
        const __m512i x1_lo = _mm512_sub_epi32(_mm512_srli_epi32(raw_lo, 4), bias7);
        const __m512i x0_hi = _mm512_sub_epi32(_mm512_and_si512(raw_hi, mask0f), bias7);
        const __m512i x1_hi = _mm512_sub_epi32(_mm512_srli_epi32(raw_hi, 4), bias7);
        acc_lo = _mm512_add_epi32(acc_lo, _mm512_add_epi32(_mm512_mullo_epi32(x0_lo, q0), _mm512_mullo_epi32(x1_lo, q1)));
        acc_hi = _mm512_add_epi32(acc_hi, _mm512_add_epi32(_mm512_mullo_epi32(x0_hi, q0), _mm512_mullo_epi32(x1_hi, q1)));
    }
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc), acc_lo);
    _mm512_storeu_si512(reinterpret_cast<void*>(out_acc + 16), acc_hi);
#elif EZ_LATTICE_HAS_AVX2
    __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                      _mm256_setzero_si256(), _mm256_setzero_si256()};
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i bias7 = _mm256_set1_epi32(7);
    const std::size_t n_pairs = width / 2u;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const __m256i q0 = _mm256_set1_epi32(static_cast<int>(q_i16[2u * p]));
        const __m256i q1 = _mm256_set1_epi32(static_cast<int>(q_i16[2u * p + 1u]));
        const std::uint8_t* row = packed_soa + p * 32u;
        for (int g = 0; g < 4; ++g) {
            const __m256i raw = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + g * 8)));
            const __m256i x0 = _mm256_sub_epi32(_mm256_and_si256(raw, mask0f), bias7);
            const __m256i x1 = _mm256_sub_epi32(_mm256_srli_epi32(raw, 4), bias7);
            acc[g] = _mm256_add_epi32(
                acc[g],
                _mm256_add_epi32(_mm256_mullo_epi32(x0, q0), _mm256_mullo_epi32(x1, q1)));
        }
    }
    for (int g = 0; g < 4; ++g) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_acc + g * 8), acc[g]);
    }
#else
    score_top_scalar4_tile32_scalar(packed_soa, width, q_i16, out_acc);
#endif
}

/// Score 32 vectors of Scalar2b (width dims divisible by 8; 4 x 2-bit Lloyd-Max levels packed
/// per byte: 0->-3, 1->-1, 2->+1, 3->+3 in exact integer levels [-3,-1,+1,+3], or exact
/// Lloyd-Max integer ratios [-151, -45, +45, +151] via 256-entry int16 4-dim LUT!).
/// Using a 256-entry int16 LUT per 4 dims (1 byte = 4 dims -> 1 LUT lookup per 4 dims!):
///   * Exact Gaussian Lloyd-Max centroids {-1.5104, -0.4528, +0.4528, +1.5104}!
///   * Exact bit-identical int32 accumulation via `score_byte_lut16_tile32`!
inline void build_scalar2b_quad_lut16(const float q[4], ByteCodebookLut16& out) noexcept {
    static constexpr float kLevels[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
    float raw[256];
    float max_abs = 1e-8f;
    for (int pat = 0; pat < 256; ++pat) {
        const float acc = q[0] * kLevels[pat & 3] +
                          q[1] * kLevels[(pat >> 2) & 3] +
                          q[2] * kLevels[(pat >> 4) & 3] +
                          q[3] * kLevels[(pat >> 6) & 3];
        raw[pat] = acc;
        const float a = std::fabs(acc);
        if (a > max_abs) max_abs = a;
    }
    const float inv = 16383.0f / max_abs;
    out.dequant_scale = max_abs / 16383.0f;
    for (int pat = 0; pat < 256; ++pat) {
        const int qi = static_cast<int>(std::lrintf(raw[pat] * inv));
        out.lut[pat] = static_cast<std::int16_t>(std::clamp(qi, -16383, 16383));
    }
}

[[nodiscard]] inline std::uint8_t encode_scalar2b_quad(const float xn[4]) noexcept {
    std::uint8_t pat = 0;
    for (int j = 0; j < 4; ++j) {
        const float v = xn[j];
        const std::uint8_t code = (v < -0.9816f) ? 0u : ((v < 0.0f) ? 1u : ((v < 0.9816f) ? 2u : 3u));
        pat |= static_cast<std::uint8_t>(code << (2 * j));
    }
    return pat;
}

}  // namespace ez_lattice

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma float_control(pop)
#endif
