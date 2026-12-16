#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ez_lattice/codecs.hpp"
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

/// Per-band query lookup tables built once per query in microseconds.
struct QueryBandState {
    BandDescriptor desc{};
    float q_norm = 0.0f;
    float q_scalar_scale = 1.0f;  ///< For TopScalar4b/8b: q_f32 ~= q_i16 * q_scalar_scale
    std::vector<std::int16_t> q_i16;
    std::vector<GolaySextetLut> golay_luts;       ///< For G8, G24, LeechShape3, TwoGolay
    std::vector<ByteCodebookLut16> byte_luts;     ///< For E8Q, NR16
    std::vector<float> q_raw;                     ///< For LeechShape3 spike term (-4*c_k*q_k)
};

struct QueryPrepared {
    std::vector<QueryBandState> bands;
    float q_secondary_norm = 0.0f;
    float q_tail_norm = 0.0f;
};

/// Contiguous 32-vector tiled SoA storage for one active band.
struct BandSlab {
    BandDescriptor desc{};
    std::size_t n_vecs = 0;
    std::size_t n_tiles = 0;
    // Per-vector float16 band reconstruction scale (16 bits/vector/band)
    std::vector<std::uint16_t> scales_f16;
    // Per-vector float16 active band quantization residual norm ||x_l - xhat_l||_2
    // (used for exact zero-FN / Spherical-Wilson progressive UCB bounds!)
    std::vector<std::uint16_t> res_norm_f16;

    // Codec-specific 32-vector tiled SoA buffers (padded to n_tiles * 32):
    // - TopScalar8b: [n_tiles][width][32] int8
    std::vector<std::int8_t> top8_soa;
    // - TopScalar4b: [n_tiles][width/2][32] uint8 (packed low/high nibbles biased +7)
    std::vector<std::uint8_t> top4_soa;
    // - E8Q / NR16 / GolayG8: [n_tiles][n_blocks][32] uint8
    std::vector<std::uint8_t> byte_soa;
    // - GolayG24 / LeechShape3 / TwoGolay (m1):
    //   lo8: [n_tiles][n_blocks][32], hi4_packed: [n_tiles][n_blocks][16]
    std::vector<std::uint8_t> g24_lo_soa;
    std::vector<std::uint8_t> g24_hi_soa;
    // - LeechShape3 spike byte (k | (sbit << 5)): [n_tiles][n_blocks][32]
    std::vector<std::uint8_t> spike_soa;
    // - TwoGolay second codeword m2:
    std::vector<std::uint8_t> g24_m2_lo_soa;
    std::vector<std::uint8_t> g24_m2_hi_soa;

    [[nodiscard]] std::size_t payload_bytes_per_vec() const noexcept {
        return (desc.n_blocks() * codec_payload_bits_per_block(desc.codec) + 7u) / 8u;
    }
};

struct ProgressiveSearchStats {
    std::size_t n_scanned = 0;
    std::size_t n_stage1_survivors = 0;
    std::size_t n_stage2_survivors = 0;
    std::size_t n_reranked = 0;
    std::size_t bytes_primary_touched = 0;
    std::size_t bytes_secondary_touched = 0;
};

/// Split-Slab SoA Index supporting bit-exact cross-ISA scoring and progressive band pruning.
class SplitSlabIndex {
public:
    std::uint32_t dim = 0;
    std::uint32_t active_dim = 0;
    std::size_t n_vecs = 0;
    std::size_t n_tiles = 0;
    std::vector<BandSlab> slabs;  ///< Active (non-DROP) bands in spectral order
    // Per-vector norms of unread secondary bands and dropped tail band B_0 (float16)
    std::vector<std::uint16_t> secondary_norm_f16;
    std::vector<std::uint16_t> tail_norm_f16;

    /// Build a Split-Slab index directly from rotated fused vectors `z_all` of shape `(n_vecs, dim)`.
    /// Coordinates `[0, active_dim)` are partitioned into `bands`; `[active_dim, dim)` is tail B_0.
    void build(
        const float* z_all,
        std::size_t n,
        std::uint32_t total_dim,
        const std::vector<BandDescriptor>& bands) {
        dim = total_dim;
        n_vecs = n;
        n_tiles = (n + kTileSize - 1u) / kTileSize;
        slabs.clear();
        active_dim = 0;

        for (const auto& bd : bands) {
            if (bd.codec == BandCodec::Drop0b) continue;
            if (bd.start_dim + bd.width > total_dim) {
                throw std::invalid_argument("Band exceeds vector dimension");
            }
            if (bd.width % codec_block_dim(bd.codec) != 0u) {
                throw std::invalid_argument("Band width not divisible by codec block_dim");
            }
            BandSlab slab;
            slab.desc = bd;
            slab.n_vecs = n;
            slab.n_tiles = n_tiles;
            slab.scales_f16.assign(n_tiles * kTileSize, 0u);
            slab.res_norm_f16.assign(n_tiles * kTileSize, 0u);

            const std::size_t nb = bd.n_blocks();
            switch (bd.codec) {
                case BandCodec::TopScalar8b:
                    slab.top8_soa.assign(n_tiles * bd.width * kTileSize, 0);
                    break;
                case BandCodec::TopScalar4b:
                    slab.top4_soa.assign(n_tiles * (bd.width / 2u) * kTileSize, 0x77u);
                    break;
                case BandCodec::E8Q:
                case BandCodec::NR16:
                case BandCodec::GolayG8:
                    slab.byte_soa.assign(n_tiles * nb * kTileSize, 0u);
                    break;
                case BandCodec::Scalar2b:
                    // 4 dims per byte -> (width / 4) = 2 * nb bytes per vector!
                    slab.byte_soa.assign(n_tiles * (bd.width / 4u) * kTileSize, 0u);
                    break;
                case BandCodec::GolayG24:
                    slab.g24_lo_soa.assign(n_tiles * nb * kTileSize, 0u);
                    slab.g24_hi_soa.assign(n_tiles * nb * 16u, 0u);
                    break;
                case BandCodec::LeechShape3:
                    slab.g24_lo_soa.assign(n_tiles * nb * kTileSize, 0u);
                    slab.g24_hi_soa.assign(n_tiles * nb * 16u, 0u);
                    slab.spike_soa.assign(n_tiles * nb * kTileSize, 0u);
                    break;
                case BandCodec::TwoGolay:
                    slab.g24_lo_soa.assign(n_tiles * nb * kTileSize, 0u);
                    slab.g24_hi_soa.assign(n_tiles * nb * 16u, 0u);
                    slab.g24_m2_lo_soa.assign(n_tiles * nb * kTileSize, 0u);
                    slab.g24_m2_hi_soa.assign(n_tiles * nb * 16u, 0u);
                    break;
                case BandCodec::Drop0b:
                    break;
            }
            slabs.push_back(std::move(slab));
            if (bd.start_dim + bd.width > active_dim) {
                active_dim = bd.start_dim + bd.width;
            }
        }

        secondary_norm_f16.assign(n_tiles * kTileSize, 0u);
        tail_norm_f16.assign(n_tiles * kTileSize, 0u);

        const auto& tb = algebraic_tables();
        std::vector<float> recon_buf(total_dim, 0.0f);

        for (std::size_t vid = 0; vid < n; ++vid) {
            const float* xv = z_all + vid * total_dim;
            const std::size_t tile = vid / kTileSize;
            const std::size_t lane = vid % kTileSize;

            float sec_norm_sq = 0.0f;
            for (auto& slab : slabs) {
                const auto& bd = slab.desc;
                const float* xb = xv + bd.start_dim;
                const std::size_t w = bd.width;
                const std::size_t nb = bd.n_blocks();

                if (!bd.is_primary) {
                    for (std::size_t j = 0; j < w; ++j) sec_norm_sq += xb[j] * xb[j];
                }

                if (bd.codec == BandCodec::TopScalar8b) {
                    float absmax = 1e-8f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float a = std::fabs(xb[j]);
                        if (a > absmax) absmax = a;
                    }
                    const std::uint16_t s16 = f32_to_f16(absmax);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    const float inv = (sf > 0.0f) ? (127.0f / sf) : 0.0f;
                    float rsq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const int qi = std::clamp(static_cast<int>(std::lrintf(xb[j] * inv)), -127, 127);
                        slab.top8_soa[(tile * w + j) * kTileSize + lane] = static_cast<std::int8_t>(qi);
                        const float xhat = (static_cast<float>(qi) / 127.0f) * sf;
                        const float d = xb[j] - xhat;
                        rsq += d * d;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::TopScalar4b) {
                    float absmax = 1e-8f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float a = std::fabs(xb[j]);
                        if (a > absmax) absmax = a;
                    }
                    const std::uint16_t s16 = f32_to_f16(absmax);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    const float inv = (sf > 0.0f) ? (7.0f / sf) : 0.0f;
                    float rsq = 0.0f;
                    const std::size_t np = w / 2u;
                    for (std::size_t p = 0; p < np; ++p) {
                        const int q0 = std::clamp(static_cast<int>(std::lrintf(xb[2u * p] * inv)), -7, 7);
                        const int q1 = std::clamp(static_cast<int>(std::lrintf(xb[2u * p + 1u] * inv)), -7, 7);
                        const std::uint8_t packed = static_cast<std::uint8_t>(
                            static_cast<std::uint8_t>(q0 + 7) |
                            (static_cast<std::uint8_t>(q1 + 7) << 4u));
                        slab.top4_soa[(tile * np + p) * kTileSize + lane] = packed;
                        const float d0 = xb[2u * p] - (static_cast<float>(q0) / 7.0f) * sf;
                        const float d1 = xb[2u * p + 1u] - (static_cast<float>(q1) / 7.0f) * sf;
                        rsq += d0 * d0 + d1 * d1;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::E8Q) {
                    float dot_xc = 0.0f;
                    float norm_c2 = 0.0f;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const std::uint8_t m = encode_e8q_block(xb + b * 8u);
                        slab.byte_soa[(tile * nb + b) * kTileSize + lane] = m;
                        for (std::size_t j = 0; j < 8u; ++j) {
                            const float cv = tb.e8_pts[m][j];
                            recon_buf[b * 8u + j] = cv;
                            dot_xc += xb[b * 8u + j] * cv;
                            norm_c2 += cv * cv;
                        }
                    }
                    const float alpha = (norm_c2 > 0.0f) ? (dot_xc / norm_c2) : 0.0f;
                    const std::uint16_t s16 = f32_to_f16(alpha);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    float rsq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float d = xb[j] - recon_buf[j] * sf;
                        rsq += d * d;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::NR16) {
                    float dot_xc = 0.0f;
                    float norm_c2 = 0.0f;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const std::uint8_t m = encode_nr16_block(xb + b * 16u);
                        slab.byte_soa[(tile * nb + b) * kTileSize + lane] = m;
                        for (std::size_t j = 0; j < 16u; ++j) {
                            const float cv = tb.nr16_pm[m][j];
                            recon_buf[b * 16u + j] = cv;
                            dot_xc += xb[b * 16u + j] * cv;
                            norm_c2 += cv * cv;
                        }
                    }
                    const float alpha = (norm_c2 > 0.0f) ? (dot_xc / norm_c2) : 0.0f;
                    const std::uint16_t s16 = f32_to_f16(alpha);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    float rsq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float d = xb[j] - recon_buf[j] * sf;
                        rsq += d * d;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::GolayG8) {
                    float dot_xc = 0.0f;
                    float norm_c2 = 0.0f;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const std::uint8_t m = encode_g8_block(xb + b * 24u);
                        slab.byte_soa[(tile * nb + b) * kTileSize + lane] = m;
                        for (std::size_t j = 0; j < 24u; ++j) {
                            const float cv = tb.g8_pm[m][j];
                            recon_buf[b * 24u + j] = cv;
                            dot_xc += xb[b * 24u + j] * cv;
                            norm_c2 += cv * cv;
                        }
                    }
                    const float alpha = (norm_c2 > 0.0f) ? (dot_xc / norm_c2) : 0.0f;
                    const std::uint16_t s16 = f32_to_f16(alpha);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    float rsq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float d = xb[j] - recon_buf[j] * sf;
                        rsq += d * d;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::GolayG24) {
                    float dot_xc = 0.0f;
                    float norm_c2 = 0.0f;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const std::uint16_t m = encode_g24_block(xb + b * 24u);
                        const std::size_t base_lo = (tile * nb + b) * kTileSize;
                        const std::size_t base_hi = (tile * nb + b) * 16u;
                        slab.g24_lo_soa[base_lo + lane] = static_cast<std::uint8_t>(m & 0xFFu);
                        const std::uint8_t nib = static_cast<std::uint8_t>((m >> 8u) & 0x0Fu);
                        if ((lane & 1u) == 0u) {
                            slab.g24_hi_soa[base_hi + (lane >> 1u)] = nib;
                        } else {
                            slab.g24_hi_soa[base_hi + (lane >> 1u)] |= static_cast<std::uint8_t>(nib << 4u);
                        }
                        const std::uint32_t cw = tb.g24_bits[m];
                        for (std::size_t j = 0; j < 24u; ++j) {
                            const float cv = ((cw >> j) & 1u) ? -1.0f : 1.0f;
                            recon_buf[b * 24u + j] = cv;
                            dot_xc += xb[b * 24u + j] * cv;
                            norm_c2 += cv * cv;
                        }
                    }
                    const float alpha = (norm_c2 > 0.0f) ? (dot_xc / norm_c2) : 0.0f;
                    const std::uint16_t s16 = f32_to_f16(alpha);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    float rsq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float d = xb[j] - recon_buf[j] * sf;
                        rsq += d * d;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::LeechShape3) {
                    float dot_xc = 0.0f;
                    float norm_c2 = 0.0f;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const auto [m, spk] = encode_leech_shape3_block(xb + b * 24u);
                        const std::size_t base_lo = (tile * nb + b) * kTileSize;
                        const std::size_t base_hi = (tile * nb + b) * 16u;
                        slab.g24_lo_soa[base_lo + lane] = static_cast<std::uint8_t>(m & 0xFFu);
                        const std::uint8_t nib = static_cast<std::uint8_t>((m >> 8u) & 0x0Fu);
                        if ((lane & 1u) == 0u) {
                            slab.g24_hi_soa[base_hi + (lane >> 1u)] = nib;
                        } else {
                            slab.g24_hi_soa[base_hi + (lane >> 1u)] |= static_cast<std::uint8_t>(nib << 4u);
                        }
                        slab.spike_soa[base_lo + lane] = spk;
                        const std::uint32_t cw = tb.g24_bits[m];
                        const int k = static_cast<int>(spk & 0x1Fu);
                        for (int j = 0; j < 24; ++j) {
                            float cv = ((cw >> j) & 1u) ? -1.0f : 1.0f;
                            if (j == k) cv *= -3.0f;
                            recon_buf[b * 24u + static_cast<std::size_t>(j)] = cv;
                            dot_xc += xb[b * 24u + static_cast<std::size_t>(j)] * cv;
                            norm_c2 += cv * cv;
                        }
                    }
                    const float alpha = (norm_c2 > 0.0f) ? (dot_xc / norm_c2) : 0.0f;
                    const std::uint16_t s16 = f32_to_f16(alpha);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    float rsq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float d = xb[j] - recon_buf[j] * sf;
                        rsq += d * d;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::Scalar2b) {
                    static constexpr float kLvl2b[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
                    float rms_sq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) rms_sq += xb[j] * xb[j];
                    const float rms = std::max(std::sqrt(rms_sq / static_cast<float>(w)), 1e-8f);
                    const std::uint16_t s16 = f32_to_f16(rms);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    const std::size_t n_quads = w / 4u;
                    float rsq = 0.0f;
                    for (std::size_t q = 0; q < n_quads; ++q) {
                        float xn[4];
                        for (int j = 0; j < 4; ++j) xn[j] = xb[q * 4u + static_cast<std::size_t>(j)] * inv;
                        const std::uint8_t pat = encode_scalar2b_quad(xn);
                        slab.byte_soa[(tile * n_quads + q) * kTileSize + lane] = pat;
                        for (int j = 0; j < 4; ++j) {
                            const float xhat = kLvl2b[(pat >> (2 * j)) & 3u] * sf;
                            const float d = xb[q * 4u + static_cast<std::size_t>(j)] - xhat;
                            rsq += d * d;
                        }
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                } else if (bd.codec == BandCodec::TwoGolay) {
                    float dot_xc = 0.0f;
                    float norm_c2 = 0.0f;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const auto [m1, m2] = encode_twogolay_block(xb + b * 24u);
                        const std::size_t base_lo = (tile * nb + b) * kTileSize;
                        const std::size_t base_hi = (tile * nb + b) * 16u;
                        slab.g24_lo_soa[base_lo + lane] = static_cast<std::uint8_t>(m1 & 0xFFu);
                        slab.g24_m2_lo_soa[base_lo + lane] = static_cast<std::uint8_t>(m2 & 0xFFu);
                        const std::uint8_t nib1 = static_cast<std::uint8_t>((m1 >> 8u) & 0x0Fu);
                        const std::uint8_t nib2 = static_cast<std::uint8_t>((m2 >> 8u) & 0x0Fu);
                        if ((lane & 1u) == 0u) {
                            slab.g24_hi_soa[base_hi + (lane >> 1u)] = nib1;
                            slab.g24_m2_hi_soa[base_hi + (lane >> 1u)] = nib2;
                        } else {
                            slab.g24_hi_soa[base_hi + (lane >> 1u)] |= static_cast<std::uint8_t>(nib1 << 4u);
                            slab.g24_m2_hi_soa[base_hi + (lane >> 1u)] |= static_cast<std::uint8_t>(nib2 << 4u);
                        }
                        const std::uint32_t cw1 = tb.g24_bits[m1];
                        const std::uint32_t cw2 = tb.g24_bits[m2];
                        for (std::size_t j = 0; j < 24u; ++j) {
                            const float c1 = ((cw1 >> j) & 1u) ? -1.0f : 1.0f;
                            const float c2 = ((cw2 >> j) & 1u) ? -1.0f : 1.0f;
                            const float cv = 3.0f * c1 + 2.0f * c2;
                            recon_buf[b * 24u + j] = cv;
                            dot_xc += xb[b * 24u + j] * cv;
                            norm_c2 += cv * cv;
                        }
                    }
                    const float alpha = (norm_c2 > 0.0f) ? (dot_xc / norm_c2) : 0.0f;
                    const std::uint16_t s16 = f32_to_f16(alpha);
                    const float sf = f16_to_f32(s16);
                    slab.scales_f16[vid] = s16;
                    float rsq = 0.0f;
                    for (std::size_t j = 0; j < w; ++j) {
                        const float d = xb[j] - recon_buf[j] * sf;
                        rsq += d * d;
                    }
                    slab.res_norm_f16[vid] = f32_to_f16(std::sqrt(rsq));
                }
            }
            secondary_norm_f16[vid] = f32_to_f16(std::sqrt(sec_norm_sq));
            float tail_sq = 0.0f;
            for (std::size_t j = active_dim; j < total_dim; ++j) {
                tail_sq += xv[j] * xv[j];
            }
            tail_norm_f16[vid] = f32_to_f16(std::sqrt(tail_sq));
        }
    }

    /// Precompute query LUTs & band norms for a rotated query vector `q_rot[dim]`.
    [[nodiscard]] QueryPrepared prepare_query(const float* q_rot) const {
        QueryPrepared qp;
        qp.bands.resize(slabs.size());
        float sec_q_sq = 0.0f;

        for (std::size_t si = 0; si < slabs.size(); ++si) {
            const auto& bd = slabs[si].desc;
            auto& qs = qp.bands[si];
            qs.desc = bd;
            const float* qb = q_rot + bd.start_dim;
            const std::size_t w = bd.width;
            const std::size_t nb = bd.n_blocks();

            float nsq = 0.0f;
            for (std::size_t j = 0; j < w; ++j) nsq += qb[j] * qb[j];
            qs.q_norm = std::sqrt(nsq);
            if (!bd.is_primary) sec_q_sq += nsq;

            if (bd.codec == BandCodec::TopScalar8b || bd.codec == BandCodec::TopScalar4b) {
                float max_q = 1e-8f;
                for (std::size_t j = 0; j < w; ++j) {
                    const float a = std::fabs(qb[j]);
                    if (a > max_q) max_q = a;
                }
                const float inv = 4095.0f / max_q;
                qs.q_scalar_scale = max_q / 4095.0f;
                qs.q_i16.resize(w);
                for (std::size_t j = 0; j < w; ++j) {
                    const int qi = std::clamp(static_cast<int>(std::lrintf(qb[j] * inv)), -4095, 4095);
                    qs.q_i16[j] = static_cast<std::int16_t>(qi);
                }
            } else if (bd.codec == BandCodec::E8Q) {
                qs.byte_luts.resize(nb);
                for (std::size_t b = 0; b < nb; ++b) {
                    build_e8q_lut16(qb + b * 8u, qs.byte_luts[b]);
                }
            } else if (bd.codec == BandCodec::NR16) {
                qs.byte_luts.resize(nb);
                for (std::size_t b = 0; b < nb; ++b) {
                    build_nr16_lut16(qb + b * 16u, qs.byte_luts[b]);
                }
            } else if (bd.codec == BandCodec::Scalar2b) {
                const std::size_t n_quads = w / 4u;
                qs.byte_luts.resize(n_quads);
                for (std::size_t q = 0; q < n_quads; ++q) {
                    build_scalar2b_quad_lut16(qb + q * 4u, qs.byte_luts[q]);
                }
            } else if (bd.codec == BandCodec::GolayG8 || bd.codec == BandCodec::GolayG24 ||
                       bd.codec == BandCodec::LeechShape3 || bd.codec == BandCodec::TwoGolay) {
                qs.golay_luts.resize(nb);
                for (std::size_t b = 0; b < nb; ++b) {
                    build_golay_sextet_lut(qb + b * 24u, qs.golay_luts[b]);
                }
                if (bd.codec == BandCodec::LeechShape3) {
                    qs.q_raw.assign(qb, qb + w);
                }
            }
        }
        qp.q_secondary_norm = std::sqrt(sec_q_sq);
        float tsq = 0.0f;
        for (std::size_t j = active_dim; j < dim; ++j) tsq += q_rot[j] * q_rot[j];
        qp.q_tail_norm = std::sqrt(tsq);
        return qp;
    }

    /// Score one 32-vector tile on slab `si` (exact scalar OR active SIMD backend; 0-mismatch parity).
    void score_slab_tile(
        std::size_t si,
        std::size_t tile,
        const QueryBandState& qs,
        float out_scores[32],
        bool force_scalar = false) const noexcept {
        const auto& slab = slabs[si];
        const auto& bd = slab.desc;
        const std::size_t nb = bd.n_blocks();
        alignas(64) std::int32_t acc[32];
        alignas(64) float raw_dot[32];
        for (int v = 0; v < 32; ++v) raw_dot[v] = 0.0f;

        if (bd.codec == BandCodec::TopScalar8b) {
            const std::int8_t* ptr = slab.top8_soa.data() + tile * bd.width * kTileSize;
            if (force_scalar) {
                score_top_scalar8_tile32_scalar(ptr, bd.width, qs.q_i16.data(), acc);
            } else {
                score_top_scalar8_tile32(ptr, bd.width, qs.q_i16.data(), acc);
            }
            const float mul = qs.q_scalar_scale / 127.0f;
            for (int v = 0; v < 32; ++v) {
                const float sf = f16_to_f32(slab.scales_f16[tile * kTileSize + static_cast<std::size_t>(v)]);
                out_scores[v] = static_cast<float>(acc[v]) * (sf * mul);
            }
            return;
        }
        if (bd.codec == BandCodec::TopScalar4b) {
            const std::size_t np = bd.width / 2u;
            const std::uint8_t* ptr = slab.top4_soa.data() + tile * np * kTileSize;
            if (force_scalar) {
                score_top_scalar4_tile32_scalar(ptr, bd.width, qs.q_i16.data(), acc);
            } else {
                score_top_scalar4_tile32(ptr, bd.width, qs.q_i16.data(), acc);
            }
            const float mul = qs.q_scalar_scale / 7.0f;
            for (int v = 0; v < 32; ++v) {
                const float sf = f16_to_f32(slab.scales_f16[tile * kTileSize + static_cast<std::size_t>(v)]);
                out_scores[v] = static_cast<float>(acc[v]) * (sf * mul);
            }
            return;
        }
        if (bd.codec == BandCodec::E8Q || bd.codec == BandCodec::NR16 || bd.codec == BandCodec::Scalar2b) {
            const std::size_t n_byte_blks = qs.byte_luts.size();
            for (std::size_t b = 0; b < n_byte_blks; ++b) {
                const std::uint8_t* ptr = slab.byte_soa.data() + (tile * n_byte_blks + b) * kTileSize;
                if (force_scalar) {
                    score_byte_lut16_tile32_scalar(ptr, qs.byte_luts[b], acc);
                } else {
                    score_byte_lut16_tile32(ptr, qs.byte_luts[b], acc);
                }
                const float ds = qs.byte_luts[b].dequant_scale;
                for (int v = 0; v < 32; ++v) raw_dot[v] += static_cast<float>(acc[v]) * ds;
            }
        } else if (bd.codec == BandCodec::GolayG8) {
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* ptr = slab.byte_soa.data() + (tile * nb + b) * kTileSize;
                if (force_scalar) {
                    score_g8_block_tile32_scalar(ptr, qs.golay_luts[b], acc);
                } else {
                    score_g8_block_tile32(ptr, qs.golay_luts[b], acc);
                }
                const float ds = qs.golay_luts[b].dequant_scale;
                for (int v = 0; v < 32; ++v) raw_dot[v] += static_cast<float>(acc[v]) * ds;
            }
        } else if (bd.codec == BandCodec::GolayG24) {
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* lo = slab.g24_lo_soa.data() + (tile * nb + b) * kTileSize;
                const std::uint8_t* hi = slab.g24_hi_soa.data() + (tile * nb + b) * 16u;
                if (force_scalar) {
                    score_g24_block_tile32_scalar(lo, hi, qs.golay_luts[b], acc);
                } else {
                    score_g24_block_tile32(lo, hi, qs.golay_luts[b], acc);
                }
                const float ds = qs.golay_luts[b].dequant_scale;
                for (int v = 0; v < 32; ++v) raw_dot[v] += static_cast<float>(acc[v]) * ds;
            }
        } else if (bd.codec == BandCodec::LeechShape3) {
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* lo = slab.g24_lo_soa.data() + (tile * nb + b) * kTileSize;
                const std::uint8_t* hi = slab.g24_hi_soa.data() + (tile * nb + b) * 16u;
                const std::uint8_t* spk = slab.spike_soa.data() + (tile * nb + b) * kTileSize;
                if (force_scalar) {
                    score_g24_block_tile32_scalar(lo, hi, qs.golay_luts[b], acc);
                } else {
                    score_g24_block_tile32(lo, hi, qs.golay_luts[b], acc);
                }
                const float ds = qs.golay_luts[b].dequant_scale;
                const float* qb = qs.q_raw.data() + b * 24u;
                for (int v = 0; v < 32; ++v) {
                    const int k = static_cast<int>(spk[v] & 0x1Fu);
                    const float ck = ((spk[v] >> 5u) & 1u) ? -1.0f : 1.0f;
                    raw_dot[v] += static_cast<float>(acc[v]) * ds - 4.0f * ck * qb[k];
                }
            }
        } else if (bd.codec == BandCodec::TwoGolay) {
            alignas(64) std::int32_t acc2[32];
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* lo1 = slab.g24_lo_soa.data() + (tile * nb + b) * kTileSize;
                const std::uint8_t* hi1 = slab.g24_hi_soa.data() + (tile * nb + b) * 16u;
                const std::uint8_t* lo2 = slab.g24_m2_lo_soa.data() + (tile * nb + b) * kTileSize;
                const std::uint8_t* hi2 = slab.g24_m2_hi_soa.data() + (tile * nb + b) * 16u;
                if (force_scalar) {
                    score_g24_block_tile32_scalar(lo1, hi1, qs.golay_luts[b], acc);
                    score_g24_block_tile32_scalar(lo2, hi2, qs.golay_luts[b], acc2);
                } else {
                    score_g24_block_tile32(lo1, hi1, qs.golay_luts[b], acc);
                    score_g24_block_tile32(lo2, hi2, qs.golay_luts[b], acc2);
                }
                const float ds = qs.golay_luts[b].dequant_scale;
                for (int v = 0; v < 32; ++v) {
                    raw_dot[v] += static_cast<float>(3 * acc[v] + 2 * acc2[v]) * ds;
                }
            }
        }

        for (int v = 0; v < 32; ++v) {
            const float sf = f16_to_f32(slab.scales_f16[tile * kTileSize + static_cast<std::size_t>(v)]);
            out_scores[v] = raw_dot[v] * sf;
        }
    }

    /// Score ALL vectors across ALL active bands (used for 100,000-vector cross-ISA parity & CapCover).
    void score_all(
        const QueryPrepared& qp,
        float* out_scores,
        float* out_err_ub = nullptr,
        bool force_scalar = false,
        BoundMode bound_mode = BoundMode::DeterministicCS,
        float z_alpha = 2.5758f) const noexcept {
        const std::size_t tail_dim = (dim > active_dim) ? static_cast<std::size_t>(dim - active_dim) : 0u;
        const float inv_tail_d = (tail_dim > 0u) ? (1.0f / static_cast<float>(tail_dim)) : 0.0f;
        alignas(64) float tile_s[32];
        for (std::size_t t = 0; t < n_tiles; ++t) {
            const std::size_t base = t * kTileSize;
            const std::size_t lim = std::min(kTileSize, n_vecs - base);
            alignas(64) float sum_s[32] = {};
            alignas(64) float sum_e[32] = {};
            alignas(64) float sum_v[32] = {};
            for (std::size_t si = 0; si < slabs.size(); ++si) {
                score_slab_tile(si, t, qp.bands[si], tile_s, force_scalar);
                const float qn = qp.bands[si].q_norm;
                const float inv_db = 1.0f / static_cast<float>(std::max<std::uint32_t>(1u, slabs[si].desc.width));
                for (std::size_t v = 0; v < lim; ++v) {
                    sum_s[v] += tile_s[v];
                    if (out_err_ub) {
                        const float cs_b = qn * f16_to_f32(slabs[si].res_norm_f16[base + v]);
                        sum_e[v] += cs_b;
                        if (bound_mode == BoundMode::SphericalWilson) {
                            sum_v[v] += (cs_b * cs_b) * inv_db;
                        }
                    }
                }
            }
            for (std::size_t v = 0; v < lim; ++v) {
                out_scores[base + v] = sum_s[v];
                if (out_err_ub) {
                    const float cs_tail = qp.q_tail_norm * f16_to_f32(tail_norm_f16[base + v]);
                    const float cs_tot = sum_e[v] + cs_tail;
                    if (bound_mode == BoundMode::SphericalWilson) {
                        const float var_tot = sum_v[v] + (cs_tail * cs_tail) * inv_tail_d;
                        const float sw_rad = z_alpha * std::sqrt(var_tot);
                        out_err_ub[base + v] = std::min(cs_tot, sw_rad);
                    } else {
                        out_err_ub[base + v] = cs_tot;
                    }
                }
            }
        }
    }

    /// Two-stage progressive Split-Slab Top-k search with exact CS or Spherical-Wilson UCB pruning (`T2b`/`T2d`).
    /// For `DeterministicCS`: `ucb_scale = 1.0f` certifies 0.0000 FN.
    /// For `SphericalWilson`: `ucb_scale` is the normal quantile `z_alpha` (e.g. `2.5758f` for two-sided delta=0.01).
    /// If `raw_vectors` (shape n_vecs x dim) is non-null, performs exact reranking on Stage-2 survivors.
    [[nodiscard]] std::vector<std::pair<float, std::uint32_t>> search_progressive(
        const float* q_rot,
        std::size_t top_k,
        float ucb_scale = 1.0f,
        const float* raw_vectors = nullptr,
        ProgressiveSearchStats* out_stats = nullptr,
        bool force_scalar = false,
        BoundMode bound_mode = BoundMode::DeterministicCS) const {
        const QueryPrepared qp = prepare_query(q_rot);
        ProgressiveSearchStats st{};
        st.n_scanned = n_vecs;

        std::vector<std::size_t> prim_idx;
        std::vector<std::size_t> sec_idx;
        std::size_t prim_bytes_per_vec = 0;
        std::size_t sec_bytes_per_vec = 0;
        std::size_t sec_dim = 0;
        for (std::size_t si = 0; si < slabs.size(); ++si) {
            if (slabs[si].desc.is_primary) {
                prim_idx.push_back(si);
                prim_bytes_per_vec += slabs[si].payload_bytes_per_vec() + 4u;
            } else {
                sec_idx.push_back(si);
                sec_bytes_per_vec += slabs[si].payload_bytes_per_vec() + 4u;
                sec_dim += slabs[si].desc.width;
            }
        }
        const std::size_t tail_dim = (dim > active_dim) ? static_cast<std::size_t>(dim - active_dim) : 0u;
        const float inv_sec_d = (sec_dim > 0u) ? (1.0f / static_cast<float>(sec_dim)) : 0.0f;
        const float inv_tail_d = (tail_dim > 0u) ? (1.0f / static_cast<float>(tail_dim)) : 0.0f;
        st.bytes_primary_touched = n_vecs * (prim_bytes_per_vec + 4u);

        // Stage 1: scan ONLY primary slabs across all 32-vector tiles
        std::vector<float> s1_score(n_vecs, 0.0f);
        std::vector<float> s1_ucb(n_vecs, 0.0f);
        std::vector<float> s1_lcb(n_vecs, 0.0f);
        alignas(64) float tile_s[32];

        // Maintain top-k highest LCB threshold for guaranteed zero-FN / delta-calibrated pruning!
        std::vector<float> top_lcbs;
        top_lcbs.reserve(top_k + 1u);
        float tau = -std::numeric_limits<float>::infinity();

        for (std::size_t t = 0; t < n_tiles; ++t) {
            const std::size_t base = t * kTileSize;
            const std::size_t lim = std::min(kTileSize, n_vecs - base);
            alignas(64) float acc_s[32] = {};
            alignas(64) float acc_e[32] = {};
            alignas(64) float acc_v[32] = {};
            for (const std::size_t si : prim_idx) {
                score_slab_tile(si, t, qp.bands[si], tile_s, force_scalar);
                const float qn = qp.bands[si].q_norm;
                const float inv_db = 1.0f / static_cast<float>(std::max<std::uint32_t>(1u, slabs[si].desc.width));
                for (std::size_t v = 0; v < lim; ++v) {
                    acc_s[v] += tile_s[v];
                    const float cs_b = qn * f16_to_f32(slabs[si].res_norm_f16[base + v]);
                    acc_e[v] += cs_b;
                    if (bound_mode == BoundMode::SphericalWilson) {
                        acc_v[v] += (cs_b * cs_b) * inv_db;
                    }
                }
            }
            for (std::size_t v = 0; v < lim; ++v) {
                const std::size_t vid = base + v;
                const float cs_sec = qp.q_secondary_norm * f16_to_f32(secondary_norm_f16[vid]);
                const float cs_tail = qp.q_tail_norm * f16_to_f32(tail_norm_f16[vid]);
                const float cs_tot = acc_e[v] + cs_sec + cs_tail;
                float rad = 0.0f;
                if (bound_mode == BoundMode::SphericalWilson) {
                    const float var_tot = acc_v[v] + (cs_sec * cs_sec) * inv_sec_d + (cs_tail * cs_tail) * inv_tail_d;
                    rad = std::min(cs_tot, ucb_scale * std::sqrt(var_tot));
                } else {
                    rad = ucb_scale * cs_tot;
                }
                s1_score[vid] = acc_s[v];
                s1_ucb[vid] = acc_s[v] + rad;
                s1_lcb[vid] = acc_s[v] - rad;
                if (top_lcbs.size() < top_k) {
                    top_lcbs.push_back(s1_lcb[vid]);
                    if (top_lcbs.size() == top_k) {
                        std::make_heap(top_lcbs.begin(), top_lcbs.end(), std::greater<float>{});
                        tau = top_lcbs.front();
                    }
                } else if (s1_lcb[vid] > tau) {
                    std::pop_heap(top_lcbs.begin(), top_lcbs.end(), std::greater<float>{});
                    top_lcbs.back() = s1_lcb[vid];
                    std::push_heap(top_lcbs.begin(), top_lcbs.end(), std::greater<float>{});
                    tau = top_lcbs.front();
                }
            }
        }

        // Collect Stage-1 survivors (UCB1 >= tau)
        std::vector<std::uint32_t> s1_surv;
        s1_surv.reserve(n_vecs / 8u + top_k);
        for (std::size_t vid = 0; vid < n_vecs; ++vid) {
            if (s1_ucb[vid] >= tau) {
                s1_surv.push_back(static_cast<std::uint32_t>(vid));
            }
        }
        st.n_stage1_survivors = s1_surv.size();

        // Stage 2: refine ONLY tiles containing Stage-1 survivors on secondary slabs!
        std::vector<std::pair<float, std::uint32_t>> s2_cands;
        s2_cands.reserve(s1_surv.size());
        if (sec_idx.empty()) {
            for (std::uint32_t vid : s1_surv) {
                s2_cands.emplace_back(s1_score[vid], vid);
            }
            st.n_stage2_survivors = s2_cands.size();
        } else {
            // Group survivors by tile so each touched secondary tile is scored once
            std::size_t i = 0;
            std::size_t tiles_touched = 0;
            std::vector<float> s2_ucb(s1_surv.size());
            std::vector<float> s2_est(s1_surv.size());
            std::vector<float> lcb2_heap;
            lcb2_heap.reserve(top_k + 1u);
            float tau2 = -std::numeric_limits<float>::infinity();

            while (i < s1_surv.size()) {
                const std::size_t t = s1_surv[i] / kTileSize;
                std::size_t j = i + 1u;
                while (j < s1_surv.size() && (s1_surv[j] / kTileSize) == t) ++j;
                ++tiles_touched;

                alignas(64) float sec_s[32] = {};
                alignas(64) float sec_e[32] = {};
                alignas(64) float sec_v[32] = {};
                for (const std::size_t si : sec_idx) {
                    score_slab_tile(si, t, qp.bands[si], tile_s, force_scalar);
                    const float qn = qp.bands[si].q_norm;
                    const float inv_db = 1.0f / static_cast<float>(std::max<std::uint32_t>(1u, slabs[si].desc.width));
                    for (std::size_t p = i; p < j; ++p) {
                        const std::size_t lane = s1_surv[p] % kTileSize;
                        sec_s[lane] += tile_s[lane];
                        const float cs_b = qn * f16_to_f32(slabs[si].res_norm_f16[s1_surv[p]]);
                        sec_e[lane] += cs_b;
                        if (bound_mode == BoundMode::SphericalWilson) {
                            sec_v[lane] += (cs_b * cs_b) * inv_db;
                        }
                    }
                }
                for (std::size_t p = i; p < j; ++p) {
                    const std::uint32_t vid = s1_surv[p];
                    const std::size_t lane = vid % kTileSize;
                    float prim_e = 0.0f;
                    float prim_v = 0.0f;
                    for (const std::size_t si : prim_idx) {
                        const float cs_b = qp.bands[si].q_norm * f16_to_f32(slabs[si].res_norm_f16[vid]);
                        prim_e += cs_b;
                        if (bound_mode == BoundMode::SphericalWilson) {
                            const float inv_db = 1.0f / static_cast<float>(std::max<std::uint32_t>(1u, slabs[si].desc.width));
                            prim_v += (cs_b * cs_b) * inv_db;
                        }
                    }
                    const float cs_tail = qp.q_tail_norm * f16_to_f32(tail_norm_f16[vid]);
                    const float cs_tot = prim_e + sec_e[lane] + cs_tail;
                    const float est = s1_score[vid] + sec_s[lane];
                    float rad = 0.0f;
                    if (bound_mode == BoundMode::SphericalWilson) {
                        const float var_tot = prim_v + sec_v[lane] + (cs_tail * cs_tail) * inv_tail_d;
                        rad = std::min(cs_tot, ucb_scale * std::sqrt(var_tot));
                    } else {
                        rad = ucb_scale * cs_tot;
                    }
                    s2_est[p] = est;
                    s2_ucb[p] = est + rad;
                    const float lcb = est - rad;
                    if (lcb2_heap.size() < top_k) {
                        lcb2_heap.push_back(lcb);
                        if (lcb2_heap.size() == top_k) {
                            std::make_heap(lcb2_heap.begin(), lcb2_heap.end(), std::greater<float>{});
                            tau2 = lcb2_heap.front();
                        }
                    } else if (lcb > tau2) {
                        std::pop_heap(lcb2_heap.begin(), lcb2_heap.end(), std::greater<float>{});
                        lcb2_heap.back() = lcb;
                        std::push_heap(lcb2_heap.begin(), lcb2_heap.end(), std::greater<float>{});
                        tau2 = lcb2_heap.front();
                    }
                }
                i = j;
            }
            st.bytes_secondary_touched = tiles_touched * kTileSize * sec_bytes_per_vec;
            for (std::size_t p = 0; p < s1_surv.size(); ++p) {
                if (s2_ucb[p] >= tau2) {
                    s2_cands.emplace_back(s2_est[p], s1_surv[p]);
                }
            }
            st.n_stage2_survivors = s2_cands.size();
        }

        // Exact reranking on Stage-2 survivors when raw vectors are provided
        if (raw_vectors != nullptr) {
            st.n_reranked = s2_cands.size();
            for (auto& [sc, vid] : s2_cands) {
                sc = dot_f32_exact(q_rot, raw_vectors + static_cast<std::size_t>(vid) * dim, dim);
            }
        }
        const std::size_t k_out = std::min(top_k, s2_cands.size());
        std::partial_sort(
            s2_cands.begin(),
            s2_cands.begin() + static_cast<std::ptrdiff_t>(k_out),
            s2_cands.end(),
            [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
        s2_cands.resize(k_out);
        if (out_stats) *out_stats = st;
        return s2_cands;
    }
};

}  // namespace ez_lattice

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma float_control(pop)
#endif
