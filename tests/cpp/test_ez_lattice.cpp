#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "ez_lattice/ez_lattice.hpp"

using namespace ez_lattice;

static std::uint32_t f32_bits(float x) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static bool test_algebraic_tables() {
    const auto& tb = algebraic_tables();
    // 1. G8 weight enumerator: 1 + 39 z^8 + 176 z^12 + 39 z^16 + z^24
    int w0 = 0, w8 = 0, w12 = 0, w16 = 0, w24 = 0, wOther = 0;
    for (std::size_t m = 0; m < 256u; ++m) {
        const auto w = detail::popcount24(tb.g8_bits[m]);
        if (w == 0u) ++w0;
        else if (w == 8u) ++w8;
        else if (w == 12u) ++w12;
        else if (w == 16u) ++w16;
        else if (w == 24u) ++w24;
        else ++wOther;
    }
    if (!(w0 == 1 && w8 == 39 && w12 == 176 && w16 == 39 && w24 == 1 && wOther == 0)) {
        std::cerr << "FAIL: G8 weight enumerator mismatch\n";
        return false;
    }
    // 2. NR16 weight enumerator: 1 + 112 z^6 + 30 z^8 + 112 z^10 + z^16
    int n0 = 0, n6 = 0, n8 = 0, n10 = 0, n16 = 0, nOther = 0;
    for (std::size_t m = 0; m < 256u; ++m) {
        const auto w = detail::popcount24(tb.nr16_bits[m]);
        if (w == 0u) ++n0;
        else if (w == 6u) ++n6;
        else if (w == 8u) ++n8;
        else if (w == 10u) ++n10;
        else if (w == 16u) ++n16;
        else ++nOther;
    }
    if (!(n0 == 1 && n6 == 112 && n8 == 30 && n10 == 112 && n16 == 1 && nOther == 0)) {
        std::cerr << "FAIL: NR16 weight enumerator mismatch\n";
        return false;
    }
    // 3. E8 spherical 256-pt exact norm^2 == 2
    for (std::size_t m = 0; m < 256u; ++m) {
        float s = 0.0f;
        for (int j = 0; j < 8; ++j) s += tb.e8_pts[m][j] * tb.e8_pts[m][j];
        if (std::fabs(s - 2.0f) > 1e-5f) {
            std::cerr << "FAIL: E8 spherical norm^2 mismatch at m=" << m << ": " << s << "\n";
            return false;
        }
    }
    return true;
}

static bool test_100k_cross_isa_parity() {
    // 100,003 vectors (non-tile-multiple!) exercising ALL 9 active codecs in one composite schedule!
    // Dimension = 4 + 4 + 8 + 8 + 16 + 24 + 24 + 24 + 24 + 16(drop) = 152 dims.
    constexpr std::size_t N = 100003u;
    constexpr std::uint32_t D = 152u;

    const std::vector<BandDescriptor> bands = {
        {0u,   4u,  BandCodec::TopScalar8b, true},
        {4u,   4u,  BandCodec::TopScalar4b, true},
        {8u,   8u,  BandCodec::Scalar2b,    true},
        {16u,  8u,  BandCodec::E8Q,         true},
        {24u,  16u, BandCodec::NR16,        true},
        {40u,  24u, BandCodec::GolayG8,     false},
        {64u,  24u, BandCodec::GolayG24,    false},
        {88u,  24u, BandCodec::LeechShape3, false},
        {112u, 24u, BandCodec::TwoGolay,    false},
        {136u, 16u, BandCodec::Drop0b,      false},
    };

    std::mt19937 rng(20261215u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> z(N * D, 0.0f);

    // Fill with realistic anisotropic decaying spectrum + edge cases!
    for (std::size_t i = 0; i < N; ++i) {
        float* row = z.data() + i * D;
        if (i == 0u) {
            // Edge case 0: exact all-zeros rank-deficient vector
            continue;
        } else if (i == 1u) {
            // Edge case 1: extreme outlier spike on top-4 + tiny tail
            row[0] = 500.0f; row[1] = -300.0f; row[2] = 120.0f; row[3] = -80.0f;
            for (std::uint32_t d = 4; d < D; ++d) row[d] = 1e-4f * ((d & 1u) ? -1.0f : 1.0f);
        } else if (i == 2u) {
            // Edge case 2: antipodal twin of vector 1
            for (std::uint32_t d = 0; d < D; ++d) row[d] = -z[1u * D + d];
        } else {
            for (std::uint32_t d = 0; d < D; ++d) {
                const float scale = (d < 8u) ? 4.0f : ((d < 32u) ? 1.5f : ((d < 128u) ? 0.5f : 0.08f));
                row[d] = norm(rng) * scale;
            }
        }
    }

    SplitSlabIndex idx;
    idx.build(z.data(), N, D, bands);

    // Test 3 distinct random queries against all 100,003 vectors -> >300,000 exact bit comparisons!
    std::vector<float> q(D);
    std::vector<float> scores_scalar(N), err_scalar(N);
    std::vector<float> scores_simd(N), err_simd(N);

    std::size_t mismatches = 0;
    std::vector<float> sw_scalar(N), sw_simd(N);
    std::size_t l2_gt_l1 = 0;
    for (int qi = 0; qi < 3; ++qi) {
        for (std::uint32_t d = 0; d < D; ++d) q[d] = norm(rng);
        const QueryPrepared qp = idx.prepare_query(q.data());
        idx.score_all(qp, scores_scalar.data(), err_scalar.data(), true, BoundMode::DeterministicCS);
        idx.score_all(qp, scores_simd.data(), err_simd.data(), false, BoundMode::DeterministicCS);
        idx.score_all(qp, scores_scalar.data(), sw_scalar.data(), true, BoundMode::SphericalWilson, 2.5758f);
        idx.score_all(qp, scores_simd.data(), sw_simd.data(), false, BoundMode::SphericalWilson, 2.5758f);
        for (std::size_t i = 0; i < N; ++i) {
            if (f32_bits(scores_scalar[i]) != f32_bits(scores_simd[i]) ||
                f32_bits(err_scalar[i]) != f32_bits(err_simd[i]) ||
                f32_bits(sw_scalar[i]) != f32_bits(sw_simd[i])) {
                if (mismatches < 5u) {
                    std::cerr << "MISMATCH q=" << qi << " v=" << i
                              << " scalar=" << scores_scalar[i]
                              << " simd=" << scores_simd[i] << "\n";
                }
                ++mismatches;
            }
            if (sw_simd[i] > err_simd[i] + 1e-6f) {
                ++l2_gt_l1;
            }
        }
    }
    std::cout << "[parity] backend=" << active_simd_backend()
              << " N=" << N << " (3 queries = " << (3u * N) << " CS+SW scores)"
              << " bit_mismatches=" << mismatches << " sw_gt_cs=" << l2_gt_l1 << "\n";
    return mismatches == 0u && l2_gt_l1 == 0u;
}

static bool test_progressive_capcover_and_siftmax() {
    constexpr std::size_t N = 4096u;
    constexpr std::uint32_t D = 96u;
    const std::vector<BandDescriptor> bands = {
        {0u,  8u,  BandCodec::TopScalar4b, true},
        {8u,  16u, BandCodec::E8Q,         true},
        {24u, 24u, BandCodec::TwoGolay,    false},
        {48u, 24u, BandCodec::GolayG24,    false},
        {72u, 24u, BandCodec::Drop0b,      false},
    };

    std::mt19937 rng(424242u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> z(N * D);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::uint32_t d = 0; d < D; ++d) {
            const float w = (d < 8u) ? 3.5f : ((d < 24u) ? 1.8f : ((d < 72u) ? 0.45f : 0.05f));
            z[i * D + d] = norm(rng) * w;
        }
    }

    SplitSlabIndex idx;
    idx.build(z.data(), N, D, bands);

    // 1. Progressive Split-Slab exact Top-10 recall == 1.0000 (0 false prunes under ucb_scale=1.0)
    constexpr std::size_t K = 10u;
    std::size_t total_hits = 0;
    std::size_t total_s1_surv = 0;
    std::size_t cap_fn = 0;
    std::size_t cap_true_pos = 0;
    std::size_t cap_false_pos = 0;
    std::size_t cap_true_neg = 0;

    std::vector<float> q(D);
    for (int qi = 0; qi < 32; ++qi) {
        for (std::uint32_t d = 0; d < D; ++d) {
            const float w = (d < 8u) ? 2.0f : ((d < 24u) ? 1.0f : 0.25f);
            q[d] = norm(rng) * w;
        }
        std::vector<std::pair<float, std::uint32_t>> gt(N);
        for (std::size_t i = 0; i < N; ++i) {
            gt[i] = {dot_f32_exact(q.data(), z.data() + i * D, D), static_cast<std::uint32_t>(i)};
        }
        std::sort(gt.begin(), gt.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        ProgressiveSearchStats st{};
        auto res = idx.search_progressive(q.data(), K, 1.0f, z.data(), &st, false);
        total_s1_surv += st.n_stage1_survivors;

        for (std::size_t k = 0; k < K; ++k) {
            for (const auto& [sc, vid] : res) {
                if (vid == gt[k].second) {
                    ++total_hits;
                    break;
                }
            }
        }

        // 2. CapCover zero-FN semantic bloom filter at tau = 98th percentile (top-2% threshold)
        const float tau = gt[N / 50u].first;
        auto cc = capcover_filter(idx, q.data(), tau, 1e-4f, false);
        for (std::size_t i = 0; i < N; ++i) {
            const float exact_ip = dot_f32_exact(q.data(), z.data() + i * D, D);
            const bool is_pos = (exact_ip >= tau);
            const bool passed = (cc.passes[i] != 0u);
            if (is_pos) {
                ++cap_true_pos;
                if (!passed) ++cap_fn;
            } else {
                if (passed) ++cap_false_pos;
                else ++cap_true_neg;
            }
        }
    }

    const double recall = static_cast<double>(total_hits) / static_cast<double>(32u * K);
    const double s1_prune_pct = 100.0 * (1.0 - static_cast<double>(total_s1_surv) / static_cast<double>(32u * N));
    const double cap_fpr = static_cast<double>(cap_false_pos) / static_cast<double>(cap_false_pos + cap_true_neg);
    std::cout << "[progressive] recall@10=" << recall << " stage1_pruned=" << s1_prune_pct << "%\n";
    std::cout << "[capcover]    fn=" << cap_fn << "/" << cap_true_pos << " fpr=" << cap_fpr << "\n";
    if (total_hits != 32u * K) {
        std::cerr << "FAIL: Progressive zero-FN recall violated (" << total_hits << "/" << (32u * K) << ")\n";
        return false;
    }
    if (cap_fn != 0u) {
        std::cerr << "FAIL: CapCover had " << cap_fn << " false negatives!\n";
        return false;
    }

    // 3. SiftMax Multi-Vector MaxSim exact zero-FN test (256 docs x 16 tokens = 4096 tokens)
    constexpr std::size_t n_docs = 256u;
    constexpr std::size_t toks_per_doc = 16u;
    std::vector<std::uint32_t> offsets(n_docs + 1u);
    for (std::size_t d = 0; d <= n_docs; ++d) offsets[d] = static_cast<std::uint32_t>(d * toks_per_doc);

    SiftMaxIndex sm;
    sm.build(z.data(), N, D, offsets, bands);

    constexpr std::size_t n_qtok = 6u;
    std::vector<float> qtoks(n_qtok * D);
    std::size_t sm_hits = 0;
    std::size_t sm_surv_total = 0;
    for (int qi = 0; qi < 16; ++qi) {
        for (std::size_t t = 0; t < n_qtok * D; ++t) {
            const std::uint32_t d = static_cast<std::uint32_t>(t % D);
            const float w = (d < 8u) ? 2.0f : ((d < 24u) ? 1.0f : 0.25f);
            qtoks[t] = norm(rng) * w;
        }
        std::vector<std::pair<float, std::uint32_t>> gt_docs(n_docs);
        for (std::size_t doc = 0; doc < n_docs; ++doc) {
            float total = 0.0f;
            for (std::size_t qt = 0; qt < n_qtok; ++qt) {
                float best = -1e30f;
                for (std::uint32_t dt = offsets[doc]; dt < offsets[doc + 1u]; ++dt) {
                    const float ip = dot_f32_exact(qtoks.data() + qt * D, z.data() + dt * D, D);
                    if (ip > best) best = ip;
                }
                total += best;
            }
            gt_docs[doc] = {total, static_cast<std::uint32_t>(doc)};
        }
        std::sort(gt_docs.begin(), gt_docs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        SiftMaxStats sst{};
        auto sres = sm.search_maxsim(qtoks.data(), n_qtok, 10u, 1.0f, z.data(), &sst, false);
        sm_surv_total += sst.n_docs_survived;
        for (std::size_t k = 0; k < 10u; ++k) {
            for (const auto& [sc, did] : sres) {
                if (did == gt_docs[k].second) {
                    ++sm_hits;
                    break;
                }
            }
        }
    }
    const double sm_prune = 100.0 * (1.0 - static_cast<double>(sm_surv_total) / static_cast<double>(16u * n_docs));
    std::cout << "[siftmax]     recall@10=" << (static_cast<double>(sm_hits) / 160.0)
              << " docs_pruned=" << sm_prune << "%\n";
    if (sm_hits != 160u) {
        std::cerr << "FAIL: SiftMax recall violated (" << sm_hits << "/160)\n";
        return false;
    }
    return true;
}

int main() {
    std::cout << "=== EZ-Lattice C++20 Test Suite (" << active_simd_backend() << ") ===\n";
    if (!test_algebraic_tables()) return 1;
    if (!test_100k_cross_isa_parity()) return 1;
    if (!test_progressive_capcover_and_siftmax()) return 1;
    std::cout << "ALL C++20 TESTS PASSED (0 mismatches, 0 FN).\n";
    return 0;
}
