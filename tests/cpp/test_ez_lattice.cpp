#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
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

static void reseal_ezkv_sha256(std::vector<std::uint8_t>& blob) {
    if (blob.size() < ezkv::kMinFileBytes) return;
    const std::size_t body_len = blob.size() - ezkv::kDigestBytes;
    const auto digest = ezkv::sha256_bytes(blob.data(), body_len);
    std::memcpy(blob.data() + body_len, digest.data(), ezkv::kDigestBytes);
}

static ezkv::EzKvArtifactV1 make_synthetic_ezkv(
    std::uint32_t profile_id,
    std::uint32_t num_layers,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> cap_dist(10.0f, 250.0f);

    ezkv::EzKvArtifactV1 art{};
    art.header.magic = ezkv::kMagic;
    art.header.version = ezkv::kVersion;
    art.header.profile_id = profile_id;
    art.header.num_layers = num_layers;
    art.header.num_kv_heads = num_kv_heads;
    art.header.head_dim = head_dim;
    art.header.sink_tokens = 4u;
    art.header.recency_tokens = 64u;
    art.header.flags = 1u;
    for (std::size_t i = 0u; i < 16u; ++i) {
        art.header.model_sha256_prefix[i] = static_cast<std::uint8_t>(i);
    }

    const std::size_t lh = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(num_kv_heads);
    const std::size_t p = static_cast<std::size_t>(head_dim / 2u);
    art.mu_k_pre.resize(lh * head_dim);
    art.perm_pairs.resize(lh * p);
    art.top_pair_count.resize(lh);
    art.ood_cap_scale.resize(lh);

    for (float& v : art.mu_k_pre) {
        v = norm(rng);
    }
    for (std::size_t idx = 0u; idx < lh; ++idx) {
        std::vector<std::uint8_t> row(p);
        for (std::size_t j = 0u; j < p; ++j) {
            row[j] = static_cast<std::uint8_t>(j);
        }
        std::shuffle(row.begin(), row.end(), rng);
        std::memcpy(art.perm_pairs.data() + idx * p, row.data(), p);
        art.top_pair_count[idx] = static_cast<std::uint8_t>(std::min<std::size_t>(8u, p));
        art.ood_cap_scale[idx] = cap_dist(rng);
    }
    return art;
}

static bool test_ezkv_v1_codec_and_hard_negatives() {
    // 1. Official RFC 6234 / NIST SHA-256 test vectors
    {
        const std::string h_empty = ezkv::sha256_hex(nullptr, 0u);
        if (h_empty != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") {
            std::cerr << "FAIL: SHA-256(\"\") mismatch: " << h_empty << "\n";
            return false;
        }
        const char* msg_abc = "abc";
        const std::string h_abc = ezkv::sha256_hex(
            reinterpret_cast<const std::uint8_t*>(msg_abc), std::strlen(msg_abc));
        if (h_abc != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
            std::cerr << "FAIL: SHA-256(\"abc\") mismatch: " << h_abc << "\n";
            return false;
        }
        const char* msg_448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        const std::string h_448 = ezkv::sha256_hex(
            reinterpret_cast<const std::uint8_t*>(msg_448), std::strlen(msg_448));
        if (h_448 != "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") {
            std::cerr << "FAIL: SHA-256(448-bit 2-block) mismatch: " << h_448 << "\n";
            return false;
        }
    }

    // 2. Profile 1 (64 B) & Profile 2 (96 B) budget helpers
    {
        std::string err;
        ezkv::EzKvProfileBudget b1{}, b2{}, bad{};
        if (!ezkv::ezkv_profile_budget(ezkv::kProfileEzLattice2_64B, 128u, b1, err) ||
            b1.k_bytes != 31u || b1.v_bytes != 33u || b1.total_bytes != 64u || b1.fp16_bytes != 512u) {
            std::cerr << "FAIL: Profile 1 budget mismatch: " << err << "\n";
            return false;
        }
        if (!ezkv::ezkv_profile_budget(ezkv::kProfileEzLattice3_96B, 128u, b2, err) ||
            b2.k_bytes != 46u || b2.v_bytes != 50u || b2.total_bytes != 96u || b2.fp16_bytes != 512u) {
            std::cerr << "FAIL: Profile 2 budget mismatch: " << err << "\n";
            return false;
        }
        if (ezkv::ezkv_profile_budget(3u, 128u, bad, err) ||
            ezkv::ezkv_profile_budget(1u, 64u, bad, err)) {
            std::cerr << "FAIL: Invalid profile budget unexpectedly succeeded\n";
            return false;
        }
    }

    // 3. Synthetic Profile 1 & Profile 2 (D=128 & D=64) roundtrip + RoPE expansion bijection
    const std::uint32_t profiles[2] = {ezkv::kProfileEzLattice2_64B, ezkv::kProfileEzLattice3_96B};
    const std::uint32_t dims[2] = {128u, 64u};
    for (std::uint32_t prof : profiles) {
        for (std::uint32_t dim : dims) {
            const auto src = make_synthetic_ezkv(prof, 2u, 3u, dim, 20261227u + prof * 1000u + dim);
            std::vector<std::uint8_t> blob;
            std::string err;
            if (!ezkv::serialize_ezkv_v1(src, blob, err)) {
                std::cerr << "FAIL: serialize_ezkv_v1 failed: " << err << "\n";
                return false;
            }
            const std::uint64_t expected_entry = 4ull * dim + (dim / 2u) + 5ull;
            const std::uint64_t expected_total = 64ull + 6ull * expected_entry + 32ull;
            if (blob.size() != expected_total) {
                std::cerr << "FAIL: serialized byte size mismatch\n";
                return false;
            }

            ezkv::EzKvArtifactV1 rt{};
            if (!ezkv::parse_ezkv_v1(blob, rt, err)) {
                std::cerr << "FAIL: parse_ezkv_v1 roundtrip failed: " << err << "\n";
                return false;
            }
            if (!(rt.header == src.header) ||
                rt.perm_pairs != src.perm_pairs ||
                rt.top_pair_count != src.top_pair_count ||
                rt.mu_k_pre.size() != src.mu_k_pre.size() ||
                rt.ood_cap_scale.size() != src.ood_cap_scale.size()) {
                std::cerr << "FAIL: roundtrip structural mismatch\n";
                return false;
            }
            for (std::size_t i = 0u; i < src.mu_k_pre.size(); ++i) {
                if (f32_bits(rt.mu_k_pre[i]) != f32_bits(src.mu_k_pre[i])) {
                    std::cerr << "FAIL: roundtrip mu_k_pre bit mismatch\n";
                    return false;
                }
            }
            for (std::size_t i = 0u; i < src.ood_cap_scale.size(); ++i) {
                if (f32_bits(rt.ood_cap_scale[i]) != f32_bits(src.ood_cap_scale[i])) {
                    std::cerr << "FAIL: roundtrip ood_cap_scale bit mismatch\n";
                    return false;
                }
            }

            std::vector<std::uint8_t> blob2;
            if (!ezkv::serialize_ezkv_v1(rt, blob2, err) || blob2 != blob) {
                std::cerr << "FAIL: re-serialization not bit-exact\n";
                return false;
            }

            // Whole-pair RoPE coordinate expansion bijection: (r, r + p)
            const std::size_t p = dim / 2u;
            for (std::uint32_t l = 0u; l < rt.header.num_layers; ++l) {
                for (std::uint32_t h = 0u; h < rt.header.num_kv_heads; ++h) {
                    std::vector<std::uint16_t> dim_perm;
                    if (!rt.expand_dim_permutation(l, h, dim_perm, err) || dim_perm.size() != dim) {
                        std::cerr << "FAIL: expand_dim_permutation failed: " << err << "\n";
                        return false;
                    }
                    std::vector<std::uint8_t> seen(dim, 0u);
                    for (std::size_t j = 0u; j < p; ++j) {
                        const std::uint16_t c0 = dim_perm[2u * j + 0u];
                        const std::uint16_t c1 = dim_perm[2u * j + 1u];
                        if (c0 >= p || c1 != static_cast<std::uint16_t>(c0 + p) ||
                            seen[c0] != 0u || seen[c1] != 0u) {
                            std::cerr << "FAIL: RoPE expansion pair bijection violated\n";
                            return false;
                        }
                        seen[c0] = 1u;
                        seen[c1] = 1u;
                    }
                }
            }
        }
    }

    // 4. Max uint8 pair boundary (head_dim=512) & finite zero ood_cap_scale (0.0f / -0.0f)
    {
        const auto art512 = make_synthetic_ezkv(ezkv::kProfileEzLattice2_64B, 1u, 1u, 512u, 777u);
        std::vector<std::uint8_t> blob512;
        std::string err;
        ezkv::EzKvArtifactV1 rt512{};
        if (!ezkv::serialize_ezkv_v1(art512, blob512, err) ||
            !ezkv::parse_ezkv_v1(blob512, rt512, err)) {
            std::cerr << "FAIL: head_dim=512 boundary roundtrip failed: " << err << "\n";
            return false;
        }

        auto art_zero_cap = make_synthetic_ezkv(ezkv::kProfileEzLattice2_64B, 1u, 2u, 64u, 778u);
        art_zero_cap.ood_cap_scale[0] = 0.0f;
        art_zero_cap.ood_cap_scale[1] = -0.0f;
        std::vector<std::uint8_t> blob_zero;
        ezkv::EzKvArtifactV1 rt_zero{};
        if (!ezkv::serialize_ezkv_v1(art_zero_cap, blob_zero, err) ||
            !ezkv::parse_ezkv_v1(blob_zero, rt_zero, err) ||
            f32_bits(rt_zero.ood_cap_scale[0]) != f32_bits(0.0f) ||
            f32_bits(rt_zero.ood_cap_scale[1]) != f32_bits(-0.0f)) {
            std::cerr << "FAIL: zero/-0.0 ood_cap_scale roundtrip failed: " << err << "\n";
            return false;
        }
    }

    // 5. Fail-closed negative controls (all MUST reject)
    const auto base_art = make_synthetic_ezkv(ezkv::kProfileEzLattice2_64B, 1u, 2u, 64u, 9001u);
    std::vector<std::uint8_t> base_blob;
    std::string ser_err;
    if (!ezkv::serialize_ezkv_v1(base_art, base_blob, ser_err)) {
        std::cerr << "FAIL: base serialize failed: " << ser_err << "\n";
        return false;
    }

    auto expect_reject = [](const char* label, const std::vector<std::uint8_t>& raw) -> bool {
        ezkv::EzKvArtifactV1 out{};
        std::string err;
        if (ezkv::parse_ezkv_v1(raw, out, err)) {
            std::cerr << "FAIL: Negative control '" << label << "' unexpectedly accepted!\n";
            return false;
        }
        return true;
    };

    // (a) Bad magic (resealed SHA-256)
    {
        auto b = base_blob;
        std::memcpy(b.data(), "BADMAGIC", 8u);
        reseal_ezkv_sha256(b);
        if (!expect_reject("bad_magic", b)) return false;
    }
    // (b) Bad version (resealed SHA-256)
    {
        auto b = base_blob;
        ezkv::detail::write_u32_le(b.data() + 8u, 2u);
        reseal_ezkv_sha256(b);
        if (!expect_reject("bad_version", b)) return false;
    }
    // (c) Bad profile (resealed SHA-256)
    {
        auto b = base_blob;
        ezkv::detail::write_u32_le(b.data() + 12u, 3u);
        reseal_ezkv_sha256(b);
        if (!expect_reject("bad_profile", b)) return false;
    }
    // (d) Odd head_dim (resealed SHA-256)
    {
        auto b = base_blob;
        ezkv::detail::write_u32_le(b.data() + 24u, 63u);
        reseal_ezkv_sha256(b);
        if (!expect_reject("odd_head_dim", b)) return false;
    }
    // (e) num_pairs > 256 (head_dim = 514, resealed SHA-256)
    {
        auto b = base_blob;
        ezkv::detail::write_u32_le(b.data() + 24u, 514u);
        reseal_ezkv_sha256(b);
        if (!expect_reject("num_pairs_gt_256", b)) return false;
    }
    // (f) Truncated payload (and short header)
    {
        std::vector<std::uint8_t> trunc(base_blob.begin(), base_blob.end() - 10);
        if (!expect_reject("truncated_payload", trunc)) return false;
        std::vector<std::uint8_t> short_hdr(base_blob.begin(), base_blob.begin() + 32);
        if (!expect_reject("truncated_header", short_hdr)) return false;
    }
    // (g) 1-bit SHA-256 tamper (trailing digest and payload bit)
    {
        auto b1 = base_blob;
        b1.back() ^= 0x01u;
        if (!expect_reject("sha256_digest_1bit_tamper", b1)) return false;
        auto b2 = base_blob;
        b2[ezkv::kHeaderBytes + 5u] ^= 0x80u;
        if (!expect_reject("sha256_payload_1bit_tamper", b2)) return false;
    }
    // (h) Duplicate perm_pairs (resealed SHA-256)
    {
        auto b = base_blob;
        const std::size_t perm_off = ezkv::kHeaderBytes + (2u * 64u * 4u);
        b[perm_off + 1u] = b[perm_off];
        reseal_ezkv_sha256(b);
        if (!expect_reject("duplicate_perm_pairs", b)) return false;
    }
    // (i) Non-finite mu_k_pre, negative/non-finite ood_cap_scale, nonzero reserved, bad top_pair_count
    {
        const float bad_mus[3] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };
        for (float bm : bad_mus) {
            auto b = base_blob;
            ezkv::detail::write_f32_le(b.data() + ezkv::kHeaderBytes, bm);
            reseal_ezkv_sha256(b);
            if (!expect_reject("nonfinite_mu_k_pre", b)) return false;
        }

        const std::size_t cap_off =
            ezkv::kHeaderBytes + (2u * 64u * 4u) + (2u * 32u) + 2u;
        const float bad_caps[5] = {
            -1.0f,
            -0.001f,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };
        for (float bc : bad_caps) {
            auto b = base_blob;
            ezkv::detail::write_f32_le(b.data() + cap_off, bc);
            reseal_ezkv_sha256(b);
            if (!expect_reject("negative_or_nonfinite_ood_cap_scale", b)) return false;
        }

        auto b_res = base_blob;
        b_res[56u] = 0x01u;
        reseal_ezkv_sha256(b_res);
        if (!expect_reject("nonzero_reserved_bytes", b_res)) return false;

        auto b_top = base_blob;
        const std::size_t top_off = ezkv::kHeaderBytes + (2u * 64u * 4u) + (2u * 32u);
        b_top[top_off] = 33u;  // > num_pairs (32)
        reseal_ezkv_sha256(b_top);
        if (!expect_reject("top_pair_count_gt_num_pairs", b_top)) return false;
    }

    // (j) Unvalidated oversized-header expand_dim_permutation overflow guard
    {
        ezkv::EzKvArtifactV1 hostile{};
        hostile.header.magic = ezkv::kMagic;
        hostile.header.version = ezkv::kVersion;
        hostile.header.profile_id = ezkv::kProfileEzLattice2_64B;
        hostile.header.num_layers = 0xFFFFFFFFu;
        hostile.header.num_kv_heads = 0xFFFFFFFFu;
        hostile.header.head_dim = 128u;
        hostile.perm_pairs.resize(64u);
        for (std::size_t j = 0u; j < 64u; ++j) hostile.perm_pairs[j] = static_cast<std::uint8_t>(j);
        std::vector<std::uint16_t> out_dim;
        std::string err;
        if (hostile.expand_dim_permutation(0xFFFFFFFEu, 0xFFFFFFFEu, out_dim, err)) {
            std::cerr << "FAIL: Oversized-header expand_dim_permutation unexpectedly succeeded!\n";
            return false;
        }
        hostile.header.num_layers = 100000u;
        hostile.header.num_kv_heads = 100000u;
        if (hostile.expand_dim_permutation(99999u, 99999u, out_dim, err)) {
            std::cerr << "FAIL: Undersized perm_pairs expand_dim_permutation unexpectedly succeeded!\n";
            return false;
        }
    }

    std::cout << "[ezkv_v1]     RFC6234 SHA-256 + Profile1/2 roundtrip + 9+ fail-closed controls PASS\n";
    return true;
}

static int run_verify_ezkv_cli(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "FAIL: unable to open .ezkv file: " << path << "\n";
        return 2;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) {
        std::cerr << "FAIL: unable to determine .ezkv file size: " << path << "\n";
        return 2;
    }
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        std::cerr << "FAIL: unable to read .ezkv file: " << path << "\n";
        return 2;
    }

    ezkv::EzKvArtifactV1 art{};
    std::string err;
    if (!ezkv::parse_ezkv_v1(raw, art, err)) {
        std::cerr << "FAIL: invalid .ezkv (" << err << ")\n";
        return 1;
    }

    const std::string digest_hex = ezkv::sha256_hex(art.sha256_digest);
    const std::uint64_t entry_bytes = art.header.entry_bytes();
    const std::uint64_t total_bytes = static_cast<std::uint64_t>(raw.size());
    const unsigned top0 = static_cast<unsigned>(art.top_pair_count[0]);
    const float mu0 = art.mu_k_pre[0];
    const unsigned perm0 = static_cast<unsigned>(art.perm_pairs[0]);

    char mu_buf[64]{};
    std::snprintf(mu_buf, sizeof(mu_buf), "%.9g", static_cast<double>(mu0));

    std::printf(
        "{\"profile_id\":%u,\"num_layers\":%u,\"num_kv_heads\":%u,\"head_dim\":%u,"
        "\"entry_bytes\":%llu,\"total_bytes\":%llu,\"sha256_hex\":\"%s\","
        "\"layer0_head0_top_pairs\":%u,\"layer0_head0_mu0\":%s,\"layer0_head0_perm0\":%u}\n",
        art.header.profile_id,
        art.header.num_layers,
        art.header.num_kv_heads,
        art.header.head_dim,
        static_cast<unsigned long long>(entry_bytes),
        static_cast<unsigned long long>(total_bytes),
        digest_hex.c_str(),
        top0,
        mu_buf,
        perm0);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--verify-ezkv") == 0) {
        if (argc != 3) {
            std::cerr << "Usage: test_ez_lattice --verify-ezkv <path>\n";
            return 2;
        }
        return run_verify_ezkv_cli(argv[2]);
    }
    std::cout << "=== EZ-Lattice C++20 Test Suite (" << active_simd_backend() << ") ===\n";
    if (!test_algebraic_tables()) return 1;
    if (!test_100k_cross_isa_parity()) return 1;
    if (!test_progressive_capcover_and_siftmax()) return 1;
    if (!test_ezkv_v1_codec_and_hard_negatives()) return 1;
    std::cout << "ALL C++20 TESTS PASSED (0 mismatches, 0 FN).\n";
    return 0;
}
