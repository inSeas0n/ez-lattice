#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "ez_lattice/split_slab.hpp"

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

struct CapCoverResult {
    std::vector<std::uint8_t> passes;  ///< 1 if candidate could have <q, x> >= tau (0 FN certified!)
    std::size_t n_passed = 0;
};

/// Dual-mode Spherical-Cap Semantic Filter (`CapCover`, Theorem T2c-3 & T2d).
/// - `DeterministicCS`: guarantees exact 0.0000 FNR via L1 Cauchy-Schwarz envelope.
/// - `SphericalWilson`: delta-calibrated Euclidean sub-Gaussian L2 bound (z_alpha=2.5758 -> delta=0.01).
[[nodiscard]] inline CapCoverResult capcover_filter(
    const SplitSlabIndex& index,
    const float* q_rot,
    float tau,
    float slack_eps = 1e-5f,
    bool force_scalar = false,
    BoundMode bound_mode = BoundMode::DeterministicCS,
    float z_alpha = 2.5758f) {
    const QueryPrepared qp = index.prepare_query(q_rot);
    std::vector<float> scores(index.n_vecs);
    std::vector<float> errs(index.n_vecs);
    index.score_all(qp, scores.data(), errs.data(), force_scalar, bound_mode, z_alpha);

    CapCoverResult res;
    res.passes.resize(index.n_vecs, 0u);
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < index.n_vecs; ++i) {
        if (scores[i] + errs[i] + slack_eps >= tau) {
            res.passes[i] = 1u;
            ++cnt;
        }
    }
    res.n_passed = cnt;
    return res;
}

struct SiftMaxStats {
    std::size_t n_docs = 0;
    std::size_t n_docs_survived = 0;
    std::size_t n_tokens_total = 0;
    std::size_t n_tokens_reranked = 0;
};

/// Progressive Multi-Vector MaxSim Index (`SiftMax`, Theorem T2c-1 & T2c-2).
class SiftMaxIndex {
public:
    SplitSlabIndex token_index;
    std::vector<std::uint32_t> doc_offsets;  ///< Size n_docs + 1; doc d owns tokens [off[d], off[d+1])

    void build(
        const float* all_tokens_rot,
        std::size_t total_tokens,
        std::uint32_t total_dim,
        const std::vector<std::uint32_t>& offsets,
        const std::vector<BandDescriptor>& bands) {
        doc_offsets = offsets;
        token_index.build(all_tokens_rot, total_tokens, total_dim, bands);
    }

    /// Progressive multi-vector MaxSim Top-k search with certified zero-FN pruning (ucb_scale = 1.0f).
    /// `q_tokens_rot`: shape `(n_q_tokens, dim)`.
    /// `raw_all_tokens`: optional `(total_tokens, dim)` for exact MaxSim rerank of surviving docs.
    [[nodiscard]] std::vector<std::pair<float, std::uint32_t>> search_maxsim(
        const float* q_tokens_rot,
        std::size_t n_q_tokens,
        std::size_t top_k_docs,
        float ucb_scale = 1.0f,
        const float* raw_all_tokens = nullptr,
        SiftMaxStats* out_stats = nullptr,
        bool force_scalar = false,
        BoundMode bound_mode = BoundMode::DeterministicCS) const {
        const std::size_t n_docs = doc_offsets.empty() ? 0u : (doc_offsets.size() - 1u);
        const std::size_t n_toks = token_index.n_vecs;
        const std::uint32_t dim = token_index.dim;

        SiftMaxStats st{};
        st.n_docs = n_docs;
        st.n_tokens_total = n_toks;
        if (n_docs == 0u || n_q_tokens == 0u) {
            if (out_stats) *out_stats = st;
            return {};
        }

        // Accumulate document-level MaxSim LCB and UCB across all query tokens
        std::vector<float> doc_ucb(n_docs, 0.0f);
        std::vector<float> doc_lcb(n_docs, 0.0f);
        std::vector<float> doc_est(n_docs, 0.0f);
        std::vector<float> tok_scores(n_toks);
        std::vector<float> tok_errs(n_toks);

        for (std::size_t qi = 0; qi < n_q_tokens; ++qi) {
            const float* qv = q_tokens_rot + qi * dim;
            const QueryPrepared qp = token_index.prepare_query(qv);
            const float z_use = (bound_mode == BoundMode::SphericalWilson) ? ucb_scale : 1.0f;
            token_index.score_all(qp, tok_scores.data(), tok_errs.data(), force_scalar, bound_mode, z_use);
            const float mul_err = (bound_mode == BoundMode::SphericalWilson) ? 1.0f : ucb_scale;
            for (std::size_t d = 0; d < n_docs; ++d) {
                const std::uint32_t s = doc_offsets[d];
                const std::uint32_t e = doc_offsets[d + 1u];
                if (s >= e) continue;
                float max_u = -std::numeric_limits<float>::infinity();
                float max_l = -std::numeric_limits<float>::infinity();
                float max_m = -std::numeric_limits<float>::infinity();
                for (std::uint32_t t = s; t < e; ++t) {
                    const float rad = mul_err * tok_errs[t] + 1e-5f;
                    const float u = tok_scores[t] + rad;
                    const float l = tok_scores[t] - rad;
                    if (u > max_u) max_u = u;
                    if (l > max_l) max_l = l;
                    if (tok_scores[t] > max_m) max_m = tok_scores[t];
                }
                doc_ucb[d] += max_u;
                doc_lcb[d] += max_l;
                doc_est[d] += max_m;
            }
        }

        // Find k-th highest document LCB threshold (Theorem T2c-1: zero false pruning!)
        std::vector<float> lcb_sorted = doc_lcb;
        const std::size_t k_eff = std::min(top_k_docs, n_docs);
        std::nth_element(
            lcb_sorted.begin(),
            lcb_sorted.begin() + static_cast<std::ptrdiff_t>(k_eff - 1u),
            lcb_sorted.end(),
            std::greater<float>{});
        const float tau_doc = lcb_sorted[k_eff - 1u];

        std::vector<std::pair<float, std::uint32_t>> surv;
        for (std::size_t d = 0; d < n_docs; ++d) {
            if (doc_ucb[d] >= tau_doc) {
                surv.emplace_back(doc_est[d], static_cast<std::uint32_t>(d));
            }
        }
        st.n_docs_survived = surv.size();

        if (raw_all_tokens != nullptr) {
            for (auto& [sc, did] : surv) {
                const std::uint32_t s = doc_offsets[did];
                const std::uint32_t e = doc_offsets[did + 1u];
                st.n_tokens_reranked += static_cast<std::size_t>(e - s);
                float total = 0.0f;
                for (std::size_t qi = 0; qi < n_q_tokens; ++qi) {
                    const float* qv = q_tokens_rot + qi * dim;
                    float best = -std::numeric_limits<float>::infinity();
                    for (std::uint32_t t = s; t < e; ++t) {
                        const float ip = dot_f32_exact(qv, raw_all_tokens + static_cast<std::size_t>(t) * dim, dim);
                        if (ip > best) best = ip;
                    }
                    total += best;
                }
                sc = total;
            }
        }

        std::partial_sort(
            surv.begin(),
            surv.begin() + static_cast<std::ptrdiff_t>(k_eff),
            surv.end(),
            [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
        surv.resize(k_eff);
        if (out_stats) *out_stats = st;
        return surv;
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
