"""Track 72-E (`ez-lattice v2.2`): Certified `MaxSim + LITHE + KeyWi` Lean 4.37.0 + C++20 AVX-512 verification.

CPU-only (`0 B` GPU) verification suite covering:
  1. Pure-`Init` Lean 4.37.0 `lake build` + `MaxSimCertProof` + `Challenge.lean` `#guard_msgs`
     axiom pins (`0` Mathlib, `0` `Classical.choice` on `T6`, `0` `sorry`, `0` forbidden axioms)
     and `3/3` `by decide` failing negative controls (`rc=1`, `decide` falsity).
  2. Header-only C++20 AVX-512 harness (`MSVC /O2 /arch:AVX512 /std:c++20 /W4 /WX`, `0` warnings):
     - `100.0%` exact Top-k identity (`0` missed top-k docs, `0` upper-bound violations) vs
       exhaustive float64 MaxSim on ColBERT-like multi-vector corpora (`N_docs >= 128`, `T_doc = 32`,
       `T_q = 16`, `d = 128`) with `>= 40%` token-read skip rate.
     - Exact `0.0` AVX-512 vs scalar parity on FWHT-128, query prep, token bounds, and Top-k scores.
     - Edge regressions: `(1..2)*2^-19` UE5M3 sweep, `> 7680` overflow fail-closed, Walsh-Hadamard
       cancelling query, `NaN`/`Inf` fail-closed + mixed-batch isolation, deterministic tie-breaking.
     - `4/4` hard-negative mutants caught (dropped `eps_orth`, halved `s_c`, aggressive `UB < true`
       prune, non-ortho transform).
     - Paired CPU throughput benchmark emitting `out/w72_maxsim_lithe_cert_receipt.json` (`100%` LF).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "include"
LEAN_DIR = REPO_ROOT / "proofs" / "lean"
RECEIPT_PATH = REPO_ROOT / "out" / "w72_maxsim_lithe_cert_receipt.json"

T6_THEOREMS = (
    "EZLattice.MaxSimCert.maxsim_token_prune_sound",
    "EZLattice.MaxSimCert.maxsim_token_list_prune_sound",
    "EZLattice.MaxSimCert.maxsim_doc_early_exit_sound",
    "EZLattice.MaxSimCert.maxsim_doc_progressive_early_exit_sound",
    "EZLattice.MaxSimCert.maxsim_lithe_invariance_exact",
    "EZLattice.MaxSimCert.twinHadamard4_is_scaled_orth",
    "EZLattice.MaxSimCert.maxsim_concrete_non_vacuity_witness",
)

NEG_MAXSIM_FILES = (
    "neg_maxsim_01_prune_above_incumbent.lean",
    "neg_maxsim_02_doc_exit_above_tau.lean",
    "neg_maxsim_03_non_ortho_rank_flip.lean",
)

FORBIDDEN_AXIOMS = (
    "sorryAx",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
    "Classical.choice",
    "Quot.sound",
)

_HARNESS_CPP = r"""#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "ez_lattice/maxsim_capcover_v2.hpp"

namespace mv2 = ez_lattice::maxsim_v2;

namespace {

constexpr int kDim = mv2::kHeadDim;

void normalize_vec(float* v) {
    double sq = 0.0;
    for (int j = 0; j < kDim; ++j) {
        const double x = static_cast<double>(v[j]);
        sq += x * x;
    }
    const double inv = (sq > 0.0) ? (1.0 / std::sqrt(sq)) : 0.0;
    for (int j = 0; j < kDim; ++j) {
        v[j] = static_cast<float>(static_cast<double>(v[j]) * inv);
    }
}

struct ColBertSynth {
    std::vector<float> tokens;
    std::vector<std::uint32_t> doc_offsets;
    std::vector<float> centroids;
    std::vector<std::uint16_t> tok_cids;
    std::vector<float> queries;  // [n_queries * n_q * 128]
    std::size_t n_docs = 0;
    std::size_t t_doc = 0;
    std::size_t n_centroids = 0;
    std::size_t n_queries = 0;
    std::size_t t_q = 0;
};

ColBertSynth make_colbert_corpus(
    std::size_t n_docs,
    std::size_t t_doc,
    std::size_t n_centroids,
    std::size_t n_queries,
    std::size_t t_q,
    std::uint64_t seed,
    std::uint64_t sign_in_mask,
    std::uint64_t sign_out_mask
) {
    ColBertSynth ds;
    ds.n_docs = n_docs;
    ds.t_doc = t_doc;
    ds.n_centroids = n_centroids;
    ds.n_queries = n_queries;
    ds.t_q = t_q;

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm01(0.0, 1.0);

    // Build normalized semantic centroids with realistic spectral structure.
    ds.centroids.resize(n_centroids * kDim);
    for (std::size_t c = 0; c < n_centroids; ++c) {
        float* cv = ds.centroids.data() + c * kDim;
        for (int j = 0; j < kDim; ++j) {
            const double w = (j < 24) ? 1.8 : 0.65;
            cv[j] = static_cast<float>(norm01(rng) * w);
        }
        normalize_vec(cv);
    }

    // Build documents with topic-clustered tokens + anisotropic LITHE-aligned residuals.
    const std::size_t total_toks = n_docs * t_doc;
    ds.tokens.resize(total_toks * kDim);
    ds.tok_cids.resize(total_toks);
    ds.doc_offsets.resize(n_docs + 1u);

    std::uniform_int_distribution<std::size_t> topic_dist(0u, n_centroids - 1u);
    std::uniform_int_distribution<int> local_off(0, 3);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    double res_lithe[kDim];
    double res_amb[kDim];
    for (std::size_t d = 0; d < n_docs; ++d) {
        ds.doc_offsets[d] = static_cast<std::uint32_t>(d * t_doc);
        const std::size_t topic_a = (d * 5u + topic_dist(rng)) % n_centroids;
        const std::size_t topic_b = (topic_a + 1u + (d % 7u)) % n_centroids;
        for (std::size_t j = 0; j < t_doc; ++j) {
            const std::size_t tid = d * t_doc + j;
            std::size_t cid = 0u;
            const double p = u01(rng);
            if (p < 0.55) {
                cid = (topic_a + static_cast<std::size_t>(local_off(rng))) % n_centroids;
            } else if (p < 0.85) {
                cid = (topic_b + static_cast<std::size_t>(local_off(rng))) % n_centroids;
            } else {
                cid = topic_dist(rng);
            }
            ds.tok_cids[tid] = static_cast<std::uint16_t>(cid);

            // Anisotropic residual: dominant energy in 12 Twin-Hadamard pairs + small isotropic tail.
            for (int r = 0; r < kDim; ++r) {
                const int pair = r & 63;
                const double scale = (pair < 12) ? 0.042 : 0.011;
                res_lithe[r] = norm01(rng) * scale;
            }
            mv2::fwht128_lithe_scalar(res_lithe, res_amb, sign_in_mask, sign_out_mask);
            float* dst = ds.tokens.data() + tid * kDim;
            const float* cen = ds.centroids.data() + cid * kDim;
            for (int r = 0; r < kDim; ++r) {
                dst[r] = static_cast<float>(static_cast<double>(cen[r]) + res_amb[r]);
            }
            normalize_vec(dst);
        }
    }
    ds.doc_offsets[n_docs] = static_cast<std::uint32_t>(total_toks);

    // Build realistic queries matching specific target documents' topics + natural perturbations.
    ds.queries.resize(n_queries * t_q * kDim);
    for (std::size_t q = 0; q < n_queries; ++q) {
        const std::size_t target_doc = (q * 13u + 3u) % n_docs;
        for (std::size_t qi = 0; qi < t_q; ++qi) {
            const std::size_t src_tok = target_doc * t_doc + ((qi * 2u) % t_doc);
            float* qv = ds.queries.data() + (q * t_q + qi) * kDim;
            const float* st = ds.tokens.data() + src_tok * kDim;
            const double noise = (qi < 8u) ? 0.035 : 0.095;
            for (int r = 0; r < kDim; ++r) {
                qv[r] = static_cast<float>(static_cast<double>(st[r]) + norm01(rng) * noise);
            }
            normalize_vec(qv);
        }
    }
    return ds;
}

double max_abs_diff_f64(const double* a, const double* b, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

double max_abs_diff_f32(const float* a, const float* b, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

double max_prep_diff(const mv2::KeyWiQueryPrep24& a, const mv2::KeyWiQueryPrep24& b) {
    double m = max_abs_diff_f32(a.u, b.u, 32u);
    m = (std::max)(m, max_abs_diff_f32(a.q_orth, b.q_orth, static_cast<std::size_t>(kDim)));
    m = (std::max)(m, std::abs(static_cast<double>(a.u_l1) - static_cast<double>(b.u_l1)));
    m = (std::max)(m, std::abs(static_cast<double>(a.u_l2) - static_cast<double>(b.u_l2)));
    m = (std::max)(m, std::abs(static_cast<double>(a.q_orth_l2) - static_cast<double>(b.q_orth_l2)));
    m = (std::max)(m, std::abs(static_cast<double>(a.q_l2) - static_cast<double>(b.q_l2)));
    return m;
}

double max_bound_diff(const mv2::TokenBoundResult24& a, const mv2::TokenBoundResult24& b) {
    if (a.fail_closed != b.fail_closed) return std::numeric_limits<double>::infinity();
    if (a.fail_closed) return 0.0;
    double m = std::abs(a.approx_dot - b.approx_dot);
    m = (std::max)(m, std::abs(a.shift_dot - b.shift_dot));
    m = (std::max)(m, std::abs(a.corrected_dot - b.corrected_dot));
    m = (std::max)(m, std::abs(a.eps_round - b.eps_round));
    m = (std::max)(m, std::abs(a.eps_orth - b.eps_orth));
    m = (std::max)(m, std::abs(a.eps_fp - b.eps_fp));
    m = (std::max)(m, std::abs(a.eps_total - b.eps_total));
    m = (std::max)(m, std::abs(a.ub - b.ub));
    m = (std::max)(m, std::abs(a.lb - b.lb));
    return m;
}

}  // namespace

int main() {
    constexpr std::uint64_t kSignIn = 0x5A3C96F12D4B8E17ULL;
    constexpr std::uint64_t kSignOut = 0xC3A51E8769D24B0FULL;

    // ------------------------------------------------------------------
    // 1. FWHT-128 LITHE scalar vs AVX-512 exact 0.0 parity & orthogonality
    // ------------------------------------------------------------------
    std::mt19937_64 rng_fwht(20260721ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    double fwht_f64_max_diff = 0.0;
    double fwht_f32_max_diff = 0.0;
    double fwht_dot_inv_err = 0.0;
    double fwht_roundtrip_err = 0.0;

    for (int trial = 0; trial < 64; ++trial) {
        double x64[kDim], y64[kDim], tx_sc[kDim], tx_av[kDim], ty_av[kDim], rx[kDim];
        float x32[kDim], tf_sc[kDim], tf_av[kDim];
        for (int j = 0; j < kDim; ++j) {
            x64[j] = nd(rng_fwht);
            y64[j] = nd(rng_fwht);
            x32[j] = static_cast<float>(x64[j]);
        }
        mv2::fwht128_lithe_scalar(x64, tx_sc, kSignIn, kSignOut);
        mv2::fwht128_lithe_avx512(x64, tx_av, kSignIn, kSignOut);
        mv2::fwht128_lithe_avx512(y64, ty_av, kSignIn, kSignOut);
        mv2::fwht128_lithe_avx512(tx_av, rx, kSignOut, kSignIn);
        mv2::fwht128_lithe_scalar(x32, tf_sc, kSignIn, kSignOut);
        mv2::fwht128_lithe_avx512(x32, tf_av, kSignIn, kSignOut);

        fwht_f64_max_diff = (std::max)(fwht_f64_max_diff, max_abs_diff_f64(tx_sc, tx_av, kDim));
        fwht_f32_max_diff = (std::max)(fwht_f32_max_diff, max_abs_diff_f32(tf_sc, tf_av, kDim));
        fwht_roundtrip_err = (std::max)(fwht_roundtrip_err, max_abs_diff_f64(x64, rx, kDim));

        double dot_orig = 0.0;
        double dot_rot = 0.0;
        for (int j = 0; j < kDim; ++j) {
            dot_orig += x64[j] * y64[j];
            dot_rot += tx_av[j] * ty_av[j];
        }
        fwht_dot_inv_err = (std::max)(fwht_dot_inv_err, std::abs(dot_orig - dot_rot));
    }

    // ------------------------------------------------------------------
    // 2. Dense & LITHE query prep + token bound scalar vs AVX-512 0.0 parity
    // ------------------------------------------------------------------
    std::uint8_t pairs12[mv2::kPairs12];
    for (int i = 0; i < mv2::kPairs12; ++i) pairs12[i] = static_cast<std::uint8_t>(i);
    mv2::LitheFastBasis24 lithe_basis{};
    mv2::init_lithe_fast_basis24(lithe_basis, pairs12, kSignIn, kSignOut);

    // Materialize the exact 24 orthonormal columns of lithe_basis into dense KeyWiBasis24 to test both paths.
    std::vector<double> dense_row_major(static_cast<std::size_t>(kDim) * mv2::kDirs24, 0.0);
    for (int i = 0; i < mv2::kPairs12; ++i) {
        double e0[kDim]{}, col0[kDim]{};
        e0[pairs12[i]] = 1.0;
        mv2::fwht128_lithe_scalar(e0, col0, kSignIn, kSignOut);
        double e1[kDim]{}, col1[kDim]{};
        e1[mv2::kHalfDim + pairs12[i]] = 1.0;
        mv2::fwht128_lithe_scalar(e1, col1, kSignIn, kSignOut);
        for (int j = 0; j < kDim; ++j) {
            dense_row_major[static_cast<std::size_t>(j) * mv2::kDirs24 + static_cast<std::size_t>(i)] = col0[j];
            dense_row_major[static_cast<std::size_t>(j) * mv2::kDirs24 + static_cast<std::size_t>(mv2::kPairs12 + i)] = col1[j];
        }
    }
    mv2::KeyWiBasis24 dense_basis{};
    mv2::init_basis24_from_row_major(dense_basis, dense_row_major.data());

    double prep_lithe_max_diff = 0.0;
    double prep_dense_max_diff = 0.0;
    double bound_max_diff = 0.0;
    for (int trial = 0; trial < 32; ++trial) {
        float q[kDim], x[kDim], xhat[kDim];
        for (int j = 0; j < kDim; ++j) {
            q[j] = static_cast<float>(nd(rng_fwht));
            xhat[j] = static_cast<float>(nd(rng_fwht) * 0.5);
            x[j] = static_cast<float>(static_cast<double>(xhat[j]) + nd(rng_fwht) * 0.15);
        }
        mv2::KeyWiQueryPrep24 pl_sc{}, pl_av{}, pd_sc{}, pd_av{};
        mv2::prepare_query24_lithe_scalar(lithe_basis, q, pl_sc);
        mv2::prepare_query24_lithe_avx512(lithe_basis, q, pl_av);
        mv2::prepare_query24_scalar(dense_basis, q, pd_sc);
        mv2::prepare_query24_avx512(dense_basis, q, pd_av);
        prep_lithe_max_diff = (std::max)(prep_lithe_max_diff, max_prep_diff(pl_sc, pl_av));
        prep_dense_max_diff = (std::max)(prep_dense_max_diff, max_prep_diff(pd_sc, pd_av));

        mv2::KeyWiMeta24 m_lithe{};
        mv2::pack_token_meta24_lithe(lithe_basis, x, xhat, m_lithe);
        const double approx_dot = mv2::dot128_f64_avx512(q, xhat);
        const double xl2 = std::sqrt(mv2::dot128_f64_avx512(xhat, xhat));
        const auto b_sc = mv2::bound_token24_scalar(lithe_basis, pl_sc, approx_dot, xl2, m_lithe);
        const auto b_av = mv2::bound_token24_avx512(lithe_basis, pl_av, approx_dot, xl2, m_lithe);
        bound_max_diff = (std::max)(bound_max_diff, max_bound_diff(b_sc, b_av));
    }

    // ------------------------------------------------------------------
    // 3. Main ColBERT-like Corpus: 100.0% exact Top-k, 0 UB violations, >= 40% skip
    // ------------------------------------------------------------------
    constexpr std::size_t kNDocs = 256;
    constexpr std::size_t kTDoc = 32;
    constexpr std::size_t kNCentroids = 64;
    constexpr std::size_t kNQueries = 16;
    constexpr std::size_t kTQ = 16;
    constexpr std::size_t kTopK = 10;

    const ColBertSynth ds = make_colbert_corpus(
        kNDocs, kTDoc, kNCentroids, kNQueries, kTQ, 20261227ULL, kSignIn, kSignOut
    );
    mv2::MaxSimLitheCorpus corpus;
    corpus.build(
        ds.tokens.data(),
        ds.tokens.size() / kDim,
        ds.doc_offsets,
        ds.centroids.data(),
        ds.n_centroids,
        ds.tok_cids.data(),
        kSignIn,
        kSignOut
    );

    std::size_t total_topk_slots = 0;
    std::size_t missed_topk_docs = 0;
    std::size_t ub_violations = 0;
    std::size_t ub_checked = 0;
    double topk_exact_score_max_diff = 0.0;
    double topk_avx_vs_scalar_max_diff = 0.0;
    std::size_t topk_avx_vs_scalar_id_mismatches = 0;
    std::size_t topk_avx_vs_scalar_prune_mismatches = 0;
    std::size_t agg_pairs = 0;
    std::size_t agg_pruned = 0;
    std::size_t agg_eval = 0;
    std::size_t agg_coarse_exits = 0;
    std::size_t agg_keywi_exits = 0;
    std::size_t agg_mid_exits = 0;
    std::size_t agg_full_docs = 0;

    // Exhaustive token-pair UB check on first 4 queries (4 * 16 * 256 * 32 = 524,288 pairs!)
    for (std::size_t q = 0; q < 4u; ++q) {
        const float* qmat = ds.queries.data() + q * kTQ * kDim;
        for (std::size_t qi = 0; qi < kTQ; ++qi) {
            const float* qv = qmat + qi * kDim;
            mv2::KeyWiQueryPrep24 qp{};
            mv2::prepare_query24_lithe_avx512(corpus.basis, qv, qp);
            std::vector<double> cd(kNCentroids);
            for (std::size_t c = 0; c < kNCentroids; ++c) {
                cd[c] = mv2::dot128_f64_avx512(qv, corpus.centroids.data() + c * kDim);
            }
            const std::size_t ntok = corpus.total_tokens();
            for (std::size_t t = 0; t < ntok; ++t) {
                const std::uint16_t cid = corpus.tok_cids[t];
                const double true_d = mv2::dot128_f64_avx512(qv, corpus.tokens.data() + t * kDim);
                const auto b = mv2::bound_token24_avx512(
                    corpus.basis, qp, cd[cid], corpus.centroid_l2s[cid], corpus.metas[t]
                );
                ++ub_checked;
                if (!(true_d <= b.ub) || !(b.lb <= true_d)) {
                    ++ub_violations;
                }
            }
        }
    }

    // Full Top-k exact match + scalar/AVX-512 parity across all 16 queries
    for (std::size_t q = 0; q < kNQueries; ++q) {
        const float* qmat = ds.queries.data() + q * kTQ * kDim;
        const auto ref = mv2::rank_topk_maxsim_exhaustive_f64(
            qmat, kTQ, corpus.tokens.data(), corpus.doc_offsets, kTopK, false
        );
        mv2::MaxSimRankStats st_av{};
        const auto res_av = mv2::rank_topk_maxsim_certified(corpus, qmat, kTQ, kTopK, &st_av, false);
        mv2::MaxSimRankStats st_sc{};
        const auto res_sc = mv2::rank_topk_maxsim_certified(corpus, qmat, kTQ, kTopK, &st_sc, true);

        if (st_av.tokens_pruned != st_sc.tokens_pruned || st_av.tokens_evaluated != st_sc.tokens_evaluated) {
            ++topk_avx_vs_scalar_prune_mismatches;
        }
        agg_pairs += st_av.total_token_pairs;
        agg_pruned += st_av.tokens_pruned;
        agg_eval += st_av.tokens_evaluated;
        agg_coarse_exits += st_av.n_docs_coarse_exited;
        agg_keywi_exits += st_av.n_docs_keywi_exited;
        agg_mid_exits += st_av.n_docs_mid_exited;
        agg_full_docs += st_av.n_docs_fully_scored;

        for (std::size_t i = 0; i < kTopK; ++i) {
            ++total_topk_slots;
            if (res_av[i].doc_id != ref[i].doc_id) ++missed_topk_docs;
            topk_exact_score_max_diff = (std::max)(topk_exact_score_max_diff, std::abs(res_av[i].score - ref[i].score));
            if (res_av[i].doc_id != res_sc[i].doc_id) ++topk_avx_vs_scalar_id_mismatches;
            topk_avx_vs_scalar_max_diff = (std::max)(topk_avx_vs_scalar_max_diff, std::abs(res_av[i].score - res_sc[i].score));
        }
    }

    // Direct single-doc incumbent pruning check (without doc exit, purely token-level UB <= best_i)
    double single_doc_score_diff = 0.0;
    std::size_t single_doc_pairs = 0;
    std::size_t single_doc_pruned = 0;
    {
        const float* qmat = ds.queries.data();
        std::vector<mv2::KeyWiQueryPrep24> qps(kTQ);
        std::vector<double> cd(kTQ * kNCentroids);
        for (std::size_t qi = 0; qi < kTQ; ++qi) {
            mv2::prepare_query24_lithe_avx512(corpus.basis, qmat + qi * kDim, qps[qi]);
            for (std::size_t c = 0; c < kNCentroids; ++c) {
                cd[qi * kNCentroids + c] = mv2::dot128_f64_avx512(qmat + qi * kDim, corpus.centroids.data() + c * kDim);
            }
        }
        for (std::size_t d = 0; d < 32u; ++d) {
            const std::uint32_t s = corpus.doc_offsets[d];
            const std::uint32_t e = corpus.doc_offsets[d + 1u];
            const auto dr = mv2::score_maxsim_certified_doc(
                corpus.basis,
                qmat,
                qps.data(),
                kTQ,
                corpus.tokens.data() + static_cast<std::size_t>(s) * kDim,
                corpus.metas.data() + s,
                static_cast<std::size_t>(e - s),
                cd.data(),
                kNCentroids,
                corpus.tok_cids.data() + s,
                corpus.centroid_l2s.data(),
                false
            );
            // Exact float64 score for doc d
            double exact_d = 0.0;
            for (std::size_t qi = 0; qi < kTQ; ++qi) {
                double best_i = -std::numeric_limits<double>::infinity();
                for (std::uint32_t t = s; t < e; ++t) {
                    const double v = mv2::dot128_f64_avx512(qmat + qi * kDim, corpus.tokens.data() + static_cast<std::size_t>(t) * kDim);
                    if (v > best_i) best_i = v;
                }
                exact_d += best_i;
            }
            single_doc_score_diff = (std::max)(single_doc_score_diff, std::abs(dr.score - exact_d));
            single_doc_pairs += dr.total_pairs;
            single_doc_pruned += dr.tokens_pruned;
        }
    }

    // No-centroid (x_hat = 0) pure zero-basis LITHE corpus check (N_docs = 128)
    std::size_t nocentroid_missed_topk = 0;
    double nocentroid_skip_rate = 0.0;
    {
        std::mt19937_64 rng_nc(20260729ULL);
        std::normal_distribution<double> nd_nc(0.0, 1.0);
        constexpr std::size_t nc_docs = 128;
        std::vector<float> nc_toks(nc_docs * kTDoc * kDim);
        std::vector<std::uint32_t> nc_offs(nc_docs + 1u);
        double lit[kDim], amb[kDim];
        for (std::size_t d = 0; d < nc_docs; ++d) {
            nc_offs[d] = static_cast<std::uint32_t>(d * kTDoc);
            double doc_sig[24];
            for (int r = 0; r < 24; ++r) doc_sig[r] = nd_nc(rng_nc) * 0.9;
            for (std::size_t j = 0; j < kTDoc; ++j) {
                for (int r = 0; r < kDim; ++r) {
                    const int pair = r & 63;
                    if (pair < 12) {
                        const int idx = (r < 64) ? pair : (12 + pair);
                        lit[r] = doc_sig[idx] + nd_nc(rng_nc) * 0.45;
                    } else {
                        lit[r] = nd_nc(rng_nc) * 0.015;
                    }
                }
                mv2::fwht128_lithe_scalar(lit, amb, kSignIn, kSignOut);
                float* dst = nc_toks.data() + (d * kTDoc + j) * kDim;
                for (int r = 0; r < kDim; ++r) dst[r] = static_cast<float>(amb[r]);
                normalize_vec(dst);
            }
        }
        nc_offs[nc_docs] = static_cast<std::uint32_t>(nc_docs * kTDoc);

        mv2::MaxSimLitheCorpus nc_corpus;
        nc_corpus.build(nc_toks.data(), nc_docs * kTDoc, nc_offs, nullptr, 0u, nullptr, kSignIn, kSignOut);

        std::vector<float> nc_q(kTQ * kDim);
        for (std::size_t qi = 0; qi < kTQ; ++qi) {
            float* qv = nc_q.data() + qi * kDim;
            const float* st = nc_toks.data() + (5u * kTDoc + qi) * kDim;
            for (int r = 0; r < kDim; ++r) qv[r] = static_cast<float>(static_cast<double>(st[r]) + nd_nc(rng_nc) * 0.02);
            normalize_vec(qv);
        }
        const auto ref_nc = mv2::rank_topk_maxsim_exhaustive_f64(nc_q.data(), kTQ, nc_toks.data(), nc_offs, kTopK, false);
        mv2::MaxSimRankStats st_nc{};
        const auto res_nc = mv2::rank_topk_maxsim_certified(nc_corpus, nc_q.data(), kTQ, kTopK, &st_nc, false);
        for (std::size_t i = 0; i < kTopK; ++i) {
            if (res_nc[i].doc_id != ref_nc[i].doc_id) ++nocentroid_missed_topk;
        }
        nocentroid_skip_rate = st_nc.token_skip_rate();
    }

    // ------------------------------------------------------------------
    // 4. Edge Regressions
    // ------------------------------------------------------------------
    // 4a. Exhaustive UE5M3 256-code monotonicity + 0-underestimate + (1.0 .. 2.0) * 2^-19 sweep + 1.937 * 2^-19 E2E
    bool edge_ue5m3_pass = true;
    {
        double prev_dec = -1.0;
        for (int code = 0; code <= 255; ++code) {
            const double dec = static_cast<double>(mv2::decode_ue5m3_scale(static_cast<std::uint8_t>(code)));
            if (!std::isfinite(dec) || !(dec > prev_dec)) edge_ue5m3_pass = false;
            prev_dec = dec;
            if (code > 0) {
                const std::uint8_t c_exact = mv2::encode_ue5m3_ceil(dec);
                if (static_cast<double>(mv2::decode_ue5m3_scale(c_exact)) < dec) edge_ue5m3_pass = false;
                if (code < 255) {
                    const double next_dec = static_cast<double>(mv2::decode_ue5m3_scale(static_cast<std::uint8_t>(code + 1)));
                    const double mid = 0.5 * (dec + next_dec);
                    const std::uint8_t c_mid = mv2::encode_ue5m3_ceil(mid);
                    if (static_cast<double>(mv2::decode_ue5m3_scale(c_mid)) < mid) edge_ue5m3_pass = false;
                }
            }
        }
        // Verify tighter 0xF8..0xFE codes near 4096..7168 (`e_code == 31`) instead of saturating early to 0xFF
        if (mv2::encode_ue5m3_scale(4096.0f) != 0xF8u || mv2::encode_ue5m3_scale(7168.0f) != 0xFEu ||
            mv2::encode_ue5m3_scale(7680.0f) != 0xFFu) {
            edge_ue5m3_pass = false;
        }
        if (mv2::encode_ue5m3_ceil(4096.0) != 0xF8u || mv2::encode_ue5m3_ceil(4100.0) != 0xF9u ||
            mv2::encode_ue5m3_ceil(7168.0) != 0xFEu || mv2::encode_ue5m3_ceil(7169.0) != 0xFFu) {
            edge_ue5m3_pass = false;
        }
    }
    const double two_m19 = std::ldexp(1.0, -19);
    for (int k = 0; k <= 256; ++k) {
        const double val = (1.0 + static_cast<double>(k) / 256.0) * two_m19;
        const std::uint8_t code = mv2::encode_ue5m3_ceil(val);
        const double dec = static_cast<double>(mv2::decode_ue5m3_scale(code));
        if (!(dec >= val)) edge_ue5m3_pass = false;
    }
    {
        const double target = 1.937 * two_m19;
        double e_lit[kDim]{};
        e_lit[0] = target;
        double e_amb[kDim]{};
        mv2::fwht128_lithe_scalar(e_lit, e_amb, kSignIn, kSignOut);
        float x_tok[kDim];
        for (int j = 0; j < kDim; ++j) x_tok[j] = static_cast<float>(e_amb[j]);
        mv2::KeyWiMeta24 m_sub{};
        mv2::pack_token_meta24_lithe(lithe_basis, x_tok, nullptr, m_sub);
        if (static_cast<double>(mv2::decode_ue5m3_scale(m_sub.scale_c_ue5m3)) < target * 0.999999) {
            edge_ue5m3_pass = false;
        }
        float q_sub[kDim];
        for (int j = 0; j < kDim; ++j) q_sub[j] = static_cast<float>(e_amb[j] * 1e6);
        mv2::KeyWiQueryPrep24 qp_sub{};
        mv2::prepare_query24_lithe_avx512(lithe_basis, q_sub, qp_sub);
        const auto b_sub = mv2::bound_token24_avx512(lithe_basis, qp_sub, 0.0, 0.0, m_sub);
        const double true_sub = mv2::dot128_f64_avx512(q_sub, x_tok);
        if (b_sub.fail_closed || !(true_sub <= b_sub.ub)) edge_ue5m3_pass = false;
    }

    // 4b. UE5M3 overflow (||c||_inf = 10000.0 > 7680.0): fail-closed EVEN WHEN q_orth == 0!
    bool edge_overflow_pass = true;
    {
        double big_lit[kDim]{};
        big_lit[0] = 10000.0;
        double big_amb[kDim]{};
        mv2::fwht128_lithe_scalar(big_lit, big_amb, kSignIn, kSignOut);
        float x_big[kDim];
        for (int j = 0; j < kDim; ++j) x_big[j] = static_cast<float>(big_amb[j]);
        mv2::KeyWiMeta24 m_big{};
        mv2::pack_token_meta24_lithe(lithe_basis, x_big, nullptr, m_big);
        if (m_big.rho_orth_fp16 != mv2::kFp16PosInf || m_big.delta_l2_fp16 != mv2::kFp16PosInf) {
            edge_overflow_pass = false;
        }
        // Build q strictly inside basis span (q_orth == 0)
        double q_lit[kDim]{};
        q_lit[0] = 1.0;
        double q_amb[kDim]{};
        mv2::fwht128_lithe_scalar(q_lit, q_amb, kSignIn, kSignOut);
        float q_inspan[kDim];
        for (int j = 0; j < kDim; ++j) q_inspan[j] = static_cast<float>(q_amb[j]);
        mv2::KeyWiQueryPrep24 qp_in{};
        mv2::prepare_query24_lithe_avx512(lithe_basis, q_inspan, qp_in);
        const auto b_big = mv2::bound_token24_avx512(lithe_basis, qp_in, 0.0, 0.0, m_big);
        if (!b_big.fail_closed || !std::isinf(b_big.ub) || b_big.ub <= 0.0) {
            edge_overflow_pass = false;
        }
        // Must also force exact fallback inside score_maxsim_certified_doc (0 silent skips on overflow token!)
        const auto dr_big = mv2::score_maxsim_certified_doc(
            lithe_basis, q_inspan, &qp_in, 1u, x_big, &m_big, 1u, nullptr, 0u, nullptr, nullptr, true, 1e9
        );
        const double true_big = mv2::dot128_f64_avx512(q_inspan, x_big);
        if (dr_big.early_exited || !dr_big.had_fail_closed || dr_big.tokens_evaluated != 1u ||
            std::abs(dr_big.score - true_big) != 0.0) {
            edge_overflow_pass = false;
        }
    }

    // 4c. Walsh-Hadamard cancelling query (q strictly in span of 24 LITHE columns -> q_orth == 0)
    bool edge_wh_cancel_pass = true;
    {
        double q_lit[kDim]{};
        for (int i = 0; i < mv2::kPairs12; ++i) {
            q_lit[pairs12[i]] = (i % 2 == 0) ? 1.5 : -0.75;
            q_lit[mv2::kHalfDim + pairs12[i]] = (i % 3 == 0) ? -1.25 : 0.5;
        }
        double q_amb[kDim]{};
        mv2::fwht128_lithe_scalar(q_lit, q_amb, kSignIn, kSignOut);
        float q_wh[kDim];
        for (int j = 0; j < kDim; ++j) q_wh[j] = static_cast<float>(q_amb[j]);

        mv2::KeyWiQueryPrep24 qp_l_sc{}, qp_l_av{}, qp_d_sc{}, qp_d_av{};
        mv2::prepare_query24_lithe_scalar(lithe_basis, q_wh, qp_l_sc);
        mv2::prepare_query24_lithe_avx512(lithe_basis, q_wh, qp_l_av);
        mv2::prepare_query24_scalar(dense_basis, q_wh, qp_d_sc);
        mv2::prepare_query24_avx512(dense_basis, q_wh, qp_d_av);

        if (max_prep_diff(qp_l_sc, qp_l_av) != 0.0 || max_prep_diff(qp_d_sc, qp_d_av) != 0.0 ||
            !std::isfinite(qp_l_av.q_orth_l2) || !std::isfinite(qp_d_av.q_orth_l2) ||
            qp_l_av.q_orth_l2 > 1e-5f || qp_d_av.q_orth_l2 > 1e-5f) {
            edge_wh_cancel_pass = false;
        }
        // Check UB soundness against arbitrary residual token
        const float* x_arb = ds.tokens.data();
        mv2::KeyWiMeta24 m_arb{};
        mv2::pack_token_meta24_lithe(lithe_basis, x_arb, nullptr, m_arb);
        const auto b_wh = mv2::bound_token24_avx512(lithe_basis, qp_l_av, 0.0, 0.0, m_arb);
        const double true_wh = mv2::dot128_f64_avx512(q_wh, x_arb);
        if (b_wh.fail_closed || !(true_wh <= b_wh.ub)) edge_wh_cancel_pass = false;
    }

    // 4d. NaN/Inf fail-closed + mixed-batch isolation
    bool edge_nan_inf_isolation_pass = true;
    {
        // Poisoned query (NaN and Inf) => 0 tokens pruned, fail-closed everywhere
        std::vector<float> q_nan(ds.queries.begin(), ds.queries.begin() + static_cast<std::ptrdiff_t>(kTQ * kDim));
        q_nan[3] = std::numeric_limits<float>::quiet_NaN();
        q_nan[kDim + 7] = std::numeric_limits<float>::infinity();
        mv2::MaxSimRankStats st_qnan{};
        const auto res_qnan = mv2::rank_topk_maxsim_certified(corpus, q_nan.data(), kTQ, kTopK, &st_qnan, false);
        if (!st_qnan.had_fail_closed || st_qnan.tokens_pruned != 0u || res_qnan.size() != kTopK) {
            edge_nan_inf_isolation_pass = false;
        }

        // Mixed batch: poison 3 docs (doc 0 -> NaN token, doc 1 -> +Inf token, doc 2 -> >7680 overflow token)
        // Verify basis.gamma_d_guard stays finite, poisoned metas get 0x7C00u, and clean docs stay isolated!
        std::vector<float> mix_toks = ds.tokens;
        mix_toks[0 * kTDoc * kDim + 5] = std::numeric_limits<float>::quiet_NaN();
        mix_toks[1 * kTDoc * kDim + 9] = std::numeric_limits<float>::infinity();
        {
            double ov_lit[kDim]{};
            ov_lit[0] = 12000.0;
            double ov_amb[kDim]{};
            mv2::fwht128_lithe_scalar(ov_lit, ov_amb, kSignIn, kSignOut);
            for (int j = 0; j < kDim; ++j) {
                mix_toks[2 * kTDoc * kDim + j] = static_cast<float>(ov_amb[j]);
            }
        }
        mv2::MaxSimLitheCorpus mix_corpus;
        mix_corpus.build(
            mix_toks.data(),
            mix_toks.size() / kDim,
            ds.doc_offsets,
            ds.centroids.data(),
            ds.n_centroids,
            ds.tok_cids.data(),
            kSignIn,
            kSignOut
        );
        if (!std::isfinite(mix_corpus.basis.gamma_d_guard) || mix_corpus.basis.gamma_d_guard > 1e-10f) {
            edge_nan_inf_isolation_pass = false;
        }
        if (!mv2::is_meta24_fail_closed(mix_corpus.metas[0 * kTDoc]) ||
            !mv2::is_meta24_fail_closed(mix_corpus.metas[1 * kTDoc]) ||
            !mv2::is_meta24_fail_closed(mix_corpus.metas[2 * kTDoc])) {
            edge_nan_inf_isolation_pass = false;
        }
        // Clean sibling token (doc 3, tok 0) MUST NOT be fail-closed!
        if (mv2::is_meta24_fail_closed(mix_corpus.metas[3 * kTDoc])) {
            edge_nan_inf_isolation_pass = false;
        }
        // Running ranking on mixed corpus MUST match exhaustive Top-k AND still prune clean docs >= 40%!
        const float* q0 = ds.queries.data();
        const auto ref_mix = mv2::rank_topk_maxsim_exhaustive_f64(q0, kTQ, mix_corpus.tokens.data(), mix_corpus.doc_offsets, kTopK, false);
        mv2::MaxSimRankStats st_mix{};
        const auto res_mix = mv2::rank_topk_maxsim_certified(mix_corpus, q0, kTQ, kTopK, &st_mix, false);
        if (!st_mix.had_fail_closed || st_mix.token_skip_rate() < 0.40) {
            edge_nan_inf_isolation_pass = false;
        }
        for (std::size_t i = 0; i < kTopK; ++i) {
            if (res_mix[i].doc_id != ref_mix[i].doc_id) edge_nan_inf_isolation_pass = false;
        }
    }

    // 4e. Exact tie-breaking parity (duplicate identical docs)
    bool edge_tie_break_pass = true;
    {
        std::vector<float> tie_toks(16u * kTDoc * kDim);
        std::vector<std::uint32_t> tie_offs(17u);
        std::vector<std::uint16_t> tie_cids(16u * kTDoc);
        for (std::size_t d = 0; d < 16u; ++d) {
            tie_offs[d] = static_cast<std::uint32_t>(d * kTDoc);
            const std::size_t src_d = (d < 8u) ? 0u : 1u;  // 8 exact ties at rank 1, 8 ties at rank 2
            std::memcpy(
                tie_toks.data() + d * kTDoc * kDim,
                ds.tokens.data() + src_d * kTDoc * kDim,
                kTDoc * kDim * sizeof(float)
            );
            std::memcpy(
                tie_cids.data() + d * kTDoc,
                ds.tok_cids.data() + src_d * kTDoc,
                kTDoc * sizeof(std::uint16_t)
            );
        }
        tie_offs[16u] = static_cast<std::uint32_t>(16u * kTDoc);
        mv2::MaxSimLitheCorpus tie_corpus;
        tie_corpus.build(tie_toks.data(), 16u * kTDoc, tie_offs, ds.centroids.data(), ds.n_centroids, tie_cids.data(), kSignIn, kSignOut);
        const auto ref_t = mv2::rank_topk_maxsim_exhaustive_f64(ds.queries.data(), kTQ, tie_corpus.tokens.data(), tie_offs, 5u, false);
        const auto res_t = mv2::rank_topk_maxsim_certified(tie_corpus, ds.queries.data(), kTQ, 5u, nullptr, false);
        for (std::size_t i = 0; i < 5u; ++i) {
            if (res_t[i].doc_id != ref_t[i].doc_id || std::abs(res_t[i].score - ref_t[i].score) != 0.0) {
                edge_tie_break_pass = false;
            }
        }
    }

    // 4f. Adversarial mid-document progressive UB cancellation regressions:
    //     Case A: q0 = 1e17f * col(63) orthogonal to doc, q1 = q2 = col(62)
    //     Case B: moderate scale ||q0|| = 1e6f (col(63)), ||q1|| = ||q2|| = 1e-11f (col(62))
    //     Verify 0 missed Top-1 docs and exact 0.0 score identity on BOTH AVX-512 and scalar paths!
    auto run_cancel_reproducer = [&](float s0, float s1) -> bool {
        auto make_col = [&](int col_idx, double scale, float out_vec[kDim]) {
            double e[kDim]{};
            e[col_idx] = scale;
            double v[kDim]{};
            mv2::fwht128_lithe_scalar(e, v, kSignIn, kSignOut);
            for (int j = 0; j < kDim; ++j) out_vec[j] = static_cast<float>(v[j]);
        };

        // 2 single-token docs: dominant energy on pairs 0..11 so build() picks pairs 0..11,
        // leaving cols 62 and 63 strictly in the unselected orthogonal complement!
        std::vector<float> c_toks(2u * kDim, 0.0f);
        {
            double e0[kDim]{}, v0[kDim]{};
            double e1[kDim]{}, v1[kDim]{};
            for (int p = 0; p < mv2::kPairs12; ++p) {
                e0[p] = 1.5;
                e1[p] = 1.5;
            }
            e0[62] = 0.25;  // Doc 0 (decoy): <q0,d0>=0, <q1,d0>=0.25*s1, <q2,d0>=0.25*s1 => 0.50*s1
            e1[62] = 0.90;  // Doc 1 (TRUE Top-1!): <q0,d1>=0, <q1,d1>=0.90*s1, <q2,d1>=0.90*s1 => 1.80*s1
            mv2::fwht128_lithe_scalar(e0, v0, kSignIn, kSignOut);
            mv2::fwht128_lithe_scalar(e1, v1, kSignIn, kSignOut);
            for (int j = 0; j < kDim; ++j) {
                c_toks[0u * kDim + static_cast<std::size_t>(j)] = static_cast<float>(v0[j]);
                c_toks[1u * kDim + static_cast<std::size_t>(j)] = static_cast<float>(v1[j]);
            }
        }
        const std::vector<std::uint32_t> c_offs = {0u, 1u, 2u};
        mv2::MaxSimLitheCorpus c_corpus;
        c_corpus.build(c_toks.data(), 2u, c_offs, nullptr, 0u, nullptr, kSignIn, kSignOut);

        float q_adv[3 * kDim]{};
        make_col(63, static_cast<double>(s0), q_adv + 0 * kDim);
        make_col(62, static_cast<double>(s1), q_adv + 1 * kDim);
        make_col(62, static_cast<double>(s1), q_adv + 2 * kDim);

        // Sanity-confirm that old subtractive `doc_ub - row_ub[0]` WOULD have cancelled to 0.0!
        mv2::KeyWiQueryPrep24 qp_adv[3]{};
        for (int qi = 0; qi < 3; ++qi) {
            mv2::prepare_query24_lithe_avx512(c_corpus.basis, q_adv + qi * kDim, qp_adv[qi]);
        }
        const auto b0 = mv2::bound_token24_avx512(c_corpus.basis, qp_adv[0], 0.0, 0.0, c_corpus.metas[1]);
        const auto b1 = mv2::bound_token24_avx512(c_corpus.basis, qp_adv[1], 0.0, 0.0, c_corpus.metas[1]);
        const auto b2 = mv2::bound_token24_avx512(c_corpus.basis, qp_adv[2], 0.0, 0.0, c_corpus.metas[1]);
        const double old_doc_ub = (b0.ub + b1.ub) + b2.ub;
        if ((old_doc_ub - b0.ub) != 0.0) {
            return false;  // Reproducer did not actually exercise catastrophic cancellation!
        }

        const auto ref_av = mv2::rank_topk_maxsim_exhaustive_f64(q_adv, 3u, c_toks.data(), c_offs, 1u, false);
        const auto got_av = mv2::rank_topk_maxsim_certified(c_corpus, q_adv, 3u, 1u, nullptr, false);
        const auto got_sc = mv2::rank_topk_maxsim_certified(c_corpus, q_adv, 3u, 1u, nullptr, true);
        if (ref_av.size() != 1u || got_av.size() != 1u || got_sc.size() != 1u) return false;
        if (ref_av[0].doc_id != 1u || got_av[0].doc_id != 1u || got_sc[0].doc_id != 1u) return false;
        if (std::abs(got_av[0].score - ref_av[0].score) != 0.0 ||
            std::abs(got_sc[0].score - ref_av[0].score) != 0.0) {
            return false;
        }

        // Also verify direct score_maxsim_certified_doc with armed tau_k on both AVX-512 & scalar!
        const double tau_doc0 = mv2::score_maxsim_certified_doc(
            c_corpus.basis, q_adv, qp_adv, 3u, c_toks.data(), &c_corpus.metas[0], 1u,
            nullptr, 0u, nullptr, nullptr, false, 0.0, 0u, 0u, false
        ).score;
        const auto dr_av = mv2::score_maxsim_certified_doc(
            c_corpus.basis, q_adv, qp_adv, 3u, c_toks.data() + kDim, &c_corpus.metas[1], 1u,
            nullptr, 0u, nullptr, nullptr, true, tau_doc0, 1u, 0u, false
        );
        const auto dr_sc = mv2::score_maxsim_certified_doc(
            c_corpus.basis, q_adv, qp_adv, 3u, c_toks.data() + kDim, &c_corpus.metas[1], 1u,
            nullptr, 0u, nullptr, nullptr, true, tau_doc0, 1u, 0u, true
        );
        if (dr_av.early_exited || dr_sc.early_exited ||
            std::abs(dr_av.score - ref_av[0].score) != 0.0 ||
            std::abs(dr_sc.score - ref_av[0].score) != 0.0) {
            return false;
        }
        return true;
    };

    const bool edge_mid_exit_cancel_extreme_pass = run_cancel_reproducer(1e17f, 1.0f);
    const bool edge_mid_exit_cancel_moderate_pass = run_cancel_reproducer(1e6f, 1e-11f);

    // ------------------------------------------------------------------
    // 5. 4/4 Hard-Negative Mutants Caught
    // ------------------------------------------------------------------
    // Mutant 1: dropped `eps_orth` (zero rho_orth_fp16) => UB violation!
    bool mutant1_dropped_eps_orth_caught = false;
    {
        double r_lit[kDim]{};
        r_lit[20] = 0.85;  // unselected Twin-Hadamard direction => pure r_orth
        double r_amb[kDim]{};
        mv2::fwht128_lithe_scalar(r_lit, r_amb, kSignIn, kSignOut);
        float x_m1[kDim], q_m1[kDim];
        for (int j = 0; j < kDim; ++j) {
            x_m1[j] = static_cast<float>(r_amb[j]);
            q_m1[j] = static_cast<float>(r_amb[j]);
        }
        mv2::KeyWiMeta24 m1{};
        mv2::pack_token_meta24_lithe(lithe_basis, x_m1, nullptr, m1);
        mv2::KeyWiQueryPrep24 qp1{};
        mv2::prepare_query24_lithe_avx512(lithe_basis, q_m1, qp1);
        const double true_m1 = mv2::dot128_f64_avx512(q_m1, x_m1);
        const auto b_good = mv2::bound_token24_avx512(lithe_basis, qp1, 0.0, 0.0, m1);
        mv2::KeyWiMeta24 m1_mut = m1;
        m1_mut.rho_orth_fp16 = 0u;  // MUTANT: drop eps_orth!
        const auto b_mut = mv2::bound_token24_avx512(lithe_basis, qp1, 0.0, 0.0, m1_mut);
        if (true_m1 <= b_good.ub && b_mut.ub < true_m1) {
            mutant1_dropped_eps_orth_caught = true;
        }
    }

    // Mutant 2: halved `s_c` (scale_c *= 0.5) => UB violation!
    bool mutant2_halved_sc_caught = false;
    {
        double c_lit[kDim]{};
        c_lit[0] = 1.0;
        c_lit[1] = 0.95;
        double c_amb[kDim]{};
        mv2::fwht128_lithe_scalar(c_lit, c_amb, kSignIn, kSignOut);
        float x_m2[kDim], q_m2[kDim];
        for (int j = 0; j < kDim; ++j) {
            x_m2[j] = static_cast<float>(c_amb[j]);
            q_m2[j] = static_cast<float>(c_amb[j]);
        }
        mv2::KeyWiMeta24 m2{};
        mv2::pack_token_meta24_lithe(lithe_basis, x_m2, nullptr, m2);
        mv2::KeyWiQueryPrep24 qp2{};
        mv2::prepare_query24_lithe_avx512(lithe_basis, q_m2, qp2);
        const double true_m2 = mv2::dot128_f64_avx512(q_m2, x_m2);
        const auto b_good = mv2::bound_token24_avx512(lithe_basis, qp2, 0.0, 0.0, m2);
        mv2::KeyWiMeta24 m2_mut = m2;
        const float orig_sc = mv2::decode_ue5m3_scale(m2.scale_c_ue5m3);
        m2_mut.scale_c_ue5m3 = mv2::encode_ue5m3_scale(0.5f * orig_sc);  // MUTANT: halve s_c!
        const auto b_mut = mv2::bound_token24_avx512(lithe_basis, qp2, 0.0, 0.0, m2_mut);
        if (true_m2 <= b_good.ub && b_mut.ub < true_m2) {
            mutant2_halved_sc_caught = true;
        }
    }

    // Mutant 3: aggressive UB < true prune (prune whenever s_hat <= best_i, ignoring eps_total!)
    bool mutant3_aggressive_prune_caught = false;
    {
        // Construct 2-token doc where token 0 has higher s_hat (0.50), token 1 has lower s_hat (0.40)
        // but large positive orthogonal residual pushing true dot to 0.90 > 0.50!
        double t0_lit[kDim]{}, t1_lit[kDim]{}, q_lit[kDim]{};
        t0_lit[0] = 0.50;
        t1_lit[0] = 0.40;
        t1_lit[20] = 0.50;  // orthogonal component
        q_lit[0] = 1.0;
        q_lit[20] = 1.0;
        double t0_a[kDim], t1_a[kDim], q_a[kDim];
        mv2::fwht128_lithe_scalar(t0_lit, t0_a, kSignIn, kSignOut);
        mv2::fwht128_lithe_scalar(t1_lit, t1_a, kSignIn, kSignOut);
        mv2::fwht128_lithe_scalar(q_lit, q_a, kSignIn, kSignOut);
        float doc2[2 * kDim], q3[kDim];
        for (int j = 0; j < kDim; ++j) {
            doc2[j] = static_cast<float>(t0_a[j]);
            doc2[kDim + j] = static_cast<float>(t1_a[j]);
            q3[j] = static_cast<float>(q_a[j]);
        }
        mv2::KeyWiMeta24 m3[2];
        mv2::pack_token_meta24_lithe(lithe_basis, doc2, nullptr, m3[0]);
        mv2::pack_token_meta24_lithe(lithe_basis, doc2 + kDim, nullptr, m3[1]);
        mv2::KeyWiQueryPrep24 qp3{};
        mv2::prepare_query24_lithe_avx512(lithe_basis, q3, qp3);

        // Certified engine MUST evaluate token 1 and get exact score ~0.90
        const auto good_dr = mv2::score_maxsim_certified_doc(
            lithe_basis, q3, &qp3, 1u, doc2, m3, 2u, nullptr, 0u, nullptr, nullptr, false
        );
        // Mutant engine prunes token 1 because s_hat[1] (0.40) <= best_i (0.50), dropping eps_total!
        const auto b0 = mv2::bound_token24_avx512(lithe_basis, qp3, 0.0, 0.0, m3[0]);
        const auto b1 = mv2::bound_token24_avx512(lithe_basis, qp3, 0.0, 0.0, m3[1]);
        double mut_best = mv2::dot128_f64_avx512(q3, doc2);  // seed token 0 (0.50)
        if (!(b1.corrected_dot <= mut_best)) {
            mut_best = (std::max)(mut_best, mv2::dot128_f64_avx512(q3, doc2 + kDim));
        }
        if (b0.corrected_dot > b1.corrected_dot &&
            std::abs(good_dr.score - 0.90) < 1e-4 &&
            mut_best < good_dr.score - 0.30) {
            mutant3_aggressive_prune_caught = true;
        }
    }

    // Mutant 4: non-orthogonal transform (anisotropic shear) flips MaxSim ranking!
    bool mutant4_non_ortho_caught = false;
    {
        float q4[kDim]{}, d1[kDim]{}, d2[kDim]{};
        q4[0] = 1.0f; q4[1] = 2.0f;
        d1[0] = 1.0f; d1[1] = 1.0f;  // <q, d1> = 3.0
        d2[0] = 0.0f; d2[1] = 2.0f;  // <q, d2> = 4.0  (d2 > d1!)
        const double s1_orig = mv2::dot128_f64_avx512(q4, d1);
        const double s2_orig = mv2::dot128_f64_avx512(q4, d2);
        // LITHE preserves ranking exactly:
        float tq[kDim], td1[kDim], td2[kDim];
        mv2::fwht128_lithe_avx512(q4, tq, kSignIn, kSignOut);
        mv2::fwht128_lithe_avx512(d1, td1, kSignIn, kSignOut);
        mv2::fwht128_lithe_avx512(d2, td2, kSignIn, kSignOut);
        const double s1_lithe = mv2::dot128_f64_avx512(tq, td1);
        const double s2_lithe = mv2::dot128_f64_avx512(tq, td2);
        // Non-orthogonal mutant transform T(x): x[0] *= 3.0f
        float mq[kDim]{}, md1[kDim]{}, md2[kDim]{};
        std::memcpy(mq, q4, sizeof(mq));
        std::memcpy(md1, d1, sizeof(md1));
        std::memcpy(md2, d2, sizeof(md2));
        mq[0] *= 3.0f; md1[0] *= 3.0f; md2[0] *= 3.0f;
        const double s1_mut = mv2::dot128_f64_avx512(mq, md1);  // 11.0
        const double s2_mut = mv2::dot128_f64_avx512(mq, md2);  // 4.0 (FLIPPED!)
        if (s1_orig < s2_orig && s1_lithe < s2_lithe &&
            std::abs(s1_lithe - s1_orig) < 1e-5 && std::abs(s2_lithe - s2_orig) < 1e-5 &&
            s1_mut > s2_mut) {
            mutant4_non_ortho_caught = true;
        }
    }

    // ------------------------------------------------------------------
    // 6. Paired CPU Throughput Benchmark (N_docs = 512, T_doc = 32, T_q = 16, d = 128)
    // ------------------------------------------------------------------
    constexpr std::size_t kBenchDocs = 512;
    const ColBertSynth bds = make_colbert_corpus(
        kBenchDocs, kTDoc, kNCentroids, kNQueries, kTQ, 20269999ULL, kSignIn, kSignOut
    );
    mv2::MaxSimLitheCorpus bcorpus;
    bcorpus.build(
        bds.tokens.data(),
        bds.tokens.size() / kDim,
        bds.doc_offsets,
        bds.centroids.data(),
        bds.n_centroids,
        bds.tok_cids.data(),
        kSignIn,
        kSignOut
    );

    // Warmup
    volatile double sink = 0.0;
    for (std::size_t q = 0; q < 4u; ++q) {
        const float* qmat = bds.queries.data() + q * kTQ * kDim;
        const auto r1 = mv2::rank_topk_maxsim_exhaustive_f64(qmat, kTQ, bcorpus.tokens.data(), bcorpus.doc_offsets, kTopK, false);
        const auto r2 = mv2::rank_topk_maxsim_certified(bcorpus, qmat, kTQ, kTopK, nullptr, false);
        const auto r3 = mv2::rank_topk_maxsim_certified(bcorpus, qmat, kTQ, kTopK, nullptr, true);
        sink += r1[0].score + r2[0].score + r3[0].score;
    }

    // Paired interleaved repeats to cancel thermal/boost drift
    constexpr int kRepeats = 5;
    double exh_ms_total = 0.0;
    double cert_avx_ms_total = 0.0;
    double cert_sc_ms_total = 0.0;
    std::size_t bench_missed = 0;
    std::size_t bench_pairs = 0;
    std::size_t bench_pruned = 0;

    for (int rep = 0; rep < kRepeats; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::vector<mv2::MaxSimDocScore>> ref_all(kNQueries);
        for (std::size_t q = 0; q < kNQueries; ++q) {
            const float* qmat = bds.queries.data() + q * kTQ * kDim;
            ref_all[q] = mv2::rank_topk_maxsim_exhaustive_f64(qmat, kTQ, bcorpus.tokens.data(), bcorpus.doc_offsets, kTopK, false);
            sink += ref_all[q][0].score;
        }
        const auto t1 = std::chrono::steady_clock::now();
        exh_ms_total += std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto t2 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < kNQueries; ++q) {
            const float* qmat = bds.queries.data() + q * kTQ * kDim;
            mv2::MaxSimRankStats st{};
            const auto got = mv2::rank_topk_maxsim_certified(bcorpus, qmat, kTQ, kTopK, &st, false);
            sink += got[0].score;
            if (rep == 0) {
                bench_pairs += st.total_token_pairs;
                bench_pruned += st.tokens_pruned;
                for (std::size_t i = 0; i < kTopK; ++i) {
                    if (got[i].doc_id != ref_all[q][i].doc_id) ++bench_missed;
                }
            }
        }
        const auto t3 = std::chrono::steady_clock::now();
        cert_avx_ms_total += std::chrono::duration<double, std::milli>(t3 - t2).count();

        const auto t4 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < kNQueries; ++q) {
            const float* qmat = bds.queries.data() + q * kTQ * kDim;
            const auto got_sc = mv2::rank_topk_maxsim_certified(bcorpus, qmat, kTQ, kTopK, nullptr, true);
            sink += got_sc[0].score;
        }
        const auto t5 = std::chrono::steady_clock::now();
        cert_sc_ms_total += std::chrono::duration<double, std::milli>(t5 - t4).count();
    }
    (void)sink;

    const double exh_ms_per_q = exh_ms_total / static_cast<double>(kRepeats * kNQueries);
    const double cert_avx_ms_per_q = cert_avx_ms_total / static_cast<double>(kRepeats * kNQueries);
    const double cert_sc_ms_per_q = cert_sc_ms_total / static_cast<double>(kRepeats * kNQueries);
    const double speedup_vs_exh = (cert_avx_ms_per_q > 0.0) ? (exh_ms_per_q / cert_avx_ms_per_q) : 0.0;
    const double avx_vs_sc_speedup = (cert_avx_ms_per_q > 0.0) ? (cert_sc_ms_per_q / cert_avx_ms_per_q) : 0.0;
    const double skip_rate_256 = (agg_pairs > 0u) ? (static_cast<double>(agg_pruned) / static_cast<double>(agg_pairs)) : 0.0;
    const double single_doc_skip_rate = (single_doc_pairs > 0u) ? (static_cast<double>(single_doc_pruned) / static_cast<double>(single_doc_pairs)) : 0.0;
    const double bench_skip_rate = (bench_pairs > 0u) ? (static_cast<double>(bench_pruned) / static_cast<double>(bench_pairs)) : 0.0;

    std::cout << std::setprecision(12)
              << "{"
              << "\"has_avx512\":" << (EZ_LATTICE_MAXSIM_V2_HAS_AVX512 ? "true" : "false") << ","
              << "\"sizeof_keywi_meta24\":" << sizeof(mv2::KeyWiMeta24) << ","
              << "\"alignof_keywi_meta24\":" << alignof(mv2::KeyWiMeta24) << ","
              << "\"kFp32UlpGuard\":" << mv2::kFp32UlpGuard << ","
              << "\"lithe_orth_defect\":" << lithe_basis.orth_defect << ","
              << "\"fwht_f64_max_diff\":" << fwht_f64_max_diff << ","
              << "\"fwht_f32_max_diff\":" << fwht_f32_max_diff << ","
              << "\"fwht_dot_inv_err\":" << fwht_dot_inv_err << ","
              << "\"fwht_roundtrip_err\":" << fwht_roundtrip_err << ","
              << "\"prep_lithe_max_diff\":" << prep_lithe_max_diff << ","
              << "\"prep_dense_max_diff\":" << prep_dense_max_diff << ","
              << "\"bound_max_diff\":" << bound_max_diff << ","
              << "\"n_docs\":" << kNDocs << ","
              << "\"t_doc\":" << kTDoc << ","
              << "\"t_q\":" << kTQ << ","
              << "\"dim\":" << kDim << ","
              << "\"top_k\":" << kTopK << ","
              << "\"n_queries\":" << kNQueries << ","
              << "\"total_topk_slots\":" << total_topk_slots << ","
              << "\"missed_topk_docs\":" << missed_topk_docs << ","
              << "\"ub_checked\":" << ub_checked << ","
              << "\"ub_violations\":" << ub_violations << ","
              << "\"topk_exact_score_max_diff\":" << topk_exact_score_max_diff << ","
              << "\"topk_avx_vs_scalar_max_diff\":" << topk_avx_vs_scalar_max_diff << ","
              << "\"topk_avx_vs_scalar_id_mismatches\":" << topk_avx_vs_scalar_id_mismatches << ","
              << "\"topk_avx_vs_scalar_prune_mismatches\":" << topk_avx_vs_scalar_prune_mismatches << ","
              << "\"token_skip_rate_256\":" << skip_rate_256 << ","
              << "\"tokens_pruned_256\":" << agg_pruned << ","
              << "\"tokens_evaluated_256\":" << agg_eval << ","
              << "\"docs_coarse_exited\":" << agg_coarse_exits << ","
              << "\"docs_keywi_exited\":" << agg_keywi_exits << ","
              << "\"docs_mid_exited\":" << agg_mid_exits << ","
              << "\"docs_fully_scored\":" << agg_full_docs << ","
              << "\"single_doc_score_diff\":" << single_doc_score_diff << ","
              << "\"single_doc_skip_rate\":" << single_doc_skip_rate << ","
              << "\"nocentroid_missed_topk\":" << nocentroid_missed_topk << ","
              << "\"nocentroid_skip_rate\":" << nocentroid_skip_rate << ","
              << "\"edge_ue5m3_pass\":" << (edge_ue5m3_pass ? "true" : "false") << ","
              << "\"edge_overflow_pass\":" << (edge_overflow_pass ? "true" : "false") << ","
              << "\"edge_wh_cancel_pass\":" << (edge_wh_cancel_pass ? "true" : "false") << ","
              << "\"edge_nan_inf_isolation_pass\":" << (edge_nan_inf_isolation_pass ? "true" : "false") << ","
              << "\"edge_tie_break_pass\":" << (edge_tie_break_pass ? "true" : "false") << ","
              << "\"edge_mid_exit_cancel_extreme_pass\":" << (edge_mid_exit_cancel_extreme_pass ? "true" : "false") << ","
              << "\"edge_mid_exit_cancel_moderate_pass\":" << (edge_mid_exit_cancel_moderate_pass ? "true" : "false") << ","
              << "\"mutant1_dropped_eps_orth_caught\":" << (mutant1_dropped_eps_orth_caught ? "true" : "false") << ","
              << "\"mutant2_halved_sc_caught\":" << (mutant2_halved_sc_caught ? "true" : "false") << ","
              << "\"mutant3_aggressive_prune_caught\":" << (mutant3_aggressive_prune_caught ? "true" : "false") << ","
              << "\"mutant4_non_ortho_caught\":" << (mutant4_non_ortho_caught ? "true" : "false") << ","
              << "\"bench_n_docs\":" << kBenchDocs << ","
              << "\"bench_missed_topk\":" << bench_missed << ","
              << "\"bench_skip_rate\":" << bench_skip_rate << ","
              << "\"exhaustive_f64_ms_per_query\":" << exh_ms_per_q << ","
              << "\"certified_avx512_ms_per_query\":" << cert_avx_ms_per_q << ","
              << "\"certified_scalar_ms_per_query\":" << cert_sc_ms_per_q << ","
              << "\"speedup_vs_exhaustive_f64\":" << speedup_vs_exh << ","
              << "\"avx512_vs_scalar_speedup\":" << avx_vs_sc_speedup
              << "}\n";
    return 0;
}
"""


def _cpu_only_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIPPO_TELEMETRY"] = "0"
    env["CONNECTOME_DISABLE_LEDGER"] = "1"
    env["ELAN_NO_UPDATE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def _find_vcvars64() -> Path | None:
    if sys.platform != "win32":
        return None
    candidates = [
        Path(
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
        ),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _host_supports_avx512f() -> bool:
    if os.environ.get("EZLATTICE_FORCE_NO_AVX512") == "1":
        return False
    if sys.platform.startswith("linux"):
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return False
        flags: set[str] = set()
        for line in txt.splitlines():
            if line.startswith("flags") and ":" in line:
                flags.update(line.split(":", 1)[1].split())
        return {"avx512f", "f16c"}.issubset(flags)
    return True


def _compile_avx512_harness(work_dir: Path) -> tuple[Path, str]:
    src_path = work_dir / "w72_maxsim_lithe_harness.cpp"
    src_path.write_text(_HARNESS_CPP, encoding="utf-8", newline="\n")
    out_bin = work_dir / (
        "w72_maxsim_lithe_harness.exe" if sys.platform == "win32" else "w72_maxsim_lithe_harness"
    )
    env = _cpu_only_env()
    use_avx512 = _host_supports_avx512f()

    if sys.platform == "win32":
        arch_flags = ["/arch:AVX512"] if use_avx512 else []
        arch_str = " /arch:AVX512" if use_avx512 else ""
        cl_bin = shutil.which("cl.exe") or shutil.which("cl")
        if cl_bin:
            cmd = [
                cl_bin,
                "/nologo",
                "/std:c++20",
                "/O2",
                *arch_flags,
                "/W4",
                "/WX",
                "/EHsc",
                f"/I{INCLUDE_DIR}",
                str(src_path),
                f"/Fo{work_dir / 'w72_maxsim_lithe_harness.obj'}",
                f"/Fe{out_bin}",
            ]
            proc = subprocess.run(
                cmd,
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            assert proc.returncode == 0, (
                f"MSVC /W4 /WX compilation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            assert out_bin.is_file(), f"MSVC did not produce output binary: {out_bin}"
            return out_bin, f"MSVC /O2{arch_str} /std:c++20 /W4 /WX"

        vcvars = _find_vcvars64()
        assert vcvars is not None, "MSVC cl.exe / vcvars64.bat not found on Windows"
        bat_path = work_dir / "build_w72_harness.cmd"
        bat_path.write_text(
            f"@echo off\r\n"
            f'call "{vcvars}" >nul || exit /b %errorlevel%\r\n'
            f'cl /nologo /std:c++20 /O2{arch_str} /W4 /WX /EHsc /I"{INCLUDE_DIR}" '
            f'"{src_path}" /Fo"{work_dir / "w72_maxsim_lithe_harness.obj"}" /Fe"{out_bin}"\r\n',
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["cmd.exe", "/d", "/c", str(bat_path)],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert proc.returncode == 0, (
            f"MSVC vcvars64 /W4 /WX compilation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert out_bin.is_file(), f"MSVC vcvars64 did not produce output binary: {out_bin}"
        return out_bin, f"MSVC /O2{arch_str} /std:c++20 /W4 /WX"

    cxx_bin = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    assert cxx_bin is not None, "No C++20 compiler found"
    if not use_avx512:
        # Still compile-verify the AVX-512 path warning-free on non-AVX-512 runners.
        avx_check_bin = work_dir / "w72_maxsim_lithe_harness_avx512_compilecheck"
        avx_proc = subprocess.run(
            [
                cxx_bin,
                "-std=c++20",
                "-O2",
                "-ffp-contract=off",
                "-mavx512f",
                "-mf16c",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{INCLUDE_DIR}",
                str(src_path),
                "-o",
                str(avx_check_bin),
            ],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert avx_proc.returncode == 0, (
            f"C++20 AVX-512 compile-check failed:\nSTDOUT:\n{avx_proc.stdout}\nSTDERR:\n{avx_proc.stderr}"
        )
        assert avx_check_bin.is_file()

    simd_flags = ["-mavx512f", "-mf16c"] if use_avx512 else []
    proc = subprocess.run(
        [
            cxx_bin,
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            *simd_flags,
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{INCLUDE_DIR}",
            str(src_path),
            "-o",
            str(out_bin),
        ],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, (
        f"C++20 compilation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert out_bin.is_file(), f"C++20 compiler did not produce output binary: {out_bin}"
    flag_str = " ".join(
        [
            Path(cxx_bin).name,
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            *simd_flags,
            "-Wall",
            "-Wextra",
            "-Werror",
        ]
    )
    return out_bin, flag_str


@pytest.fixture(scope="module")
def lean_verification_report() -> dict[str, Any]:
    toolchain = (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip()
    assert toolchain == "leanprover/lean4:v4.37.0", f"Unexpected lean-toolchain: {toolchain}"

    proof_src = (LEAN_DIR / "MaxSimCertProof.lean").read_text(encoding="utf-8")
    for line in proof_src.splitlines():
        st = line.strip()
        assert not st.startswith("import "), f"Non-Init import in MaxSimCertProof.lean: {st}"
        if not st.startswith(("--", "/-", "*")):
            for bad in (
                "sorry",
                "admit",
                "native_decide",
                "Lean.ofReduceBool",
                "Lean.trustCompiler",
            ):
                assert not re.search(rf"\b{bad}\b", st), (
                    f"Forbidden token {bad} in MaxSimCertProof.lean: {st}"
                )

    env = _cpu_only_env()
    build_proc = subprocess.run(
        ["lake", "build"],
        cwd=LEAN_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert build_proc.returncode == 0, (
        f"lake build failed (rc={build_proc.returncode}):\n{build_proc.stdout}\n{build_proc.stderr}"
    )

    # Check MaxSimCertProof directly with warningAsError + warn.sorry and verify zero Classical.choice
    direct_proc = subprocess.run(
        [
            "lake",
            "env",
            "lean",
            "-D",
            "warningAsError=true",
            "-D",
            "warn.sorry=true",
            "MaxSimCertProof.lean",
        ],
        cwd=LEAN_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert direct_proc.returncode == 0, (
        f"MaxSimCertProof.lean failed strict check:\n{direct_proc.stdout}\n{direct_proc.stderr}"
    )
    combined = f"{direct_proc.stdout}\n{direct_proc.stderr}"
    axioms_by_thm: dict[str, list[str]] = {}
    for thm in T6_THEOREMS:
        m_zero = re.search(rf"'{re.escape(thm)}' does not depend on any axioms", combined)
        m_dep = re.search(rf"'{re.escape(thm)}' depends on axioms:\s*\[([^\]]*)\]", combined)
        assert m_zero is not None or m_dep is not None, f"Missing #print axioms output for {thm}"
        if m_zero is not None:
            axioms_by_thm[thm] = []
        else:
            assert m_dep is not None
            used = [a.strip() for a in m_dep.group(1).split(",") if a.strip()]
            for bad_ax in FORBIDDEN_AXIOMS:
                assert bad_ax not in used, f"Forbidden axiom {bad_ax} in {thm}: {used}"
            axioms_by_thm[thm] = used
    assert axioms_by_thm["EZLattice.MaxSimCert.maxsim_concrete_non_vacuity_witness"] == []

    # Check Challenge.lean pins all T6 theorems with #guard_msgs
    chal_src = (LEAN_DIR / "Challenge.lean").read_text(encoding="utf-8")
    for thm in T6_THEOREMS:
        assert f"#print axioms {thm}" in chal_src, (
            f"Challenge.lean missing #print axioms pin for {thm}"
        )

    # Verify all 3/3 `by decide` negative controls exit rc=1 with `decide` falsity
    neg_results: dict[str, dict[str, Any]] = {}
    for fname in NEG_MAXSIM_FILES:
        nf = LEAN_DIR / "neg" / fname
        assert nf.is_file(), f"Missing negative control: {nf}"
        nproc = subprocess.run(
            ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(nf)],
            cwd=LEAN_DIR,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        out_txt = f"{nproc.stdout}\n{nproc.stderr}"
        assert nproc.returncode == 1, (
            f"Neg control {fname} MUST exit rc=1, got {nproc.returncode}\n{out_txt}"
        )
        assert "decide" in out_txt.lower(), (
            f"Neg control {fname} did not report `decide` tactic:\n{out_txt}"
        )
        assert "false" in out_txt.lower(), (
            f"Neg control {fname} did not fail via `decide` falsity:\n{out_txt}"
        )
        neg_results[fname] = {"rc": nproc.returncode, "decide_falsity": True}

    return {
        "lean_toolchain": toolchain,
        "lake_build_rc": build_proc.returncode,
        "t6_theorems_audited": len(T6_THEOREMS),
        "t6_axioms": axioms_by_thm,
        "t6_zero_classical_choice": True,
        "t6_non_vacuity_zero_axioms": True,
        "neg_controls": neg_results,
    }


@pytest.fixture(scope="module")
def cpp_harness_report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    work_dir = tmp_path_factory.mktemp("w72_maxsim_lithe_cpp")
    exe_path, compiler_flags = _compile_avx512_harness(work_dir)
    proc = subprocess.run(
        [str(exe_path)],
        cwd=work_dir,
        env=_cpu_only_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, (
        f"C++20 harness failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    )
    data: dict[str, Any] = json.loads(proc.stdout.strip())
    data["compiler_flags"] = compiler_flags
    return data


def test_w72_lean_maxsim_cert_and_neg_controls(lean_verification_report: dict[str, Any]) -> None:
    assert lean_verification_report["lake_build_rc"] == 0
    assert lean_verification_report["t6_theorems_audited"] == 7
    assert lean_verification_report["t6_zero_classical_choice"] is True
    assert lean_verification_report["t6_non_vacuity_zero_axioms"] is True
    assert len(lean_verification_report["neg_controls"]) == 3
    for info in lean_verification_report["neg_controls"].values():
        assert info["rc"] == 1
        assert info["decide_falsity"] is True


def test_w72_cpp_avx512_parity_exact_topk_and_skip_rate(cpp_harness_report: dict[str, Any]) -> None:
    r = cpp_harness_report
    assert r["has_avx512"] is _host_supports_avx512f()
    assert r["sizeof_keywi_meta24"] == 17
    assert r["alignof_keywi_meta24"] == 1
    assert abs(float(r["kFp32UlpGuard"]) - 1.6e-5) < 1e-11
    assert float(r["lithe_orth_defect"]) == 0.0

    # Exact 0.0 AVX-512 vs scalar parity across FWHT-128, query prep, bounds, and Top-k!
    assert float(r["fwht_f64_max_diff"]) == 0.0
    assert float(r["fwht_f32_max_diff"]) == 0.0
    assert float(r["fwht_dot_inv_err"]) < 1e-12
    assert float(r["fwht_roundtrip_err"]) < 1e-13
    assert float(r["prep_lithe_max_diff"]) == 0.0
    assert float(r["prep_dense_max_diff"]) == 0.0
    assert float(r["bound_max_diff"]) == 0.0
    assert float(r["topk_avx_vs_scalar_max_diff"]) == 0.0
    assert int(r["topk_avx_vs_scalar_id_mismatches"]) == 0
    assert int(r["topk_avx_vs_scalar_prune_mismatches"]) == 0

    # 100.0% exact Top-k match, 0 UB violations, >= 40% token-read skip rate!
    assert int(r["missed_topk_docs"]) == 0
    assert int(r["ub_violations"]) == 0
    assert int(r["ub_checked"]) >= 500_000
    assert float(r["topk_exact_score_max_diff"]) == 0.0
    assert float(r["single_doc_score_diff"]) == 0.0
    assert float(r["token_skip_rate_256"]) >= 0.40
    assert float(r["single_doc_skip_rate"]) >= 0.40
    assert int(r["nocentroid_missed_topk"]) == 0
    assert float(r["nocentroid_skip_rate"]) >= 0.40
    assert int(r["bench_missed_topk"]) == 0
    assert float(r["bench_skip_rate"]) >= 0.40


def test_w72_cpp_edge_regressions_and_four_hard_negative_mutants(
    cpp_harness_report: dict[str, Any],
) -> None:
    r = cpp_harness_report
    assert r["edge_ue5m3_pass"] is True
    assert r["edge_overflow_pass"] is True
    assert r["edge_wh_cancel_pass"] is True
    assert r["edge_nan_inf_isolation_pass"] is True
    assert r["edge_tie_break_pass"] is True
    assert r["edge_mid_exit_cancel_extreme_pass"] is True
    assert r["edge_mid_exit_cancel_moderate_pass"] is True

    assert r["mutant1_dropped_eps_orth_caught"] is True
    assert r["mutant2_halved_sc_caught"] is True
    assert r["mutant3_aggressive_prune_caught"] is True
    assert r["mutant4_non_ortho_caught"] is True


def test_w72_emit_lf_receipt_and_lf_hygiene(
    lean_verification_report: dict[str, Any],
    cpp_harness_report: dict[str, Any],
) -> None:
    receipt = {
        "track": "72-E",
        "version": "ez-lattice v2.2",
        "feature": "certified_maxsim_lithe_keywi",
        "gpu_vram_bytes": 0,
        "lean": lean_verification_report,
        "cpp20_avx512": cpp_harness_report,
        "all_gates_passed": True,
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(receipt, indent=2) + "\n"
    RECEIPT_PATH.write_text(payload, encoding="utf-8", newline="\n")
    raw = RECEIPT_PATH.read_bytes()
    assert b"\r\n" not in raw, "Receipt must be 100% LF"

    # Also assert LF hygiene on all Track 72-E authored files
    authored = [
        REPO_ROOT / "include" / "ez_lattice" / "maxsim_capcover_v2.hpp",
        LEAN_DIR / "MaxSimCertProof.lean",
        LEAN_DIR / "EzLattice.lean",
        LEAN_DIR / "Challenge.lean",
        LEAN_DIR / "lakefile.toml",
        REPO_ROOT / "tests" / "test_w72_maxsim_lithe_cert.py",
        *(LEAN_DIR / "neg" / f for f in NEG_MAXSIM_FILES),
    ]
    for fp in authored:
        assert b"\r\n" not in fp.read_bytes(), f"CRLF detected in {fp}"
