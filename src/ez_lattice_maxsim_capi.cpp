// EZ-Lattice v2.2 Certified MaxSim + LITHE + KeyWi24 Zero-Copy C ABI Shared Library
// Compiles warning-free under BOTH MSVC `/O2 /W4 /WX /arch:AVX512` AND `/O2 /W4 /WX` (scalar).
// Strictly CPU-only (0 B GPU), fail-closed input validation on every entry point, zero exceptions
// crossing extern "C" boundary.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "ez_lattice/maxsim_capcover_v2.hpp"

#if defined(_WIN32)
#define EZ_MAXSIM_API __declspec(dllexport)
#else
#define EZ_MAXSIM_API __attribute__((visibility("default")))
#endif

extern "C" {

static constexpr std::int32_t EZ_MAXSIM_V2_ABI_VERSION = 1;

static constexpr std::int32_t EZ_MAXSIM_OK = 0;
static constexpr std::int32_t EZ_MAXSIM_ERR_NULL_PTR = -1;
static constexpr std::int32_t EZ_MAXSIM_ERR_INVALID_DIM = -2;
static constexpr std::int32_t EZ_MAXSIM_ERR_INVALID_TOPK = -3;
static constexpr std::int32_t EZ_MAXSIM_ERR_INVALID_OFFSETS = -4;
static constexpr std::int32_t EZ_MAXSIM_ERR_INVALID_PAIRS = -5;
static constexpr std::int32_t EZ_MAXSIM_ERR_INVALID_GAMMA = -6;
static constexpr std::int32_t EZ_MAXSIM_ERR_CENTROID_MISMATCH = -7;
static constexpr std::int32_t EZ_MAXSIM_ERR_CENTROID_OOB = -8;
static constexpr std::int32_t EZ_MAXSIM_ERR_OVERFLOW = -9;
static constexpr std::int32_t EZ_MAXSIM_ERR_INTERNAL = -10;
static constexpr std::int32_t EZ_MAXSIM_ERR_OVERLAP = -11;

struct EzMaxSimV2Stats {
    std::uint64_t n_docs;
    std::uint64_t n_docs_coarse_exited;
    std::uint64_t n_docs_keywi_exited;
    std::uint64_t n_docs_mid_exited;
    std::uint64_t n_docs_fully_scored;
    std::uint64_t total_token_pairs;
    std::uint64_t tokens_evaluated;
    std::uint64_t tokens_pruned;
    std::int32_t had_fail_closed;
    std::int32_t used_avx512;
};

static_assert(sizeof(EzMaxSimV2Stats) == 72u, "EzMaxSimV2Stats ABI size must be exactly 72 bytes");

}  // extern "C"

namespace {

namespace mv2 = ez_lattice::maxsim_v2;

// Upper limits preventing size_t / byte-offset arithmetic overflow before any pointer arithmetic.
constexpr std::uint64_t kMaxVecCountF32 =
    static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) /
    (static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float));

constexpr std::uint64_t kMaxVecCountF64 =
    static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) /
    (static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(double));

constexpr std::uint64_t kMaxMetaTokens =
    static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) /
    static_cast<std::uint64_t>(mv2::kMetaBytes24);

constexpr std::uint64_t kMaxCorpusTokens =
    (kMaxVecCountF32 < kMaxMetaTokens) ? kMaxVecCountF32 : kMaxMetaTokens;

constexpr std::uint64_t kMaxDocs =
    static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());

// `0xFFFFu` is reserved for `mv2::kNoCentroid`, so valid centroid IDs are `0 .. 0xFFFEu`.
constexpr std::uint64_t kMaxCentroids = static_cast<std::uint64_t>(mv2::kNoCentroid);

inline bool ranges_overlap_bytes(
    const void* a,
    std::uint64_t a_bytes,
    const void* b,
    std::uint64_t b_bytes
) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0ULL || b_bytes == 0ULL) {
        return false;
    }
    const std::uintptr_t a_start = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t b_start = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t max_addr = std::numeric_limits<std::uintptr_t>::max();
    if (a_bytes > static_cast<std::uint64_t>(max_addr) ||
        b_bytes > static_cast<std::uint64_t>(max_addr)) {
        return true;
    }
    const std::uintptr_t a_len = static_cast<std::uintptr_t>(a_bytes);
    const std::uintptr_t b_len = static_cast<std::uintptr_t>(b_bytes);
    if (a_start > max_addr - a_len || b_start > max_addr - b_len) {
        return true;
    }
    const std::uintptr_t a_end = a_start + a_len;
    const std::uintptr_t b_end = b_start + b_len;
    return (a_start < b_end) && (b_start < a_end);
}

struct ByteRange {
    const void* ptr;
    std::uint64_t bytes;
};

inline bool any_output_overlaps(
    const ByteRange* outs,
    std::size_t n_outs,
    const ByteRange* ins,
    std::size_t n_ins
) noexcept {
    for (std::size_t i = 0; i < n_outs; ++i) {
        for (std::size_t j = i + 1u; j < n_outs; ++j) {
            if (ranges_overlap_bytes(outs[i].ptr, outs[i].bytes, outs[j].ptr, outs[j].bytes)) {
                return true;
            }
        }
        for (std::size_t j = 0; j < n_ins; ++j) {
            if (ranges_overlap_bytes(outs[i].ptr, outs[i].bytes, ins[j].ptr, ins[j].bytes)) {
                return true;
            }
        }
    }
    return false;
}

inline std::int32_t validate_pair_idx12(const std::uint8_t* pair_idx12) noexcept {
    if (pair_idx12 == nullptr) return EZ_MAXSIM_ERR_NULL_PTR;
    std::uint64_t seen = 0ULL;
    for (int i = 0; i < mv2::kPairs12; ++i) {
        const std::uint8_t p = pair_idx12[i];
        if (p >= static_cast<std::uint8_t>(mv2::kHalfDim)) {
            return EZ_MAXSIM_ERR_INVALID_PAIRS;
        }
        const std::uint64_t bit = 1ULL << static_cast<unsigned>(p);
        if ((seen & bit) != 0ULL) {
            return EZ_MAXSIM_ERR_INVALID_PAIRS;
        }
        seen |= bit;
    }
    return EZ_MAXSIM_OK;
}

inline std::int32_t validate_doc_offsets(
    const std::uint64_t* doc_offsets,
    std::uint64_t n_docs,
    std::uint64_t& out_total_tokens,
    std::uint64_t& out_max_doc_tokens
) noexcept {
    if (doc_offsets == nullptr) return EZ_MAXSIM_ERR_NULL_PTR;
    if (n_docs == 0ULL) return EZ_MAXSIM_ERR_INVALID_DIM;
    if (n_docs > kMaxDocs) return EZ_MAXSIM_ERR_OVERFLOW;
    if (doc_offsets[0] != 0ULL) return EZ_MAXSIM_ERR_INVALID_OFFSETS;

    std::uint64_t max_doc_toks = 0ULL;
    for (std::uint64_t d = 0ULL; d < n_docs; ++d) {
        const std::uint64_t s = doc_offsets[d];
        const std::uint64_t e = doc_offsets[d + 1ULL];
        if (e <= s) {
            return EZ_MAXSIM_ERR_INVALID_OFFSETS;
        }
        const std::uint64_t len = e - s;
        if (len > max_doc_toks) max_doc_toks = len;
    }

    const std::uint64_t total_tokens = doc_offsets[n_docs];
    if (total_tokens == 0ULL || total_tokens > kMaxCorpusTokens) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    out_total_tokens = total_tokens;
    out_max_doc_tokens = max_doc_toks;
    return EZ_MAXSIM_OK;
}

}  // namespace

extern "C" {

EZ_MAXSIM_API std::int32_t ez_maxsim_v2_abi_version(void) {
    return EZ_MAXSIM_V2_ABI_VERSION;
}

EZ_MAXSIM_API std::int32_t ez_maxsim_v2_has_avx512(void) {
    return EZ_LATTICE_MAXSIM_V2_HAS_AVX512;
}

EZ_MAXSIM_API std::int32_t ez_maxsim_v2_fwht128_lithe_f32(
    const float* in_vecs,
    float* out_vecs,
    std::uint64_t n_vecs,
    std::uint64_t sign_in_mask,
    std::uint64_t sign_out_mask,
    std::int32_t force_scalar
) {
    if (in_vecs == nullptr || out_vecs == nullptr) {
        return EZ_MAXSIM_ERR_NULL_PTR;
    }
    if (n_vecs == 0ULL) {
        return EZ_MAXSIM_ERR_INVALID_DIM;
    }
    if (n_vecs > kMaxVecCountF32) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    const std::uint64_t vec_bytes =
        n_vecs * static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float);
    if (static_cast<const void*>(in_vecs) != static_cast<const void*>(out_vecs) &&
        ranges_overlap_bytes(in_vecs, vec_bytes, out_vecs, vec_bytes)) {
        return EZ_MAXSIM_ERR_OVERLAP;
    }

    const bool use_scalar = (force_scalar != 0);
    const std::size_t n = static_cast<std::size_t>(n_vecs);
    for (std::size_t i = 0; i < n; ++i) {
        mv2::fwht128_lithe(
            in_vecs + i * static_cast<std::size_t>(mv2::kHeadDim),
            out_vecs + i * static_cast<std::size_t>(mv2::kHeadDim),
            sign_in_mask,
            sign_out_mask,
            use_scalar
        );
    }
    return EZ_MAXSIM_OK;
}

EZ_MAXSIM_API std::int32_t ez_maxsim_v2_quantize_corpus_lithe_keywi24(
    const float* doc_tokens,
    const float* approx_tokens_or_null,
    std::uint64_t total_tokens,
    const std::uint8_t pair_idx12[12],
    std::uint64_t sign_in_mask,
    std::uint64_t sign_out_mask,
    std::uint8_t* out_metas_17b,
    float* out_gamma_d_guard,
    std::int32_t force_scalar
) {
    if (doc_tokens == nullptr || pair_idx12 == nullptr ||
        out_metas_17b == nullptr || out_gamma_d_guard == nullptr) {
        return EZ_MAXSIM_ERR_NULL_PTR;
    }
    if (total_tokens == 0ULL) {
        return EZ_MAXSIM_ERR_INVALID_DIM;
    }
    if (total_tokens > kMaxCorpusTokens) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    const std::int32_t pair_rc = validate_pair_idx12(pair_idx12);
    if (pair_rc != EZ_MAXSIM_OK) {
        return pair_rc;
    }

    const std::uint64_t tok_bytes =
        total_tokens * static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float);
    const std::uint64_t meta_bytes =
        total_tokens * static_cast<std::uint64_t>(mv2::kMetaBytes24);
    const ByteRange outs[2] = {
        {out_metas_17b, meta_bytes},
        {out_gamma_d_guard, sizeof(float)},
    };
    const ByteRange ins[3] = {
        {doc_tokens, tok_bytes},
        {approx_tokens_or_null, (approx_tokens_or_null != nullptr) ? tok_bytes : 0ULL},
        {pair_idx12, static_cast<std::uint64_t>(mv2::kPairs12)},
    };
    if (any_output_overlaps(outs, 2u, ins, 3u)) {
        return EZ_MAXSIM_ERR_OVERLAP;
    }

    mv2::LitheFastBasis24 basis{};
    mv2::init_lithe_fast_basis24(basis, pair_idx12, sign_in_mask, sign_out_mask);

    const bool use_scalar = (force_scalar != 0);
    const std::size_t n_toks = static_cast<std::size_t>(total_tokens);
    float max_gd = basis.gamma_d_guard;

    for (std::size_t t = 0; t < n_toks; ++t) {
        const float* xt = doc_tokens + t * static_cast<std::size_t>(mv2::kHeadDim);
        const float* xh = (approx_tokens_or_null != nullptr)
                              ? (approx_tokens_or_null + t * static_cast<std::size_t>(mv2::kHeadDim))
                              : nullptr;
        mv2::KeyWiMeta24 meta{};
        float gd = 0.0f;
        mv2::pack_token_meta24_lithe(basis, xt, xh, meta, &gd, use_scalar);
        std::memcpy(
            out_metas_17b + t * static_cast<std::size_t>(mv2::kMetaBytes24),
            &meta,
            static_cast<std::size_t>(mv2::kMetaBytes24)
        );
        if (std::isfinite(gd) && gd > max_gd) {
            max_gd = gd;
        }
    }

    *out_gamma_d_guard = max_gd;
    return EZ_MAXSIM_OK;
}

EZ_MAXSIM_API std::int32_t ez_maxsim_v2_rank_topk_lithe(
    const float* q_tokens,
    std::uint64_t n_q,
    const float* doc_tokens,
    const std::uint8_t* doc_metas_17b,
    const std::uint64_t* doc_offsets,
    std::uint64_t n_docs,
    const std::uint8_t pair_idx12[12],
    std::uint64_t sign_in_mask,
    std::uint64_t sign_out_mask,
    float gamma_d_guard,
    const float* centroids_or_null,
    std::uint64_t n_centroids,
    const std::uint16_t* doc_centroid_ids_or_null,
    std::uint64_t top_k,
    std::int32_t force_scalar,
    std::uint32_t* out_doc_ids,
    double* out_scores,
    EzMaxSimV2Stats* out_stats
) {
    if (q_tokens == nullptr || doc_tokens == nullptr || doc_metas_17b == nullptr ||
        doc_offsets == nullptr || pair_idx12 == nullptr ||
        out_doc_ids == nullptr || out_scores == nullptr) {
        return EZ_MAXSIM_ERR_NULL_PTR;
    }
    if (n_q == 0ULL || n_docs == 0ULL) {
        return EZ_MAXSIM_ERR_INVALID_DIM;
    }
    if (n_q > kMaxVecCountF64) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    if (n_docs > kMaxDocs) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    if (top_k == 0ULL || top_k > n_docs) {
        return EZ_MAXSIM_ERR_INVALID_TOPK;
    }
    const std::int32_t pair_rc = validate_pair_idx12(pair_idx12);
    if (pair_rc != EZ_MAXSIM_OK) {
        return pair_rc;
    }
    if (!std::isfinite(gamma_d_guard) || gamma_d_guard < 0.0f) {
        return EZ_MAXSIM_ERR_INVALID_GAMMA;
    }

    const bool has_c_ptr = (centroids_or_null != nullptr);
    const bool has_cid_ptr = (doc_centroid_ids_or_null != nullptr);
    const bool has_c_cnt = (n_centroids > 0ULL);
    if (has_c_ptr != has_cid_ptr || has_c_ptr != has_c_cnt) {
        return EZ_MAXSIM_ERR_CENTROID_MISMATCH;
    }
    if (has_c_cnt && n_centroids > kMaxCentroids) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }

    std::uint64_t total_tokens = 0ULL;
    std::uint64_t max_doc_tokens = 0ULL;
    const std::int32_t off_rc = validate_doc_offsets(doc_offsets, n_docs, total_tokens, max_doc_tokens);
    if (off_rc != EZ_MAXSIM_OK) {
        return off_rc;
    }

    // Check tile-padded scratch allocation and total-pair counter overflow before allocating.
    if (n_q > (std::numeric_limits<std::uint64_t>::max() - 7ULL)) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    const std::uint64_t n_q_pad = (n_q + 7ULL) & ~7ULL;
    if (n_q_pad > (std::numeric_limits<std::uint64_t>::max() / total_tokens)) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    const std::uint64_t max_pairs_per_doc_cap =
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) / sizeof(double);
    if (n_q_pad > (max_pairs_per_doc_cap / max_doc_tokens)) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    if (has_c_cnt && n_q_pad > (max_pairs_per_doc_cap / n_centroids)) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }

    // Reject any overlap among output buffers or between any output buffer and any input buffer.
    const std::uint64_t q_bytes =
        n_q * static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float);
    const std::uint64_t tok_bytes =
        total_tokens * static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float);
    const std::uint64_t meta_bytes =
        total_tokens * static_cast<std::uint64_t>(mv2::kMetaBytes24);
    const std::uint64_t off_bytes = (n_docs + 1ULL) * sizeof(std::uint64_t);
    const std::uint64_t cen_bytes =
        has_c_cnt ? (n_centroids * static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float)) : 0ULL;
    const std::uint64_t cid_bytes = has_c_cnt ? (total_tokens * sizeof(std::uint16_t)) : 0ULL;
    const ByteRange outs[3] = {
        {out_doc_ids, top_k * sizeof(std::uint32_t)},
        {out_scores, top_k * sizeof(double)},
        {out_stats, (out_stats != nullptr) ? sizeof(EzMaxSimV2Stats) : 0ULL},
    };
    const ByteRange ins[7] = {
        {q_tokens, q_bytes},
        {doc_tokens, tok_bytes},
        {doc_metas_17b, meta_bytes},
        {doc_offsets, off_bytes},
        {pair_idx12, static_cast<std::uint64_t>(mv2::kPairs12)},
        {centroids_or_null, cen_bytes},
        {doc_centroid_ids_or_null, cid_bytes},
    };
    if (any_output_overlaps(outs, 3u, ins, 7u)) {
        return EZ_MAXSIM_ERR_OVERLAP;
    }

    if (has_c_cnt) {
        const std::size_t n_toks = static_cast<std::size_t>(total_tokens);
        for (std::size_t t = 0; t < n_toks; ++t) {
            const std::uint16_t cid = doc_centroid_ids_or_null[t];
            if (cid != mv2::kNoCentroid && static_cast<std::uint64_t>(cid) >= n_centroids) {
                return EZ_MAXSIM_ERR_CENTROID_OOB;
            }
        }
    }

    try {
        mv2::LitheFastBasis24 basis{};
        mv2::init_lithe_fast_basis24(basis, pair_idx12, sign_in_mask, sign_out_mask);
        basis.gamma_d_guard = gamma_d_guard;

        mv2::MaxSimRankStats cpp_stats{};
        const bool use_scalar = (force_scalar != 0);
        const std::vector<mv2::MaxSimDocScore> ranked = mv2::rank_topk_maxsim_certified_view(
            basis,
            q_tokens,
            static_cast<std::size_t>(n_q),
            doc_tokens,
            doc_metas_17b,
            doc_offsets,
            static_cast<std::size_t>(n_docs),
            centroids_or_null,
            static_cast<std::size_t>(n_centroids),
            doc_centroid_ids_or_null,
            static_cast<std::size_t>(top_k),
            &cpp_stats,
            use_scalar
        );

        const std::size_t k_out = static_cast<std::size_t>(top_k);
        if (ranked.size() != k_out) {
            return EZ_MAXSIM_ERR_INTERNAL;
        }
        for (std::size_t i = 0; i < k_out; ++i) {
            out_doc_ids[i] = ranked[i].doc_id;
            out_scores[i] = ranked[i].score;
        }

        if (out_stats != nullptr) {
            out_stats->n_docs = static_cast<std::uint64_t>(cpp_stats.n_docs);
            out_stats->n_docs_coarse_exited = static_cast<std::uint64_t>(cpp_stats.n_docs_coarse_exited);
            out_stats->n_docs_keywi_exited = static_cast<std::uint64_t>(cpp_stats.n_docs_keywi_exited);
            out_stats->n_docs_mid_exited = static_cast<std::uint64_t>(cpp_stats.n_docs_mid_exited);
            out_stats->n_docs_fully_scored = static_cast<std::uint64_t>(cpp_stats.n_docs_fully_scored);
            out_stats->total_token_pairs = static_cast<std::uint64_t>(cpp_stats.total_token_pairs);
            out_stats->tokens_evaluated = static_cast<std::uint64_t>(cpp_stats.tokens_evaluated);
            out_stats->tokens_pruned = static_cast<std::uint64_t>(cpp_stats.tokens_pruned);
            out_stats->had_fail_closed = cpp_stats.had_fail_closed ? 1 : 0;
            out_stats->used_avx512 = (EZ_LATTICE_MAXSIM_V2_HAS_AVX512 != 0 && !use_scalar) ? 1 : 0;
        }
        return EZ_MAXSIM_OK;
    } catch (...) {
        return EZ_MAXSIM_ERR_INTERNAL;
    }
}

EZ_MAXSIM_API std::int32_t ez_maxsim_v2_rank_topk_exhaustive_f64(
    const float* q_tokens,
    std::uint64_t n_q,
    const float* doc_tokens,
    const std::uint64_t* doc_offsets,
    std::uint64_t n_docs,
    std::uint64_t top_k,
    std::int32_t force_scalar,
    std::uint32_t* out_doc_ids,
    double* out_scores
) {
    if (q_tokens == nullptr || doc_tokens == nullptr || doc_offsets == nullptr ||
        out_doc_ids == nullptr || out_scores == nullptr) {
        return EZ_MAXSIM_ERR_NULL_PTR;
    }
    if (n_q == 0ULL || n_docs == 0ULL) {
        return EZ_MAXSIM_ERR_INVALID_DIM;
    }
    if (n_q > kMaxVecCountF64 || n_docs > kMaxDocs) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }
    if (top_k == 0ULL || top_k > n_docs) {
        return EZ_MAXSIM_ERR_INVALID_TOPK;
    }

    std::uint64_t total_tokens = 0ULL;
    std::uint64_t max_doc_tokens = 0ULL;
    const std::int32_t off_rc = validate_doc_offsets(doc_offsets, n_docs, total_tokens, max_doc_tokens);
    if (off_rc != EZ_MAXSIM_OK) {
        return off_rc;
    }
    if (n_q > (std::numeric_limits<std::uint64_t>::max() / total_tokens)) {
        return EZ_MAXSIM_ERR_OVERFLOW;
    }

    const std::uint64_t q_bytes =
        n_q * static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float);
    const std::uint64_t tok_bytes =
        total_tokens * static_cast<std::uint64_t>(mv2::kHeadDim) * sizeof(float);
    const std::uint64_t off_bytes = (n_docs + 1ULL) * sizeof(std::uint64_t);
    const ByteRange outs[2] = {
        {out_doc_ids, top_k * sizeof(std::uint32_t)},
        {out_scores, top_k * sizeof(double)},
    };
    const ByteRange ins[3] = {
        {q_tokens, q_bytes},
        {doc_tokens, tok_bytes},
        {doc_offsets, off_bytes},
    };
    if (any_output_overlaps(outs, 2u, ins, 3u)) {
        return EZ_MAXSIM_ERR_OVERLAP;
    }

    try {
        const std::vector<mv2::MaxSimDocScore> ranked = mv2::rank_topk_maxsim_exhaustive_f64_view(
            q_tokens,
            static_cast<std::size_t>(n_q),
            doc_tokens,
            doc_offsets,
            static_cast<std::size_t>(n_docs),
            static_cast<std::size_t>(top_k),
            force_scalar != 0
        );
        const std::size_t k_out = static_cast<std::size_t>(top_k);
        if (ranked.size() != k_out) {
            return EZ_MAXSIM_ERR_INTERNAL;
        }
        for (std::size_t i = 0; i < k_out; ++i) {
            out_doc_ids[i] = ranked[i].doc_id;
            out_scores[i] = ranked[i].score;
        }
        return EZ_MAXSIM_OK;
    } catch (...) {
        return EZ_MAXSIM_ERR_INTERNAL;
    }
}

}  // extern "C"
