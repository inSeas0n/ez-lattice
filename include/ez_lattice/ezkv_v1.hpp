#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ez_lattice::ezkv {

inline constexpr std::array<std::uint8_t, 8> kMagic = {'E', 'Z', 'K', 'V', '1', 0u, 0u, 0u};
inline constexpr std::uint32_t kVersion = 1u;
inline constexpr std::size_t kHeaderBytes = 64u;
inline constexpr std::size_t kDigestBytes = 32u;
inline constexpr std::size_t kMinFileBytes = kHeaderBytes + kDigestBytes;
inline constexpr std::uint32_t kProfileEzLattice2_64B = 1u;
inline constexpr std::uint32_t kProfileEzLattice3_96B = 2u;
inline constexpr std::uint32_t kMaxNumPairs = 256u;
inline constexpr std::uint32_t kMaxHeadDim = 2u * kMaxNumPairs;

// ============================================================================
// 1. Self-Contained RFC 6234 SHA-256 (0 external dependencies)
// ============================================================================

namespace detail {

inline constexpr std::array<std::uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u,
};

[[nodiscard]] inline constexpr std::uint32_t rotr32(std::uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

[[nodiscard]] inline std::uint32_t read_u32_be(const std::uint8_t* p) noexcept {
    return (static_cast<std::uint32_t>(p[0]) << 24u) |
           (static_cast<std::uint32_t>(p[1]) << 16u) |
           (static_cast<std::uint32_t>(p[2]) << 8u) |
           static_cast<std::uint32_t>(p[3]);
}

[[nodiscard]] inline std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) |
           (static_cast<std::uint32_t>(p[3]) << 24u);
}

inline void write_u32_le(std::uint8_t* p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<std::uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<std::uint8_t>((v >> 24u) & 0xFFu);
}

[[nodiscard]] inline float read_f32_le(const std::uint8_t* p) noexcept {
    const std::uint32_t bits = read_u32_le(p);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void write_f32_le(std::uint8_t* p, float v) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    write_u32_le(p, bits);
}

class Sha256State {
public:
    Sha256State() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        bit_len_ = 0u;
        buf_len_ = 0u;
    }

    void update(const std::uint8_t* data, std::size_t len) noexcept {
        if (len == 0u || data == nullptr) {
            return;
        }
        std::size_t offset = 0u;
        if (buf_len_ > 0u) {
            const std::size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64u) {
                compress(buf_.data());
                bit_len_ += 512u;
                buf_len_ = 0u;
            }
        }
        while (len - offset >= 64u) {
            compress(data + offset);
            bit_len_ += 512u;
            offset += 64u;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_.data(), data + offset, buf_len_);
        }
    }

    [[nodiscard]] std::array<std::uint8_t, 32> finalize() noexcept {
        const std::uint64_t total_bits = bit_len_ + static_cast<std::uint64_t>(buf_len_) * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) {
                buf_[buf_len_++] = 0x00u;
            }
            compress(buf_.data());
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) {
            buf_[buf_len_++] = 0x00u;
        }
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<std::uint8_t>((total_bits >> (i * 8)) & 0xFFu);
        }
        compress(buf_.data());

        std::array<std::uint8_t, 32> out{};
        for (std::size_t i = 0u; i < 8u; ++i) {
            out[4u * i + 0u] = static_cast<std::uint8_t>((h_[i] >> 24u) & 0xFFu);
            out[4u * i + 1u] = static_cast<std::uint8_t>((h_[i] >> 16u) & 0xFFu);
            out[4u * i + 2u] = static_cast<std::uint8_t>((h_[i] >> 8u) & 0xFFu);
            out[4u * i + 3u] = static_cast<std::uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    void compress(const std::uint8_t block[64]) noexcept {
        std::uint32_t w[64]{};
        for (std::size_t i = 0u; i < 16u; ++i) {
            w[i] = read_u32_be(block + 4u * i);
        }
        for (std::size_t i = 16u; i < 64u; ++i) {
            const std::uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const std::uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        std::uint32_t a = h_[0];
        std::uint32_t b = h_[1];
        std::uint32_t c = h_[2];
        std::uint32_t d = h_[3];
        std::uint32_t e = h_[4];
        std::uint32_t f = h_[5];
        std::uint32_t g = h_[6];
        std::uint32_t h = h_[7];

        for (std::size_t i = 0u; i < 64u; ++i) {
            const std::uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
            const std::uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    std::array<std::uint32_t, 8> h_{};
    std::array<std::uint8_t, 64> buf_{};
    std::uint64_t bit_len_ = 0u;
    std::size_t buf_len_ = 0u;
};

[[nodiscard]] inline bool checked_mul_u64(
    std::uint64_t a,
    std::uint64_t b,
    std::uint64_t& out) noexcept {
    if (a != 0u && b > (std::numeric_limits<std::uint64_t>::max)() / a) {
        return false;
    }
    out = a * b;
    return true;
}

}  // namespace detail

[[nodiscard]] inline std::array<std::uint8_t, 32> sha256_bytes(
    const std::uint8_t* data,
    std::size_t len) noexcept {
    detail::Sha256State st;
    st.update(data, len);
    return st.finalize();
}

[[nodiscard]] inline std::array<std::uint8_t, 32> sha256_bytes(
    std::span<const std::uint8_t> data) noexcept {
    return sha256_bytes(data.data(), data.size());
}

[[nodiscard]] inline std::string sha256_hex(const std::array<std::uint8_t, 32>& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (std::size_t i = 0u; i < 32u; ++i) {
        out[2u * i + 0u] = kHex[(digest[i] >> 4u) & 0x0Fu];
        out[2u * i + 1u] = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

[[nodiscard]] inline std::string sha256_hex(const std::uint8_t* data, std::size_t len) {
    return sha256_hex(sha256_bytes(data, len));
}

[[nodiscard]] inline std::string sha256_hex(std::span<const std::uint8_t> data) {
    return sha256_hex(sha256_bytes(data));
}

// ============================================================================
// 2. Profile Budget Helpers (Matching EzKvInterop.lean T5a & ezkv_codec.py)
// ============================================================================

struct EzKvProfileBudget {
    std::uint32_t profile_id = 0u;
    std::string_view profile_name{};
    std::uint32_t head_dim = 0u;
    std::uint32_t k_top_bytes = 0u;
    std::uint32_t k_nve8_bytes = 0u;
    std::uint32_t k_e8q_bytes = 0u;
    std::uint32_t v_nve8_bytes = 0u;
    std::uint32_t v_resid_bytes = 0u;
    std::uint32_t k_bytes = 0u;
    std::uint32_t v_bytes = 0u;
    std::uint32_t total_bytes = 0u;
    std::uint32_t fp16_bytes = 0u;
};

[[nodiscard]] inline bool ezkv_profile_budget(
    std::uint32_t profile_id,
    std::uint32_t head_dim,
    EzKvProfileBudget& out,
    std::string& err) {
    if (head_dim != 128u) {
        err = "Canonical .ezkv v1 profile budget requires head_dim == 128";
        return false;
    }
    if (profile_id == kProfileEzLattice2_64B) {
        out = EzKvProfileBudget{
            kProfileEzLattice2_64B,
            "ezlattice2_64B",
            128u,
            9u,
            13u,
            9u,
            33u,
            0u,
            31u,
            33u,
            64u,
            512u,
        };
        return true;
    }
    if (profile_id == kProfileEzLattice3_96B) {
        out = EzKvProfileBudget{
            kProfileEzLattice3_96B,
            "ezlattice3_96B",
            128u,
            17u,
            29u,
            0u,
            33u,
            17u,
            46u,
            50u,
            96u,
            512u,
        };
        return true;
    }
    err = "Unsupported .ezkv v1 profile_id (expected 1 or 2)";
    return false;
}

// ============================================================================
// 3. `.ezkv` v1 Header, Artifact & Whole-Pair RoPE Permutation Expansion
// ============================================================================

struct EzKvHeaderV1 {
    std::array<std::uint8_t, 8> magic = kMagic;
    std::uint32_t version = kVersion;
    std::uint32_t profile_id = kProfileEzLattice2_64B;
    std::uint32_t num_layers = 0u;
    std::uint32_t num_kv_heads = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t sink_tokens = 4u;
    std::uint32_t recency_tokens = 64u;
    std::uint32_t flags = 0u;
    std::array<std::uint8_t, 16> model_sha256_prefix{};
    std::array<std::uint8_t, 8> reserved{};

    [[nodiscard]] constexpr std::uint32_t num_pairs() const noexcept {
        return head_dim / 2u;
    }

    [[nodiscard]] constexpr std::uint64_t entry_bytes() const noexcept {
        return 4ull * static_cast<std::uint64_t>(head_dim) +
               static_cast<std::uint64_t>(head_dim / 2u) + 5ull;
    }

    [[nodiscard]] bool checked_sizes(
        std::uint64_t& out_num_lh,
        std::uint64_t& out_payload_bytes,
        std::uint64_t& out_total_bytes) const noexcept {
        std::uint64_t lh = 0u;
        if (!detail::checked_mul_u64(
                static_cast<std::uint64_t>(num_layers),
                static_cast<std::uint64_t>(num_kv_heads),
                lh)) {
            return false;
        }
        std::uint64_t payload = 0u;
        if (!detail::checked_mul_u64(lh, entry_bytes(), payload)) {
            return false;
        }
        if (payload > (std::numeric_limits<std::uint64_t>::max)() - kMinFileBytes) {
            return false;
        }
        out_num_lh = lh;
        out_payload_bytes = payload;
        out_total_bytes = static_cast<std::uint64_t>(kHeaderBytes) + payload +
                          static_cast<std::uint64_t>(kDigestBytes);
        return true;
    }

    [[nodiscard]] bool validate(std::string& err) const {
        if (magic != kMagic) {
            err = "Invalid .ezkv magic (expected EZKV1\\0\\0\\0)";
            return false;
        }
        if (version != kVersion) {
            err = "Unsupported .ezkv version (expected 1)";
            return false;
        }
        if (profile_id != kProfileEzLattice2_64B && profile_id != kProfileEzLattice3_96B) {
            err = "Unsupported .ezkv profile_id (expected 1 or 2)";
            return false;
        }
        if (num_layers == 0u) {
            err = "Invalid .ezkv num_layers == 0";
            return false;
        }
        if (num_kv_heads == 0u) {
            err = "Invalid .ezkv num_kv_heads == 0";
            return false;
        }
        if (head_dim == 0u || (head_dim % 2u) != 0u) {
            err = "Invalid .ezkv head_dim: must be even and > 0";
            return false;
        }
        const std::uint32_t pairs = num_pairs();
        if (pairs == 0u || pairs > kMaxNumPairs) {
            err = "Invalid .ezkv num_pairs: exceeds uint8 bijection ceiling 256";
            return false;
        }
        for (std::uint8_t b : reserved) {
            if (b != 0u) {
                err = "Non-zero .ezkv reserved header bytes";
                return false;
            }
        }
        std::uint64_t lh = 0u;
        std::uint64_t payload = 0u;
        std::uint64_t total = 0u;
        if (!checked_sizes(lh, payload, total)) {
            err = "Overflow computing .ezkv payload/total byte size";
            return false;
        }
        if (total > static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)())) {
            err = ".ezkv container total_bytes exceeds addressable size_t";
            return false;
        }
        return true;
    }

    [[nodiscard]] bool operator==(const EzKvHeaderV1& rhs) const noexcept = default;
};

[[nodiscard]] inline bool expand_rope_pair_permutation(
    std::span<const std::uint8_t> perm_pairs,
    std::vector<std::uint16_t>& out_dim_perm,
    std::string& err) {
    const std::size_t p = perm_pairs.size();
    if (p == 0u || p > kMaxNumPairs) {
        err = "Invalid RoPE pair count (must be in 1..256)";
        return false;
    }
    std::array<std::uint8_t, kMaxNumPairs> seen{};
    for (std::size_t j = 0u; j < p; ++j) {
        const std::size_t r = static_cast<std::size_t>(perm_pairs[j]);
        if (r >= p) {
            err = "perm_pairs entry out of range 0..num_pairs-1";
            return false;
        }
        if (seen[r] != 0u) {
            err = "perm_pairs is not a strict bijection (duplicate pair index)";
            return false;
        }
        seen[r] = 1u;
    }
    out_dim_perm.resize(2u * p);
    for (std::size_t j = 0u; j < p; ++j) {
        const std::uint16_t r = static_cast<std::uint16_t>(perm_pairs[j]);
        out_dim_perm[2u * j + 0u] = r;
        out_dim_perm[2u * j + 1u] = static_cast<std::uint16_t>(r + p);
    }
    return true;
}

struct EzKvArtifactV1 {
    EzKvHeaderV1 header{};
    std::vector<float> mu_k_pre{};             ///< Flattened [L, Hkv, D], finite
    std::vector<std::uint8_t> perm_pairs{};    ///< Flattened [L, Hkv, p], bijection on 0..p-1
    std::vector<std::uint8_t> top_pair_count{}; ///< Flattened [L, Hkv], <= p
    std::vector<float> ood_cap_scale{};        ///< Flattened [L, Hkv], finite and >= 0
    std::array<std::uint8_t, 32> sha256_digest{};

    [[nodiscard]] bool validate(std::string& err) const {
        if (!header.validate(err)) {
            return false;
        }
        std::uint64_t lh64 = 0u;
        std::uint64_t payload64 = 0u;
        std::uint64_t total64 = 0u;
        if (!header.checked_sizes(lh64, payload64, total64)) {
            err = "Overflow computing .ezkv tensor sizes";
            return false;
        }
        std::uint64_t mu_count64 = 0u;
        std::uint64_t perm_count64 = 0u;
        if (!detail::checked_mul_u64(lh64, static_cast<std::uint64_t>(header.head_dim), mu_count64) ||
            !detail::checked_mul_u64(lh64, static_cast<std::uint64_t>(header.num_pairs()), perm_count64)) {
            err = "Overflow computing .ezkv element counts";
            return false;
        }
        const std::size_t lh = static_cast<std::size_t>(lh64);
        const std::size_t mu_count = static_cast<std::size_t>(mu_count64);
        const std::size_t perm_count = static_cast<std::size_t>(perm_count64);
        const std::size_t p = static_cast<std::size_t>(header.num_pairs());

        if (mu_k_pre.size() != mu_count) {
            err = "mu_k_pre element count mismatch";
            return false;
        }
        if (perm_pairs.size() != perm_count) {
            err = "perm_pairs element count mismatch";
            return false;
        }
        if (top_pair_count.size() != lh) {
            err = "top_pair_count element count mismatch";
            return false;
        }
        if (ood_cap_scale.size() != lh) {
            err = "ood_cap_scale element count mismatch";
            return false;
        }

        for (float v : mu_k_pre) {
            if (!std::isfinite(v)) {
                err = "Non-finite float detected in mu_k_pre";
                return false;
            }
        }
        for (float s : ood_cap_scale) {
            if (!std::isfinite(s) || s < 0.0f) {
                err = "Non-finite or negative float detected in ood_cap_scale";
                return false;
            }
        }
        for (std::size_t idx = 0u; idx < lh; ++idx) {
            if (static_cast<std::size_t>(top_pair_count[idx]) > p) {
                err = "top_pair_count exceeds num_pairs";
                return false;
            }
            std::array<std::uint8_t, kMaxNumPairs> seen{};
            const std::uint8_t* row = perm_pairs.data() + idx * p;
            for (std::size_t j = 0u; j < p; ++j) {
                const std::size_t r = static_cast<std::size_t>(row[j]);
                if (r >= p) {
                    err = "perm_pairs index out of range 0..num_pairs-1";
                    return false;
                }
                if (seen[r] != 0u) {
                    err = "perm_pairs row is not a strict bijection (duplicate index)";
                    return false;
                }
                seen[r] = 1u;
            }
        }
        return true;
    }

    [[nodiscard]] bool expand_dim_permutation(
        std::uint32_t layer_idx,
        std::uint32_t head_idx,
        std::vector<std::uint16_t>& out_dim_perm,
        std::string& err) const {
        if (!header.validate(err)) {
            return false;
        }
        if (layer_idx >= header.num_layers || head_idx >= header.num_kv_heads) {
            err = "Layer or KV head index out of bounds";
            return false;
        }
        const std::uint64_t p64 = static_cast<std::uint64_t>(header.num_pairs());
        std::uint64_t row_base = 0u;
        if (!detail::checked_mul_u64(
                static_cast<std::uint64_t>(layer_idx),
                static_cast<std::uint64_t>(header.num_kv_heads),
                row_base)) {
            err = "Overflow computing .ezkv layer/head index";
            return false;
        }
        const std::uint64_t head64 = static_cast<std::uint64_t>(head_idx);
        if (row_base > (std::numeric_limits<std::uint64_t>::max)() - head64) {
            err = "Overflow computing .ezkv flat head index";
            return false;
        }
        const std::uint64_t flat64 = row_base + head64;
        std::uint64_t off64 = 0u;
        if (!detail::checked_mul_u64(flat64, p64, off64) ||
            off64 > (std::numeric_limits<std::uint64_t>::max)() - p64) {
            err = "Overflow computing .ezkv perm_pairs byte offset";
            return false;
        }
        const std::uint64_t end64 = off64 + p64;
        const std::uint64_t perm_size64 = static_cast<std::uint64_t>(perm_pairs.size());
        if (end64 > perm_size64 ||
            off64 > static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)())) {
            err = "perm_pairs storage smaller than header geometry";
            return false;
        }
        return expand_rope_pair_permutation(
            std::span<const std::uint8_t>(
                perm_pairs.data() + static_cast<std::size_t>(off64),
                static_cast<std::size_t>(p64)),
            out_dim_perm,
            err);
    }
};

// ============================================================================
// 4. Fail-Closed Header & Container Parser / Serializer
// ============================================================================

[[nodiscard]] inline bool parse_ezkv_header_v1(
    const std::uint8_t* data,
    std::size_t len,
    EzKvHeaderV1& out,
    std::string& err) {
    if (data == nullptr || len < kHeaderBytes) {
        err = "Truncated .ezkv header (< 64 bytes)";
        return false;
    }
    EzKvHeaderV1 hdr{};
    std::memcpy(hdr.magic.data(), data + 0u, 8u);
    hdr.version = detail::read_u32_le(data + 8u);
    hdr.profile_id = detail::read_u32_le(data + 12u);
    hdr.num_layers = detail::read_u32_le(data + 16u);
    hdr.num_kv_heads = detail::read_u32_le(data + 20u);
    hdr.head_dim = detail::read_u32_le(data + 24u);
    hdr.sink_tokens = detail::read_u32_le(data + 28u);
    hdr.recency_tokens = detail::read_u32_le(data + 32u);
    hdr.flags = detail::read_u32_le(data + 36u);
    std::memcpy(hdr.model_sha256_prefix.data(), data + 40u, 16u);
    std::memcpy(hdr.reserved.data(), data + 56u, 8u);

    if (!hdr.validate(err)) {
        return false;
    }
    out = hdr;
    return true;
}

[[nodiscard]] inline bool serialize_ezkv_v1(
    const EzKvArtifactV1& artifact,
    std::vector<std::uint8_t>& out_bytes,
    std::string& err) {
    if (!artifact.validate(err)) {
        return false;
    }
    std::uint64_t lh64 = 0u;
    std::uint64_t payload64 = 0u;
    std::uint64_t total64 = 0u;
    if (!artifact.header.checked_sizes(lh64, payload64, total64)) {
        err = "Overflow computing .ezkv serialized size";
        return false;
    }

    out_bytes.assign(static_cast<std::size_t>(total64), 0u);
    std::uint8_t* dst = out_bytes.data();

    // 64-byte little-endian header (<8sIIIIIIII16s8s)
    std::memcpy(dst + 0u, artifact.header.magic.data(), 8u);
    detail::write_u32_le(dst + 8u, artifact.header.version);
    detail::write_u32_le(dst + 12u, artifact.header.profile_id);
    detail::write_u32_le(dst + 16u, artifact.header.num_layers);
    detail::write_u32_le(dst + 20u, artifact.header.num_kv_heads);
    detail::write_u32_le(dst + 24u, artifact.header.head_dim);
    detail::write_u32_le(dst + 28u, artifact.header.sink_tokens);
    detail::write_u32_le(dst + 32u, artifact.header.recency_tokens);
    detail::write_u32_le(dst + 36u, artifact.header.flags);
    std::memcpy(dst + 40u, artifact.header.model_sha256_prefix.data(), 16u);
    std::memcpy(dst + 56u, artifact.header.reserved.data(), 8u);

    // Contiguous payload: mu_k_pre | perm_pairs | top_pair_count | ood_cap_scale
    std::size_t off = kHeaderBytes;
    for (float v : artifact.mu_k_pre) {
        detail::write_f32_le(dst + off, v);
        off += 4u;
    }
    if (!artifact.perm_pairs.empty()) {
        std::memcpy(dst + off, artifact.perm_pairs.data(), artifact.perm_pairs.size());
        off += artifact.perm_pairs.size();
    }
    if (!artifact.top_pair_count.empty()) {
        std::memcpy(dst + off, artifact.top_pair_count.data(), artifact.top_pair_count.size());
        off += artifact.top_pair_count.size();
    }
    for (float s : artifact.ood_cap_scale) {
        detail::write_f32_le(dst + off, s);
        off += 4u;
    }

    const std::size_t body_len = static_cast<std::size_t>(kHeaderBytes + payload64);
    if (off != body_len) {
        err = "Internal serializer byte-offset invariant violation";
        out_bytes.clear();
        return false;
    }

    const auto digest = sha256_bytes(dst, body_len);
    std::memcpy(dst + body_len, digest.data(), kDigestBytes);
    return true;
}

[[nodiscard]] inline bool parse_ezkv_v1(
    const std::uint8_t* data,
    std::size_t len,
    EzKvArtifactV1& out,
    std::string& err) {
    if (data == nullptr || len < kMinFileBytes) {
        err = "Truncated .ezkv container (< 96 bytes)";
        return false;
    }

    EzKvHeaderV1 hdr{};
    if (!parse_ezkv_header_v1(data, len, hdr, err)) {
        return false;
    }

    std::uint64_t lh64 = 0u;
    std::uint64_t payload64 = 0u;
    std::uint64_t total64 = 0u;
    if (!hdr.checked_sizes(lh64, payload64, total64)) {
        err = "Overflow computing .ezkv expected total_bytes";
        return false;
    }
    if (static_cast<std::uint64_t>(len) != total64) {
        err = "Exact .ezkv total_bytes mismatch (truncated or trailing bytes)";
        return false;
    }

    const std::size_t body_len = len - kDigestBytes;
    const auto computed_sha = sha256_bytes(data, body_len);
    if (std::memcmp(computed_sha.data(), data + body_len, kDigestBytes) != 0) {
        err = "SHA-256 integrity verification failed";
        return false;
    }

    const std::size_t lh = static_cast<std::size_t>(lh64);
    const std::size_t d = static_cast<std::size_t>(hdr.head_dim);
    const std::size_t p = static_cast<std::size_t>(hdr.num_pairs());

    EzKvArtifactV1 parsed{};
    parsed.header = hdr;
    parsed.mu_k_pre.resize(lh * d);
    parsed.perm_pairs.resize(lh * p);
    parsed.top_pair_count.resize(lh);
    parsed.ood_cap_scale.resize(lh);
    parsed.sha256_digest = computed_sha;

    std::size_t off = kHeaderBytes;
    for (std::size_t i = 0u; i < parsed.mu_k_pre.size(); ++i) {
        parsed.mu_k_pre[i] = detail::read_f32_le(data + off);
        off += 4u;
    }
    std::memcpy(parsed.perm_pairs.data(), data + off, parsed.perm_pairs.size());
    off += parsed.perm_pairs.size();
    std::memcpy(parsed.top_pair_count.data(), data + off, parsed.top_pair_count.size());
    off += parsed.top_pair_count.size();
    for (std::size_t i = 0u; i < parsed.ood_cap_scale.size(); ++i) {
        parsed.ood_cap_scale[i] = detail::read_f32_le(data + off);
        off += 4u;
    }

    if (off != body_len) {
        err = "Internal parser byte-offset invariant violation";
        return false;
    }

    if (!parsed.validate(err)) {
        return false;
    }

    out = std::move(parsed);
    return true;
}

[[nodiscard]] inline bool parse_ezkv_v1(
    std::span<const std::uint8_t> data,
    EzKvArtifactV1& out,
    std::string& err) {
    return parse_ezkv_v1(data.data(), data.size(), out, err);
}

}  // namespace ez_lattice::ezkv
