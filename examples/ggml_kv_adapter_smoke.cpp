// Self-contained C++20 llama.cpp / ggml-cpu KV-cache adapter smoke reference for EZ-Lattice .ezkv v1.
// Zero external dependencies beyond the C++20 standard library and include/ez_lattice/ezkv_v1.hpp.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ez_lattice/ezkv_v1.hpp"

namespace {

struct GgmlEzKvHeadView {
    std::uint32_t layer_idx = 0u;
    std::uint32_t head_idx = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t top_pairs = 0u;
    float ood_cap_scale = 0.0f;
    std::vector<std::uint16_t> dim_perm{};
    const float* mu_k_pre = nullptr;
};

struct GgmlEzKvTransformSummary {
    double centered_norm_sq = 0.0;
    double top_kept_norm_sq = 0.0;
    double pythagorean_tail_sq = 0.0;
    bool ood_triggered = false;
    double first_permuted = 0.0;
    double last_permuted = 0.0;
    double checksum = 0.0;
};

[[nodiscard]] bool bind_ggml_head_view(
    const ez_lattice::ezkv::EzKvArtifactV1& art,
    std::uint32_t layer_idx,
    std::uint32_t head_idx,
    GgmlEzKvHeadView& out,
    std::string& err) {
    if (layer_idx >= art.header.num_layers || head_idx >= art.header.num_kv_heads) {
        err = "Requested (layer, kv_head) out of .ezkv artifact bounds";
        return false;
    }
    std::vector<std::uint16_t> dim_perm;
    if (!art.expand_dim_permutation(layer_idx, head_idx, dim_perm, err)) {
        return false;
    }
    const std::size_t flat =
        static_cast<std::size_t>(layer_idx) * static_cast<std::size_t>(art.header.num_kv_heads) +
        static_cast<std::size_t>(head_idx);
    const std::size_t d = static_cast<std::size_t>(art.header.head_dim);
    out = GgmlEzKvHeadView{
        layer_idx,
        head_idx,
        art.header.head_dim,
        static_cast<std::uint32_t>(art.top_pair_count[flat]),
        art.ood_cap_scale[flat],
        std::move(dim_perm),
        art.mu_k_pre.data() + flat * d,
    };
    return true;
}

// Deterministic synthetic pre-RoPE key vector matching the Python parity verifier exactly.
[[nodiscard]] std::vector<float> make_deterministic_probe_key(std::uint32_t head_dim) {
    std::vector<float> k(static_cast<std::size_t>(head_dim), 0.0f);
    for (std::uint32_t i = 0u; i < head_dim; ++i) {
        const std::int32_t centered = static_cast<std::int32_t>(i) - static_cast<std::int32_t>(head_dim / 2u);
        k[static_cast<std::size_t>(i)] = 0.03125f * static_cast<float>(centered);
    }
    return k;
}

[[nodiscard]] GgmlEzKvTransformSummary run_ggml_kv_pre_quant_step(
    const GgmlEzKvHeadView& view,
    const std::vector<float>& k_raw) {
    const std::size_t d = static_cast<std::size_t>(view.head_dim);
    std::vector<float> k_centered(d, 0.0f);
    double total_sq = 0.0;
    for (std::size_t i = 0u; i < d; ++i) {
        const float c = k_raw[i] - view.mu_k_pre[i];
        k_centered[i] = c;
        total_sq += static_cast<double>(c) * static_cast<double>(c);
    }

    std::vector<float> k_perm(d, 0.0f);
    double top_sq = 0.0;
    double checksum = 0.0;
    const std::size_t top_dims = static_cast<std::size_t>(view.top_pairs) * 2u;
    for (std::size_t j = 0u; j < d; ++j) {
        const std::size_t src = static_cast<std::size_t>(view.dim_perm[j]);
        const float v = k_centered[src];
        k_perm[j] = v;
        if (j < top_dims) {
            top_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        checksum += static_cast<double>(j + 1u) * static_cast<double>(v);
    }

    const double tail_sq = std::max(0.0, total_sq - top_sq);
    const double cap = static_cast<double>(view.ood_cap_scale);
    const bool ood = tail_sq > (cap * cap);

    return GgmlEzKvTransformSummary{
        total_sq,
        top_sq,
        tail_sq,
        ood,
        static_cast<double>(k_perm.front()),
        static_cast<double>(k_perm.back()),
        checksum,
    };
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || std::strcmp(argv[1], "--verify-adapter") != 0) {
        std::cerr << "Usage: ggml_kv_adapter_smoke --verify-adapter <ezkv_path> [layer] [head]\n";
        return 2;
    }

    const std::uint32_t layer_idx = (argc >= 4) ? static_cast<std::uint32_t>(std::stoul(argv[3])) : 0u;
    const std::uint32_t head_idx = (argc >= 5) ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 0u;

    std::ifstream ifs(argv[2], std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "FAIL: unable to open .ezkv file\n";
        return 2;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) {
        std::cerr << "FAIL: invalid file size\n";
        return 2;
    }
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        std::cerr << "FAIL: read error\n";
        return 2;
    }

    ez_lattice::ezkv::EzKvArtifactV1 art{};
    std::string err;
    if (!ez_lattice::ezkv::parse_ezkv_v1(raw, art, err)) {
        std::cerr << "FAIL: " << err << "\n";
        return 1;
    }

    ez_lattice::ezkv::EzKvProfileBudget budget{};
    if (!ez_lattice::ezkv::ezkv_profile_budget(art.header.profile_id, art.header.head_dim, budget, err)) {
        std::cerr << "FAIL: " << err << "\n";
        return 1;
    }

    GgmlEzKvHeadView view{};
    if (!bind_ggml_head_view(art, layer_idx, head_idx, view, err)) {
        std::cerr << "FAIL: " << err << "\n";
        return 1;
    }

    const auto k_probe = make_deterministic_probe_key(art.header.head_dim);
    const auto summary = run_ggml_kv_pre_quant_step(view, k_probe);
    const std::string hex = ez_lattice::ezkv::sha256_hex(art.sha256_digest);

    std::printf(
        "{\"ok\":true,\"profile_id\":%u,\"profile_name\":\"%.*s\","
        "\"k_bytes\":%u,\"v_bytes\":%u,\"total_bytes\":%u,\"fp16_bytes\":%u,"
        "\"layer\":%u,\"head\":%u,\"head_dim\":%u,\"top_pairs\":%u,"
        "\"sha256_hex\":\"%s\",\"centered_norm_sq\":%.10f,"
        "\"top_kept_norm_sq\":%.10f,\"pythagorean_tail_sq\":%.10f,"
        "\"ood_triggered\":%s,\"first_permuted\":%.10f,"
        "\"last_permuted\":%.10f,\"checksum\":%.10f}\n",
        budget.profile_id,
        static_cast<int>(budget.profile_name.size()),
        budget.profile_name.data(),
        budget.k_bytes,
        budget.v_bytes,
        budget.total_bytes,
        budget.fp16_bytes,
        view.layer_idx,
        view.head_idx,
        view.head_dim,
        view.top_pairs,
        hex.c_str(),
        summary.centered_norm_sq,
        summary.top_kept_norm_sq,
        summary.pythagorean_tail_sq,
        summary.ood_triggered ? "true" : "false",
        summary.first_permuted,
        summary.last_permuted,
        summary.checksum);
    return 0;
}
