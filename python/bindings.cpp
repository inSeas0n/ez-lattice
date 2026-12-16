#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ez_lattice/ez_lattice.hpp"

namespace nb = nanobind;
using namespace ez_lattice;

using F32Array2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F32Array1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U32Array1D = nb::ndarray<const std::uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

NB_MODULE(_ez_lattice_ext, m) {
    m.doc() = "EZ-Lattice bare-metal C++20 AVX-512+GFNI+VBMI / AVX2 / scalar bindings";

    m.def("active_simd_backend", []() { return std::string(active_simd_backend()); });

    nb::enum_<BoundMode>(m, "BoundMode")
        .value("DeterministicCS", BoundMode::DeterministicCS)
        .value("SphericalWilson", BoundMode::SphericalWilson);

    nb::enum_<BandCodec>(m, "BandCodec")
        .value("Drop0b", BandCodec::Drop0b)
        .value("TopScalar4b", BandCodec::TopScalar4b)
        .value("TopScalar8b", BandCodec::TopScalar8b)
        .value("GolayG8", BandCodec::GolayG8)
        .value("GolayG24", BandCodec::GolayG24)
        .value("LeechShape3", BandCodec::LeechShape3)
        .value("TwoGolay", BandCodec::TwoGolay)
        .value("NR16", BandCodec::NR16)
        .value("E8Q", BandCodec::E8Q)
        .value("Scalar2b", BandCodec::Scalar2b);

    nb::class_<BandDescriptor>(m, "BandDescriptor")
        .def(nb::init<>())
        .def(nb::init<std::uint32_t, std::uint32_t, BandCodec, bool>(),
             nb::arg("start_dim"), nb::arg("width"), nb::arg("codec"), nb::arg("is_primary"))
        .def_rw("start_dim", &BandDescriptor::start_dim)
        .def_rw("width", &BandDescriptor::width)
        .def_rw("codec", &BandDescriptor::codec)
        .def_rw("is_primary", &BandDescriptor::is_primary)
        .def("total_bits", &BandDescriptor::total_bits);

    nb::class_<ProgressiveSearchStats>(m, "ProgressiveSearchStats")
        .def_ro("n_scanned", &ProgressiveSearchStats::n_scanned)
        .def_ro("n_stage1_survivors", &ProgressiveSearchStats::n_stage1_survivors)
        .def_ro("n_stage2_survivors", &ProgressiveSearchStats::n_stage2_survivors)
        .def_ro("n_reranked", &ProgressiveSearchStats::n_reranked)
        .def_ro("bytes_primary_touched", &ProgressiveSearchStats::bytes_primary_touched)
        .def_ro("bytes_secondary_touched", &ProgressiveSearchStats::bytes_secondary_touched);

    nb::class_<SplitSlabIndex>(m, "SplitSlabIndex")
        .def(nb::init<>())
        .def_ro("dim", &SplitSlabIndex::dim)
        .def_ro("active_dim", &SplitSlabIndex::active_dim)
        .def_ro("n_vecs", &SplitSlabIndex::n_vecs)
        .def("build", [](SplitSlabIndex& self, F32Array2D z_all, const std::vector<BandDescriptor>& bands) {
            self.build(z_all.data(), z_all.shape(0), static_cast<std::uint32_t>(z_all.shape(1)), bands);
        })
        .def("score_all", [](const SplitSlabIndex& self, F32Array1D q_rot, bool force_scalar,
                             BoundMode bound_mode, float z_alpha) {
            if (q_rot.shape(0) != self.dim) {
                throw std::invalid_argument("Query dim mismatch");
            }
            const auto qp = self.prepare_query(q_rot.data());
            std::vector<float> scores(self.n_vecs);
            std::vector<float> errs(self.n_vecs);
            {
                nb::gil_scoped_release release;
                self.score_all(qp, scores.data(), errs.data(), force_scalar, bound_mode, z_alpha);
            }
            return std::make_pair(std::move(scores), std::move(errs));
        }, nb::arg("q_rot"), nb::arg("force_scalar") = false,
           nb::arg("bound_mode") = BoundMode::DeterministicCS, nb::arg("z_alpha") = 2.5758f)
        .def("search_progressive", [](const SplitSlabIndex& self, F32Array1D q_rot,
                                      std::size_t top_k, float ucb_scale, bool force_scalar,
                                      BoundMode bound_mode) {
            if (q_rot.shape(0) != self.dim) {
                throw std::invalid_argument("Query dim mismatch");
            }
            ProgressiveSearchStats st{};
            std::vector<std::pair<float, std::uint32_t>> res;
            {
                nb::gil_scoped_release release;
                res = self.search_progressive(q_rot.data(), top_k, ucb_scale, nullptr, &st, force_scalar, bound_mode);
            }
            return std::make_pair(std::move(res), st);
        }, nb::arg("q_rot"), nb::arg("top_k"), nb::arg("ucb_scale") = 1.0f,
           nb::arg("force_scalar") = false, nb::arg("bound_mode") = BoundMode::DeterministicCS)
        .def("search_progressive_rerank", [](const SplitSlabIndex& self, F32Array1D q_rot,
                                             F32Array2D raw_vecs, std::size_t top_k,
                                             float ucb_scale, bool force_scalar,
                                             BoundMode bound_mode) {
            if (q_rot.shape(0) != self.dim || raw_vecs.shape(0) != self.n_vecs || raw_vecs.shape(1) != self.dim) {
                throw std::invalid_argument("Shape mismatch in search_progressive_rerank");
            }
            ProgressiveSearchStats st{};
            std::vector<std::pair<float, std::uint32_t>> res;
            {
                nb::gil_scoped_release release;
                res = self.search_progressive(q_rot.data(), top_k, ucb_scale, raw_vecs.data(), &st, force_scalar, bound_mode);
            }
            return std::make_pair(std::move(res), st);
        }, nb::arg("q_rot"), nb::arg("raw_vecs"), nb::arg("top_k"), nb::arg("ucb_scale") = 1.0f,
           nb::arg("force_scalar") = false, nb::arg("bound_mode") = BoundMode::DeterministicCS)
        .def("capcover_filter", [](const SplitSlabIndex& self, F32Array1D q_rot, float tau,
                                   float slack_eps, bool force_scalar,
                                   BoundMode bound_mode, float z_alpha) {
            if (q_rot.shape(0) != self.dim) {
                throw std::invalid_argument("Query dim mismatch");
            }
            CapCoverResult cc;
            {
                nb::gil_scoped_release release;
                cc = capcover_filter(self, q_rot.data(), tau, slack_eps, force_scalar, bound_mode, z_alpha);
            }
            return std::make_pair(std::move(cc.passes), cc.n_passed);
        }, nb::arg("q_rot"), nb::arg("tau"), nb::arg("slack_eps") = 1e-5f,
           nb::arg("force_scalar") = false, nb::arg("bound_mode") = BoundMode::DeterministicCS,
           nb::arg("z_alpha") = 2.5758f)
        .def("num_slabs", [](const SplitSlabIndex& self) { return self.slabs.size(); })
        .def("export_slab_dict", [](const SplitSlabIndex& self, std::size_t si) {
            if (si >= self.slabs.size()) throw std::out_of_range("slab index out of range");
            const auto& sl = self.slabs[si];
            nb::dict d;
            d["codec"] = static_cast<int>(sl.desc.codec);
            d["start_dim"] = sl.desc.start_dim;
            d["width"] = sl.desc.width;
            d["n_blocks"] = (sl.desc.codec == BandCodec::Scalar2b)
                                ? static_cast<std::size_t>(sl.desc.width / 4u)
                                : sl.desc.n_blocks();
            d["is_primary"] = sl.desc.is_primary;
            d["n_vecs"] = sl.n_vecs;
            d["n_tiles"] = sl.n_tiles;
            d["scales_f16"] = nb::bytes(reinterpret_cast<const char*>(sl.scales_f16.data()),
                                        sl.scales_f16.size() * sizeof(std::uint16_t));
            d["res_norm_f16"] = nb::bytes(reinterpret_cast<const char*>(sl.res_norm_f16.data()),
                                          sl.res_norm_f16.size() * sizeof(std::uint16_t));
            d["top8_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.top8_soa.data()), sl.top8_soa.size());
            d["top4_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.top4_soa.data()), sl.top4_soa.size());
            d["byte_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.byte_soa.data()), sl.byte_soa.size());
            d["g24_lo_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.g24_lo_soa.data()), sl.g24_lo_soa.size());
            d["g24_hi_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.g24_hi_soa.data()), sl.g24_hi_soa.size());
            d["spike_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.spike_soa.data()), sl.spike_soa.size());
            d["g24_m2_lo_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.g24_m2_lo_soa.data()), sl.g24_m2_lo_soa.size());
            d["g24_m2_hi_soa"] = nb::bytes(reinterpret_cast<const char*>(sl.g24_m2_hi_soa.data()), sl.g24_m2_hi_soa.size());
            return d;
        })
        .def("export_query_band_dict", [](const SplitSlabIndex& self, F32Array1D q_rot, std::size_t si) {
            if (q_rot.shape(0) != self.dim || si >= self.slabs.size()) {
                throw std::invalid_argument("Invalid dim or slab index");
            }
            const auto qp = self.prepare_query(q_rot.data());
            const auto& qs = qp.bands[si];
            nb::dict d;
            d["q_norm"] = qs.q_norm;
            d["q_scalar_scale"] = qs.q_scalar_scale;
            d["q_i16"] = nb::bytes(reinterpret_cast<const char*>(qs.q_i16.data()),
                                   qs.q_i16.size() * sizeof(std::int16_t));
            d["q_raw"] = nb::bytes(reinterpret_cast<const char*>(qs.q_raw.data()),
                                   qs.q_raw.size() * sizeof(float));
            // Pack byte_luts [nb][256] int16 + scales [nb] float
            std::vector<std::int16_t> bluts;
            std::vector<float> bscales;
            bluts.reserve(qs.byte_luts.size() * 256u);
            bscales.reserve(qs.byte_luts.size());
            for (const auto& bl : qs.byte_luts) {
                bluts.insert(bluts.end(), bl.lut, bl.lut + 256u);
                bscales.push_back(bl.dequant_scale);
            }
            d["byte_luts_i16"] = nb::bytes(reinterpret_cast<const char*>(bluts.data()),
                                           bluts.size() * sizeof(std::int16_t));
            d["byte_lut_scales"] = nb::bytes(reinterpret_cast<const char*>(bscales.data()),
                                             bscales.size() * sizeof(float));
            // Pack golay_luts [nb][4][64] int8 + scales [nb] float
            std::vector<std::int8_t> gluts;
            std::vector<float> gscales;
            gluts.reserve(qs.golay_luts.size() * 256u);
            gscales.reserve(qs.golay_luts.size());
            for (const auto& gl : qs.golay_luts) {
                for (int s = 0; s < 4; ++s) {
                    gluts.insert(gluts.end(), gl.lut[s], gl.lut[s] + 64u);
                }
                gscales.push_back(gl.dequant_scale);
            }
            d["golay_luts_i8"] = nb::bytes(reinterpret_cast<const char*>(gluts.data()), gluts.size());
            d["golay_lut_scales"] = nb::bytes(reinterpret_cast<const char*>(gscales.data()),
                                              gscales.size() * sizeof(float));
            return d;
        });

    nb::class_<SiftMaxStats>(m, "SiftMaxStats")
        .def_ro("n_docs", &SiftMaxStats::n_docs)
        .def_ro("n_docs_survived", &SiftMaxStats::n_docs_survived)
        .def_ro("n_tokens_total", &SiftMaxStats::n_tokens_total)
        .def_ro("n_tokens_reranked", &SiftMaxStats::n_tokens_reranked);

    nb::class_<SiftMaxIndex>(m, "SiftMaxIndex")
        .def(nb::init<>())
        .def("build", [](SiftMaxIndex& self, F32Array2D all_tokens, U32Array1D offsets,
                         const std::vector<BandDescriptor>& bands) {
            std::vector<std::uint32_t> off(offsets.data(), offsets.data() + offsets.shape(0));
            self.build(all_tokens.data(), all_tokens.shape(0),
                       static_cast<std::uint32_t>(all_tokens.shape(1)), off, bands);
        })
        .def("search_maxsim", [](const SiftMaxIndex& self, F32Array2D q_tokens,
                                 F32Array2D raw_tokens, std::size_t top_k_docs,
                                 float ucb_scale, bool force_scalar,
                                 BoundMode bound_mode) {
            SiftMaxStats st{};
            std::vector<std::pair<float, std::uint32_t>> res;
            {
                nb::gil_scoped_release release;
                res = self.search_maxsim(
                    q_tokens.data(), q_tokens.shape(0), top_k_docs, ucb_scale,
                    raw_tokens.data(), &st, force_scalar, bound_mode);
            }
            return std::make_pair(std::move(res), st);
        }, nb::arg("q_tokens"), nb::arg("raw_tokens"), nb::arg("top_k_docs"),
           nb::arg("ucb_scale") = 1.0f, nb::arg("force_scalar") = false,
           nb::arg("bound_mode") = BoundMode::DeterministicCS);
}
