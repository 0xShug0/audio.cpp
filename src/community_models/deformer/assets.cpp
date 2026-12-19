#include "engine/community_models/deformer/assets.h"

#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace engine::models::deformer {
namespace {

// Upstream deformer/model/sparse.py: band edges are rounded up (low, low + mid).
std::array<int64_t, 3> band_sizes(int64_t bins, const std::array<double, 3> & ratios) {
    const auto low_end = static_cast<int64_t>(std::ceil(static_cast<double>(bins) * ratios[0]));
    const auto mid_end = static_cast<int64_t>(std::ceil(static_cast<double>(bins) * (ratios[0] + ratios[1])));
    return {low_end, mid_end - low_end, bins - mid_end};
}

bool near(double a, double b) { return std::abs(a - b) < 1e-6; }

}  // namespace

int64_t pick_num_heads(int64_t dim) {
    int64_t best = 0;
    for (int64_t heads = 1; heads <= dim; ++heads) {
        if (dim % heads != 0 || (dim / heads) % 4 != 0) continue;
        const auto distance = std::llabs(dim / heads - 64);
        if (best == 0 || distance < std::llabs(dim / best - 64) ||
            (distance == std::llabs(dim / best - 64) && heads > best)) best = heads;
    }
    if (best == 0) throw std::runtime_error("DeFormer width admits no attention head count");
    return best;
}

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto out = std::make_shared<Assets>();
    out->resources = model_spec::load_resource_bundle(path, model_spec::default_spec_path("deformer"));
    out->tensors = out->resources.open_tensor_source("weights");
    const auto j = out->resources.parse_json("config");
    namespace json = io::json;
    if (json::require_string(j, "model_type") != "deformer") throw std::runtime_error("Expected a DeFormer package");
    auto & c = out->config;
    c.variant = json::require_string(j, "variant");
    c.sources = json::require_string_array(j, "sources");
    c.sample_rate = json::require_i32(j, "sample_rate");
    c.channels = json::require_i64(j, "audio_channels");
    c.segment_samples = json::require_i64(j, "segment_samples");
    c.n_fft = json::require_i64(j, "nfft");
    c.hop = json::require_i64(j, "hop_size");
    c.slot_width = json::require_i64(j, "slot_width");
    c.demix_layers = json::require_i64(j, "n_demix_layers");
    const auto dims = json::require_i64_array(j, "dims");
    const auto strides = json::require_i64_array(j, "band_strides");
    const auto kernels = json::require_i64_array(j, "band_kernels");
    const auto depths = json::require_i64_array(j, "band_depths");
    const auto & ratio_values = j.require("band_ratios").as_array();
    const auto & compress = j.require("band_compress").as_array();
    if (c.sample_rate != 44100 || c.channels != 2 || c.segment_samples != 176400 || c.n_fft != 4096 ||
        c.hop != 1024 || dims.size() != 3 || dims[0] != 4 || strides != std::vector<int64_t>{1, 4, 16} ||
        kernels != std::vector<int64_t>{3, 4, 16} || depths.size() != 3 || ratio_values.size() != 3 ||
        compress.size() != 3 || json::require_i64(j, "conv_kernel") != 3 ||
        !near(json::require_f32(j, "mlp_ratio"), 4.0) || c.slot_width <= 0 || c.demix_layers <= 0 ||
        c.sources.empty())
        throw std::runtime_error("DeFormer package configuration is not the released two-level stereo architecture");
    std::array<double, 3> ratios{};
    for (size_t i = 0; i < 3; ++i) {
        ratios[i] = ratio_values[i].as_number();
        if (!near(compress[i].as_number(), 4.0)) throw std::runtime_error("DeFormer band_compress must be 4");
    }
    if (!near(ratios[0], 0.175) || !near(ratios[1], 0.392) || !near(ratios[2], 0.433))
        throw std::runtime_error("DeFormer band_ratios differ from the released checkpoints");

    // Right padding that makes the STFT frame count odd (deformer.py: stft_padding).
    c.stft_pad = c.hop - c.segment_samples % c.hop;
    if (((c.segment_samples + c.stft_pad) / c.hop) % 2 == 0) c.stft_pad += c.hop;
    c.frames = (c.segment_samples + c.stft_pad) / c.hop + 1;
    c.freq_bins = c.n_fft / 2 + 1;
    c.latent_channels = dims[2];
    int64_t freq = c.freq_bins;
    for (size_t level = 0; level < 2; ++level) {
        auto & l = c.levels[level];
        l.channels_in = dims[level];
        l.channels_out = dims[level + 1];
        l.freq_in = freq;
        const auto sizes = band_sizes(freq, ratios);
        freq = 0;
        for (size_t b = 0; b < 3; ++b) {
            auto & band = l.bands[b];
            band.stride = strides[b];
            band.kernel = kernels[b];
            band.depth = depths[b];
            band.bins_in = sizes[b];
            const auto total = band.stride == 1 ? band.kernel - 1 : ((-band.bins_in) % band.stride + band.stride) % band.stride;
            band.pad_before = total / 2;
            band.pad_after = total - total / 2;
            band.bins_out = (band.bins_in + total - band.kernel) / band.stride + 1;
            if (band.bins_in <= 0 || band.bins_out <= 0 || (band.stride != 1 && band.stride != band.kernel))
                throw std::runtime_error("Unsupported DeFormer band layout");
            freq += band.bins_out;
        }
        l.freq_out = freq;
    }
    if (c.levels[0].channels_out % 4 != 0 || c.levels[1].channels_out % 4 != 0)
        throw std::runtime_error("DeFormer widths must be divisible by the conv compression");
    return out;
}

}  // namespace engine::models::deformer
