#include "engine/models/dbs/assets.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::dbs {
std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto out = std::make_shared<Assets>();
    out->resources = model_spec::load_resource_bundle(path, model_spec::default_spec_path("dbs"));
    out->tensors = out->resources.open_tensor_source("weights");
    for (const auto & tensor : out->tensors->tensors())
        if (tensor.shape.size() == 1 && tensor.shape[0] == 1 && tensor.name.size() >= 7 &&
            tensor.name.compare(tensor.name.size() - 7, 7, ".weight") == 0)
            out->scalar_weights.emplace(tensor.name, out->tensors->require_f32(tensor.name, {1}).front());
    const auto j = out->resources.parse_json("config");
    namespace json = io::json;
    if (json::require_string(j, "model_type") != "dbs") throw std::runtime_error("Expected a DBS package");
    const auto variant = json::require_string(j, "variant");
    if (variant != "bsrnn" && variant != "tiger") throw std::runtime_error("Unknown DBS backbone: " + variant);
    auto & c = out->config;
    c.backbone = variant == "tiger" ? Backbone::Tiger : Backbone::Bsrnn;
    const bool tiger = c.backbone == Backbone::Tiger;
    c.dim = json::require_i64(j, tiger ? "out_channels" : "dim");
    c.depth = json::require_i64(j, tiger ? "num_blocks" : "depth");
    c.hidden = json::require_i64(j, tiger ? "in_channels" : "rnn_hidden_size");
    c.upsampling_depth = tiger ? json::require_i64(j, "upsampling_depth") : 0;
    c.sample_rate = json::require_i32(j, "sample_rate");
    if (!tiger) c.energy_delta_bias = json::require_f32(j, "energy_delta_bias_weight");
    c.chunk_samples = std::llround(json::require_f32(j, "chunk_seconds") * c.sample_rate);
    c.hop_samples = std::llround(json::require_f32(j, "hop_seconds") * c.sample_rate);
    if (c.sample_rate != 44100 || c.dim <= 0 || c.depth <= 0 || c.hidden <= 0 ||
        c.chunk_samples <= 1024 || c.hop_samples <= 0 || c.hop_samples > c.chunk_samples ||
        json::require_string(j, "energy_feature_mode") != "mean_peak_std" ||
        json::require_bool(j, "use_mixture_context") ||
        json::require_i64(j, "dechunker_refine_layers") != 1 ||
        json::require_i64(j, "dechunker_refine_kernel_size") != 3)
        throw std::runtime_error("Unsupported DBS package configuration");
    if (tiger ? (json::require_bool(j, "use_fla") || json::require_i64(j, "num_sources") != 3 ||
                  json::require_i64(j, "win") != 2048 || json::require_i64(j, "stride") != 512)
              : (json::require_bool(j, "stereo") || !json::require_bool(j, "bidirectional") ||
                 json::require_string(j, "rnn_type") != "lstm" || json::require_i64(j, "num_stems") != 3 ||
                 json::require_i64(j, "stft_n_fft") != 2048 || json::require_i64(j, "stft_hop_length") != 512 ||
                 json::require_i64(j, "stft_win_length") != 2048 || json::require_bool(j, "stft_normalized") ||
                 !json::require_bool(j, "enforce_chunk_budget") || !json::require_bool(j, "use_explicit_energy")))
        throw std::runtime_error("DBS requires the released mono three-stem DnR architecture");
    int64_t end = 0;
    for (const auto & r : j.require("region_configs").as_array()) {
        Region region{json::require_i64(r, "start"), json::require_i64(r, "end"),
                      json::require_i64(r, "max_chunks"), 0, tiger ? json::require_bool(r, "use_energy") : true};
        const double ratio = r.require("target_ratio").as_number();
        if (region.start != end || region.end <= region.start || region.end > 1025 ||
            region.slots <= 0 || !std::isfinite(ratio) || ratio <= 0)
            throw std::runtime_error("Invalid DBS frequency regions");
        region.tokens = std::clamp<int64_t>(static_cast<int64_t>(std::nearbyint((region.end - region.start) / ratio)),
                                           1, std::min(region.slots, region.end - region.start));
        c.regions.push_back(region);
        end = region.end;
    }
    if (end != 1025) throw std::runtime_error("DBS regions must cover all 1025 STFT bins");
    const auto scalar = [&](const std::string & name) { return out->tensors->require_f32(name, {1}).front(); };
    const auto sigmoid = [](float x) { return 1.0F / (1.0F + std::exp(-x)); };
    for (size_t i = 0; i < c.regions.size(); ++i) {
        const auto p = "chunkers." + std::to_string(i);
        RoutingParameters params;
        params.bias = out->tensors->require_f32(p + (tiger ? ".bias" : ".boundary_bias"),
            {c.regions[i].end - c.regions[i].start});
        if (tiger) {
            params.alpha = scalar(p + ".alpha"); params.beta = scalar(p + ".beta");
            params.gamma = scalar(p + ".gamma"); params.residual = scalar(p + ".residual_scale");
            params.boundary_gain = sigmoid(scalar(p + ".boundary_pool_gain"));
            params.interior_gain = sigmoid(scalar(p + ".interior_pool_gain"));
        } else params.temperature = std::max(1.0F, scalar(p + ".boundary_temperature"));
        out->routing.push_back(std::move(params));
    }
    if (tiger) out->energy_strength = sigmoid(scalar("shared_similarity_projection.energy_strength"));
    out->window = out->resources.open_tensor_source("frontend")->require_f32("window", {2048});
    return out;
}
}
