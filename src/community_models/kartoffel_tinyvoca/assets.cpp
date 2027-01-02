#include "engine/community_models/kartoffel_tinyvoca/assets.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"
#include "gguf.h"
#include <stdexcept>

namespace engine::community_models::kartoffel_tinyvoca {

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path) {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    std::filesystem::path gguf_file;
    if (std::filesystem::is_regular_file(path) && path.extension() == ".gguf") {
        resources = assets::ResourceBundle(path.parent_path());
        resources.add_tensor_source("weights", path);
        weights = resources.open_tensor_source("weights");
        gguf_file = path;
    } else {
        resources = model_spec::load_resource_bundle_for_family(path, "kartoffel_tinyvoca");
        weights = resources.open_tensor_source("weights");
        gguf_file = resources.require_file("weights");
    }
    if (!weights) {
        throw std::runtime_error("kartoffel_tinyvoca: failed to open GGUF weights");
    }

    const auto gguf_path = gguf_file.string();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file(gguf_path.c_str(), {true, nullptr}), gguf_free);
    if (!gctx) {
        throw std::runtime_error("kartoffel_tinyvoca: failed to read GGUF metadata from " + gguf_path);
    }

    auto get_str = [&](const char * key) -> std::string {
        const int64_t idx = gguf_find_key(gctx.get(), key);
        if (idx < 0) return {};
        return gguf_get_val_str(gctx.get(), idx);
    };

    const auto arch = get_str("general.architecture");
    if (arch != "kartoffel_tinyvoca") {
        throw std::runtime_error("kartoffel_tinyvoca: unexpected GGUF architecture '" + arch + "'");
    }

    const auto cfg_json_str = get_str("kartoffel_tinyvoca.config_json");
    if (cfg_json_str.empty()) {
        throw std::runtime_error("kartoffel_tinyvoca: missing kartoffel_tinyvoca.config_json in GGUF metadata");
    }

    const auto j = io::json::parse(cfg_json_str);
    ModelAssets out;
    out.config.sample_rate = static_cast<int32_t>(j.require("sample_rate").as_i64());
    out.config.hop = static_cast<int32_t>(j.require("hop").as_i64());
    out.config.n_fft = static_cast<int32_t>(j.require("n_fft").as_i64());
    out.config.n_mels = static_cast<int32_t>(j.require("n_mels").as_i64());
    out.config.f0_min = j.require("f0_min").as_f32();
    out.config.f0_max = j.require("f0_max").as_f32();
    out.config.pitch_reference_hz = j.require("pitch_reference_hz").as_f32();
    out.config.vocab_size = static_cast<int32_t>(j.require("vocab_size").as_i64());
    out.config.extra_speakers = static_cast<int32_t>(j.require("extra_speakers").as_i64());
    out.config.model_format = j.require("model_format").as_string();

    const auto & arch_j = j.require("arch");
    out.config.dim = static_cast<int32_t>(arch_j.require("dim").as_i64());
    out.config.heads = static_cast<int32_t>(arch_j.require("heads").as_i64());
    out.config.enc_layers = static_cast<int32_t>(arch_j.require("enc_layers").as_i64());
    out.config.pros_layers = static_cast<int32_t>(arch_j.require("pros_layers").as_i64());
    out.config.dec_layers = static_cast<int32_t>(arch_j.require("dec_layers").as_i64());
    out.config.flow_dim = static_cast<int32_t>(arch_j.require("flow_dim").as_i64());
    out.config.flow_layers = static_cast<int32_t>(arch_j.require("flow_layers").as_i64());
    out.config.default_flow_steps = static_cast<int32_t>(arch_j.require("default_flow_steps").as_i64());
    out.config.default_noise_scale = arch_j.require("default_noise_scale").as_f32();

    const auto & voc_j = j.require("vocoder");
    out.config.vocoder.in_ch = static_cast<int32_t>(voc_j.require("in_ch").as_i64());
    out.config.vocoder.ch = static_cast<int32_t>(voc_j.require("ch").as_i64());
    out.config.vocoder.n_fft = static_cast<int32_t>(voc_j.require("n_fft").as_i64());
    out.config.vocoder.hop_istft = static_cast<int32_t>(voc_j.require("hop_istft").as_i64());
    out.config.vocoder.ups.clear();
    for (const auto & v : voc_j.require("ups").as_array()) {
        out.config.vocoder.ups.push_back(static_cast<int32_t>(v.as_i64()));
    }
    out.config.vocoder.kernels.clear();
    for (const auto & v : voc_j.require("kernels").as_array()) {
        out.config.vocoder.kernels.push_back(static_cast<int32_t>(v.as_i64()));
    }
    out.config.vocoder.dilations.clear();
    for (const auto & v : voc_j.require("dilations").as_array()) {
        out.config.vocoder.dilations.push_back(static_cast<int32_t>(v.as_i64()));
    }

    int32_t sp_idx = 0;
    for (const auto & s : j.require("speakers").as_array()) {
        const auto name = s.as_string();
        out.speaker_to_id.emplace(name, sp_idx++);
        out.config.speakers.push_back(name);
    }

    int32_t emo_idx = 0;
    for (const auto & e : j.require("emotions").as_array()) {
        const auto name = e.as_string();
        out.emotion_to_id.emplace(name, emo_idx++);
        out.config.emotions.push_back(name);
    }

    out.weights = std::move(weights);
    out.resources = std::move(resources);
    return std::make_shared<ModelAssets>(std::move(out));
}

} // namespace engine::community_models::kartoffel_tinyvoca
