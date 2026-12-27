#include "engine/community_models/piper_tts/assets.h"

#include "engine/framework/io/config.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace engine::models::piper_tts {
namespace {

namespace json = engine::io::json;

std::vector<int64_t> i64_array(const json::Value & value, const char * name) {
    const auto out = json::number_array_as<int64_t>(value);
    if (out.empty()) {
        throw std::runtime_error(std::string("Piper TTS ") + name + " must not be empty");
    }
    for (const int64_t item : out) {
        if (item <= 0) {
            throw std::runtime_error(std::string("Piper TTS ") + name + " must contain positive values");
        }
    }
    return out;
}

PiperTtsConfig parse_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("config");
    if (json::require_string(root, "format") != "piper_tts_inference_config_v1") {
        throw std::runtime_error("Piper TTS requires piper_tts_inference_config_v1 config");
    }
    PiperTtsConfig out;
    // Legacy converted voices carry no architecture block; keep the original
    // medium-voice dimensions for them. Converters now infer the architecture
    // from the ONNX shapes and store it in the config.
    out.hidden_channels = out.inter_channels = 192;
    out.filter_channels = 768;
    out.attention_heads = 2;
    out.encoder_layers = 6;
    out.upsample_initial_channels = 256;
    out.upsample_rates = {8, 8, 4};
    out.upsample_kernel_sizes = {16, 16, 8};
    out.resblock_kernel_sizes = {3, 5, 7};
    out.resblock_dilations = {{1, 2}, {2, 6}, {3, 12}};
    out.resblock_kind = modules::HifiGanResBlockKind::SingleConv;
    out.stochastic_duration = modules::VitsStochasticDuration{{7, 5, 3}, {1, 3, 9}, 10};
    out.cpu_pointwise_matmul = false;
    if (const auto * architecture = root.find("architecture"); architecture != nullptr) {
        out.hidden_channels = json::require_i64(*architecture, "hidden_channels");
        out.inter_channels = json::require_i64(*architecture, "inter_channels");
        out.filter_channels = json::require_i64(*architecture, "filter_channels");
        out.attention_heads = json::require_i64(*architecture, "attention_heads");
        out.encoder_layers = json::require_i64(*architecture, "encoder_layers");
        out.upsample_initial_channels = json::require_i64(*architecture, "upsample_initial_channels");
        out.flow_count = json::require_i64(*architecture, "flow_count");
        out.flow_layers = json::require_i64(*architecture, "flow_layers");
        out.upsample_rates = i64_array(architecture->require("upsample_rates"), "upsample_rates");
        out.upsample_kernel_sizes = i64_array(architecture->require("upsample_kernel_sizes"), "upsample_kernel_sizes");
        out.resblock_kernel_sizes = i64_array(architecture->require("resblock_kernel_sizes"), "resblock_kernel_sizes");
        out.resblock_dilations.clear();
        for (const auto & row : architecture->require("resblock_dilation_sizes").as_array()) {
            out.resblock_dilations.push_back(i64_array(row, "resblock_dilation_sizes"));
        }
        const auto kind = json::require_string(*architecture, "resblock_kind");
        if (kind == "paired") {
            out.resblock_kind = modules::HifiGanResBlockKind::PairedConv;
        } else if (kind == "single") {
            out.resblock_kind = modules::HifiGanResBlockKind::SingleConv;
        } else {
            throw std::runtime_error("Piper TTS resblock_kind must be \"paired\" or \"single\"");
        }
        const auto & duration = architecture->require("stochastic_duration");
        modules::VitsStochasticDuration stochastic;
        for (const int64_t flow : i64_array(duration.require("inverse_flows"), "inverse_flows")) {
            stochastic.inverse_flows.push_back(static_cast<int>(flow));
        }
        for (const int64_t dilation : i64_array(duration.require("dilations"), "stochastic dilations")) {
            stochastic.dilations.push_back(static_cast<int>(dilation));
        }
        stochastic.spline_bins = static_cast<int>(json::require_i64(duration, "spline_bins"));
        out.stochastic_duration = stochastic;
    }
    out.vocab_size = json::require_i64(root, "num_symbols");
    out.sample_rate = json::require_i64(root.require("audio"), "sample_rate");
    out.espeak_voice = json::require_string(root.require("espeak"), "voice");
    for (const auto & [symbol, ids] : root.require("phoneme_id_map").as_object()) {
        const auto values = json::number_array_as<int32_t>(ids);
        if (values.size() != 1) {
            throw std::runtime_error("Piper TTS requires one ID per phoneme symbol");
        }
        out.phoneme_id_map.emplace(symbol, values.front());
    }
    engine::io::require_positive(out.vocab_size, "Piper TTS symbol count");
    engine::io::require_positive(out.sample_rate, "Piper TTS sample rate");
    engine::io::require_positive(out.hidden_channels, "Piper TTS hidden channels");
    engine::io::require_positive(out.inter_channels, "Piper TTS inter channels");
    engine::io::require_positive(out.filter_channels, "Piper TTS filter channels");
    engine::io::require_positive(out.attention_heads, "Piper TTS attention heads");
    engine::io::require_positive(out.encoder_layers, "Piper TTS encoder layers");
    engine::io::require_positive(out.upsample_initial_channels, "Piper TTS upsample initial channels");
    engine::io::require_positive(out.flow_count, "Piper TTS flow count");
    engine::io::require_positive(out.flow_layers, "Piper TTS flow layers");
    engine::io::require_divisible(out.hidden_channels, out.attention_heads, "Piper TTS hidden channels");
    engine::io::require_divisible(out.inter_channels, 2, "Piper TTS inter channels");
    if (out.upsample_rates.empty() || out.upsample_rates.size() != out.upsample_kernel_sizes.size()) {
        throw std::runtime_error("Piper TTS upsample rates and kernel sizes must have the same length");
    }
    if (out.resblock_kernel_sizes.empty() || out.resblock_dilations.size() != out.resblock_kernel_sizes.size()) {
        throw std::runtime_error("Piper TTS resblock dilations must match the resblock kernels");
    }
    const auto & stochastic = *out.stochastic_duration;
    if (stochastic.inverse_flows.empty() || stochastic.dilations.empty() || stochastic.spline_bins < 1) {
        throw std::runtime_error("Piper TTS stochastic duration configuration is incomplete");
    }
    if (out.espeak_voice.empty() || out.phoneme_id_map.empty()) {
        throw std::runtime_error("Piper TTS config requires an eSpeak voice and phoneme symbols");
    }
    return out;
}

using TensorInventory = std::unordered_map<std::string, std::vector<int64_t>>;

void add_conv(
    TensorInventory & tensors,
    const std::string & prefix,
    std::vector<int64_t> weight,
    std::vector<int64_t> bias) {
    tensors.emplace(prefix + ".weight", std::move(weight));
    tensors.emplace(prefix + ".bias", std::move(bias));
}

void add_norm(TensorInventory & tensors, const std::string & prefix, int64_t channels) {
    tensors.emplace(prefix + ".gamma", std::vector<int64_t>{channels});
    tensors.emplace(prefix + ".beta", std::vector<int64_t>{channels});
}

void add_dds(TensorInventory & tensors, const std::string & prefix, const PiperTtsConfig & config) {
    const int64_t hidden = config.hidden_channels;
    for (size_t layer = 0; layer < config.stochastic_duration->dilations.size(); ++layer) {
        const auto index = std::to_string(layer);
        add_conv(tensors, prefix + ".convs_sep." + index, {hidden, 1, config.duration_kernel}, {hidden});
        add_norm(tensors, prefix + ".norms_1." + index, hidden);
        add_conv(tensors, prefix + ".convs_1x1." + index, {hidden, hidden, 1}, {hidden});
        add_norm(tensors, prefix + ".norms_2." + index, hidden);
    }
}

TensorInventory expected_tensors(const PiperTtsConfig & c) {
    TensorInventory out;
    const int64_t hidden = c.hidden_channels;
    const int64_t inter = c.inter_channels;
    const int64_t half = inter / 2;
    out.emplace("enc_p.emb.weight", std::vector<int64_t>{c.vocab_size, hidden});
    for (int64_t layer = 0; layer < c.encoder_layers; ++layer) {
        const auto attention = "enc_p.encoder.attn_layers." + std::to_string(layer);
        for (const char * projection : {"conv_q", "conv_k", "conv_v", "conv_o"}) {
            add_conv(out, attention + "." + projection, {hidden, hidden, 1}, {hidden});
        }
        for (const char * group : {"norm_layers_1", "norm_layers_2"}) {
            add_norm(out, "enc_p.encoder." + std::string(group) + "." + std::to_string(layer), hidden);
        }
        const auto ffn = "enc_p.encoder.ffn_layers." + std::to_string(layer);
        add_conv(out, ffn + ".conv_1", {c.filter_channels, hidden, c.encoder_kernel}, {c.filter_channels});
        add_conv(out, ffn + ".conv_2", {hidden, c.filter_channels, c.encoder_kernel}, {hidden});
    }
    add_conv(out, "enc_p.proj", {2 * inter, hidden, 1}, {2 * inter});

    add_conv(out, "dp.pre", {hidden, hidden, 1}, {hidden});
    add_dds(out, "dp.convs", c);
    add_conv(out, "dp.proj", {hidden, hidden, 1}, {hidden});
    out.emplace("dp.flows.0.m", std::vector<int64_t>{2, 1});
    const int64_t spline = 3 * c.stochastic_duration->spline_bins - 1;
    for (const int flow : c.stochastic_duration->inverse_flows) {
        const auto prefix = "dp.flows." + std::to_string(flow);
        add_conv(out, prefix + ".pre", {hidden, 1, 1}, {hidden});
        add_dds(out, prefix + ".convs", c);
        add_conv(out, prefix + ".proj", {spline, hidden, 1}, {spline});
    }

    for (int64_t flow = 0; flow < c.flow_count; ++flow) {
        const auto prefix = "flow.flows." + std::to_string(flow * 2);
        add_conv(out, prefix + ".pre", {hidden, half, 1}, {hidden});
        for (int64_t layer = 0; layer < c.flow_layers; ++layer) {
            add_conv(out, prefix + ".enc.in_layers." + std::to_string(layer), {2 * hidden, hidden, c.flow_kernel},
                     {2 * hidden});
            const int64_t skip_out = layer + 1 < c.flow_layers ? 2 * hidden : hidden;
            add_conv(out, prefix + ".enc.res_skip_layers." + std::to_string(layer), {skip_out, hidden, 1}, {skip_out});
        }
        add_conv(out, prefix + ".post", {half, hidden, 1}, {half});
    }

    add_conv(out, "dec.conv_pre", {c.upsample_initial_channels, inter, 7}, {c.upsample_initial_channels});
    int64_t channels = c.upsample_initial_channels;
    std::vector<int64_t> stage_channels;
    for (size_t stage = 0; stage < c.upsample_rates.size(); ++stage) {
        const int64_t output_channels = channels / 2;
        add_conv(out, "dec.ups." + std::to_string(stage),
                 {channels, output_channels, c.upsample_kernel_sizes[stage]}, {output_channels});
        stage_channels.push_back(output_channels);
        channels = output_channels;
    }
    int64_t block = 0;
    for (size_t stage = 0; stage < stage_channels.size(); ++stage) {
        const int64_t stage_channel = stage_channels[stage];
        for (size_t kernel_index = 0; kernel_index < c.resblock_kernel_sizes.size(); ++kernel_index) {
            const int64_t kernel = c.resblock_kernel_sizes[kernel_index];
            const auto prefix = "dec.resblocks." + std::to_string(block++);
            for (size_t layer = 0; layer < c.resblock_dilations[kernel_index].size(); ++layer) {
                const auto index = std::to_string(layer);
                if (c.resblock_kind == modules::HifiGanResBlockKind::PairedConv) {
                    add_conv(out, prefix + ".convs1." + index, {stage_channel, stage_channel, kernel}, {stage_channel});
                    add_conv(out, prefix + ".convs2." + index, {stage_channel, stage_channel, kernel}, {stage_channel});
                } else {
                    add_conv(out, prefix + ".convs." + index, {stage_channel, stage_channel, kernel}, {stage_channel});
                }
            }
        }
    }
    out.emplace("dec.conv_post.weight", std::vector<int64_t>{1, channels, 7});
    return out;
}

void validate_tensors(const PiperTtsAssets & assets) {
    const auto & c = assets.config;
    const auto expected = expected_tensors(c);
    std::unordered_map<std::string, assets::TensorMetadata> actual;
    for (const auto & tensor : assets.weights->tensors()) {
        if (!actual.emplace(tensor.name, tensor).second) {
            throw std::runtime_error("Piper TTS weights contain a duplicate tensor: " + tensor.name);
        }
    }
    // The reverse affine scale of dp.flows.0, under its current and legacy names.
    static const std::unordered_set<std::string> affine_names = {
        "dp.flows.0.affine_scale",
        "/dp/flows.0/Exp_output_0",
    };
    const int64_t head_dim = c.hidden_channels / c.attention_heads;
    std::unordered_set<std::string> allowed;
    for (int64_t layer = 0; layer < c.encoder_layers; ++layer) {
        for (const char * table : {"emb_rel_k", "emb_rel_v"}) {
            allowed.insert("enc_p.encoder.attn_layers." + std::to_string(layer) + "." + table);
        }
    }
    allowed.insert(affine_names.begin(), affine_names.end());

    for (const auto & [name, shape] : expected) {
        const auto found = actual.find(name);
        if (found == actual.end()) {
            throw std::runtime_error("Piper TTS weights are missing tensor: " + name);
        }
        if (found->second.shape != shape) {
            throw std::runtime_error("Piper TTS tensor shape mismatch: " + name);
        }
        if (engine::assets::ggml_type_for_tensor_dtype(found->second.dtype) != GGML_TYPE_F32) {
            throw std::runtime_error("Piper TTS supports FP32 weights only: " + name);
        }
    }
    for (const auto & [name, tensor] : actual) {
        if (expected.find(name) != expected.end()) {
            continue;
        }
        if (allowed.find(name) == allowed.end()) {
            throw std::runtime_error("Piper TTS weights contain an unexpected tensor: " + name);
        }
        if (engine::assets::ggml_type_for_tensor_dtype(tensor.dtype) != GGML_TYPE_F32) {
            throw std::runtime_error("Piper TTS supports FP32 weights only: " + name);
        }
        if (affine_names.find(name) != affine_names.end()) {
            if (tensor.shape != std::vector<int64_t>({2, 1})) {
                throw std::runtime_error("Piper TTS tensor shape mismatch: " + name);
            }
        } else {
            const auto valid_table = tensor.shape.size() == 3 && tensor.shape[0] == 1 &&
                                     tensor.shape[1] >= 1 && tensor.shape[1] % 2 == 1 &&
                                     tensor.shape[2] == head_dim;
            if (!valid_table) {
                throw std::runtime_error("Piper TTS tensor shape mismatch: " + name);
            }
        }
    }
    for (int64_t layer = 0; layer < c.encoder_layers; ++layer) {
        const auto k = "enc_p.encoder.attn_layers." + std::to_string(layer) + ".emb_rel_k";
        const auto v = "enc_p.encoder.attn_layers." + std::to_string(layer) + ".emb_rel_v";
        if (actual.find(k) == actual.end() || actual.find(v) == actual.end() ||
            actual.at(k).shape != actual.at(v).shape) {
            throw std::runtime_error("Piper TTS relative attention tables are missing or mismatched");
        }
    }
}

float affine_scale(const assets::TensorSource & weights) {
    if (weights.has_tensor("dp.flows.0.affine_scale")) {
        return weights.require_f32("dp.flows.0.affine_scale", {2, 1})[0];
    }
    if (weights.has_tensor("/dp/flows.0/Exp_output_0")) {
        return weights.require_f32("/dp/flows.0/Exp_output_0", {2, 1})[0];
    }
    throw std::runtime_error(
        "Piper TTS weights are missing the duration affine scale "
        "(dp.flows.0.affine_scale or /dp/flows.0/Exp_output_0)");
}

}  // namespace

std::shared_ptr<const PiperTtsAssets> load_piper_tts_assets(
    const std::filesystem::path & model_path) {
    auto resources = engine::model_spec::load_resource_bundle_for_family(
        model_path,
        "piper_tts");
    PiperTtsAssets out;
    out.config = parse_config(resources);
    out.weights = resources.open_tensor_source("weights");
    out.config.stochastic_duration->affine_mean = out.weights->require_f32("dp.flows.0.m", {2, 1})[0];
    out.config.stochastic_duration->affine_scale = affine_scale(*out.weights);
    out.resources = std::move(resources);
    if (out.weights->tensors().empty()) {
        throw std::runtime_error("Piper TTS weights are empty");
    }
    validate_tensors(out);
    return std::make_shared<PiperTtsAssets>(std::move(out));
}

}  // namespace engine::models::piper_tts
