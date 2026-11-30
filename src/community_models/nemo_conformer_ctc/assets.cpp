#include "engine/community_models/nemo_conformer_ctc/assets.h"

#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::community_models::nemo_conformer_ctc {
namespace {

std::string trim_ascii(std::string_view input) {
    size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start])) != 0) {
        ++start;
    }
    size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1])) != 0) {
        --end;
    }
    return std::string(input.substr(start, end - start));
}

void validate_config(const NemoConformerCtcConfig & cfg) {
    if (cfg.sample_rate <= 0) {
        throw std::runtime_error("NeMo Conformer-CTC sample_rate must be positive");
    }
    if (cfg.n_mels <= 0 || cfg.n_fft <= 0 || cfg.win_length <= 0 || cfg.hop_length <= 0) {
        throw std::runtime_error("NeMo Conformer-CTC frontend dimensions must be positive");
    }
    if (cfg.subsampling_factor != 4 || cfg.subsampling_channels <= 0 ||
        cfg.subsampling_kernel <= 0 || cfg.subsampling_stride <= 0 || cfg.subsampling_padding < 0) {
        throw std::runtime_error("NeMo Conformer-CTC requires 4x striding conv2d subsampling parameters");
    }
    if (compute_subsampled_length(
            cfg.n_mels, cfg.subsampling_kernel, cfg.subsampling_stride, cfg.subsampling_padding) <= 0) {
        throw std::runtime_error("NeMo Conformer-CTC subsampled feature dimension must be positive");
    }
    if (cfg.hidden_size <= 0 || cfg.hidden_size % 2 != 0) {
        throw std::runtime_error("NeMo Conformer-CTC hidden_size must be positive and even");
    }
    if (cfg.num_layers <= 0 || cfg.num_heads <= 0 || cfg.hidden_size % cfg.num_heads != 0) {
        throw std::runtime_error("NeMo Conformer-CTC layer/head configuration is invalid");
    }
    if (cfg.intermediate_size <= 0) {
        throw std::runtime_error("NeMo Conformer-CTC intermediate_size must be positive");
    }
    if (cfg.conv_kernel_size <= 0 || cfg.conv_kernel_size % 2 != 1) {
        throw std::runtime_error("NeMo Conformer-CTC conv_kernel_size must be positive and odd");
    }
    if (cfg.vocab_size <= 0 || cfg.blank_id < 0 || cfg.blank_id >= cfg.vocab_size) {
        throw std::runtime_error("NeMo Conformer-CTC vocab_size/blank_id configuration is invalid");
    }
    if (!std::isfinite(cfg.xscale) || cfg.xscale <= 0.0f) {
        throw std::runtime_error("NeMo Conformer-CTC xscale must be finite and positive");
    }
    if (!std::isfinite(cfg.layer_norm_eps) || cfg.layer_norm_eps <= 0.0f ||
        !std::isfinite(cfg.batch_norm_eps) || cfg.batch_norm_eps <= 0.0f) {
        throw std::runtime_error("NeMo Conformer-CTC normalization epsilons must be positive");
    }
    if (cfg.max_position_embeddings <= 0) {
        throw std::runtime_error("NeMo Conformer-CTC max_position_embeddings must be positive");
    }
}

}  // namespace

int64_t compute_subsampled_length(
    int64_t input_frames,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding) {
    if (input_frames <= 0 || kernel_size <= 0 || stride <= 0 || padding < 0) {
        return 0;
    }
    const int64_t stage1_num = input_frames + 2 * padding - kernel_size;
    if (stage1_num < 0) {
        return 0;
    }
    const int64_t stage1 = stage1_num / stride + 1;
    const int64_t stage2_num = stage1 + 2 * padding - kernel_size;
    if (stage2_num < 0) {
        return 0;
    }
    return stage2_num / stride + 1;
}

std::vector<std::string> parse_nemo_tokens_text(std::string_view text) {
    std::unordered_map<int64_t, std::string> by_id;
    int64_t max_id = -1;

    size_t offset = 0;
    while (offset < text.size()) {
        size_t newline = text.find('\n', offset);
        if (newline == std::string_view::npos) {
            newline = text.size();
        }
        std::string_view line = text.substr(offset, newline - offset);
        offset = newline < text.size() ? newline + 1 : text.size();

        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.empty()) {
            continue;
        }
        const size_t sep = line.find_last_of(" \t");
        if (sep == std::string_view::npos || sep == 0 || sep + 1 >= line.size()) {
            throw std::runtime_error("Invalid line in NeMo Conformer-CTC tokens.txt: " + std::string(line));
        }
        const std::string token(line.substr(0, sep));
        const std::string id_str(line.substr(sep + 1));
        size_t parsed_chars = 0;
        long long parsed_id = 0;
        try {
            parsed_id = std::stoll(id_str, &parsed_chars, 10);
        } catch (const std::exception &) {
            throw std::runtime_error("Invalid token ID in NeMo Conformer-CTC tokens.txt: " + id_str);
        }
        if (parsed_chars != id_str.size() || parsed_id < 0 ||
            parsed_id > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error("Out-of-range token ID in NeMo Conformer-CTC tokens.txt: " + id_str);
        }
        const int64_t id = static_cast<int64_t>(parsed_id);
        if (!by_id.emplace(id, token).second) {
            throw std::runtime_error("Duplicate token ID in NeMo Conformer-CTC tokens.txt: " + id_str);
        }
        if (id > max_id) {
            max_id = id;
        }
    }

    if (by_id.empty()) {
        throw std::runtime_error("NeMo Conformer-CTC tokens.txt is empty");
    }
    if (static_cast<int64_t>(by_id.size()) != max_id + 1) {
        throw std::runtime_error("NeMo Conformer-CTC tokens.txt IDs must be contiguous from 0");
    }

    std::vector<std::string> tokens(static_cast<size_t>(max_id + 1));
    for (auto & [id, piece] : by_id) {
        tokens[static_cast<size_t>(id)] = std::move(piece);
    }
    return tokens;
}

std::string decode_nemo_tokens(
    const std::vector<std::string> & tokens,
    const std::vector<int32_t> & ids,
    int32_t blank_id,
    int32_t unk_id) {
    std::string raw;
    for (const int32_t id : ids) {
        if (id == blank_id || (unk_id >= 0 && id == unk_id)) {
            continue;
        }
        if (id < 0 || static_cast<size_t>(id) >= tokens.size()) {
            throw std::out_of_range("NeMo Conformer-CTC token ID out of range");
        }
        raw += tokens[static_cast<size_t>(id)];
    }

    constexpr const char * kSentencePieceSpace = "\xE2\x96\x81";
    for (size_t pos = 0; (pos = raw.find(kSentencePieceSpace, pos)) != std::string::npos;) {
        raw.replace(pos, 3, " ");
        ++pos;
    }
    return trim_ascii(raw);
}

std::shared_ptr<const NemoConformerCtcAssets> load_nemo_conformer_ctc_assets(
    const std::filesystem::path & model_path) {
    auto result = std::make_shared<NemoConformerCtcAssets>();
    result->resources = engine::model_spec::load_resource_bundle_for_family(
        model_path, "nemo_conformer_ctc");
    result->weights = result->resources.open_tensor_source(
        "weights", engine::assets::TensorSourceOptions{true});
    if (!result->weights) {
        throw std::runtime_error("NeMo Conformer-CTC failed to open weight tensor source");
    }

    const auto config_json = result->resources.parse_json("config");
    const std::string model_type = engine::io::json::optional_string(config_json, "model_type", "");
    if (!model_type.empty() && model_type != "nemo_conformer_ctc" &&
        model_type != "EncDecCTCModelBPE") {
        throw std::runtime_error("Unsupported NeMo Conformer-CTC model_type: " + model_type);
    }

    NemoConformerCtcConfig cfg;
    cfg.sample_rate = engine::io::json::optional_i32(config_json, "sample_rate", cfg.sample_rate);
    cfg.n_mels = engine::io::json::optional_i64(config_json, "n_mels", cfg.n_mels);
    cfg.n_fft = engine::io::json::optional_i64(config_json, "n_fft", cfg.n_fft);
    cfg.win_length = engine::io::json::optional_i64(config_json, "win_length", cfg.win_length);
    cfg.hop_length = engine::io::json::optional_i64(config_json, "hop_length", cfg.hop_length);
    cfg.preemphasis = engine::io::json::optional_f32(config_json, "preemphasis", cfg.preemphasis);
    cfg.log_zero_guard = engine::io::json::optional_f32(
        config_json, "log_zero_guard", cfg.log_zero_guard);
    cfg.subsampling_factor = engine::io::json::optional_i64(
        config_json, "subsampling_factor", cfg.subsampling_factor);
    cfg.subsampling_channels = engine::io::json::optional_i64(
        config_json, "subsampling_channels", cfg.subsampling_channels);
    cfg.subsampling_kernel = engine::io::json::optional_i64(
        config_json, "subsampling_kernel", cfg.subsampling_kernel);
    cfg.subsampling_stride = engine::io::json::optional_i64(
        config_json, "subsampling_stride", cfg.subsampling_stride);
    cfg.subsampling_padding = engine::io::json::optional_i64(
        config_json, "subsampling_padding", cfg.subsampling_padding);
    cfg.hidden_size = engine::io::json::optional_i64(config_json, "hidden_size", cfg.hidden_size);
    cfg.num_layers = engine::io::json::optional_i64(config_json, "num_layers", cfg.num_layers);
    cfg.num_heads = engine::io::json::optional_i64(config_json, "num_heads", cfg.num_heads);
    cfg.intermediate_size = engine::io::json::optional_i64(
        config_json, "intermediate_size", cfg.intermediate_size);
    cfg.conv_kernel_size = engine::io::json::optional_i64(
        config_json, "conv_kernel_size", cfg.conv_kernel_size);
    cfg.vocab_size = engine::io::json::optional_i64(config_json, "vocab_size", cfg.vocab_size);
    cfg.blank_id = static_cast<int32_t>(engine::io::json::optional_i64(
        config_json, "blank_id", cfg.vocab_size - 1));
    cfg.unk_id = static_cast<int32_t>(engine::io::json::optional_i64(
        config_json, "unk_id", cfg.unk_id));
    cfg.xscale = engine::io::json::optional_f32(config_json, "xscale", 0.0f);
    if (cfg.xscale <= 0.0f) {
        cfg.xscale = std::sqrt(static_cast<float>(cfg.hidden_size));
    }
    cfg.layer_norm_eps = engine::io::json::optional_f32(
        config_json, "layer_norm_eps", cfg.layer_norm_eps);
    cfg.batch_norm_eps = engine::io::json::optional_f32(
        config_json, "batch_norm_eps", cfg.batch_norm_eps);
    cfg.max_position_embeddings = engine::io::json::optional_i64(
        config_json, "max_position_embeddings", cfg.max_position_embeddings);
    cfg.language = engine::io::json::optional_string(config_json, "language", cfg.language);

    validate_config(cfg);
    result->config = std::move(cfg);

    result->tokens = parse_nemo_tokens_text(result->resources.read_text("tokens"));
    if (static_cast<int64_t>(result->tokens.size()) != result->config.vocab_size) {
        throw std::runtime_error(
            "NeMo Conformer-CTC token count does not match config vocab_size");
    }

    const int64_t subsampled_mels = compute_subsampled_length(
        result->config.n_mels,
        result->config.subsampling_kernel,
        result->config.subsampling_stride,
        result->config.subsampling_padding);
    engine::assets::require_tensor_shape(
        *result->weights,
        "encoder.pre_encode.conv.0.weight",
        {result->config.subsampling_channels, 1,
         result->config.subsampling_kernel, result->config.subsampling_kernel});
    engine::assets::require_tensor_shape(
        *result->weights,
        "encoder.pre_encode.out.weight",
        {result->config.hidden_size, result->config.subsampling_channels * subsampled_mels});
    const auto decoder_meta = result->weights->require_metadata("decoder.decoder_layers.0.weight");
    const std::vector<int64_t> expected_dec_3d = {result->config.vocab_size, result->config.hidden_size, 1};
    const std::vector<int64_t> expected_dec_2d = {result->config.vocab_size, result->config.hidden_size};
    if (decoder_meta.shape != expected_dec_3d && decoder_meta.shape != expected_dec_2d) {
        throw std::runtime_error("NeMo Conformer-CTC decoder weight shape mismatch");
    }
    return result;
}

}  // namespace engine::community_models::nemo_conformer_ctc
