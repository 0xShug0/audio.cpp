#include "engine/community_models/kroko_asr/assets.h"

#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::models::kroko_asr {
namespace json = engine::io::json;
namespace {

constexpr auto kHotwords = [] {
    decoders::HotwordConfig config;
    config.default_score = 1.5f;
    config.max_score = std::numeric_limits<float>::max();
    config.max_input_bytes = std::numeric_limits<size_t>::max();
    config.max_states = std::numeric_limits<int32_t>::max();
    config.input = decoders::HotwordConfig::Input::SlashSeparated;
    config.encoding = decoders::HotwordConfig::Encoding::ShortestPath;
    config.scoring = decoders::HotwordConfig::Scoring::RefundIncomplete;
    return config;
}();

KrokoASRConfig parse_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("config");
    KrokoASRConfig config;
    config.encoder = modules::ZipformerEncoderConfig::from_json(root, json::optional_bool(root, "streaming", true));
    config.model_type = json::optional_string(root, "model_type", config.model_type);
    config.variant = json::optional_string(root, "variant", config.variant);
    config.sample_rate = json::optional_i64(root, "sample_rate", config.sample_rate);
    config.feature_dim = json::optional_i64(root, "feature_dim", config.feature_dim);
    config.subsampling_factor = json::optional_i64(root, "subsampling_factor", config.subsampling_factor);
    config.vocab_size = json::require_i64(root, "vocab_size");
    config.context_size = json::optional_i64(root, "context_size", config.context_size);
    config.blank_id = json::optional_i64(root, "blank_id", config.blank_id);
    config.unk_id = json::optional_i64(root, "unk_id", config.unk_id);
    if (const auto * language = root.find("language"); language != nullptr && language->is_object()) {
        config.language = json::optional_string(*language, "iso", config.language);
    }
    return config;
}

void validate_config(const KrokoASRConfig & config) {
    if (config.model_type != "zipformer2") {
        throw std::runtime_error("Kroko ASR currently supports only Zipformer2 packages");
    }
    if (config.sample_rate != 16000 || config.feature_dim != 80 || config.subsampling_factor != 4) {
        throw std::runtime_error("Kroko ASR expects 16 kHz audio, 80-bin filterbanks and 4x subsampling");
    }
    if (config.context_size != 2 || config.blank_id != 0 || config.vocab_size <= 3) {
        throw std::runtime_error("Kroko ASR currently expects a context-2 stateless predictor with blank id 0");
    }
}

std::vector<std::string> load_tokens(const std::filesystem::path & path, int64_t vocab_size) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open Kroko token table: " + path.string());
    }
    std::vector<std::string> tokens(static_cast<size_t>(vocab_size));
    std::string line;
    int64_t count = 0;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const size_t split = line.find_last_of(' ');
        if (split == std::string::npos) {
            throw std::runtime_error("invalid Kroko token row: " + line);
        }
        const int64_t id = std::stoll(line.substr(split + 1));
        if (id < 0) {
            throw std::runtime_error("Kroko token id is negative");
        }
        // Kroko symbol tables may append k2 disambiguation symbols (#0,
        // #1, ...) after the decoder vocabulary.  They are graph-building
        // helpers and can never be emitted by the joiner.
        if (id >= vocab_size) {
            continue;
        }
        tokens[static_cast<size_t>(id)] = line.substr(0, split);
        ++count;
    }
    if (count != vocab_size) {
        throw std::runtime_error("Kroko token table size does not match vocab_size");
    }
    return tokens;
}

}  // namespace

std::shared_ptr<const KrokoASRAssets> load_kroko_asr_assets(
    const std::filesystem::path & model_path) {
    auto resources = engine::model_spec::load_resource_bundle_for_family(
        model_path, "kroko_asr");
    auto result = std::make_shared<KrokoASRAssets>();
    result->config = parse_config(resources);
    validate_config(result->config);
    result->tokens = load_tokens(
        resources.require_file("tokens"),
        result->config.vocab_size);
    result->hotwords.emplace(result->tokens, kHotwords, static_cast<int32_t>(result->config.blank_id),
                             std::vector<int32_t>{1, static_cast<int32_t>(result->config.unk_id)});
    result->weights = resources.open_tensor_source("weights");
    result->resources = std::move(resources);
    return result;
}

}  // namespace engine::models::kroko_asr
