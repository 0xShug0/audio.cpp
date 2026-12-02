#include "engine/community_models/gigaedge_tts/assets.h"

#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <stdexcept>

namespace engine::models::gigaedge_tts {
namespace {

namespace json = engine::io::json;

std::u32string decode_utf8(const std::string & text) {
    std::u32string out;
    for (size_t i = 0; i < text.size();) {
        const auto byte = static_cast<unsigned char>(text[i]);
        char32_t value = 0;
        size_t length = 1;
        if (byte < 0x80) {
            value = byte;
        } else if ((byte >> 5) == 0x6) {
            value = byte & 0x1F;
            length = 2;
        } else if ((byte >> 4) == 0xE) {
            value = byte & 0x0F;
            length = 3;
        } else if ((byte >> 3) == 0x1E) {
            value = byte & 0x07;
            length = 4;
        } else {
            throw std::runtime_error("GigaEdge TTS voice alphabet is not UTF-8");
        }
        if (i + length > text.size()) {
            throw std::runtime_error("GigaEdge TTS voice alphabet is not UTF-8");
        }
        for (size_t k = 1; k < length; ++k) {
            value = (value << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
        }
        out.push_back(value);
        i += length;
    }
    return out;
}

std::vector<std::pair<size_t, int64_t>> feature_labels(
    const json::Value & root,
    const std::string & key,
    const std::vector<std::string> & names) {
    std::vector<std::pair<size_t, int64_t>> out;
    const auto * object = root.find(key);
    if (object == nullptr || object->is_null()) {
        return out;
    }
    for (const auto & [name, label] : object->as_object()) {
        const auto found = std::find(names.begin(), names.end(), name);
        if (found == names.end()) {
            throw std::runtime_error("GigaEdge TTS voice.json: unknown feature " + name + " in " + key);
        }
        out.emplace_back(static_cast<size_t>(found - names.begin()), label.as_i64());
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

GigaEdgeVoiceConfig parse_gigaedge_voice_config(const std::string & text) {
    const auto root = json::parse(text);
    GigaEdgeVoiceConfig out;
    out.alphabet = decode_utf8(json::require_string(root, "supported_characters"));
    out.feature_names = json::require_string_array(root, "feature_names");
    out.embedding_dims = json::require_i64_array(root, "embedding_dims");
    if (out.embedding_dims.size() != out.feature_names.size() || out.embedding_dims.empty()) {
        throw std::runtime_error("GigaEdge TTS voice.json: feature_names and embedding_dims differ");
    }
    out.forced_labels = feature_labels(root, "force_feature_label_dict", out.feature_names);
    out.question_labels = feature_labels(root, "question_label_dict", out.feature_names);
    out.use_question_rules = json::optional_bool(root, "use_questions_rules", false);
    out.blank_intersperse = json::optional_bool(root, "blank_intersperse", true);
    out.pause_threshold = json::optional_f32(root, "pause_threshold", 0.7F);
    out.length_scale = json::optional_f32(root, "length_scale", 1.0F);
    out.noise_scale = json::optional_f32(root, "noise_scale", 0.0F);
    out.noise_scale_w = json::optional_f32(root, "noise_scale_w", 0.0F);
    out.gain_db = json::optional_f32(root, "gain_db", 0.0F);
    out.sample_rate = json::require_i64(root, "model_sample_rate");
    out.speakers = json::optional_i64(root, "n_speakers", 0);
    if (const auto * streaming = root.find("cpu_vits_configuration")) {
        out.num_frames = json::require_i64(*streaming, "num_frames");
        out.flow_overlap = json::require_i64(*streaming, "flow_overlap");
        out.decoder_overlap = json::require_i64(*streaming, "decoder_overlap");
    }
    if (json::optional_string(root, "model_type", "vits") != "vits" || out.sample_rate <= 0 ||
        out.num_frames <= out.decoder_overlap || out.decoder_overlap < 0 || out.flow_overlap < 0) {
        throw std::runtime_error("GigaEdge TTS voice.json does not describe a supported voice");
    }
    return out;
}

std::shared_ptr<const GigaEdgeTtsAssets> load_gigaedge_tts_assets(const std::filesystem::path & model_path) {
    auto out = std::make_shared<GigaEdgeTtsAssets>();
    out->resources = engine::model_spec::load_resource_bundle_for_family(model_path, "gigaedge_tts");
    const auto config = out->resources.parse_json("config");
    if (json::require_string(config, "format") != "gigaedge_tts_v1") {
        throw std::runtime_error("GigaEdge TTS requires a gigaedge_tts_v1 config");
    }
    for (const auto & [name, row] : config.require("voices").as_object()) {
        out->voices.emplace_back(name, row.as_i64());
    }
    std::sort(out->voices.begin(), out->voices.end());
    out->default_voice = json::optional_string(config, "default_voice", "voice_1");
    out->voice_json = out->resources.read_text("voice");
    out->voice = parse_gigaedge_voice_config(out->voice_json);
    out->bert_vocab = out->resources.read_text("bert_vocab");
    if (out->resources.has_file("question_rules")) {
        out->question_rules = out->resources.read_text("question_rules");
    }
    out->weights = out->resources.open_tensor_source("weights");
    if (out->weights->tensors().empty()) {
        throw std::runtime_error("GigaEdge TTS weights are empty");
    }
    return out;
}

}  // namespace engine::models::gigaedge_tts
