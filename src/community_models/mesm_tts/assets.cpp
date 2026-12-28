#include "engine/community_models/mesm_tts/assets.h"

#include "engine/framework/model_spec/package.h"
#include "engine/framework/text/codepoints.h"

#include <cmath>
#include <stdexcept>

namespace engine::community_models::mesm_tts {
namespace {

constexpr const char * kConversionFormat = "mesm-tts-onnx-archive-v1";

}  // namespace

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path) {
    auto resources = model_spec::load_resource_bundle_for_family(path, "mesm_tts");
    const auto manifest = resources.parse_json("conversion");
    if (manifest.require("format").as_string() != kConversionFormat)
        throw std::runtime_error("not a mesm-tts GGUF; convert with tools/gguf/mesm_tts/mesm_tts_convert.py");
    ModelAssets out;
    const auto runtime = resources.parse_json("runtime");
    out.sample_rate = runtime.require("sample_rate").as_i64();
    out.max_ids = runtime.require("max_ids").as_i64();
    if (out.sample_rate != 24000 || out.max_ids != 512)
        throw std::runtime_error("unsupported mesm-tts runtime configuration");
    for (const auto & item : runtime.require("vocab").as_object()) {
        const auto symbols = text::utf8_to_utf32(item.first);
        const auto value = item.second.as_number();
        if (symbols.size() != 1 || !std::isfinite(value) || value != std::floor(value) || value < 0 || value >= 178)
            throw std::runtime_error("invalid mesm-tts vocabulary entry");
        out.vocabulary.emplace(symbols[0], static_cast<int32_t>(value));
    }
    if (out.vocabulary.size() < 100) throw std::runtime_error("mesm-tts vocabulary looks truncated");
    out.weights = resources.open_tensor_source("weights");
    if (const auto * architecture = runtime.find("architecture")) {
        const auto & name = architecture->as_string();
        if (name == "heart_v2f") out.architecture = Architecture::HeartV2F;
        else if (name == "heart_v2g") out.architecture = Architecture::HeartV2G;
        else if (name == "phonon") out.architecture = Architecture::Phonon;
        else throw std::runtime_error("unsupported mesm-tts architecture: " + name);
        out.head_blocks = runtime.require("head_blocks").as_i64();
        out.gain_db = static_cast<float>(runtime.require("gain_db").as_number());
    } else {
        // Earlier packages identified Heart by export ID and Phonon by family.
        out.legacy_names = true;
        const auto & variant = manifest.require("variant").as_string();
        const auto * family = runtime.find("family");
        if (family && family->as_string() == "phonon") {
            out.architecture = Architecture::Phonon;
            out.head_blocks = variant == "edwin" ? 6 : 4;
            out.gain_db = static_cast<float>(runtime.require("gain_db").as_number());
        } else if (variant == "v2f_noint8" || variant == "v2f_lite_noint8" || variant == "v2g_noint8") {
            out.architecture = variant == "v2g_noint8" ? Architecture::HeartV2G : Architecture::HeartV2F;
            out.gain_db = 2.4F;
        } else {
            throw std::runtime_error("unsupported mesm-tts variant: " + variant);
        }
    }
    if (out.head_blocks != 4 && !(out.architecture == Architecture::Phonon && out.head_blocks == 6))
        throw std::runtime_error("unsupported mesm-tts head depth");
    assets::require_tensor_shape(*out.weights, "ts.emb.weight", {178, 128});
    assets::require_tensor_shape(*out.weights, "ts.pos_emb.weight", {512, 128});
    if (out.architecture == Architecture::Phonon) {
        const auto & join = runtime.require("join");
        out.gap_scale = join.require("gap_scale").as_number();
        out.lead_keep_s = join.require("lead_keep_s").as_number();
        if (!(out.gap_scale >= 0 && out.gap_scale <= 1 && out.lead_keep_s >= 0 && out.lead_keep_s <= 1))
            throw std::runtime_error("invalid mesm-tts join settings");
        // Phonon anchors: the marker matrix, the shared text-side tables, and
        // the 962-wide head projection (160 output channels for the eight 160x4
        // voices, 256 for edwin's wider head). Shapes are in tensor_source
        // order (the gguf-py probe reports them reversed).
        const std::vector<int64_t> mod{2, 38, 24};
        assets::require_tensor_shape(*out.weights, "dec.content.mod.weight", mod);
        const auto head_out = out.weights->require_metadata("head.out.weight").shape;
        if (head_out.size() != 2 || head_out[1] != 962 || (head_out[0] != 160 && head_out[0] != 256))
            throw std::runtime_error("mesm-tts Phonon weights look stale: head.out.weight shape");
    } else {
        // Structural anchors that hold for every Heart variant; a wrong or stale
        // package fails here. Widths that differ between variants are validated by
        // the components when they load.
        const std::vector<int64_t> head_out{160, 642}, noise{2048, 64};
        assets::require_tensor_shape(*out.weights, "head.out.weight", head_out);
        assets::require_tensor_shape(*out.weights, "voc.noise_table", noise);
        {
            const auto qkv = out.weights->require_metadata("ts.loop.qkv.weight").shape;
            if (qkv.size() != 2 || qkv[1] != 3 * qkv[0])
                throw std::runtime_error("mesm-tts weights look stale: ts.loop.qkv.weight shape");
            if (out.architecture == Architecture::HeartV2F) {
                // v2g has no length-regulator BiLSTM.
                const auto recurrent = out.weights->require_metadata("dec.lstm.r").shape;
                if (recurrent.size() != 3 || recurrent[0] != 2 || recurrent[1] != 4 * recurrent[2])
                    throw std::runtime_error("mesm-tts weights look stale: dec.lstm.r shape");
            }
        }
    }
    out.resources = std::move(resources);
    return std::make_shared<ModelAssets>(std::move(out));
}

std::vector<int32_t> phoneme_ids(const std::string & phonemes, const ModelAssets & assets) {
    std::vector<int32_t> ids{0};
    const int64_t cap = assets.max_ids - 2;
    bool has_symbol = false;
    for (const auto symbol : text::utf8_to_utf32(phonemes)) {
        const auto found = assets.vocabulary.find(symbol);
        // The reference tokenizer silently drops characters outside its map.
        if (found == assets.vocabulary.end()) continue;
        if (static_cast<int64_t>(ids.size()) - 1 >= cap)
            throw std::length_error("mesm_tts phoneme entry exceeds " + std::to_string(cap) + " vocabulary symbols");
        has_symbol |= !text::is_extended_whitespace(symbol);
        ids.push_back(found->second);
    }
    ids.push_back(0);
    if (!has_symbol) throw std::invalid_argument("mesm-tts input produced no known phonemes");
    return ids;
}

}  // namespace engine::community_models::mesm_tts