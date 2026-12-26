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
    const auto variant = manifest.require("variant").as_string();
    ModelAssets out;
    const auto runtime = resources.parse_json("runtime");
    out.sample_rate = runtime.require("sample_rate").as_i64();
    out.max_ids = runtime.require("max_ids").as_i64();
    if (out.sample_rate != 24000 || out.max_ids != 512)
        throw std::runtime_error("unsupported mesm-tts runtime configuration");
    for (const auto & item : runtime.require("vocab").as_object()) {
        const auto symbols = text::utf8_to_utf32(item.first);
        const auto value = item.second.as_number();
        if (symbols.size() != 1 || !std::isfinite(value) || value != std::floor(value) || value < 0 || value >= out.max_ids)
            throw std::runtime_error("invalid mesm-tts vocabulary entry");
        out.vocabulary.emplace(symbols[0], static_cast<int32_t>(value));
    }
    if (out.vocabulary.size() < 100) throw std::runtime_error("mesm-tts vocabulary looks truncated");
    out.weights = resources.open_tensor_source("weights");
    // Phonon is detected by the content-noise modulation marker -- the same
    // anchor the decoder and vocoder select on; Heart packages lack it.
    if (out.weights->has_tensor("dec.content.mod.weight")) {
        out.phonon = true;
        if (const auto * gain = runtime.find("gain_db"))
            out.gain_db = static_cast<float>(gain->as_number());
        if (const auto * join = runtime.find("join")) {
            out.has_join = true;
            out.gap_scale = join->require("gap_scale").as_number();
            out.lead_keep_s = join->require("lead_keep_s").as_number();
        }
        // Phonon anchors: the marker matrix, the shared text-side tables, and
        // the 962-wide head projection (160 output channels for the eight 160x4
        // voices, 256 for edwin's wider head). Shapes are in tensor_source
        // order (the gguf-py probe reports them reversed).
        const std::vector<int64_t> mod{2, 38, 24}, emb{178, 128}, pos{512, 128};
        out.weights->require_f32("dec.content.mod.weight", mod);
        out.weights->require_f32("ts.emb.weight", emb);
        out.weights->require_f32("ts.pos_emb.weight", pos);
        const auto head_out = out.weights->require_metadata("head.out.weight").shape;
        if (head_out.size() != 2 || head_out[1] != 962 || (head_out[0] != 160 && head_out[0] != 256))
            throw std::runtime_error("mesm-tts Phonon weights look stale: head.out.weight shape");
    } else {
        if (variant != "v2f_noint8" && variant != "v2f_lite_noint8" && variant != "v2g_noint8")
            throw std::runtime_error("unsupported mesm-tts variant: " + variant +
                                     "; this build accepts the pinned v2f, v2f_lite and v2g exports");
        // Structural anchors that hold for every Heart variant; a wrong or stale
        // package fails here. Widths that differ between variants are validated by
        // the components when they load.
        const std::vector<int64_t> emb{178, 128}, pos{512, 128}, head_out{160, 642}, noise{2048, 64};
        out.weights->require_f32("ts.emb.weight", emb);
        out.weights->require_f32("ts.pos_emb.weight", pos);
        out.weights->require_f32("head.out.weight", head_out);
        out.weights->require_f32("voc.noise_table", noise);
        {
            const auto qkv = out.weights->require_metadata("ts.loop.qkv.weight").shape;
            if (qkv.size() != 2 || qkv[1] != 3 * qkv[0])
                throw std::runtime_error("mesm-tts weights look stale: ts.loop.qkv.weight shape");
            if (variant != "v2g_noint8") {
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
    // Reference tts.py _run: [0] + [vocab[c] for c in phonemes if c in vocab][:MAX_PHONEMES] + [0]
    // with MAX_PHONEMES = max_ids - 2 (the two pad positions).
    std::vector<int32_t> ids{0};
    const int64_t cap = assets.max_ids - 2;
    for (const auto symbol : text::utf8_to_utf32(phonemes)) {
        if (static_cast<int64_t>(ids.size()) - 1 >= cap) break;
        const auto found = assets.vocabulary.find(symbol);
        // The reference tokenizer silently drops characters outside its map.
        if (found == assets.vocabulary.end()) continue;
        ids.push_back(found->second);
    }
    ids.push_back(0);
    if (ids.size() <= 2) throw std::invalid_argument("mesm-tts input produced no known phonemes");
    return ids;
}

}  // namespace engine::community_models::mesm_tts