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
    if (variant != "v2f_noint8")
        throw std::runtime_error("unsupported mesm-tts variant: " + variant +
                                 "; this build accepts the pinned v2f_noint8 export");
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
    // A few structural anchors: missing or misshapen ones mean a wrong or stale package.
    const std::vector<int64_t> emb{178, 128}, pos{512, 128}, qkv{256, 768}, lstm{2, 384, 192},
        head_out{160, 642}, noise{2048, 64};
    out.weights->require_f32("ts.emb.weight", emb);
    out.weights->require_f32("ts.pos_emb.weight", pos);
    out.weights->require_f32("ts.loop.qkv.weight", qkv);
    out.weights->require_f32("dec.lstm.w", lstm);
    out.weights->require_f32("head.out.weight", head_out);
    out.weights->require_f32("voc.noise_table", noise);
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