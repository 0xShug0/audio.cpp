#include "engine/community_models/chotu_tts/assets.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/text/codepoints.h"
#include <cmath>
#include <set>
#include <stdexcept>

namespace engine::community_models::chotu_tts {
std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path) {
    auto resources = model_spec::load_resource_bundle_for_family(path,"chotu_tts");
    const auto manifest = resources.parse_json("conversion");
    if (manifest.require("format").as_string() != "chotu-onnx-archive-v4" ||
        !manifest.require("runtime_package").as_bool() ||
        manifest.require("checkpoint_sha256").as_string() != "6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f")
        throw std::runtime_error("Chotu requires the pinned FP32 runtime GGUF; convert with --assets MODEL_DIRECTORY");
    const auto data = resources.parse_json("runtime");
    const auto & config = data.require("config");
    if (config.require("revision").as_string() != "v0.3.4-s15" || config.require("sample_rate").as_i64() != 24000 ||
        config.require("hop_80hz").as_i64() != 300 || config.require("chunk_size_default").as_i64() != 8 ||
        config.require("lookahead_halo_phonemes").as_i64() != 8)
        throw std::runtime_error("unsupported Chotu runtime configuration");
    ModelAssets out;
    std::set<int32_t> ids;
    for (const auto & item : data.require("vocab").as_object()) {
        const auto symbols = text::utf8_to_utf32(item.first);
        const auto value = item.second.as_number();
        if (symbols.size() != 1 || !std::isfinite(value) || value != std::floor(value) || value <= 0 || value >= 178 ||
            !ids.insert(static_cast<int32_t>(value)).second)
            throw std::runtime_error("invalid Chotu vocabulary");
        out.vocabulary.emplace(symbols[0],static_cast<int32_t>(value));
    }
    if (out.vocabulary.empty()) throw std::runtime_error("empty Chotu vocabulary");
    const std::set<std::string> expected{"af_heart","af_bella","af_nicole","am_adam","am_fenrir","am_michael","bf_emma","bm_lewis"};
    for (const auto & item : data.require("voices").as_object()) {
        if (!expected.count(item.first)) throw std::runtime_error("unexpected Chotu voice");
        auto & voice = out.voices[item.first];
        for (const auto & v : item.second.as_array()) {
            const auto f = v.as_f32();
            if (!std::isfinite(f)) throw std::runtime_error("nonfinite Chotu voice");
            voice.push_back(f);
        }
        if (voice.size() != 224) throw std::runtime_error("invalid Chotu voice dimensions");
    }
    if (out.voices.size() != expected.size()) throw std::runtime_error("missing Chotu voices");
    out.weights = resources.open_tensor_source("weights");
    if (out.weights->tensors().size() != 232) throw std::runtime_error("invalid Chotu tensor inventory");
    for (const auto & tensor : out.weights->tensors()) {
        if (tensor.dtype != "f32" && tensor.dtype != "i32" && tensor.dtype != "i64")
            throw std::runtime_error("Chotu currently requires original FP32/integer tensor storage");
    }
    out.resources = std::move(resources);
    return std::make_shared<ModelAssets>(std::move(out));
}
std::vector<int32_t> phoneme_ids(const std::string & phonemes, const ModelAssets & assets) {
    std::vector<int32_t> ids{0};
    for (const auto symbol : text::utf8_to_utf32(phonemes)) {
        const auto found = assets.vocabulary.find(symbol);
        if (found == assets.vocabulary.end()) throw std::invalid_argument("Chotu input contains a phoneme outside its vocabulary");
        ids.push_back(found->second);
    }
    if (ids.size() <= 1) throw std::invalid_argument("Chotu text produced no phonemes");
    if (ids.size() > 100000) throw std::invalid_argument("Chotu phoneme sequence exceeds 100000 symbols; split the request");
    ids.push_back(0);
    return ids;
}
}
