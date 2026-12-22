#include "engine/framework/text/codepoints.h"
#include "engine/community_models/kitten_tts/assets.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/io/binary.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/runtime/model_routing.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::kitten_tts {

// Family routing: Mini 0.8 and TTS2 Mini share the predictor/decoder runtimes.
// Missing variant is the published Mini 0.8 package contract.
const KittenRoute & resolve_kitten_route(const engine::io::json::Value & config) {
    static const KittenRoute mini08{KittenVariant::Mini08, "expr-voice-5-m"};
    static const KittenRoute mini2{KittenVariant::Mini2, "en.eleanor"};
    static const runtime::ModelRouteEntry<std::string, KittenRoute> entries[] = {
        {"mini_0_8", &mini08},
        {"mini_2", &mini2},
    };
    static const runtime::ModelRouteTable<std::string, KittenRoute> routes("KittenTTS variant", entries);
    const auto * variant = config.find("variant");
    return routes.require(variant ? variant->as_string() : "mini_0_8");
}

namespace {

KittenVoicePack load_embedded_voice_pack(const assets::TensorSource &source, const std::string &tensor_name) {
    auto tensor = source.require_f32_tensor(tensor_name);
    KittenVoicePack pack;
    constexpr std::string_view prefix = "voices.";
    if (tensor_name.rfind(prefix, 0) != 0) {
        throw std::runtime_error("Kitten embedded voice tensor has unexpected name: " + tensor_name);
    }
    pack.id = tensor_name.substr(prefix.size());
    pack.language_code = "en-us";
    if (tensor.shape.rank != 2) {
        throw std::runtime_error("Kitten embedded voice tensor must have shape [rows, cols]: " + tensor_name);
    }
    pack.rows = tensor.shape.at(0);
    pack.cols = tensor.shape.at(1);
    pack.values = std::move(tensor.values);
    if (static_cast<int64_t>(pack.values.size()) != pack.rows * pack.cols) {
        throw std::runtime_error("Kitten embedded voice tensor element count mismatch: " + tensor_name);
    }
    return pack;
}

void load_embedded_voices(const assets::TensorSource &source, std::unordered_map<std::string, KittenVoicePack> &out) {
    for (const auto &tensor : source.tensors()) {
        if (tensor.name.rfind("voices.", 0) == 0) {
            auto pack = load_embedded_voice_pack(source, tensor.name);
            out.emplace(pack.id, std::move(pack));
        }
    }
    if (out.empty()) {
        throw std::runtime_error("Kitten safetensors package does not contain "
                                 "embedded voices.* tensors");
    }
}

std::unordered_map<std::string, std::string> parse_voice_aliases(const io::json::Value &config) {
    std::unordered_map<std::string, std::string> aliases;
    const auto *value = config.find("voice_aliases");
    if (value == nullptr || !value->is_object()) {
        return aliases;
    }
    for (const auto &[alias, target] : value->as_object()) {
        aliases.emplace(alias, target.as_string());
    }
    return aliases;
}

std::unordered_map<std::string, float> parse_speed_priors(const io::json::Value &config) {
    std::unordered_map<std::string, float> priors;
    const auto *value = config.find("speed_priors");
    if (value == nullptr || !value->is_object()) {
        return priors;
    }
    for (const auto &[voice, prior] : value->as_object()) {
        priors.emplace(voice, prior.as_f32());
    }
    return priors;
}

std::unordered_map<std::string, int32_t> make_kitten_symbol_vocab() {
    const std::string punctuation = ";:,.!?\xC2\xA1\xC2\xBF\xE2\x80\x94\xE2\x80\xA6\"\xC2\xAB\xC2\xBB\"\" ";
    const std::string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    const std::string ipa = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤ"
                            "ʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ";
    std::unordered_map<std::string, int32_t> vocab;
    int32_t index = 0;
    for (const auto & symbol : text::split_codepoints("$" + punctuation + letters + ipa)) {
        vocab[symbol] = index++;
    }
    return vocab;
}

} // namespace

std::shared_ptr<const KittenAssets> load_kitten_assets(const std::filesystem::path &model_path) {
    auto resources = engine::model_spec::load_resource_bundle_for_family(model_path, "kitten_tts");
    auto config = resources.parse_json("config");
    if (!config.is_object()) {
        throw std::runtime_error("Kitten config root must be an object");
    }
    auto weights = resources.open_tensor_source("weights");

    auto assets = std::make_shared<KittenAssets>();
    assets->model_root = resources.model_root();
    assets->resources = std::move(resources);
    assets->config = std::move(config);
    assets->model_weights = std::move(weights);
    assets->route = &resolve_kitten_route(assets->config);
    assets->weight_config = modules::parse_styletts2_config(assets->config);
    assets->context_length = assets->weight_config.plbert_max_position_embeddings;
    assets->weight_config.native_bias_f32 = true;
    if (assets->route->variant == KittenVariant::Mini08) assets->weight_config.resblock_kernel_sizes = {3, 3};
    if (assets->route->variant == KittenVariant::Mini2) {
        for (const auto & [symbol, id] : assets->config.require("vocab").as_object()) assets->vocab.emplace(symbol, id.as_i64());
        for (const auto & [voice, language] : assets->config.require("voice_languages").as_object()) {
            assets->voice_languages.emplace(voice, language.as_string());
        }
    } else {
        assets->vocab = make_kitten_symbol_vocab();
    }
    assets->voice_aliases = parse_voice_aliases(assets->config);
    assets->speed_priors = parse_speed_priors(assets->config);
    load_embedded_voices(*assets->model_weights, assets->voices);
    for (auto & [voice, pack] : assets->voices) {
        if (assets->route->variant == KittenVariant::Mini2) pack.language_code = assets->voice_languages.at(voice);
    }

    return assets;
}

std::shared_ptr<const KittenWeights> load_kitten_backend_weights(const KittenAssets &assets, ggml_backend_t backend,
                                                                 engine::core::BackendType backend_type,
                                                                 engine::assets::TensorStorageType matmul_storage_type,
                                                                 engine::assets::TensorStorageType conv_storage_type,
                                                                 size_t weight_context_bytes) {
    if (!assets.model_weights) {
        throw std::runtime_error("Kitten assets are missing model weights");
    }
    auto weights = std::make_shared<KittenWeights>();
    weights->variant = assets.route->variant;
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend, backend_type, "kitten.weights", weight_context_bytes);
    modules::bind_styletts2_weights(*weights, assets.weight_config, *assets.model_weights,
                                    matmul_storage_type, conv_storage_type);
    assets.model_weights->release_storage();
    return weights;
}

} // namespace engine::models::kitten_tts
