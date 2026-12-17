#include "engine/framework/io/safetensors.h"
#include "engine/framework/runtime/errors.h"
#include "engine/models/irodori_tts_v5/lora.h"

#include "test_assert.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace engine::models::irodori_tts_v5;
using engine::test::require;

engine::io::SafeTensorWriteEntry tensor(const std::string & name, std::vector<int64_t> shape,
                                        const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "F32", std::move(shape), std::move(data)};
}

engine::io::SafeTensorWriteEntry int8_tensor(const std::string & name, const std::vector<int8_t> & values) {
    std::vector<unsigned char> data(values.size());
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "I8", {static_cast<int64_t>(values.size())}, std::move(data)};
}

const std::string kTarget = "blocks.0.attention.wk_voice.weight";
const std::string kConfig = R"({"peft_type":"LORA","r":2,"lora_alpha":4,)"
                            R"("rank_pattern":{},"alpha_pattern":{},"modules_to_save":["duration_predictor"]})";
const std::vector<int8_t> kCodes{0, 1, 2, 0};

// W is 3x4 ones. A (2x4) and B (3x2) give B*A = rows {1,2,3,4}, {-2,-1,0,1}, {-1,1,3,5}.
std::vector<engine::io::SafeTensorWriteEntry> adapter_tensors() {
    return {
        tensor("base_model.model.blocks.0.attention.wk_voice.lora_A.weight", {2, 4}, {1, 2, 3, 4, -2, -1, 0, 1}),
        tensor("base_model.model.blocks.0.attention.wk_voice.lora_B.weight", {3, 2}, {1, 0, 0, 1, 1, 1}),
        tensor("base_model.model.duration_predictor.unit_out_proj.weight", {1, 2}, {7, 8}),
        tensor("base_model.model.duration_predictor.unit_out_proj.bias", {1}, {9}),
        int8_tensor("base_model.model.duration_predictor.bracket_codes", kCodes),
        tensor("base_model.model.duration_predictor.null_speaker", {2}, {5, 6}),
    };
}

std::filesystem::path write_adapter(const std::filesystem::path & directory,
                                    const std::vector<engine::io::SafeTensorWriteEntry> & tensors,
                                    const std::string & config = kConfig) {
    std::filesystem::create_directories(directory);
    engine::io::write_safetensors_file(directory / "adapter_model.safetensors", tensors);
    std::ofstream(directory / "adapter_config.json") << config;
    return directory;
}

using Options = std::unordered_map<std::string, std::string>;

// Every adapter the model cannot take is a client error that names the model.
void require_rejected(const std::shared_ptr<const IrodoriV5Assets> & base, const Options & options,
                      const std::string & expected, const std::string & label) {
    try {
        apply_irodori_tts_v5_lora(base, options);
    } catch (const engine::runtime::InvalidRequestError & error) {
        const std::string message = error.what();
        require(message.rfind("Irodori-TTS v5", 0) == 0, label + ": error does not start with the model name: " + message);
        require(message.find(expected) != std::string::npos, label + ": unexpected error: " + message);
        return;
    }
    throw std::runtime_error(label + ": adapter was accepted");
}

void require_rejected(const std::shared_ptr<const IrodoriV5Assets> & base, const std::filesystem::path & adapter,
                      const std::string & expected, const std::string & label) {
    require_rejected(base, Options{{"irodori_tts_v5.lora", adapter.string()}}, expected, label);
}

std::vector<int8_t> int8_values(const engine::assets::TensorSource & source, const std::string & name) {
    const auto raw = source.require_tensor_data(name);
    std::vector<int8_t> values(raw.bytes.size());
    std::memcpy(values.data(), raw.bytes.data(), values.size());
    return values;
}

void run(const std::filesystem::path & root) {
    const auto base_path = root / "base.safetensors";
    const std::vector<float> ones(12, 1.0F);
    engine::io::write_safetensors_file(base_path, {
                                                      tensor(kTarget, {3, 4}, ones),
                                                      tensor("blocks.0.attention.wv_voice.weight", {3, 4}, ones),
                                                      tensor("blocks.0.attention.wk_voice.bias", {3}, {0, 0, 0}),
                                                      tensor("blocks.0.attention.wv_voice.bias", {3}, {0, 0, 0}),
                                                      tensor("duration_predictor.unit_out_proj.weight", {1, 2}, {1, 2}),
                                                      tensor("duration_predictor.unit_out_proj.bias", {1}, {3}),
                                                      int8_tensor("duration_predictor.bracket_codes", kCodes),
                                                      tensor("duration_predictor.null_speaker", {2}, {4, 4}),
                                                  });
    auto loaded = std::make_shared<IrodoriV5Assets>();
    loaded->model_weights = engine::assets::open_tensor_source(base_path);
    const std::shared_ptr<const IrodoriV5Assets> base = loaded;

    require(apply_irodori_tts_v5_lora(base, {}) == base, "assets without an adapter must be unchanged");

    const auto directory = write_adapter(root / "adapter", adapter_tensors());
    // alpha / r = 2.
    const std::vector<float> merged{3, 5, 7, 9, -3, -1, 1, 3, -1, 3, 7, 11};
    const auto adapted = apply_irodori_tts_v5_lora(base, {{"irodori_tts_v5.lora", directory.string()}});
    const auto & weights = *adapted->model_weights;
    require(weights.require_f32(kTarget) == merged, "target is not W + alpha/r * B*A");
    require(weights.require_f32("blocks.0.attention.wv_voice.weight") == ones, "untargeted weight changed");
    require(weights.require_f32("duration_predictor.unit_out_proj.weight") == std::vector<float>({7, 8}),
            "saved module weight was not replaced");
    require(weights.require_f32("duration_predictor.unit_out_proj.bias") == std::vector<float>({9}),
            "saved module bias was not replaced");
    require(weights.require_f32("duration_predictor.null_speaker") == std::vector<float>({5, 6}),
            "saved module parameter was not replaced");
    require(int8_values(weights, "duration_predictor.bracket_codes") == kCodes, "int8 table must stay int8");
    require(base->model_weights->require_f32(kTarget) == ones, "base weights were modified");

    const auto file = directory / "adapter_model.safetensors";
    const auto half = apply_irodori_tts_v5_lora(
        base, {{"irodori_tts_v5.lora", file.string()}, {"irodori_tts_v5.lora_scale", "0.5"}});
    require(half->model_weights->require_f32(kTarget) == std::vector<float>({2, 3, 4, 5, -1, 0, 1, 2, 0, 2, 4, 6}),
            "lora_scale does not multiply alpha/r");
    require(half->model_weights->require_f32("duration_predictor.null_speaker") == std::vector<float>({5, 6}),
            "saved modules must not be scaled");
    const auto off = apply_irodori_tts_v5_lora(
        base, {{"irodori_tts_v5.lora", file.string()}, {"irodori_tts_v5.lora_scale", "0"}});
    require(off->model_weights->require_f32(kTarget) == ones, "lora_scale 0 must leave the LoRA target unchanged");
    require(off->model_weights->require_f32("duration_predictor.unit_out_proj.weight") == std::vector<float>({7, 8}),
            "saved modules replace the base ones whatever lora_scale is");
    require_rejected(base, Options{{"irodori_tts_v5.lora", file.string()}, {"irodori_tts_v5.lora_scale", "nan"}},
                     "finite", "non-finite lora_scale");
    require_rejected(base, Options{{"irodori_tts_v5.lora", file.string()}, {"irodori_tts_v5.lora_scale", "inf"}},
                     "finite", "infinite lora_scale");

    auto wrong_shape = adapter_tensors();
    wrong_shape[1] =
        tensor("base_model.model.blocks.0.attention.wk_voice.lora_B.weight", {5, 2}, std::vector<float>(10, 1.0F));
    require_rejected(base, write_adapter(root / "shape", wrong_shape), "shape mismatch", "other architecture");
    auto wrong_module = adapter_tensors();
    wrong_module.push_back(
        tensor("base_model.model.blocks.0.attention.wk_caption.lora_A.weight", {2, 4}, std::vector<float>(8, 1.0F)));
    wrong_module.push_back(
        tensor("base_model.model.blocks.0.attention.wk_caption.lora_B.weight", {3, 2}, std::vector<float>(6, 1.0F)));
    require_rejected(base, write_adapter(root / "module", wrong_module),
                     "no model binding: blocks.0.attention.wk_caption", "missing target");
    auto partial_module = adapter_tensors();
    partial_module.pop_back();
    require_rejected(base, write_adapter(root / "partial", partial_module),
                     "does not provide duration_predictor.null_speaker", "incomplete saved module");
    auto other_codes = adapter_tensors();
    other_codes[4] = int8_tensor("base_model.model.duration_predictor.bracket_codes", {0, 1, 1, 0});
    require_rejected(base, write_adapter(root / "codes", other_codes), "duration_predictor.bracket_codes",
                     "other vocabulary");
    auto unpaired = adapter_tensors();
    unpaired.erase(unpaired.begin() + 1);
    require_rejected(base, write_adapter(root / "unpaired", unpaired), "missing an A/B pair", "unpaired factor");
    auto unknown = adapter_tensors();
    unknown.push_back(tensor("base_model.model.blocks.0.attention.wk_voice.dora_scale", {1}, {1}));
    require_rejected(base, write_adapter(root / "unknown", unknown), "unsupported adapter tensor", "unknown tensor");
    require_rejected(base,
                     write_adapter(root / "dora", adapter_tensors(),
                                   R"({"r":2,"lora_alpha":4,"use_dora":true,"modules_to_save":["duration_predictor"]})"),
                     "DoRA", "DoRA");
    require_rejected(base,
                     write_adapter(root / "lora-bias", adapter_tensors(),
                                   R"({"r":2,"lora_alpha":4,"lora_bias":true,"modules_to_save":["duration_predictor"]})"),
                     "unsupported", "LoRA bias");
    const auto no_config = root / "no-config";
    std::filesystem::create_directories(no_config);
    engine::io::write_safetensors_file(no_config / "adapter_model.safetensors", adapter_tensors());
    require_rejected(base, no_config, "requires adapter_config.json", "missing config");
    require_rejected(base, root / "missing", "not found", "missing adapter");

    // bias="all": every bias is saved, a LoRA layer's as <module>.base_layer.bias.
    const std::string bias_config = R"({"peft_type":"LORA","r":2,"lora_alpha":4,"bias":"all",)"
                                    R"("modules_to_save":["duration_predictor"]})";
    auto with_bias = adapter_tensors();
    with_bias.push_back(tensor("base_model.model.blocks.0.attention.wk_voice.base_layer.bias", {3}, {1, 2, 3}));
    with_bias.push_back(tensor("base_model.model.blocks.0.attention.wv_voice.bias", {3}, {4, 5, 6}));
    const auto biased = apply_irodori_tts_v5_lora(
        base, {{"irodori_tts_v5.lora", write_adapter(root / "bias", with_bias, bias_config).string()}});
    require(biased->model_weights->require_f32("blocks.0.attention.wk_voice.bias") == std::vector<float>({1, 2, 3}),
            "LoRA layer bias was not replaced");
    require(biased->model_weights->require_f32("blocks.0.attention.wv_voice.bias") == std::vector<float>({4, 5, 6}),
            "plain bias was not replaced");
    require(biased->model_weights->require_f32(kTarget) == merged, "bias=all changed the LoRA merge");
    auto stray_bias = adapter_tensors();
    stray_bias.push_back(tensor("base_model.model.blocks.0.attention.wq.base_layer.bias", {3}, {1, 2, 3}));
    require_rejected(base, write_adapter(root / "bias-missing", stray_bias, bias_config),
                     "no model binding: blocks.0.attention.wq.bias", "bias without a target");

    // modules_to_save "none": no saved modules, so the Duration Predictor stays the model's.
    auto factors_only = adapter_tensors();
    factors_only.resize(2);
    const auto lora_only = write_adapter(
        root / "lora-only", factors_only, R"({"peft_type":"LORA","r":2,"lora_alpha":4,"modules_to_save":null})");
    const auto only = apply_irodori_tts_v5_lora(base, {{"irodori_tts_v5.lora", lora_only.string()}});
    require(only->model_weights->require_f32(kTarget) == merged, "adapter without saved modules did not merge");
    require(only->model_weights->require_f32("duration_predictor.null_speaker") == std::vector<float>({4, 4}),
            "adapter without saved modules changed the Duration Predictor");
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() / "irodori_tts_v5_lora_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    int status = 0;
    try {
        run(root);
        std::cout << "irodori_tts_v5_lora_test: ok\n";
    } catch (const std::exception & error) {
        std::cerr << "irodori_tts_v5_lora_test: " << error.what() << '\n';
        status = 1;
    }
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    return status;
}
