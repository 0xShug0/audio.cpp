#include "engine/framework/assets/weight_adapter.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/safetensors.h"
#include "test_assert.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

namespace {
using namespace engine;
using test::require;

io::SafeTensorWriteEntry tensor(const std::string & name, std::vector<int64_t> shape,
                                 const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "F32", std::move(shape), std::move(data)};
}

io::SafeTensorWriteEntry int8_tensor(const std::string & name, const std::vector<int8_t> & values) {
    std::vector<unsigned char> data(values.size());
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "I8", {static_cast<int64_t>(values.size())}, std::move(data)};
}

template<class F>
void rejects(F && fn, const std::string & message) {
    try { fn(); } catch (const std::runtime_error &) { return; }
    throw std::runtime_error(message);
}

template<class F>
void rejects_with(F && fn, const std::string & expected, const std::string & message) {
    try {
        fn();
    } catch (const std::runtime_error & error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                message + ": unexpected error: " + error.what());
        return;
    }
    throw std::runtime_error(message + ": accepted");
}

// PEFT adapters that save whole modules (modules_to_save).
void run_saved_modules(const std::filesystem::path & root) {
    const std::vector<int8_t> codes{0, 1, 2, 0};
    const auto base_path = root / "saved_base.safetensors";
    const std::vector<float> ones(12, 1.0F);
    io::write_safetensors_file(base_path, {
        tensor("blocks.0.proj.weight", {3, 4}, ones),
        tensor("blocks.0.proj.bias", {3}, {0, 0, 0}),
        tensor("head.w.weight", {1, 2}, {1, 2}),
        tensor("head.w.bias", {1}, {3}),
        int8_tensor("head.codes", codes),
        tensor("head.null_speaker", {2}, {4, 4}),
    });
    const auto base = assets::open_tensor_source(base_path);
    assets::WeightAdapterBindings bindings;
    for (const auto & info : base->tensors()) bindings.add(info.name, info.name);

    const std::vector<float> a{1, 2, 3, 4, -2, -1, 0, 1};
    const std::vector<float> b{1, 0, 0, 1, 1, 1};
    const auto write = [&](const std::string & name, std::vector<io::SafeTensorWriteEntry> tensors,
                           const std::string & json = R"({"r":2,"lora_alpha":2,"bias":"none","modules_to_save":["head"]})") {
        const auto dir = root / name;
        std::filesystem::create_directories(dir);
        io::write_safetensors_file(dir / "adapter_model.safetensors", tensors);
        std::ofstream(dir / "adapter_config.json") << json;
        return dir;
    };
    const auto factors = [&] {
        return std::vector<io::SafeTensorWriteEntry>{
            tensor("base_model.model.blocks.0.proj.lora_A.weight", {2, 4}, a),
            tensor("base_model.model.blocks.0.proj.lora_B.weight", {3, 2}, b),
        };
    };
    const auto saved = [&] {
        auto tensors = factors();
        tensors.push_back(tensor("base_model.model.head.w.weight", {1, 2}, {7, 8}));
        tensors.push_back(tensor("base_model.model.head.w.bias", {1}, {9}));
        tensors.push_back(int8_tensor("base_model.model.head.codes", codes));
        tensors.push_back(tensor("base_model.model.head.null_speaker", {2}, {5, 6}));
        return tensors;
    };
    assets::WeightAdapterReadOptions complete;
    complete.require_complete_saved_modules = true;
    const auto bind = [&](const std::filesystem::path & dir, assets::WeightAdapterReadOptions options = {}) {
        return assets::bind_weight_adapter(*base, assets::read_weight_adapter(dir, options), bindings,
                                           assets::WeightMergeMode::DeltaF32);
    };

    const auto dir = write("saved", saved());
    const auto read = assets::read_weight_adapter(dir, complete);
    require(read.replacements.count("head.null_speaker") == 1, "a bare parameter of a saved module is not a replacement");
    require(read.replacements.count("head.w.weight") == 1 && read.replacements.count("head.w.bias") == 1,
            "saved module weight and bias are not replacements");
    require(read.replacements.count("head.codes") == 0 && read.expected_tables.count("head.codes") == 1,
            "an integer tensor of a saved module must be an expected table");
    require(read.expected_tables.at("head.codes").bytes.size() == codes.size(), "expected table bytes differ");
    require(read.saved_modules == std::vector<std::string>({"head"}), "saved modules differ");
    const auto merged = assets::make_weight_adapter_source(base, bind(dir, complete));
    require(merged->require_f32("blocks.0.proj.weight") == std::vector<float>({2, 3, 4, 5, -1, 0, 1, 2, 0, 2, 4, 6}),
            "LoRA merge differs next to saved modules");
    require(merged->require_f32("head.null_speaker") == std::vector<float>({5, 6}), "bare parameter was not replaced");
    require(merged->require_f32("head.w.weight") == std::vector<float>({7, 8}), "saved weight was not replaced");
    require(merged->require_f32("head.w.bias") == std::vector<float>({9}), "saved bias was not replaced");
    const auto raw = merged->require_tensor_data("head.codes");
    require(raw.metadata.dtype == base->require_tensor_data("head.codes").metadata.dtype && raw.bytes.size() == codes.size() &&
            std::memcmp(raw.bytes.data(), codes.data(), codes.size()) == 0, "integer table changed");
    // Strength scales the low-rank update only.
    assets::WeightAdapterReadOptions zero;
    zero.strength = 0;
    const auto off = assets::make_weight_adapter_source(base, bind(dir, zero));
    require(off->require_f32("blocks.0.proj.weight") == ones, "zero strength changed the LoRA target");
    require(off->require_f32("head.null_speaker") == std::vector<float>({5, 6}), "strength scaled a saved module");

    auto other = saved();
    other[4] = int8_tensor("base_model.model.head.codes", {0, 1, 1, 0});
    const auto other_dir = write("other_codes", other);
    require(assets::read_weight_adapter(other_dir).expected_tables.count("head.codes") == 1,
            "a different table must be readable");
    rejects_with([&] { bind(other_dir); }, "differs from the model", "different integer table");
    auto longer = saved();
    longer[4] = int8_tensor("base_model.model.head.codes", {0, 1, 2, 0, 0});
    rejects_with([&] { bind(write("longer_codes", longer)); }, "differs from the model", "different table shape");

    auto incomplete = saved();
    incomplete.pop_back();
    const auto incomplete_dir = write("incomplete", incomplete);
    rejects_with([&] { bind(incomplete_dir, complete); }, "does not provide head.null_speaker",
                 "incomplete saved module");
    require(assets::read_weight_adapter(incomplete_dir).saved_modules.empty(),
            "saved modules are recorded only when completeness is required");
    require(assets::make_weight_adapter_source(base, bind(incomplete_dir))->require_f32("head.null_speaker") ==
            std::vector<float>({4, 4}), "an incomplete saved module must pass without the completeness option");
    auto no_table = saved();
    no_table.erase(no_table.begin() + 4);
    rejects_with([&] { bind(write("no_table", no_table), complete); }, "does not provide head.codes",
                 "missing integer table");
    rejects_with([&] {
        auto extra = saved();
        extra.push_back(tensor("base_model.model.head.extra", {1}, {1}));
        bind(write("extra", extra));
    }, "no model binding", "saved tensor the model lacks");

    // Without modules_to_save the same tensors are not a supported layout.
    const std::string no_modules = R"({"r":2,"lora_alpha":2})";
    rejects_with([&] { assets::read_weight_adapter(write("no_modules", saved(), no_modules)); },
                 "unsupported adapter tensor", "bare parameter without modules_to_save");
    rejects_with([&] { assets::read_weight_adapter(
        write("lora_bias", saved(), R"({"r":2,"lora_alpha":2,"lora_bias":true,"modules_to_save":["head"]})")); },
        "unsupported", "lora_bias");
    rejects_with([&] { assets::read_weight_adapter(
        write("dora", saved(), R"({"r":2,"lora_alpha":2,"use_dora":true,"modules_to_save":["head"]})")); },
        "DoRA", "DoRA");

    // bias="all": a LoRA layer's bias is named <module>.base_layer.bias.
    auto biased = saved();
    biased.push_back(tensor("base_model.model.blocks.0.proj.base_layer.bias", {3}, {1, 2, 3}));
    const auto bias_dir = write("biased", biased, R"({"r":2,"lora_alpha":2,"bias":"all","modules_to_save":["head"]})");
    const auto with_bias = assets::make_weight_adapter_source(base, bind(bias_dir));
    require(with_bias->require_f32("blocks.0.proj.bias") == std::vector<float>({1, 2, 3}),
            "base_layer.bias did not replace the bias");
    require(with_bias->require_f32("blocks.0.proj.weight") == merged->require_f32("blocks.0.proj.weight"),
            "bias replacement changed the LoRA merge");
    auto wrapped_tensors = factors();
    wrapped_tensors.push_back(tensor("base_model.model.blocks.0.proj.base_layer.weight", {3, 4}, std::vector<float>(12, 2.0F)));
    const auto wrapped_weight = write("wrapped_weight", wrapped_tensors, R"({"r":2,"lora_alpha":2})");
    require(assets::read_weight_adapter(wrapped_weight).replacements.count("blocks.0.proj.weight") == 1,
            "base_layer.weight did not name the weight");

    // Only a PEFT adapter has base_layer names to unwrap: native and replacement-only
    // adapters keep the names they have.
    assets::WeightAdapterBindings native_bindings;
    for (const auto & info : base->tensors()) native_bindings.add(info.name, info.name);
    native_bindings.add("blocks.0.proj.base_layer.weight", "blocks.0.proj.weight");
    const auto native_dir = root / "native_base_layer";
    std::filesystem::create_directories(native_dir);
    for (const bool with_factors : {true, false}) {
        std::vector<io::SafeTensorWriteEntry> native_tensors;
        if (with_factors) {
            native_tensors.push_back(tensor("blocks.0.proj.lora_A", {2, 4}, a));
            native_tensors.push_back(tensor("blocks.0.proj.lora_B", {3, 2}, b));
        }
        native_tensors.push_back(tensor("blocks.0.proj.base_layer.weight", {3, 4}, std::vector<float>(12, 2.0F)));
        const auto native_file = native_dir / (with_factors ? "with_factors.safetensors" : "replacement_only.safetensors");
        io::write_safetensors_file(native_file, native_tensors);
        auto read_native = assets::read_weight_adapter(native_file);
        require(read_native.replacements.count("blocks.0.proj.base_layer.weight") == 1 &&
                read_native.replacements.count("blocks.0.proj.weight") == 0, "a native adapter lost its base_layer name");
        const auto bound = assets::bind_weight_adapter(*base, std::move(read_native), native_bindings,
                                                        assets::WeightMergeMode::DeltaF32);
        require(assets::make_weight_adapter_source(base, bound)->require_f32("blocks.0.proj.weight") ==
                std::vector<float>(12, 2.0F), "a native base_layer replacement did not bind");
    }

    // PEFT's wrapper layout of a saved module, as written next to bias="all": the plain
    // tensor, its modules_to_save.<adapter> copy, and the frozen original_module copy.
    auto three = saved();
    three.push_back(tensor("base_model.model.head.modules_to_save.default.w.bias", {1}, {9}));
    three.push_back(int8_tensor("base_model.model.head.modules_to_save.default.codes", codes));
    three.push_back(tensor("base_model.model.head.original_module.w.bias", {1}, {3}));
    three.push_back(tensor("base_model.model.head.original_module.w.weight", {1, 2}, {1, 2}));
    const auto three_dir = write("three_copies", three);
    const auto three_read = assets::read_weight_adapter(three_dir, complete);
    require(three_read.replacements.size() == read.replacements.size() &&
            three_read.expected_tables.size() == read.expected_tables.size(),
            "wrapper copies must load as one replacement set");
    require(three_read.replacements.at("head.w.bias").values == std::vector<float>({9}), "wrapper copy changed the bias");
    require(assets::make_weight_adapter_source(base, bind(three_dir, complete))->require_f32("head.w.bias") ==
            std::vector<float>({9}), "three-copy layout was not applied");
    auto wrapped_only = saved();
    wrapped_only.erase(wrapped_only.begin() + 3);  // plain head.w.bias
    wrapped_only.erase(wrapped_only.begin() + 3);  // plain head.codes
    wrapped_only.push_back(tensor("base_model.model.head.modules_to_save.default.w.bias", {1}, {9}));
    wrapped_only.push_back(int8_tensor("base_model.model.head.modules_to_save.default.codes", codes));
    const auto wrapped_read = assets::read_weight_adapter(write("wrapped_only", wrapped_only), complete);
    require(wrapped_read.replacements.at("head.w.bias").values == std::vector<float>({9}) &&
            wrapped_read.expected_tables.count("head.codes") == 1, "a wrapped-only copy was not read");
    auto unequal = saved();
    unequal.push_back(tensor("base_model.model.head.modules_to_save.default.w.bias", {1}, {10}));
    rejects_with([&] { assets::read_weight_adapter(write("unequal_copies", unequal), complete); },
                 "different copies of head.w.bias", "unequal plain and wrapped copies");
    auto unequal_table = saved();
    unequal_table.push_back(int8_tensor("base_model.model.head.modules_to_save.default.codes", {0, 1, 1, 0}));
    rejects_with([&] { assets::read_weight_adapter(write("unequal_tables", unequal_table), complete); },
                 "different copies of head.codes", "unequal integer copies");

    // PEFT matches modules_to_save by module name, so a nested module counts.
    const auto nested_path = root / "nested_base.safetensors";
    io::write_safetensors_file(nested_path, {
        tensor("model.head.w.weight", {1, 2}, {1, 2}),
        int8_tensor("model.head.codes", codes),
        tensor("model.head.null_speaker", {2}, {4, 4}),
        tensor("model.other.weight", {1, 2}, {1, 1}),
    });
    const auto nested_base = assets::open_tensor_source(nested_path);
    assets::WeightAdapterBindings nested_bindings;
    for (const auto & info : nested_base->tensors()) nested_bindings.add(info.name, info.name);
    const auto nested_tensors = [&] {
        return std::vector<io::SafeTensorWriteEntry>{
            tensor("base_model.model.model.head.w.weight", {1, 2}, {7, 8}),
            int8_tensor("base_model.model.model.head.codes", codes),
            tensor("base_model.model.model.head.null_speaker", {2}, {5, 6}),
        };
    };
    const auto nested_dir = write("nested", nested_tensors());
    const auto nested = assets::read_weight_adapter(nested_dir, complete);
    require(nested.replacements.count("model.head.null_speaker") == 1 && nested.expected_tables.count("model.head.codes") == 1,
            "a nested saved module was not matched");
    const auto nested_bound = assets::bind_weight_adapter(*nested_base, nested, nested_bindings,
                                                          assets::WeightMergeMode::DeltaF32);
    require(assets::make_weight_adapter_source(nested_base, nested_bound)->require_f32("model.head.null_speaker") ==
            std::vector<float>({5, 6}), "nested saved module was not replaced");
    auto nested_incomplete = nested_tensors();
    nested_incomplete.pop_back();
    rejects_with([&] {
        assets::bind_weight_adapter(*nested_base, assets::read_weight_adapter(write("nested_incomplete", nested_incomplete), complete),
                                    nested_bindings, assets::WeightMergeMode::DeltaF32);
    }, "does not provide model.head.null_speaker", "incomplete nested saved module");
    // PEFT matches an entry by string suffix of the module name, with no boundary.
    auto suffix = nested_tensors();
    suffix.push_back(tensor("base_model.model.model.subhead.scale", {1}, {1}));
    require(assets::read_weight_adapter(write("suffix", suffix)).replacements.count("model.subhead.scale") == 1,
            "an entry must match a module whose name ends with it");
    auto not_suffix = nested_tensors();
    not_suffix.push_back(tensor("base_model.model.model.headroom.scale", {1}, {1}));
    rejects_with([&] { assets::read_weight_adapter(write("not_suffix", not_suffix)); },
                 "unsupported adapter tensor", "a module name that only starts with the entry");

    // Entry "predictor" saves "duration_predictor"; completeness uses the same rule.
    const auto suffix_base_path = root / "suffix_base.safetensors";
    io::write_safetensors_file(suffix_base_path, {
        tensor("duration_predictor.null_speaker", {2}, {4, 4}),
        tensor("duration_predictor.w.weight", {1, 2}, {1, 2}),
    });
    const auto suffix_base = assets::open_tensor_source(suffix_base_path);
    assets::WeightAdapterBindings suffix_bindings;
    for (const auto & info : suffix_base->tensors()) suffix_bindings.add(info.name, info.name);
    const std::string predictor_config = R"({"r":2,"lora_alpha":2,"modules_to_save":["predictor"]})";
    const auto predictor_dir = write("predictor", {
        tensor("base_model.model.duration_predictor.null_speaker", {2}, {5, 6}),
    }, predictor_config);
    require(assets::read_weight_adapter(predictor_dir, complete).replacements.count("duration_predictor.null_speaker") == 1,
            "entry predictor must save duration_predictor");
    rejects_with([&] {
        assets::bind_weight_adapter(*suffix_base, assets::read_weight_adapter(predictor_dir, complete), suffix_bindings,
                                    assets::WeightMergeMode::DeltaF32);
    }, "does not provide duration_predictor.w.weight", "incomplete module saved by suffix");

    // A parameter directly on a wrapped module drops the adapter name: M.modules_to_save.<leaf>.
    const auto direct_dir = write("direct", {
        tensor("base_model.model.out_proj.modules_to_save.weight", {1, 2}, {7, 8}),
        tensor("base_model.model.out_proj.modules_to_save.bias", {1}, {9}),
        tensor("base_model.model.out_proj.original_module.bias", {1}, {0}),
        tensor("base_model.model.out_proj.bias", {1}, {9}),
        tensor("base_model.model.blk.token_out_proj.modules_to_save.default.x.bias", {1}, {3}),
        tensor("base_model.model.blk.token_out_proj.original_module.x.bias", {1}, {0}),
    }, R"({"r":2,"lora_alpha":2,"modules_to_save":["out_proj"]})");
    const auto direct = assets::read_weight_adapter(direct_dir);
    require(direct.replacements.size() == 3 && direct.replacements.count("out_proj.weight") == 1 &&
            direct.replacements.at("out_proj.bias").values == std::vector<float>({9}) &&
            direct.replacements.count("blk.token_out_proj.x.bias") == 1,
            "a parameter directly on a wrapped module was not read");

    // Formats that never consult adapter_config.json still do not.
    const auto plain = root / "plain";
    std::filesystem::create_directories(plain);
    io::write_safetensors_file(plain / "weights.safetensors", {tensor("head.w.bias", {1}, {5})});
    std::ofstream(plain / "adapter_config.json") << "not json";
    require(assets::read_weight_adapter(plain / "weights.safetensors").replacements.count("head.w.bias") == 1,
            "a replacement-only file must not need a valid adapter_config.json");
}

void run(const std::filesystem::path & root) {
    const auto base_path = root / "base.safetensors";
    const std::vector<float> weights(12, 1.0F);
    io::write_safetensors_file(base_path, {
        tensor("model.layers.0.proj.weight", {3, 4}, weights),
        tensor("model.q.weight", {1, 4}, {1, 1, 1, 1}),
        tensor("model.k.weight", {2, 4}, std::vector<float>(8, 1)),
    });
    const auto base = assets::open_tensor_source(base_path);
    assets::WeightAdapterBindings bindings;
    bindings.add("layers.0.proj", "model.layers.0.proj.weight");
    bindings.add("qkv", std::vector<assets::WeightAdapterTarget>{
        {"model.q.weight", 0, 1}, {"model.k.weight", 1, 2}});
    const std::vector<float> a{1, 2, 3, 4, -2, -1, 0, 1};
    const std::vector<float> b{1, 0, 0, 1, 1, 1};
    const auto native_path = root / "native.safetensors";
    const auto comfy_path = root / "comfy.safetensors";
    io::write_safetensors_file(native_path, {
        tensor("layers.0.proj.lora_A", {2, 4}, a),
        tensor("layers.0.proj.lora_B", {3, 2}, b),
    });
    io::write_safetensors_file(comfy_path, {
        tensor("lora_unet_layers_0_proj.lora_down.weight", {2, 4}, a),
        tensor("lora_unet_layers_0_proj.lora_up.weight", {3, 2}, b),
        tensor("lora_unet_layers_0_proj.alpha", {}, {2}),
    });
    const auto materialize = [&](const std::filesystem::path & path,
                                 assets::WeightAdapterReadOptions options = {}) {
        return assets::make_weight_adapter_source(base, assets::bind_weight_adapter(
            *base, assets::read_weight_adapter(path, options), bindings, assets::WeightMergeMode::DeltaF32));
    };
    const auto native = materialize(native_path)->require_f32("model.layers.0.proj.weight");
    require(native == materialize(comfy_path)->require_f32("model.layers.0.proj.weight"),
            "ComfyUI alpha/r mapping differs from native A/B");
    assets::WeightAdapterReadOptions embedded_scale;
    embedded_scale.require_scaling_metadata = true;
    require(native == materialize(comfy_path, embedded_scale)->require_f32("model.layers.0.proj.weight"),
            "per-tensor alpha must not require a PEFT config file");
    require(native == std::vector<float>({2, 3, 4, 5, -1, 0, 1, 2, 0, 2, 4, 6}), "LoRA merge math differs");

    const auto peft_dir = root / "peft";
    std::filesystem::create_directories(peft_dir);
    io::write_safetensors_file(peft_dir / "adapter_model.safetensors", {
        tensor("base_model.model.layers.0.proj.lora_A.weight", {2, 4}, a),
        tensor("base_model.model.layers.0.proj.lora_B.weight", {3, 2}, b),
    });
    std::ofstream(peft_dir / "adapter_config.json") << R"({"r":2,"lora_alpha":2,"use_rslora":false})";
    require(native == materialize(peft_dir)->require_f32("model.layers.0.proj.weight"), "PEFT import differs");
    std::ofstream(peft_dir / "adapter_config.json") << R"({"r":2,"lora_alpha":2,"use_rslora":true})";
    const auto rs = assets::read_weight_adapter(peft_dir);
    require(std::abs(rs.updates.begin()->second.scale - std::sqrt(2.0F)) < 1e-6F, "rsLoRA scale differs");
    assets::WeightAdapterReadOptions scale;
    scale.strength = 0.5F;
    scale.scale_override = 3.0F;
    require(assets::read_weight_adapter(peft_dir, scale).updates.begin()->second.scale == 1.5F,
            "explicit scale was multiplied by metadata twice");

    const auto fused = root / "fused.safetensors";
    io::write_safetensors_file(fused, {
        tensor("qkv.lora_down.weight", {2, 4}, a),
        tensor("qkv.lora_up.weight", {3, 2}, b),
    });
    const auto split = materialize(fused);
    require(split->require_f32("model.q.weight") == std::vector<float>({2, 3, 4, 5}), "fused Q slice differs");
    require(split->require_f32("model.k.weight") == std::vector<float>({-1, 0, 1, 2, 0, 2, 4, 6}), "fused K slice differs");

    const auto kron_path = root / "kron.safetensors";
    io::write_safetensors_file(kron_path, {
        tensor("lycoris_layers_0_proj.lokr_w1", {3, 2}, {1, 2, 3, 4, 5, 6}),
        tensor("lycoris_layers_0_proj.lokr_w2", {1, 2}, {-1, 0.5F}),
        tensor("lycoris_layers_0_proj.alpha", {}, {100}),
    });
    const auto kron = materialize(kron_path)->require_f32("model.layers.0.proj.weight");
    require(kron == std::vector<float>({0, 1.5F, -1, 2, -2, 2.5F, -3, 3, -4, 3.5F, -5, 4}),
            "full-matrix LoKr shape, scaling, or Kronecker order differs");
    io::write_safetensors_file(kron_path, {
        tensor("layers.0.proj.lokr_w1_a", {3, 1}, {1, 3, 5}),
        tensor("layers.0.proj.lokr_w1_b", {1, 2}, {1, 2}),
        tensor("layers.0.proj.lokr_w2", {1, 2}, {-1, 0.5F}),
        tensor("layers.0.proj.alpha", {}, {0.5F}),
    });
    const auto decomposed = materialize(kron_path)->require_f32("model.layers.0.proj.weight");
    require(decomposed == std::vector<float>({0.5F, 1.25F, 0, 1.5F, -0.5F, 1.75F, -2, 2.5F, -1.5F, 2.25F, -4, 3.5F}),
            "decomposed LoKr reconstruction differs");

    scale.strength = 0;
    const auto disabled = materialize(native_path, scale);
    require(disabled->require_f32("model.layers.0.proj.weight") == weights, "zero adapter changed weights");
    require(base->require_f32("model.layers.0.proj.weight") == weights, "base tensor was modified");
    require(assets::make_weight_adapter_source(base, {}).get() == base.get(), "empty plan is not identity");
    rejects([&] { bindings.add("layers_0_proj", "model.q.weight"); }, "ambiguous bindings accepted");
    assets::WeightAdapterBindings missing;
    rejects([&] { assets::bind_weight_adapter(*base, assets::read_weight_adapter(native_path), missing,
        assets::WeightMergeMode::DeltaF32); }, "unbound target accepted");
    const auto bad_path = root / "bad.safetensors";
    io::write_safetensors_file(bad_path, {tensor("layers.0.proj.lora_A", {2, 4}, a)});
    rejects([&] { assets::read_weight_adapter(bad_path); }, "unpaired adapter accepted");
    io::write_safetensors_file(bad_path, {tensor("layers.0.proj.dora_scale", {1}, {1})});
    rejects([&] { assets::read_weight_adapter(bad_path); }, "unsupported DoRA silently ignored");
    assets::WeightAdapterReadOptions needs_scale;
    needs_scale.require_scaling_metadata = true;
    rejects([&] { assets::read_weight_adapter(native_path, needs_scale); }, "required scale metadata ignored");
    std::ofstream(peft_dir / "adapter_config.json") << R"({"r":3,"lora_alpha":2})";
    rejects([&] { assets::read_weight_adapter(peft_dir); }, "incorrect configured rank accepted");

    io::write_safetensors_file(peft_dir / "native.safetensors", {
        tensor("layers.0.proj.lora_A", {7, 4}, std::vector<float>(28, 1)),
        tensor("layers.0.proj.lora_B", {3, 7}, std::vector<float>(21, 1)),
    });
    assets::WeightAdapterReadOptions native_strength;
    native_strength.strength = 0.1F;
    require(assets::read_weight_adapter(peft_dir / "native.safetensors", native_strength)
        .updates.begin()->second.scale == native_strength.strength,
        "native direct scale was rounded through alpha/r or used adjacent PEFT config");
    io::write_safetensors_file(peft_dir / "comfy.safetensors", {
        tensor("layers.0.proj.lora_down.weight", {2, 4}, a),
        tensor("layers.0.proj.lora_up.weight", {3, 2}, b),
        tensor("layers.0.proj.alpha", {}, {2}),
    });
    require(materialize(peft_dir / "comfy.safetensors")->require_f32("model.layers.0.proj.weight") == native,
            "ComfyUI factors used adjacent PEFT rank/alpha metadata");
}
}  // namespace

int main(int argc, char ** argv) {
    const auto root = std::filesystem::temp_directory_path() / "audiocpp_weight_adapter_test";
    try {
        debug::configure_logging({argc > 1 && std::string(argv[1]) == "--log", std::nullopt});
        std::filesystem::create_directories(root);
        run(root);
        run_saved_modules(root);
        std::filesystem::remove_all(root);
        std::cout << "weight_adapter_test passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::filesystem::remove_all(root);
        std::cerr << e.what() << '\n';
        return 1;
    }
}
