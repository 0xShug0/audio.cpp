#include "engine/framework/assets/weight_adapter.h"

#include "engine/framework/io/filesystem.h"
#include "engine/framework/io/json.h"
#include "engine/framework/io/text.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <regex>
#include <set>
#include <stdexcept>

namespace engine::assets {
namespace {
namespace json = engine::io::json;

bool ends_with(const std::string & name, std::string_view suffix) {
    return name.size() >= suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string target_name(std::string name) {
    for (const auto prefix : {"base_model.model.", "text_encoders.", "lora_unet_", "lora_transformer_", "lycoris_"}) {
        if (name.rfind(prefix, 0) == 0) {
            name.erase(0, std::char_traits<char>::length(prefix));
            break;
        }
    }
    return name;
}

// PEFT names the weight or bias of a layer that carries LoRA factors
// <module>.base_layer.<leaf>.
std::string unwrap_base_layer(std::string name) {
    for (const auto leaf : {".weight", ".bias"}) {
        const std::string wrapped = std::string(".base_layer") + leaf;
        if (ends_with(name, wrapped)) {
            name.replace(name.size() - wrapped.size(), wrapped.size(), leaf);
            break;
        }
    }
    return name;
}

bool is_integer_dtype(const std::string & dtype) {
    const auto lower = io::lowercase_ascii(dtype);
    if (lower == "bool") return true;
    // Safetensors spells integers I8..I64 and U8..U64; GGUF reuses those names.
    return lower.size() > 1 && (lower[0] == 'i' || lower[0] == 'u') &&
        std::isdigit(static_cast<unsigned char>(lower[1]));
}

// PEFT matches a modules_to_save entry by string suffix of the module name, with no
// boundary: entry "predictor" saves "duration_predictor".
bool is_saved_module(const std::string & module_name, const std::vector<std::string> & modules) {
    return std::any_of(modules.begin(), modules.end(), [&](const std::string & module) {
        return !module.empty() && ends_with(module_name, module);
    });
}

// A tensor belongs to a saved module when a prefix of its name that ends before a
// '.' is one.
bool under_module(const std::string & name, const std::vector<std::string> & modules) {
    for (size_t dot = name.find('.'); dot != std::string::npos; dot = name.find('.', dot + 1)) {
        if (is_saved_module(name.substr(0, dot), modules)) return true;
    }
    return false;
}

// Where a tensor of a saved module lands. PEFT wraps a saved module M: the adapter
// holds M.modules_to_save.<adapter>.<rest> (the adapter name is dropped when it is
// the second-to-last part, so a parameter directly on M is M.modules_to_save.<leaf>)
// next to the plain M.<rest>, and M.original_module.<rest>, the frozen copy of M.
struct SavedPlacement {
    enum class Kind { Plain, Wrapped, Original } kind = Kind::Plain;
    std::string name;
};

std::optional<SavedPlacement> saved_placement(const std::string & name, const std::vector<std::string> & modules) {
    for (const std::string_view marker : {".modules_to_save.", ".original_module."}) {
        for (size_t at = name.find(marker); at != std::string::npos; at = name.find(marker, at + 1)) {
            const auto module_name = name.substr(0, at);
            if (!is_saved_module(module_name, modules)) continue;
            if (marker == ".original_module.") return SavedPlacement{SavedPlacement::Kind::Original, {}};
            auto rest = name.substr(at + marker.size());
            if (const auto dot = rest.find('.'); dot != std::string::npos) rest.erase(0, dot + 1);
            return SavedPlacement{SavedPlacement::Kind::Wrapped, module_name + "." + rest};
        }
    }
    if (under_module(name, modules)) return SavedPlacement{SavedPlacement::Kind::Plain, name};
    return std::nullopt;
}

enum class FactorFormat { Native, Peft, Comfy, LoKr };

struct FactorNames {
    std::map<std::string, std::string> tensors;
    std::optional<FactorFormat> format;
};

float scalar(const TensorSource & source, const std::string & name) {
    const auto values = source.require_f32(name);
    if (values.size() != 1 || !std::isfinite(values.front())) {
        throw std::runtime_error("adapter scalar must have one finite value: " + name);
    }
    return values.front();
}

float pattern_value(const json::Value & config, const std::string & field,
                    const std::string & target, float fallback) {
    const auto * pattern = config.find(field);
    if (pattern == nullptr) return fallback;
    std::optional<float> matched;
    for (const auto & [key, value] : pattern->as_object()) {
        if (!std::regex_match(target, std::regex("(.*\\.)?(" + key + ")"))) continue;
        if (matched && *matched != value.as_f32()) {
            throw std::runtime_error("ambiguous adapter " + field + " for " + target);
        }
        matched = value.as_f32();
    }
    return matched.value_or(fallback);
}

struct Matrix {
    std::vector<float> values;
    int64_t rows;
    int64_t cols;
};

Matrix read_matrix(const TensorSource & source, const std::string & name) {
    const auto shape = source.require_metadata(name).shape;
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
        throw std::runtime_error("adapter factor must be a non-empty matrix: " + name);
    }
    return {source.require_f32(name, shape), shape[0], shape[1]};
}

Matrix kronecker_factor(const TensorSource & source, const FactorNames & names,
                        const std::string & key, int64_t & rank) {
    const auto full = names.tensors.find(key);
    const auto a = names.tensors.find(key + "_a");
    const auto b = names.tensors.find(key + "_b");
    if (full != names.tensors.end()) {
        if (a != names.tensors.end() || b != names.tensors.end()) {
            throw std::runtime_error("adapter supplies full and decomposed " + key);
        }
        return read_matrix(source, full->second);
    }
    if (a == names.tensors.end() || b == names.tensors.end()) {
        throw std::runtime_error("adapter is missing LoKr factor " + key);
    }
    const auto left = read_matrix(source, a->second);
    const auto right = read_matrix(source, b->second);
    if (left.cols != right.rows || (rank != 0 && rank != left.cols)) {
        throw std::runtime_error("adapter LoKr factor rank mismatch: " + key);
    }
    rank = left.cols;
    Matrix result{std::vector<float>(static_cast<size_t>(left.rows * right.cols), 0.0F), left.rows, right.cols};
    for (int64_t o = 0; o < result.rows; ++o) {
        for (int64_t k = 0; k < left.cols; ++k) {
            for (int64_t i = 0; i < result.cols; ++i) {
                result.values[o * result.cols + i] += left.values[o * left.cols + k] * right.values[k * right.cols + i];
            }
        }
    }
    return result;
}

float update_scale(const TensorSource & source, const FactorNames & names,
                   const json::Value & config, const std::string & target,
                   int64_t rank, const WeightAdapterReadOptions & options) {
    if (options.scale_override) return options.strength * *options.scale_override;
    // Full-matrix LoKr stores the complete Kronecker factors; no rank divisor.
    if (rank == 0) return options.strength;
    const float configured_rank = pattern_value(config, "rank_pattern", target,
        json::optional_f32(config, "r", static_cast<float>(rank)));
    if (configured_rank != static_cast<float>(rank)) {
        throw std::runtime_error("adapter configured rank differs from factors: " + target);
    }
    float alpha = pattern_value(config, "alpha_pattern", target,
        json::optional_f32(config, "lora_alpha", static_cast<float>(rank)));
    if (const auto it = names.tensors.find("alpha"); it != names.tensors.end()) alpha = scalar(source, it->second);
    const bool rs = json::optional_bool(config, "use_rslora", false);
    const float coefficient = alpha / (rs ? std::sqrt(static_cast<float>(rank)) : static_cast<float>(rank));
    const float scale = options.strength * coefficient;
    if (!std::isfinite(scale)) throw std::runtime_error("adapter scale is not finite: " + target);
    return scale;
}
}  // namespace

WeightAdapter read_weight_adapter(const std::filesystem::path & path, const WeightAdapterReadOptions & options) {
    if (!std::isfinite(options.strength) || (options.scale_override && !std::isfinite(*options.scale_override))) {
        throw std::runtime_error("adapter strength and scale must be finite");
    }
    auto file = path;
    if (io::is_existing_directory(path)) {
        const auto resolved = find_tensor_file(path, "adapter_model");
        if (!resolved) throw std::runtime_error("missing adapter_model checkpoint in " + path.string());
        file = *resolved;
    }
    const auto config_path = file.parent_path() / "adapter_config.json";
    const bool has_config = io::is_existing_file(config_path);
    const auto source = open_tensor_source(file);
    std::map<std::string, FactorNames> groups;
    WeightAdapter result;
    std::vector<TensorMetadata> others;
    struct Suffix {
        std::string_view suffix;
        std::string_view part;
        std::optional<FactorFormat> format;
    };
    const Suffix suffixes[] = {
        {".lora_A.weight", "a", FactorFormat::Peft}, {".lora_B.weight", "b", FactorFormat::Peft},
        {".lora_A.default.weight", "a", FactorFormat::Peft}, {".lora_B.default.weight", "b", FactorFormat::Peft},
        {".lora_A", "a", FactorFormat::Native}, {".lora_B", "b", FactorFormat::Native},
        {".lora_down.weight", "a", FactorFormat::Comfy}, {".lora_up.weight", "b", FactorFormat::Comfy},
        {".lokr_w1", "w1", FactorFormat::LoKr}, {".lokr_w2", "w2", FactorFormat::LoKr},
        {".lokr_w1_a", "w1_a", FactorFormat::LoKr}, {".lokr_w1_b", "w1_b", FactorFormat::LoKr},
        {".lokr_w2_a", "w2_a", FactorFormat::LoKr}, {".lokr_w2_b", "w2_b", FactorFormat::LoKr},
        {".alpha", "alpha", std::nullopt},
    };
    for (const auto & tensor : source->tensors()) {
        bool factor = false;
        for (const auto & [suffix, part, format] : suffixes) {
            if (!ends_with(tensor.name, suffix)) continue;
            const auto target = target_name(tensor.name.substr(0, tensor.name.size() - suffix.size()));
            auto & group = groups[target];
            if (format && group.format && format != group.format) {
                throw std::runtime_error("mixed adapter formats for " + target);
            }
            if (format) group.format = format;
            if (!group.tensors.emplace(std::string(part), tensor.name).second) {
                throw std::runtime_error("duplicate adapter factor: " + tensor.name);
            }
            factor = true;
            break;
        }
        if (!factor) others.push_back(tensor);
    }
    // Only a PEFT adapter, a tensor no other format can explain, or PEFT's wrapper names consult the config.
    const bool needs_config = std::any_of(groups.begin(), groups.end(), [](const auto & entry) {
        return entry.second.format == FactorFormat::Peft;
    }) || std::any_of(others.begin(), others.end(), [](const TensorMetadata & tensor) {
        return (!ends_with(tensor.name, ".weight") && !ends_with(tensor.name, ".bias")) ||
            tensor.name.find(".modules_to_save.") != std::string::npos ||
            tensor.name.find(".original_module.") != std::string::npos;
    });
    const auto empty_config = json::Value::make_object({});
    const auto peft_config = needs_config && has_config ? json::parse_file(config_path) : empty_config;
    if (json::optional_bool(peft_config, "use_dora", false)) {
        throw std::runtime_error("DoRA adapters are not supported");
    }
    if (json::optional_bool(peft_config, "fan_in_fan_out", false) ||
        json::optional_bool(peft_config, "use_qalora", false) ||
        json::optional_bool(peft_config, "lora_bias", false)) {
        throw std::runtime_error("adapter requires unsupported transposed, QALoRA, or bias updates");
    }
    std::vector<std::string> saved_modules;
    if (const auto * modules = peft_config.find("modules_to_save"); modules != nullptr && !modules->is_null()) {
        for (const auto & module : modules->as_array()) saved_modules.push_back(module.as_string());
    }
    if (options.require_complete_saved_modules) result.saved_modules = saved_modules;
    // A saved module is a replacement (floating point) or an expected table (integer).
    // A copy under PEFT's wrapper, <module>.modules_to_save.<adapter>.<rest>, names
    // <module>.<rest> and must equal the plain tensor when both are present.
    const auto add_saved = [&](const std::string & name, const TensorMetadata & tensor, bool wrapped_copy) {
        if (is_integer_dtype(tensor.dtype)) {
            ExpectedWeightTable table{tensor.dtype, tensor.shape, source->require_tensor_data(tensor.name).bytes};
            const auto [it, inserted] = result.expected_tables.emplace(name, table);
            if (!inserted && !(wrapped_copy && it->second.dtype == table.dtype && it->second.shape == table.shape &&
                               it->second.bytes == table.bytes)) {
                throw std::runtime_error(wrapped_copy ? "adapter holds different copies of " + name
                                                      : "duplicate adapter table: " + name);
            }
            return;
        }
        WeightReplacement replacement{tensor.shape, source->require_f32(tensor.name)};
        const auto [it, inserted] = result.replacements.emplace(name, replacement);
        if (!inserted && !(wrapped_copy && it->second.shape == replacement.shape &&
                           it->second.values == replacement.values)) {
            throw std::runtime_error(wrapped_copy ? "adapter holds different copies of " + name
                                                  : "duplicate adapter replacement: " + name);
        }
    };
    std::vector<std::pair<std::string, const TensorMetadata *>> wrapped;
    const bool peft_factors = std::any_of(groups.begin(), groups.end(), [](const auto & entry) {
        return entry.second.format == FactorFormat::Peft;
    });
    for (const auto & tensor : others) {
        auto name = target_name(tensor.name);
        if (peft_factors) name = unwrap_base_layer(std::move(name));
        if (const auto placement = saved_placement(name, saved_modules)) {
            using Kind = SavedPlacement::Kind;
            if (placement->kind == Kind::Wrapped) {
                wrapped.emplace_back(placement->name, &tensor);
            } else if (placement->kind == Kind::Plain) {
                add_saved(name, tensor, false);
            }
            continue;
        }
        if (!ends_with(tensor.name, ".weight") && !ends_with(tensor.name, ".bias")) {
            throw std::runtime_error("unsupported adapter tensor: " + tensor.name);
        }
        if (!result.replacements.emplace(name, WeightReplacement{tensor.shape, source->require_f32(tensor.name)}).second) {
            throw std::runtime_error("duplicate adapter replacement: " + name);
        }
    }
    for (const auto & [name, tensor] : wrapped) add_saved(name, *tensor, true);
    for (const auto & [target, names] : groups) {
        const bool uses_config = names.format == FactorFormat::Peft && has_config;
        const auto & config = uses_config ? peft_config : empty_config;
        const bool full_kronecker = names.tensors.count("w1") != 0 && names.tensors.count("w2") != 0;
        if (options.require_scaling_metadata && !uses_config && !options.scale_override &&
            names.tensors.count("alpha") == 0 && !full_kronecker) {
            throw std::runtime_error("adapter has no scaling metadata for " + target + "; specify its effective scale explicitly");
        }
        WeightUpdate update;
        const auto a = names.tensors.find("a");
        const auto b = names.tensors.find("b");
        if (a != names.tensors.end() || b != names.tensors.end()) {
            if (a == names.tensors.end() || b == names.tensors.end()) {
                throw std::runtime_error("adapter is missing an A/B pair: " + target);
            }
            if (names.tensors.size() != 2 + names.tensors.count("alpha")) {
                throw std::runtime_error("mixed adapter algorithms for " + target);
            }
            auto down = read_matrix(*source, a->second);
            auto up = read_matrix(*source, b->second);
            if (up.cols != down.rows) throw std::runtime_error("adapter A/B rank mismatch: " + target);
            update.scale = update_scale(*source, names, config, target, down.rows, options);
            update.factors = LowRankWeightUpdate{std::move(down.values), std::move(up.values), down.rows, down.cols, up.rows};
        } else {
            int64_t rank = 0;
            auto left = kronecker_factor(*source, names, "w1", rank);
            auto right = kronecker_factor(*source, names, "w2", rank);
            update.scale = update_scale(*source, names, config, target, rank, options);
            update.factors = KroneckerWeightUpdate{std::move(left.values), std::move(right.values),
                left.rows, left.cols, right.rows, right.cols};
        }
        result.updates.emplace(target, std::move(update));
    }
    if (result.updates.empty() && result.replacements.empty()) throw std::runtime_error("adapter has no supported tensors");
    return result;
}

void WeightAdapterBindings::add(std::string name, std::vector<WeightAdapterTarget> targets) {
    if (ends_with(name, ".weight")) name.resize(name.size() - 7);
    const auto insert = [&](const std::string & key) {
        const auto it = targets_.find(key);
        if (it != targets_.end()) {
            const auto & old = it->second;
            bool same = old.size() == targets.size();
            for (size_t i = 0; same && i < old.size(); ++i) {
                same = old[i].tensor == targets[i].tensor && old[i].first_row == targets[i].first_row && old[i].rows == targets[i].rows;
            }
            if (!same) throw std::runtime_error("ambiguous adapter target binding: " + key);
        } else {
            targets_.emplace(key, targets);
        }
    };
    insert(name);
    std::replace(name.begin(), name.end(), '.', '_');
    insert(name);
}

void WeightAdapterBindings::add(std::string name, std::string tensor) {
    add(std::move(name), std::vector<WeightAdapterTarget>{{std::move(tensor), 0, 0}});
}

const std::vector<WeightAdapterTarget> & WeightAdapterBindings::resolve(const std::string & name) const {
    auto key = name;
    if (ends_with(key, ".weight")) key.resize(key.size() - 7);
    const auto it = targets_.find(key);
    if (it == targets_.end()) throw std::runtime_error("adapter target has no model binding: " + name);
    return it->second;
}

WeightAdapter bind_weight_adapter(const TensorSource & base, WeightAdapter adapter,
                                 const WeightAdapterBindings & bindings, WeightMergeMode merge_mode) {
    WeightAdapter result;
    std::set<std::string> checked;
    for (auto & [name, update] : adapter.updates) {
        const auto & targets = bindings.resolve(name);
        if (const auto * low = std::get_if<LowRankWeightUpdate>(&update.factors)) {
            if (targets.size() == 1 && targets[0].first_row == 0 && targets[0].rows == 0) {
                require_tensor_shape(base, targets[0].tensor, {low->out, low->in});
                update.merge_mode = merge_mode;
                if (!result.updates.emplace(targets[0].tensor, std::move(update)).second) {
                    throw std::runtime_error("multiple adapter updates target " + targets[0].tensor);
                }
                continue;
            }
            std::vector<std::pair<int64_t, int64_t>> ranges;
            for (const auto & target : targets) {
                const int64_t rows = target.rows == 0 ? low->out : target.rows;
                if (target.first_row < 0 || rows <= 0 || target.first_row > low->out - rows) {
                    throw std::runtime_error("adapter output slice is invalid: " + name);
                }
                require_tensor_shape(base, target.tensor, {rows, low->in});
                LowRankWeightUpdate sliced{low->a,
                    std::vector<float>(low->b.begin() + target.first_row * low->r,
                                       low->b.begin() + (target.first_row + rows) * low->r),
                    low->r, low->in, rows};
                WeightUpdate bound{std::move(sliced), update.scale, merge_mode};
                if (!result.updates.emplace(target.tensor, std::move(bound)).second) {
                    throw std::runtime_error("multiple adapter updates target " + target.tensor);
                }
                ranges.emplace_back(target.first_row, target.first_row + rows);
            }
            std::sort(ranges.begin(), ranges.end());
            int64_t next = 0;
            for (const auto & range : ranges) {
                if (range.first != next) throw std::runtime_error("adapter output slices overlap or leave a gap: " + name);
                next = range.second;
            }
            if (next != low->out) throw std::runtime_error("adapter output rows were not fully bound: " + name);
        } else {
            const auto & kron = std::get<KroneckerWeightUpdate>(update.factors);
            if (targets.size() != 1 || targets[0].first_row != 0 || targets[0].rows != 0) {
                throw std::runtime_error("sliced LoKr targets are not supported: " + name);
            }
            require_tensor_shape(base, targets[0].tensor,
                {kron.left_rows * kron.right_rows, kron.left_cols * kron.right_cols});
            update.merge_mode = merge_mode;
            if (!result.updates.emplace(targets[0].tensor, std::move(update)).second) {
                throw std::runtime_error("multiple adapter updates target " + targets[0].tensor);
            }
        }
    }
    for (auto & [name, replacement] : adapter.replacements) {
        const auto & targets = bindings.resolve(name);
        if (targets.size() != 1 || targets[0].first_row != 0 || targets[0].rows != 0) {
            throw std::runtime_error("sliced full replacements are not supported: " + name);
        }
        require_tensor_shape(base, targets[0].tensor, replacement.shape);
        if (merge_mode == WeightMergeMode::RoundedBF16Delta) {
            for (auto & value : replacement.values) value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
        }
        if (!result.replacements.emplace(targets[0].tensor, std::move(replacement)).second) {
            throw std::runtime_error("multiple adapter replacements target " + targets[0].tensor);
        }
    }
    for (const auto & [name, table] : adapter.expected_tables) {
        const auto & targets = bindings.resolve(name);
        if (targets.size() != 1 || targets[0].first_row != 0 || targets[0].rows != 0) {
            throw std::runtime_error("sliced adapter tables are not supported: " + name);
        }
        const auto & tensor = targets[0].tensor;
        if (!base.has_tensor(tensor)) throw std::runtime_error("adapter table has no model tensor: " + tensor);
        const auto actual = base.require_tensor_data(tensor);
        if (io::lowercase_ascii(actual.metadata.dtype) != io::lowercase_ascii(table.dtype) || actual.metadata.shape != table.shape ||
            actual.bytes != table.bytes) {
            throw std::runtime_error("adapter table differs from the model's " + tensor);
        }
        checked.insert(tensor);
    }
    // A saved module replaces the whole module: nothing under it may be left to the base.
    for (const auto & module : adapter.saved_modules) {
        for (const auto & tensor : base.tensors()) {
            if (under_module(tensor.name, {module}) && result.replacements.count(tensor.name) == 0 &&
                checked.count(tensor.name) == 0) {
                throw std::runtime_error("adapter does not provide " + tensor.name + " of saved module " + module);
            }
        }
    }
    return result;
}

}  // namespace engine::assets
