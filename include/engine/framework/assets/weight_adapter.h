#pragma once

#include "engine/framework/assets/tensor_source.h"

#include <map>
#include <unordered_map>
#include <variant>

namespace engine::assets {

enum class WeightMergeMode {
    RankWiseF32,
    DeltaF32,
    RoundedBF16Delta,
};

struct LowRankWeightUpdate {
    std::vector<float> a;
    std::vector<float> b;
    int64_t r = 0;
    int64_t in = 0;
    int64_t out = 0;
};

struct KroneckerWeightUpdate {
    std::vector<float> left;
    std::vector<float> right;
    int64_t left_rows = 0;
    int64_t left_cols = 0;
    int64_t right_rows = 0;
    int64_t right_cols = 0;
};

struct WeightUpdate {
    std::variant<LowRankWeightUpdate, KroneckerWeightUpdate> factors;
    float scale = 1.0F;
    WeightMergeMode merge_mode = WeightMergeMode::DeltaF32;
};

struct WeightReplacement {
    std::vector<int64_t> shape;
    std::vector<float> values;
};

// An integer tensor of a saved module (a vocabulary or code table). It is not
// applied: the base must already hold the same bytes.
struct ExpectedWeightTable {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

struct WeightAdapter {
    std::map<std::string, WeightUpdate> updates;
    std::map<std::string, WeightReplacement> replacements;
    // PEFT modules_to_save entries, recorded when
    // WeightAdapterReadOptions::require_complete_saved_modules is set: bind
    // requires every base tensor of such a module to be replaced or checked.
    std::vector<std::string> saved_modules;
    std::map<std::string, ExpectedWeightTable> expected_tables;
};

struct WeightAdapterReadOptions {
    float strength = 1.0F;
    // Overrides the effective alpha/r coefficient, not the user strength.
    std::optional<float> scale_override;
    bool require_scaling_metadata = false;
    // Makes bind_weight_adapter() fail when a modules_to_save module leaves a base
    // tensor neither replaced nor checked against an expected table.
    bool require_complete_saved_modules = false;
};

// Reads native A/B, PEFT A/B, ComfyUI up/down, and matrix LoKr factors.
// When the PEFT adapter_config.json lists modules_to_save, every tensor of such a
// module replaces its base tensor whatever its name, bare parameters included;
// integer tensors of those modules go to expected_tables instead. As in PEFT, an
// entry matches a module by string suffix of its name ("predictor" saves
// "duration_predictor"). PEFT's wrapper layout is understood:
// "<module>.modules_to_save.<adapter>.<rest>" (or "<module>.modules_to_save.<leaf>"
// for a parameter directly on the module) names "<module>.<rest>" and must equal the
// plain tensor when both are present, and "<module>.original_module.<rest>", the
// frozen copy of the module, is skipped.
// In a PEFT adapter (one with PEFT-format factors), "<module>.base_layer.weight|bias"
// names "<module>.weight|bias"; other formats keep their names.
// Target names remain external until bound to a model. No model names here.
WeightAdapter read_weight_adapter(
    const std::filesystem::path & path, const WeightAdapterReadOptions & options = {});

struct WeightAdapterTarget {
    std::string tensor;
    // Slice of the adapter's output rows, for fused external projections.
    int64_t first_row = 0;
    int64_t rows = 0;
};

class WeightAdapterBindings {
public:
    // Also registers the underscore spelling used by ComfyUI/LyCORIS.
    void add(std::string name, std::vector<WeightAdapterTarget> targets);
    void add(std::string name, std::string tensor);
    const std::vector<WeightAdapterTarget> & resolve(const std::string & name) const;
private:
    std::unordered_map<std::string, std::vector<WeightAdapterTarget>> targets_;
};

// Fails when an expected table differs from the bound base tensor (dtype, shape
// or bytes). When the adapter was read with require_complete_saved_modules, it
// also fails when a saved module leaves a base tensor neither replaced nor
// checked; saved modules are then matched against base tensor names, so the
// bindings of such tensors must keep the adapter's names.
WeightAdapter bind_weight_adapter(
    const TensorSource & base, WeightAdapter adapter,
    const WeightAdapterBindings & bindings, WeightMergeMode merge_mode);

// Merges on host during weight loading, then uses the existing dtype/upload API.
// Inference graphs and base storage stay untouched. Replacements win over updates.
// Optional caching retains one uploaded dtype per adapted weight, never its variants.
std::shared_ptr<const TensorSource> make_weight_adapter_source(
    std::shared_ptr<const TensorSource> base, WeightAdapter adapter,
    std::string log_prefix = "adapter", bool cache_backend_weights = false);

}  // namespace engine::assets
