#pragma once

#include "engine/framework/moe_engine/moe_engine.h"

#include <set>
#include <string>

namespace engine::models::zonos3 {

inline moe::LayerSpec expert_layer(const std::string & prefix, int64_t experts, int64_t selected,
                                   int64_t hidden, int64_t latent, std::set<std::string> & consumed) {
    moe::LayerSpec layer;
    auto & routing = layer.math.routing;
    routing.experts = experts;
    routing.selected = selected;
    routing.scoring = moe::Scoring::SelectedSoftmax;
    routing.normalization = moe::Normalization::None;
    routing.precision = GGML_PREC_F32;

    const auto add_bank = [&](const char * suffix, moe::ProjectionRole role, int64_t out, int64_t in) {
        const auto name = prefix + suffix;
        consumed.insert(name);
        layer.bindings.experts.push_back({name, name, {experts, out, in}, assets::TensorStorageType::Native, role});
    };
    add_bank("ffn_up_exps.weight", moe::ProjectionRole::Up, hidden, latent);
    add_bank("ffn_gate_exps.weight", moe::ProjectionRole::Gate, hidden, latent);
    add_bank("ffn_down_exps.weight", moe::ProjectionRole::Down, latent, hidden);
    return layer;
}

}  // namespace engine::models::zonos3
