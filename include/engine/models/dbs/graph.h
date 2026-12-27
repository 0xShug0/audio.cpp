#pragma once
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/core/constant_tensor_cache.h"
#include "engine/models/dbs/assets.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/models/dbs/lstm_cudnn.h"
#include <unordered_map>

namespace engine::models::dbs {
// Checkpoint binding and composite graph operations shared by both backbones.
class GraphBuilder {
public:
    struct Projection {
        modules::Conv1dConfig config;
        modules::Conv1dWeights weights;
    };
    using PointwiseWeights = std::unordered_map<std::string, Projection>;
    GraphBuilder(core::PreparedGraph & owner, const std::unordered_map<std::string, core::TensorValue> & weights,
                 const PointwiseWeights & direct, const Assets & assets, bool cudnn_lstm, core::ConstantTensorCache * constants = nullptr)
        : ctx(owner.build_context()), g(ctx.ggml), weights(weights), direct(direct), assets(assets), constants(constants), owner(owner),
          cudnn_lstm(cudnn_lstm) {}
    ggml_tensor * weight(const std::string & name) const;
    ggml_tensor * permute(ggml_tensor * x, int a, int b, int c, int d = 3) const;
    ggml_tensor * slice(ggml_tensor * x, int axis, int64_t start, int64_t count) const;
    ggml_tensor * pointwise(ggml_tensor * x, const std::string & name, bool bias = true) const;
    ggml_tensor * conv1(ggml_tensor * x, const std::string & name, int stride = 1, int groups = 1) const;
    ggml_tensor * conv2(ggml_tensor * x, const std::string & name, int stride = 1) const;
    ggml_tensor * group_norm(ggml_tensor * x, const std::string & name, float eps, bool image = false) const;
    ggml_tensor * channel_norm(ggml_tensor * x, const std::string & name, bool attention = false) const;
    ggml_tensor * prelu(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * bilstm(ggml_tensor * x, const std::string & name, bool last_only = false,
                        LstmAlgorithm algorithm = LstmAlgorithm::SmallHidden) const;
    ggml_tensor * token_features(ggml_tensor * spec, const std::string & name, bool tiger) const;
    ggml_tensor * routing_vectors(ggml_tensor * spec, ggml_tensor * energy, const Config & config,
                                  size_t region) const;
    ggml_tensor * separate_bsrnn(ggml_tensor * x, const Config & config, ggml_tensor * mask) const;
    ggml_tensor * separate_tiger(ggml_tensor * x, const Config & config, ggml_tensor * mask) const;
    ggml_tensor * decode_masks(ggml_tensor * x, const std::string & prefix, bool tiger) const;
    core::ModuleBuildContext & ctx;
    ggml_context * g;
private:
    ggml_tensor * uconv(ggml_tensor * x, const std::string & name, int64_t depth) const;
    ggml_tensor * injection(ggml_tensor * local, ggml_tensor * global, const std::string & name) const;
    ggml_tensor * attention(ggml_tensor * x, const std::string & name) const;
    const std::unordered_map<std::string, core::TensorValue> & weights;
    const PointwiseWeights & direct;
    const Assets & assets;
    core::ConstantTensorCache * constants;
    core::PreparedGraph & owner;
    bool cudnn_lstm;
    mutable std::unordered_map<std::string, ggml_tensor *> pool_weights;
};
}
