#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/norm_modules.h"

#include <array>
#include <map>

namespace engine::community_models::beat_this {

struct ModelAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    int width;
};

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path);

class Network {
public:
    Network(const ModelAssets & model, const core::ExecutionContext & execution);
    std::vector<float> predict(const std::vector<float> & mel);

private:
    using Tensor = ggml_tensor *;
    struct Convolution {
        modules::Conv2dWeights weights;
        modules::ChannelAffineWeights norm;
    };
    struct Block {
        modules::NormWeights attention_norm;
        modules::LinearWeights qkv, gates, output;
        modules::NormWeights ff_norm;
        modules::FeedForwardWeights ff;
    };

    void build(int frames);
    Tensor block(Tensor x, const Block & layer);
    Tensor linear(Tensor x, const modules::LinearWeights & weights);
    Tensor norm(Tensor x, const modules::NormWeights & weights);
    core::TensorValue affine(const core::TensorValue & x, const modules::ChannelAffineWeights & weights);
    Tensor convolution(Tensor x, const Convolution & layer);

    core::BackendWeightStore store_;
    core::PreparedGraph graph_;
    modules::ChannelAffineWeights input_norm_;
    Convolution stem_;
    std::array<Convolution, 3> convolutions_;
    modules::NormWeights output_norm_;
    std::array<Block, 3> frequency_, time_;
    std::array<Block, 6> layers_;
    modules::LinearWeights frontend_, head_;
    std::map<int, Tensor> positions_;
    ggml_context * ctx_ = nullptr;
    Tensor input_ = nullptr;
    Tensor output_ = nullptr;
    int frames_ = 0;
};

}
