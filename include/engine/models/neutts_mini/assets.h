#pragma once

#include "engine/models/neutts_mini/frontend.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace engine::models::neutts_mini {

class FrameSpace;

struct BackboneWeights {
    core::BackendWeightStore store;
    core::TensorValue embedding;
    modules::LinearWeights frame, projection;
    modules::NormWeights norm;
    struct Block {
        modules::NormWeights before_attention, before_ffn;
        modules::LinearWeights qkv, output;
        modules::FeedForwardWeights ffn;
    };
    std::array<Block, 9> layers;
    std::vector<float> bos, event_matrix, event_bias;
    float gate;
    BackboneWeights(const core::ExecutionContext &, const assets::TensorSource &);
};

struct DecoderInput {
    DecoderInput(core::BackendWeightStore & store, const assets::TensorSource & source);
    core::TensorValue build(core::ModuleBuildContext & ctx, const core::TensorValue & frames) const;

private:
    friend struct DecoderWeights;
    modules::LinearWeights projection;
    core::TensorValue mean, stddev;
};

struct FlowWeights {
    core::BackendWeightStore store;
    modules::TimestepEmbeddingWeights time;
    core::TensorValue times;
    modules::LinearWeights input, condition;
    std::array<modules::AdaLNResidualMLPWeights, 4> blocks;
    modules::FinalAdaLNProjectionWeights output;
    FlowWeights(const core::ExecutionContext &, const assets::TensorSource &);
};

struct DecoderWeights {
    core::BackendWeightStore store;
    DecoderInput latent;
    modules::LinearWeights input, generated_input;
    core::TensorValue up, bias, norm;
    struct Layer {
        core::TensorValue n1, n2, ls1, ls2;
        modules::LinearWeights qkv, output;
        modules::GatedFeedForwardWeights ffn;
    };
    struct Residual {
        modules::Snake1dWeights first, second;
        modules::Conv1dWeights temporal;
        modules::LinearWeights pointwise;
    };
    struct Stage {
        int stride;
        modules::Snake1dWeights activation;
        modules::LinearWeights projection;
        core::TensorValue bias;
        std::array<Residual, 3> residuals;
    };
    std::array<Layer, 2> layers;
    std::array<Stage, 4> stages;
    modules::Conv1dWeights initial, final;
    modules::Snake1dWeights activation;
    DecoderWeights(const core::ExecutionContext &, const assets::TensorSource &, const FrameSpace &);
};

// Mini stores time-major convolution windows as matrices in the GGUF.
struct EncoderWeights {
    core::BackendWeightStore store;
    modules::LinearWeights input, final, downsample;
    struct Stage {
        int stride;
        modules::LinearWeights first, second, down;
    };
    std::array<Stage, 4> stages;
    modules::StreamingTransformerStackWeights transformer;
    EncoderWeights(const core::ExecutionContext &, const assets::TensorSource &);
};

struct VoicePrompt {
    // Each -1 in the event sequence consumes one 512-channel frame.
    std::vector<float> frames;
    std::vector<int32_t> events;

    static VoicePrompt load(const std::filesystem::path & path);
};


struct Speaker {
    std::string language;
    std::string transcript;
    VoicePrompt prompt;
};

struct Model {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> backbone, decoder;
    std::unique_ptr<Vocabulary> vocabulary;
    std::unordered_map<std::string, Speaker> speakers;
    std::unique_ptr<FrameSpace> space;
    ~Model();

    explicit Model(const std::filesystem::path & path);
};

} // namespace engine::models::neutts_mini
