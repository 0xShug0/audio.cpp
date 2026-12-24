#include "engine/models/sidon/runtime.h"

#include "engine/framework/codecs/dac_autoencoder_runtime.h"

namespace engine::models::sidon {
namespace {
constexpr size_t kContextBytes = 4 * 1024 * 1024;

codecs::DacAutoencoderConfig decoder_config() {
    codecs::DacAutoencoderConfig config;
    config.latent_dim = 1024;
    config.decoder_dim = 1536;
    config.decoder_rates = {8, 5, 4, 3, 2};
    config.output_sample_rate = 48000;
    config.decoder_prefix = "decoder";
    config.decoder_keys = codecs::DacDecoderKeys::NamedStages;
    config.padding = codecs::DacPadding::SymmetricCrop;
    config.reciprocal_snake = true;
    return config;
}

codecs::DacAutoencoderOptions decoder_options(core::BackendType backend) {
    codecs::DacAutoencoderOptions options;
    options.trace_name = "sidon";
    options.pointwise_as_linear = true;
    options.tile_threshold_frames = 2048;
    options.tile_frames = 1024;
    options.tile_overlap_frames = 16;
    if (backend == core::BackendType::Cuda || backend == core::BackendType::Vulkan)
        options.decoder_conv = codecs::DacConvImpl::ImplicitGemm;
    if (backend == core::BackendType::Cuda)
        options.temporal_weight_storage = assets::TensorStorageType::F16;
    return options;
}
}  // namespace

struct SidonRuntime::State {
    codecs::DacAutoencoderRuntime decoder;
    modules::Wav2Vec2BertEncoderComponent wav2vec2bert_encoder;

    State(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & context)
        : decoder(*source, context, decoder_config(), decoder_options(context.backend_type())),
          wav2vec2bert_encoder(modules::Wav2Vec2BertEncoderComponent::load_from_tensor_source(
              source, nullptr, context, kContextBytes, kContextBytes, [] {
                  modules::Wav2Vec2BertEncoderConfig config;
                  config.num_hidden_layers = 8;
                  config.output_hidden_layer = 8;
                  config.apply_semantic_normalization = false;
                  config.mask_padded_frames = false;
                  config.project_relative_keys_first = true;
                  config.pointwise_conv_as_linear = true;
                  return config;
              }())) {}
};

SidonRuntime::SidonRuntime(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & execution)
    : state_(std::make_unique<State>(std::move(source), execution)) {}
SidonRuntime::~SidonRuntime() = default;

modules::Wav2Vec2BertEncoderOutput SidonRuntime::encode(const modules::Wav2Vec2BertEncoderInput & input) {
    state_->wav2vec2bert_encoder.prepare(input.frames);
    return state_->wav2vec2bert_encoder.encode(input);
}

std::vector<float> SidonRuntime::decode(const std::vector<float> & hidden, int64_t frames) {
    return state_->decoder.decode(hidden, frames).samples;
}

}  // namespace engine::models::sidon
