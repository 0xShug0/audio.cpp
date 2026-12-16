#include "engine/community_models/voxtream3/codec.h"
#include "engine/framework/audio/conversion.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::community_models::voxtream3 {

CodecRuntime::CodecRuntime(core::ExecutionContext & execution,
    std::shared_ptr<const assets::TensorSource> source, assets::TensorStorageType storage) {
    const auto mimi = assets::make_prefixed_tensor_source(source, "mimi");
    codecs::MimiCodecConfig config;
    config.codebooks = 32;
    codec_ = codecs::MimiCodecComponent::load_from_tensor_source(mimi, config, {},
        execution.backend(), execution.backend_type(), 8 << 20, storage);
    encoder_ = std::make_unique<codecs::MimiEncoderRuntime>(codec_.weights(), config,
        execution.backend(), execution.backend_type(), execution.config().threads, 32 << 20);
    projection_store_ = std::make_shared<core::BackendWeightStore>(execution.backend(),
        execution.backend_type(), "voxtream3.codec.projection", 1 << 20);
    codecs::MimiLatentDecoderWeights weights;
    weights.store = projection_store_;
    for (const auto & layer : codec_.weights()->decoder.transformer_layers) {
        modules::TransformerEncoderBlockWeights block;
        block.norm1 = layer.norm1;
        block.self_attention = layer.self_attn;
        block.layer_scale1 = layer.layer_scale1;
        block.norm2 = layer.norm2;
        block.feed_forward = layer.feed_forward;
        block.layer_scale2 = layer.layer_scale2;
        weights.transformer_layers.push_back(std::move(block));
    }
    // Concatenate the two original projections along their input dimension.
    // This applies semantic_output_proj(semantic) + acoustic_output_proj(latent)
    // through the existing continuous-latent decoder, without an identity matmul.
    const auto semantic = mimi->require_f32("quantizer.rvq_first.output_proj.weight", {512, 256, 1});
    const auto acoustic = mimi->require_f32("quantizer.rvq_rest.output_proj.weight", {512, 256, 1});
    std::vector<float> projection(512 * 512);
    for (size_t row = 0; row < 512; ++row) {
        std::copy_n(semantic.begin() + row * 256, 256, projection.begin() + row * 512);
        std::copy_n(acoustic.begin() + row * 256, 256, projection.begin() + row * 512 + 256);
    }
    weights.quantizer_output_proj_weight = projection_store_->make_from_f32(
        core::TensorShape::from_dims({512, 512, 1}),
        assets::resolve_tensor_storage_type(*mimi, "quantizer.rvq_first.output_proj.weight", storage),
        std::move(projection));
    const auto upsample = mimi->require_f32("upsample.convtr.convtr.convtr.weight", {512, 1, 4});
    if (execution.uses_host_graph_plan()) {
        auto reversed = upsample;
        for (size_t channel = 0; channel < 512; ++channel) {
            std::reverse(reversed.begin() + channel * 4, reversed.begin() + (channel + 1) * 4);
        }
        weights.encoder_upsample_weight = projection_store_->make_f32(
            core::TensorShape::from_dims({512, 1, 1, 4}), reversed);
    } else {
        std::vector<float> dense(512 * 512 * 4, 0);
        for (size_t channel = 0; channel < 512; ++channel) {
            std::copy_n(upsample.begin() + channel * 4, 4, dense.begin() + (channel * 512 + channel) * 4);
        }
        weights.encoder_upsample_weight = projection_store_->make_f32(
            core::TensorShape::from_dims({512, 512, 4}), dense);
    }
    weights.seanet = codec_.weights()->decoder.seanet;
    projection_store_->upload();
    codecs::MimiLatentDecoderConfig decoder;
    decoder.latent_size = 512;
    decoder.hidden_size = 512;
    decoder.num_heads = 8;
    decoder.intermediate_size = 2048;
    decoder.transformer_layers = 8;
    decoder.encoder_upsample_stride = 2;
    decoder.context = 250;
    decoder.stage_strides = {8, 6, 5, 4};
    codecs::MimiLatentDecoderExecutionConfig settings;
    settings.log_prefix = "voxtream3.mimi";
    decoder_ = std::make_unique<codecs::MimiLatentDecoderRuntime>(execution, decoder, std::move(weights), settings);
    const auto normalized = source->require_f32("mog_codebooks", {31, 2048, 256});
    const auto & original = codec_.weights()->quantizer.acoustic_codebooks.front().host_embedding;
    double original_norm = 0, normalized_norm = 0;
    for (size_t i = 0; i < original.size(); ++i) {
        original_norm += static_cast<double>(original[i]) * original[i];
        normalized_norm += static_cast<double>(normalized[i]) * normalized[i];
    }
    acoustic_scale_ = static_cast<float>(std::sqrt(original_norm / normalized_norm));
}

std::vector<int32_t> CodecRuntime::encode_reference(const runtime::AudioBuffer & audio) {
    runtime::AudioBuffer mono{24000, 1,
        audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
            audio.samples, audio.sample_rate, audio.channels, 24000)};
    return encoder_->encode(mono);
}

std::vector<float> CodecRuntime::decode_frame(int32_t semantic_code, const std::vector<float> & acoustic_latent) {
    if (semantic_code < 0 || semantic_code >= 2048 || acoustic_latent.size() != 256) {
        throw std::runtime_error("VoXtream3 codec requires one semantic code and a 256-dimensional acoustic latent");
    }
    const auto & semantic = codec_.weights()->quantizer.semantic_codebooks.front().host_embedding;
    std::vector<float> latent(512);
    std::copy_n(semantic.begin() + static_cast<size_t>(semantic_code) * 256, 256, latent.begin());
    for (size_t i = 0; i < acoustic_latent.size(); ++i) latent[256 + i] = acoustic_latent[i] * acoustic_scale_;
    return decoder_->decode_streaming(latent);
}

void CodecRuntime::reset() {
    encoder_->reset_streaming();
    decoder_->reset_streaming();
}

}  // namespace engine::community_models::voxtream3
