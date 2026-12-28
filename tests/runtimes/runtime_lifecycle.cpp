#include "app/cli/args.h"
#include "lifecycle.h"
#include "engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h"
#include "engine/framework/model_spec/package.h"
#if defined(LIFECYCLE_VOXCPM1)
#include "engine/community_models/voxcpm1/assets.h"
#endif
#if defined(LIFECYCLE_VOXCPM2)
#include "engine/models/voxcpm2/assets.h"
#endif
#if defined(LIFECYCLE_MIRA_TTS)
#include "engine/community_models/mira_tts/assets.h"
#endif
#ifdef LIFECYCLE_PIPER_TTS
#include "engine/community_models/piper_tts/assets.h"
#include "engine/community_models/piper_tts/frontend.h"
#endif
#ifdef LIFECYCLE_INFLECT_V2
#include "engine/community_models/inflect_v2/assets.h"
#include "engine/community_models/inflect_v2/frontend.h"
#endif
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"
#include "engine/framework/conditioners/musicgen_style_conditioner_runtime.h"
#include "engine/framework/conditioners/clap_audio_conditioner_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"
#include "engine/framework/modules/speaker_encoders/campplus_encoder_runtime.h"
#include "engine/framework/audio/reference_audio_frontend.h"
#include "engine/framework/modules/speech_encoders/s3_tokenizer_runtime.h"
#include "engine/framework/modules/vocoders/vocos_vocoder.h"

#include <algorithm>
#include <iostream>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>

#ifdef LIFECYCLE_VIBEVOICE
#include "engine/models/vibevoice/assets.h"
#endif
#ifdef LIFECYCLE_NEUTTS
#include "engine/models/neutts/assets.h"
#include "engine/models/neutts/codec.h"
#endif
#ifdef LIFECYCLE_IRODORI_TTS
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/text_encoders/modernbert_runtime.h"
#include "engine/framework/codecs/semantic_dac_vae_runtime.h"
#include "engine/models/irodori_tts/assets.h"
#endif
#ifdef LIFECYCLE_LONGCAT_AUDIODIT2
#include "engine/framework/codecs/oobleck_audio_vae_runtime.h"
#include "engine/models/longcat_audiodit2/assets.h"
#endif
#ifdef LIFECYCLE_POCKET_TTS_SMALL
#include "engine/framework/codecs/mimi_codec_runtime.h"
#include "engine/models/pocket_tts_small/assets.h"
#endif

namespace {
using minitts::cli::find_arg;

#ifdef LIFECYCLE_NEUTTS
void fsq(const RuntimeLifecycleSuite & suite, const std::string & model, const std::string &) {
    auto & execution = suite.execution;
    const auto assets = engine::models::neutts::load_neutts_assets(model);
    const auto config = engine::models::neutts::make_neutts_fsq_audio_codec_config(assets->codec);
    const auto make = [&] {
        return std::make_unique<engine::codecs::FsqAudioCodecDecoderRuntime>(
            config, assets->codec_weights, execution, 32ull << 20, 32ull << 20,
            engine::assets::TensorStorageType::Native, engine::assets::TensorStorageType::Native);
    };
    const auto encode = [](auto & runtime, const auto & codes) { return runtime.decode_head(codes).values; };
    const auto size = static_cast<size_t>(std::accumulate(config.quantization_levels.begin(), config.quantization_levels.end(), int64_t{1}, std::multiplies<int64_t>()));
    std::vector<int32_t> a(128), b(128);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<int32_t>((i * 997) % size);
        b[i] = static_cast<int32_t>((i * 431 + 17) % size);
    }
    auto c = a;
    c.resize(c.size() / 2);
    auto larger = a;
    larger.insert(larger.end(), c.begin(), c.end());
    suite.run(make, encode, a, b, c, larger, [](auto & runtime) { runtime.release_runtime_graphs(); },
          "FSQ audio codec graph compute failed");
}
#endif

#ifdef LIFECYCLE_IRODORI_TTS
void modernbert(const RuntimeLifecycleSuite & suite, const std::string & model, const std::string &) {
    auto & execution = suite.execution;
    using namespace engine;
    struct Input { std::vector<int32_t> ids; std::vector<uint8_t> mask; };
    const auto assets = models::irodori_tts::load_irodori_tts_assets(model);
    const auto &c = assets->config;
    if (!c.use_pretrained_text_encoder() || c.use_t5gemma2_text_encoder())
        throw std::invalid_argument("supply a ModernBERT checkpoint");
    modules::ModernBertEncoderConfig config;
    config.hidden_size = c.pretrained_text_dim;
    config.layers = c.pretrained_text_layers;
    config.attention_heads = c.pretrained_text_heads;
    config.intermediate_size = c.pretrained_text_intermediate_dim;
    config.vocab_size = c.text_vocab_size;
    config.norm_eps = c.norm_eps;
    config.full_rope_theta = c.pretrained_text_full_rope_theta;
    config.sliding_rope_theta = c.pretrained_text_sliding_rope_theta;
    config.sliding_window = c.pretrained_text_sliding_window;
    for (const auto &kind : c.pretrained_text_layer_types)
        config.layer_attention.push_back(kind == "sliding_attention"
            ? modules::ModernBertAttentionKind::Sliding : modules::ModernBertAttentionKind::Full);
    auto store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
        "modernbert_encoder.weights", 32ull * 1024ull * 1024ull);
    auto encoder = modules::load_modernbert_encoder_weights(*store, *assets->model_weights,
        "pretrained_text_backbone.backbone", config, assets::TensorStorageType::Native);
    store->upload();
    const auto make = [&] {
        return std::make_unique<modules::ModernBertEncoderRuntime>(execution, config,
            modules::ModernBertEncoderRuntimeWeights{store, encoder});
    };
    const auto encode = [&](auto &runtime, const Input &input) {
        const auto output = runtime.encode(input.ids, input.mask);
        if (output.size() != input.ids.size() * static_cast<size_t>(config.hidden_size) ||
            !std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("ModernBERT output shape/nonfinite failure");
        for (size_t row = 0; row < input.mask.size(); ++row)
            if (!input.mask[row])
                for (int64_t channel = 0; channel < config.hidden_size; ++channel)
                    if (output[row * static_cast<size_t>(config.hidden_size) + static_cast<size_t>(channel)] != 0)
                        throw std::runtime_error("ModernBERT masked row is not zero");
        return output;
    };
    // Exceed the local-attention radius so both full and sliding masks matter.
    const size_t length = static_cast<size_t>(config.sliding_window + 17);
    Input a{std::vector<int32_t>(length), std::vector<uint8_t>(length, 1)};
    for (size_t i = 0; i < length; ++i) a.ids[i] = static_cast<int32_t>(i % 100 + 10);
    std::fill(a.mask.end() - 3, a.mask.end(), 0);
    auto b = a;
    std::reverse(b.ids.begin(), b.ids.end());
    Input csmall{{a.ids.begin(), a.ids.begin() + 7}, std::vector<uint8_t>(7, 1)};
    auto larger = a;
    larger.ids.insert(larger.ids.end(), b.ids.begin(), b.ids.end());
    larger.mask.insert(larger.mask.end(), b.mask.begin(), b.mask.end());
    suite.run(make, encode, a, b, csmall, larger, [](auto &runtime) { runtime.release_graphs(); },
          "modernbert_encoder graph execution failed");

    auto fresh = make(), reused = make();
    const auto expected_a = encode(*fresh, a);
    encode(*reused, a);
    auto changed_mask = a;
    for (size_t i = 1; i < length; i += 3) changed_mask.mask[i] = 0;
    if (encode(*reused, changed_mask) != encode(*fresh, changed_mask) || encode(*reused, a) != expected_a)
        throw std::runtime_error("ModernBERT mask-only refill changed output");
    auto all_masked = a;
    std::fill(all_masked.mask.begin(), all_masked.mask.end(), 0);
    encode(*reused, all_masked);
    Input one{{a.ids[0]}, {1}};
    if (encode(*reused, one) != encode(*fresh, one) || encode(*reused, a) != expected_a)
        throw std::runtime_error("ModernBERT singleton return changed output");
    try { reused->encode({-1}); throw std::runtime_error("invalid token accepted"); }
    catch (const std::invalid_argument &) {}
    try { reused->encode(a.ids, {1}); throw std::runtime_error("invalid mask accepted"); }
    catch (const std::invalid_argument &) {}
    if (encode(*reused, a) != expected_a) throw std::runtime_error("invalid-input retry corrupted graph");
    reused->release_graphs(); reused->release_graphs();
    if (encode(*reused, a) != expected_a) throw std::runtime_error("double release corrupted graph");
    std::cout << "mask_only_all_masked_singleton_invalid_retry_double_release exact=1\n";
    // Homogeneous attention layouts must not allocate/write unused mask inputs.
    for (const auto kind : {modules::ModernBertAttentionKind::Full, modules::ModernBertAttentionKind::Sliding}) {
        auto homogeneous = config;
        std::fill(homogeneous.layer_attention.begin(), homogeneous.layer_attention.end(), kind);
        modules::ModernBertEncoderRuntime first(execution, homogeneous, {store, encoder});
        modules::ModernBertEncoderRuntime second(execution, homogeneous, {store, encoder});
        const auto expected = encode(first, a);
        encode(second, b);
        if (encode(second, a) != expected) throw std::runtime_error("ModernBERT homogeneous mask refill failed");
    }
    fresh.reset(); reused.reset();
    auto owned = make();
    encoder = {}; store.reset();
    if (encode(*owned, a) != expected_a) throw std::runtime_error("ModernBERT weight ownership failed");
    std::cout << "full_only_local_only_owned_weights exact=1\n";
}
#endif

#ifdef LIFECYCLE_IRODORI_TTS
void semantic_dac_vae(const RuntimeLifecycleSuite & suite, const std::string & model, const std::string & audio_path) {
    auto & execution = suite.execution;
    const auto assets = engine::models::irodori_tts::load_irodori_tts_assets(model);
    const auto wav = engine::audio::read_wav_f32(std::filesystem::path(audio_path));
    const auto &config = assets->codec;
    const auto hop = static_cast<size_t>(config.hop_length);
    if (wav.channels != 1 || wav.sample_rate != config.sample_rate || wav.samples.size() < 100 * hop)
        throw std::invalid_argument("supply at least four seconds of mono speech at the codec sample rate");
    // A is deliberately unaligned; C is shorter and aligned. B changes every input
    // sample without changing the shape, exercising refills rather than only rebuilds.
    std::vector<float> a(wav.samples.begin(), wav.samples.begin() + 100 * hop - 7);
    auto b = a;
    std::reverse(b.begin(), b.end());
    std::vector<float> c(a.begin(), a.begin() + 40 * hop);
    const auto make = [&] {
        return std::make_unique<engine::codecs::SemanticDacVaeRuntime>(assets->codec_weights, execution, config);
    };
    const auto roundtrip = [&](auto &runtime, const auto &input) {
        int64_t frames = 0;
        auto encoded = runtime.encode(input, frames);
        if (frames != static_cast<int64_t>((input.size() + hop - 1) / hop) ||
            encoded.size() != static_cast<size_t>(frames * config.codebook_dim))
            throw std::runtime_error("Semantic DACVAE encoder shape mismatch");
        const auto audio = runtime.decode(encoded, frames, static_cast<int64_t>(input.size()));
        if (audio.sample_rate != config.sample_rate || audio.channels != 1 || audio.samples.size() != input.size())
            throw std::runtime_error("Semantic DACVAE decoder shape mismatch");
        encoded.insert(encoded.end(), audio.samples.begin(), audio.samples.end());
        if (!std::all_of(encoded.begin(), encoded.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Semantic DACVAE returned nonfinite values");
        return encoded;
    };
    auto larger = a;
    larger.insert(larger.end(), c.begin(), c.end());
    suite.run(make, roundtrip, a, b, c, larger, [](auto &runtime) { runtime.release_runtime_graphs(); },
          "semantic_dacvae.decode graph execution failed");

    // Decode first, then encode: neither phase may invalidate the other's weights/graphs.
    auto fresh = make();
    int64_t frames = 0;
    const auto latent = fresh->encode(a, frames);
    const auto whole = fresh->decode(latent, frames, static_cast<int64_t>(a.size()));
    auto reused = make();
    if (reused->decode(latent, frames, static_cast<int64_t>(a.size())).samples != whole.samples ||
        reused->encode(a, frames) != latent)
        throw std::runtime_error("Semantic DACVAE decoder-first phase transition changed output");
    std::cout << "decoder_first_then_encode exact=1" << std::endl;

    // Fixed graph size, multiple windows with different contents and a partial last
    // contribution. Compare every output against a fresh identically configured runtime.
    const auto configure = [](auto &runtime) {
        runtime.set_encode_chunking(24, 16);
        runtime.set_decode_chunking(24, 16);
    };
    configure(*fresh);
    configure(*reused);
    const auto expected_chunked = roundtrip(*fresh, a);
    if (roundtrip(*reused, a) != expected_chunked)
        throw std::runtime_error("Semantic DACVAE whole-to-chunk transition changed output");
    const auto changed_chunked = roundtrip(*fresh, b);
    if (changed_chunked == expected_chunked) throw std::runtime_error("different speech contents produced identical codec output");
    if (roundtrip(*reused, b) != changed_chunked || roundtrip(*reused, a) != expected_chunked)
        throw std::runtime_error("Semantic DACVAE chunked refill changed output");
    auto chunk_latent = reused->encode(a, frames);
    std::vector<float> published;
    const auto chunked = reused->decode(chunk_latent, frames, static_cast<int64_t>(a.size()),
        [&](const auto &chunk) { published.insert(published.end(), chunk.samples.begin(), chunk.samples.end()); }, 24);
    if (published != chunked.samples || chunked.samples.empty() || published.size() != a.size())
        throw std::runtime_error("Semantic DACVAE callback concatenation/trim mismatch");
    reused->set_encode_chunking(0, 16);
    reused->set_decode_chunking(0, 16);
    const auto expected_whole = roundtrip(*make(), a);
    if (roundtrip(*reused, a) != expected_whole)
        throw std::runtime_error("Semantic DACVAE chunk-to-whole transition changed output");
    std::cout << "chunk_transitions_refills_callback_trim exact=1" << std::endl;

    // An invalid input must fail explicitly and leave a valid prepared graph reusable.
    auto bad = latent;
    bad.pop_back();
    bool rejected = false;
    try { (void)reused->decode(bad, frames); }
    catch (const std::invalid_argument &) { rejected = true; }
    if (!rejected || reused->decode(latent, frames, static_cast<int64_t>(a.size())).samples != whole.samples)
        throw std::runtime_error("Semantic DACVAE invalid-input recovery failed");
    std::cout << "invalid_input_retry exact=1" << std::endl;

    // Compare the same warmed A after explicit release against its pre-release value.
    const auto before = roundtrip(*reused, a);
    reused->release_runtime_graphs();
    reused->release_runtime_graphs();
    if (roundtrip(*reused, a) != before) throw std::runtime_error("Semantic DACVAE double release/reprepare failed");
    std::cout << "double_release_reprepare exact=1" << std::endl;
    const std::vector<float> one_hop(a.begin(), a.begin() + hop);
    if (roundtrip(*reused, one_hop) != roundtrip(*make(), one_hop) ||
        roundtrip(*reused, a) != before)
        throw std::runtime_error("Semantic DACVAE one-frame boundary/recovery failed");
    std::cout << "one_frame_return_A exact=1" << std::endl;
    fresh.reset();
    reused.reset();
    if (execution.backend_type() == engine::core::BackendType::Cpu) {
        // Interrupt the encoder separately, then return to the longer roundtrip.
        const auto encode = [](auto & runtime, const auto & input) {
            int64_t count = 0;
            return runtime.encode(input, count);
        };
        check_runtime_abort_retry(make, encode, c, c, "semantic_dacvae.encode graph execution failed",
            nullptr, [&](auto &) { return execution.backend(); }, [&](auto & runtime) {
                if (roundtrip(runtime, a) != before) throw std::runtime_error("Semantic DACVAE abort/retry failed");
            });
    } else {
        check_runtime_memory_cycles(execution, make, roundtrip, a,
            [](auto & runtime) { runtime.release_runtime_graphs(); }, true);
    }
}
#endif

#ifdef LIFECYCLE_LONGCAT_AUDIODIT2
void wav_vae(const RuntimeLifecycleSuite & suite, const std::string & model, const std::string & audio_path) {
    auto & execution = suite.execution;
    const auto assets = engine::models::longcat_audiodit2::load_assets(model);
    const auto wav = engine::audio::read_wav_f32(std::filesystem::path(audio_path));
    if (wav.channels != 1 || wav.sample_rate != assets->sample_rate)
        throw std::invalid_argument("supply mono speech at the checkpoint sample rate");
    const size_t hop = static_cast<size_t>(assets->hop);
    const size_t samples = std::min(wav.samples.size(), static_cast<size_t>(wav.sample_rate)) / hop * hop;
    if (samples < 2 * hop)
        throw std::invalid_argument("supply at least two latent hops of audio");
    std::vector<float> a(wav.samples.begin(), wav.samples.begin() + samples);
    auto b = a;
    std::reverse(b.begin(), b.end());
    auto c = a;
    c.resize(samples / (2 * hop) * hop);
    const auto run = [&](auto & runtime, const auto & audio) {
        auto moments = runtime.encode_planar(audio, audio.size());
        const int64_t frames = static_cast<int64_t>(audio.size() / hop);
        const auto mean_values = static_cast<size_t>(frames * assets->vae.decoder_latent_dim);
        if (moments.size() != 2 * mean_values)
            throw std::runtime_error("WavVAE encoder output shape mismatch");
        std::vector<float> mean(moments.begin(), moments.begin() + mean_values);
        const auto decoded = runtime.decode_planar(mean, 1, frames);
        if (decoded.size() != audio.size())
            throw std::runtime_error("WavVAE decoder output shape mismatch");
        moments.insert(moments.end(), decoded.begin(), decoded.end());
        if (!std::all_of(moments.begin(), moments.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("WavVAE returned nonfinite values");
        return moments;
    };
    auto larger = a;
    larger.insert(larger.end(), c.begin(), c.end());
    for (const bool release_inactive : {false, true}) {
        auto options = assets->vae_options;
        options.release_inactive_buffers = release_inactive;
        const auto make = [&] {
            return std::make_unique<engine::codecs::OobleckAudioVaeRuntime>(assets->weights, execution, assets->vae, options);
        };
        std::cout << "release_inactive_buffers=" << release_inactive << std::endl;
        suite.run(make, run, a, b, c, larger, [](auto & runtime) { runtime.release_runtime_graphs(); },
          "framework.oobleck_audio_vae.decode graph execution failed");
        const auto reference = run(*make(), a);
        const int64_t frames = static_cast<int64_t>(a.size() / hop);
        const auto mean_values = static_cast<size_t>(frames * assets->vae.decoder_latent_dim);
        const std::vector<float> mean(reference.begin(), reference.begin() + mean_values);
        auto decoder_first = make();
        const auto decoded = decoder_first->decode_planar(mean, 1, frames);
        if (decoded.size() != a.size() ||
            !std::equal(decoded.begin(), decoded.end(), reference.begin() + 2 * mean_values))
            throw std::runtime_error("fresh WavVAE decoder output changed");
        const auto encoded = decoder_first->encode_planar(a, a.size());
        if (encoded.size() != 2 * mean_values ||
            !std::equal(encoded.begin(), encoded.end(), reference.begin()))
            throw std::runtime_error("WavVAE decode-to-encode output changed");
        std::cout << "decoder_first_then_encode exact=1" << std::endl;
    }
}
#endif

#ifdef LIFECYCLE_POCKET_TTS_SMALL
void mimi(const RuntimeLifecycleSuite & suite, const std::string & model, const std::string &) {
    auto & execution = suite.execution;
    auto assets = engine::models::pocket_tts_small::load_assets(model);
    auto weights = engine::models::pocket_tts_small::load_pocket_tts_small_backend_weights(*assets,
            execution.backend(), execution.backend_type(), engine::assets::TensorStorageType::Native,
            engine::assets::TensorStorageType::Native, 64ull << 20, 64ull << 20, 64ull << 20);
    const auto & model_config = assets->model_config;
    const auto make_encoder = [&] {
        engine::codecs::MimiEncoderConfig cfg{model_config.mimi_heads, model_config.mimi_intermediate_size,
            model_config.mimi_context, {4, 5, 6}, static_cast<int>(model_config.mimi_encoder_upsample_stride),
            engine::modules::GeluApproximation::Tanh};
        return std::make_unique<engine::codecs::MimiEncoderRuntime>(execution, cfg, weights->mimi_encoder,
            weights->flow.speaker_proj_weight, 64ull << 20);
    };
    std::vector<float> audio(13 * 1920);
    for (size_t i = 0; i < audio.size(); ++i) audio[i] = .3F * std::sin(static_cast<float>(i) * .173F);
    auto reversed = audio;
    std::reverse(reversed.begin(), reversed.end());
    suite.run(make_encoder, [](auto & runtime, const auto & input) { return runtime.encode_prompt(input); },
              audio, reversed, std::vector<float>(1920, .1F), std::vector<float>(31 * 1920, .2F),
              [](auto & runtime) { runtime.clear_runtime_cache(); }, "mimi.encoder graph execution failed");
    const auto & config = assets->model_config.decoder;
    using engine::codecs::MimiDecoderRuntime;
    const engine::codecs::MimiLatentDecoderExecutionConfig settings{
        32ull << 20, 96ull << 20, 64ull << 20, 4, 90, 900, "mimi.lifecycle"};
    const auto make = [&] {
        return std::make_unique<MimiDecoderRuntime>(execution, config, weights->mimi_decoder, settings);
    };
    const auto decode = [&](auto & runtime, const auto & input) {
        return runtime.decode(input, input.size() / config.latent_size, false);
    };
    std::vector<float> a(13 * config.latent_size);
    for (size_t i = 0; i < a.size(); ++i) a[i] = .3F * std::sin(static_cast<float>(i) * .173F);
    auto b = a;
    std::reverse(b.begin(), b.end());
    auto c = a;
    c.resize(config.latent_size);
    auto larger = a;
    larger.resize(57 * config.latent_size, 0.125F);
    suite.run(make, decode, a, b, c, larger, [](auto & runtime) { runtime.clear_runtime_cache(); },
              "mimi.lifecycle.block graph execution failed");

    MimiDecoderRuntime reused(execution, config, weights->mimi_decoder, settings);
    for (const bool full : {false, true}) {
        for (const int64_t frames : {1, 13, 56, 13}) {
            std::vector<float> input(static_cast<size_t>(frames * config.latent_size));
            for (size_t i = 0; i < input.size(); ++i) input[i] = .3F * std::sin(static_cast<float>(i) * .173F);
            MimiDecoderRuntime fresh(execution, config, weights->mimi_decoder, settings);
            const auto expected = fresh.decode(input, frames, full);
            if (expected.size() != static_cast<size_t>(frames * 1920) ||
                !std::all_of(expected.begin(), expected.end(), [](float value) { return std::isfinite(value); })) {
                throw std::runtime_error("Invalid offline waveform");
            }
            if (reused.decode(input, frames, full) != expected) throw std::runtime_error("Cached offline decode differs");
            auto changed = input;
            for (auto & value : changed) value *= -.7F;
            if (reused.decode(changed, frames, full) == expected) throw std::runtime_error("Offline decoder ignored input");
            if (reused.decode(input, frames, full) != expected) throw std::runtime_error("Offline state leaked between requests");
        }
    }
    // Cross the history-fill boundary and exercise the saturated mask as well.
    std::vector<std::vector<float>> inputs(20, std::vector<float>(static_cast<size_t>(config.latent_size)));
    for (size_t frame = 0; frame < inputs.size(); ++frame) {
        for (size_t i = 0; i < inputs[frame].size(); ++i) inputs[frame][i] = .2F * std::sin(static_cast<float>(frame * config.latent_size + i));
    }
    MimiDecoderRuntime fresh(execution, config, weights->mimi_decoder, settings);
    std::vector<std::vector<float>> expected;
    for (const auto & input : inputs) expected.push_back(fresh.decode_streaming(input));
    for (int cycle = 0; cycle < 3; ++cycle) {
        if (cycle == 2) reused.clear_runtime_cache();
        reused.reset_streaming();
        for (size_t frame = 0; frame < inputs.size(); ++frame) {
            if (frame == 1) {
                // Offline execution must not overwrite the active stream's KV/history.
                reused.decode(inputs[0], 1, true);
            }
            if (reused.decode_streaming(inputs[frame]) != expected[frame]) {
                throw std::runtime_error("Streaming reset/interleaving changed output");
            }
        }
    }
    if (execution.uses_host_graph_plan()) {
        // A causal decoder's valid samples cannot depend on how the two
        // bounded tail stages partition frames. Use non-aligned partitions
        // to catch histories incorrectly advanced by intermediate zero padding.
        std::vector<float> latent(static_cast<size_t>(13 * config.latent_size));
        for (size_t i = 0; i < latent.size(); ++i) latent[i] = .3F * std::sin(static_cast<float>(i) * .173F);
        MimiDecoderRuntime reference(execution, config, weights->mimi_decoder, settings);
        const auto expected = reference.decode(latent, 13, true);
        for (const auto & partition : {std::pair<int64_t, int64_t>{4, 900}, {7, 97}, {13, 11}}) {
            auto alternate = settings;
            alternate.tail_chunk_frames = partition.first;
            alternate.final_stage_chunk_frames = partition.second;
            MimiDecoderRuntime decoder(execution, config, weights->mimi_decoder, alternate);
            const auto actual = decoder.decode(latent, 13, true);
            if (actual.size() != expected.size()) throw std::runtime_error("Tail partition changed sample count");
            double aa = 0, bb = 0, ab = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                if (!std::isfinite(actual[i])) throw std::runtime_error("Nonfinite partitioned decoder output");
                aa += double(actual[i]) * actual[i];
                bb += double(expected[i]) * expected[i];
                ab += double(actual[i]) * expected[i];
            }
            if (!(ab / std::sqrt(aa * bb) > .99999))
                throw std::runtime_error("Tail partition changed the waveform");
        }
    }
    auto block = inputs[0];
    block.insert(block.end(), inputs[1].begin(), inputs[1].end());
    bool rejected = false;
    try { reused.decode_streaming(block); }
    catch (const std::invalid_argument &) { rejected = true; }
    catch (const std::runtime_error &) { rejected = true; }
    if (!rejected) throw std::runtime_error("Changing stream block size without reset was accepted");
    reused.reset_streaming();
    MimiDecoderRuntime block_reference(execution, config, weights->mimi_decoder, settings);
    if (reused.decode_streaming(block) != block_reference.decode_streaming(block)) {
        throw std::runtime_error("Reset did not permit a new block size");
    }
}
#endif

// Register each adapter once. Only the selected adapter constructs a runtime.
// The suite owns the test sequence, comparisons and mode selection.
void run_component(const std::string & name, int argc, char ** argv, const RuntimeLifecycleSuite & suite) {
    auto & execution = suite.execution;
    const auto model = find_arg(argc, argv, "--model").value();
    const auto audio_path = find_arg(argc, argv, "--audio").value_or("");
    struct Registration {
        const char * name;
        std::function<void()> run;
    };
    const auto audio_case = [&](auto adapter, void (*prepare)(engine::runtime::AudioBuffer &) = nullptr) {
        return [&, adapter, prepare] {
            const auto source = engine::assets::open_tensor_source(
                std::filesystem::path(model), find_arg(argc, argv, "--prefix").value_or(""));
            const auto wav = engine::audio::read_wav_f32(std::filesystem::path(audio_path));
            if (wav.channels != 1 || wav.samples.size() < 2) throw std::runtime_error("supply a nonempty mono recording");
            engine::runtime::AudioBuffer audio{wav.sample_rate, wav.channels, wav.samples};
            if (prepare) prepare(audio);
            auto b = audio;
            std::reverse(b.samples.begin(), b.samples.end());
            auto c = audio;
            c.samples.resize(c.samples.size() / 2);
            auto larger = audio;
            larger.samples.insert(larger.samples.end(), c.samples.begin(), c.samples.end());
            adapter(source, audio, b, c, larger);
        };
    };
    const auto mert = [](engine::runtime::AudioBuffer & input) {
        if (input.sample_rate != 24000) throw std::runtime_error("MERT input must be 24 kHz");
        input.samples.resize(std::min(input.samples.size(), size_t{4 * 24000}));
    };
#if defined(LIFECYCLE_PIPER_TTS) || defined(LIFECYCLE_INFLECT_V2)
    const auto vits = [&](const auto & assets, const auto & frontend) {
        using namespace engine::modules;
        const auto make = [&] {
            return std::make_unique<VitsRuntime>(*assets->weights, assets->config, execution, VitsExecutionPlan{}, name);
        };
        const auto run = [](auto & runtime, const auto & ids) {
            auto samples = runtime.synthesize(ids, {}).samples;
            if (runtime.cached_graph_count() < 2) throw std::runtime_error("Missing VITS graphs");
            return samples;
        };
        const auto a = frontend.encode("Good morning.").token_ids;
        auto b = a;
        std::reverse(b.begin(), b.end());
        const auto c = frontend.encode("Hi.").token_ids;
        const auto larger = frontend.encode("The train arrives tomorrow morning.").token_ids;
        suite.run(make, run, a, b, c, larger, [](auto & runtime) {
            runtime.release_runtime_graphs();
            if (runtime.cached_graph_count()) throw std::runtime_error("VITS graph retained after release");
        }, assets->config.stochastic_duration ? "vits.duration_flow graph execution failed" :
                                                "vits.decoder graph execution failed",
           "vits.encoder graph execution failed");
    };
#endif
#if defined(LIFECYCLE_VOXCPM1) || defined(LIFECYCLE_VOXCPM2) || defined(LIFECYCLE_MIRA_TTS)
    const auto dac = [&](const auto & source, const engine::codecs::DacAutoencoderConfig & cfg, int64_t patch,
                         engine::assets::TensorStorageType storage) {
        using namespace engine::codecs;
        DacAutoencoderOptions opts;
        opts.weight_storage_type = storage;
        opts.frame_alignment = patch;
        opts.tile_frames = 17;
        const auto make = [&] { return std::make_unique<DacAutoencoderRuntime>(source, execution, cfg, opts); };
        const auto latent = [&](int frames, float phase) {
            std::vector<float> values(frames * cfg.latent_dim);
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = .3F * std::sin(static_cast<float>(i) * .173F + phase);
            return values;
        };
        auto a = latent(24, 0), b = latent(24, 1), c = latent(8, 0), d = latent(80, 1);
        const auto decode = [&](auto & runtime, const auto & input) {
            return runtime.decode(input, input.size() / cfg.latent_dim).samples;
        };
        const auto release = [](auto & runtime) {
            runtime.release_runtime_graphs();
            if (runtime.cached_graph_count()) throw std::runtime_error("DAC retained released graphs");
        };
        const auto compare = [](const char * label, const auto & expected, const auto & actual) {
            if (expected.size() != actual.size()) throw std::runtime_error("DAC tile length mismatch");
            double signal = 0, error = 0;
            for (size_t i = 0; i < expected.size(); ++i) {
                signal += expected[i] * expected[i];
                error += (expected[i] - actual[i]) * (expected[i] - actual[i]);
            }
            std::cout << label << " tile_relative_rms=" << std::sqrt(error / signal) << std::endl;
            if (!(signal > 0 && error < signal * 1e-4)) throw std::runtime_error("DAC tile error exceeds -40 dB");
        };
        if (!cfg.encoder_rates.empty()) {
            int64_t stride = 1;
            for (auto rate : cfg.encoder_rates) stride *= rate;
            std::vector<float> samples(91 * stride - 23);
            for (size_t i = 0; i < samples.size(); ++i)
                samples[i] = .3F * std::sin(.03F * i) + .2F * std::cos(.001F * i * i);
            auto encoder_options = opts;
            const auto make_encoder = [&] {
                return std::make_unique<DacAutoencoderRuntime>(source, execution, cfg, encoder_options);
            };
            auto reference = make_encoder();
            encoder_options.encode_tile_frames = 17;
            auto encoder = make_encoder();
            for (bool left : {false, true}) {
                const auto expected = reference->encode(samples, left);
                compare(left ? "prompt" : "reference", expected, encoder->encode(samples, left));
                encoder->release_encoder_graph();
                if (encoder->cached_graph_count()) throw std::runtime_error("DAC encoder graph retained");
            }
            encoder_options.encode_tile_overlap_frames = 32;
            compare("explicit overlap", reference->encode(samples, true), make_encoder()->encode(samples, true));
            encoder_options.encode_tile_overlap_frames = 0;
            bool rejected = false;
            try { make_encoder(); } catch (const std::invalid_argument &) { rejected = true; }
            if (!rejected) throw std::runtime_error("DAC accepted insufficient encoder context");
        }
        suite.run(make, decode, a, b, c, d, release, "framework.dac.decoder graph execution failed");
        auto runtime = make();
        const auto tiled = decode(*runtime, d);
        if (runtime->cached_graph_count() != 1) throw std::runtime_error("Expected a single DAC tile graph");
        opts.tile_frames = 0;
        const auto full = decode(*make(), d);
        compare("decode", full, tiled);
        if (cfg.padding == DacPadding::Causal) {
            a.resize(patch * cfg.latent_dim);
            b.resize(a.size());
            const auto first = runtime->decode_step(a).samples;
            const auto next = runtime->decode_step(b).samples;
            runtime->reset_stream();
            if (runtime->decode_step(a).samples != first || runtime->decode_step(b).samples != next)
                throw std::runtime_error("DAC stream history survived reset");
            release(*runtime);
            if (runtime->decode_step(a).samples != first) throw std::runtime_error("DAC stream reprepare failed");
        }
    };
#endif
    const auto zipformer = [&](const char * family, bool kws) {
        using namespace engine::modules;
        const auto bundle = engine::model_spec::load_resource_bundle_for_family(model, family);
        const auto source = bundle.open_tensor_source("weights");
        const auto root = bundle.parse_json("config");
        auto config = ZipformerEncoderConfig::from_json(root, engine::io::json::optional_bool(root, "streaming", true));
        if (kws) {
            config.attention = ZipformerAttentionImpl::Default;
            config.subsampling_layout = Conv2dLayout::ChannelsFirst;
        }
        const auto make = [&] {
            return std::make_unique<ZipformerEncoderRuntime>(execution, *source, config, "zipformer");
        };
        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(audio_path));
        const auto a = zipformer_fbank({wav.sample_rate, wav.channels, wav.samples});
        auto b = a;
        std::reverse(b.values.begin(), b.values.end());
        auto c = a;
        c.frames /= 2;
        c.values.resize(c.frames * c.channels);
        auto larger = a;
        larger.frames += c.frames;
        larger.values.insert(larger.values.end(), c.values.begin(), c.values.end());
        const auto run = [&](auto & runtime, const auto & input) {
            runtime.reset();
            std::vector<float> output;
            const auto shift = config.streaming ? config.chunk_shift : input.frames;
            for (int64_t offset = 0; offset < input.frames; offset += shift) {
                const auto chunk = runtime.encode(input, offset);
                output.insert(output.end(), chunk.values.begin(), chunk.values.end());
            }
            if (runtime.cached_graph_count() != 2) throw std::runtime_error("Missing Zipformer graphs");
            return output;
        };
        suite.run(make, run, a, b, c, larger, [](auto & runtime) {
            runtime.release_graphs();
            if (runtime.cached_graph_count()) throw std::runtime_error("Zipformer graphs retained after release");
        }, "zipformer.zipformer graph execution failed", "zipformer.subsampling graph execution failed");
    };
    const Registration runtimes[] = {
        {"zipformer_asr", [&] { zipformer("kroko_asr", false); }},
        {"zipformer_kws", [&] { zipformer("sherpa_kws", true); }},
#ifdef LIFECYCLE_VOXCPM1
        {"dac_voxcpm1", [&] {
            const auto assets = engine::community_models::voxcpm1::load_voxcpm1_assets(model);
            dac(*assets->audiovae_weights, assets->config.audio_vae, assets->config.patch_size,
                engine::assets::TensorStorageType::F32);
        }},
#endif
#ifdef LIFECYCLE_VOXCPM2
        {"dac_voxcpm2", [&] {
            const auto assets = engine::models::voxcpm2::load_voxcpm2_assets(model);
            dac(*assets->audiovae_weights, assets->config.audio_vae, assets->config.patch_size,
                engine::assets::TensorStorageType::Native);
        }},
#endif
#ifdef LIFECYCLE_MIRA_TTS
        {"dac_mira_tts", [&] {
            const auto assets = engine::community_models::mira_tts::load_mira_tts_assets(model);
            dac(*assets->decoder_weights, assets->decoder, 1, engine::assets::TensorStorageType::F32);
        }},
#endif
#ifdef LIFECYCLE_PIPER_TTS
        {"piper_tts", [&] {
            using namespace engine::models::piper_tts;
            const auto assets = load_piper_tts_assets(model);
            vits(assets, PiperTtsFrontend({}, {}, assets->config.espeak_voice, assets->config.phoneme_id_map, 1000));
        }},
#endif
#ifdef LIFECYCLE_INFLECT_V2
        {"inflect_v2", [&] {
            using namespace engine::models::inflect_v2;
            vits(load_inflect_v2_assets(model), InflectV2Frontend());
        }},
#endif
#ifdef LIFECYCLE_VIBEVOICE
        {"vibevoice", audio_case([&](const auto &, auto & audio, auto & b, auto & c, auto & larger) {
            using namespace engine::codecs;
            const auto assets = engine::models::vibevoice::load_vibevoice_assets(model);
            const VibeVoiceCodecConfig config{assets->config.acoustic_tokenizer,
                                              assets->config.semantic_tokenizer, std::nullopt};
            const auto make = [&] {
                return std::make_unique<VibeVoiceCodecRuntime>(*assets->model_weights, execution, config,
                    VibeVoiceCodecRuntimeOptions{engine::assets::TensorStorageType::Native, 256ull << 20});
            };
            const auto encode = [](auto & codec, const auto & input) {
                auto output = codec.encode_acoustic(input);
                if (codec.cached_graph_count() != 1) throw std::runtime_error("Missing acoustic encoder graph");
                return std::move(output.values);
            };
            const auto release = [](auto & codec) {
                codec.release_runtime_graphs();
                if (codec.cached_graph_count()) throw std::runtime_error("VibeVoice retained a released graph");
            };
            suite.run(make, encode, audio, b, c, larger, release,
                      "vibevoice.tokenizer.acoustic_encoder graph execution failed");

            {
                auto codec = make();
                const auto codes = codec->encode_acoustic(audio);
                const auto expected = codec->decode_acoustic(codes);
                codec->encode_semantic(audio);
                if (codec->cached_graph_count() != 3) throw std::runtime_error("Missing offline codec graph");
                codec->release_offline_encoder_graphs();
                if (codec->cached_graph_count() != 1 || codec->decode_acoustic(codes).samples != expected.samples)
                    throw std::runtime_error("Encoder release disturbed acoustic decoding");
                release(*codec);
                if (codec->decode_acoustic(codes).samples != expected.samples)
                    throw std::runtime_error("Decoder changed after release");
            }
            {
                auto encoders = config;
                encoders.decoder_prefix.reset();
                VibeVoiceCodecRuntime codec(*assets->model_weights, execution, encoders,
                    {engine::assets::TensorStorageType::Native, 256ull << 20});
                const auto codes = codec.encode_acoustic(audio);
                bool rejected = false;
                try {
                    codec.decode_acoustic(codes);
                } catch (const std::logic_error & error) {
                    if (std::string(error.what()) != "VibeVoice acoustic decoder is disabled") throw;
                    rejected = true;
                }
                if (!rejected) throw std::runtime_error("Encoder-only codec accepted decode");
            }

            // Two independent conversations, interleaved on one graph cache.
            // Release graph storage between chunks while keeping stream state alive.
            const auto streamed = [&](auto & codec, const auto & first, const auto & second, bool interleave) {
                VibeVoiceTokenizerStreamingState encoder, decoder, semantic;
                const auto step = [&](const auto & input, bool final) {
                    auto codes = codec.encode_acoustic_streaming(input, encoder, final);
                    auto pcm = codec.decode_acoustic_streaming(codes, decoder);
                    auto features = codec.encode_semantic_streaming(input, semantic, final);
                    if (codec.cached_graph_count() != 3) throw std::runtime_error("Missing streaming codec graph");
                    pcm.samples.insert(pcm.samples.end(), features.values.begin(), features.values.end());
                    return pcm.samples;
                };
                auto result = step(first, false);
                if (interleave) {
                    VibeVoiceTokenizerStreamingState other_encoder, other_decoder, other_semantic;
                    auto other = codec.encode_acoustic_streaming(larger, other_encoder, true);
                    codec.decode_acoustic_streaming(other, other_decoder);
                    codec.encode_semantic_streaming(larger, other_semantic, true);
                    release(codec);
                }
                auto tail = step(second, true);
                result.insert(result.end(), tail.begin(), tail.end());
                return result;
            };
            const auto expected = streamed(*make(), audio, c, false);
            auto codec = make();
            if (streamed(*codec, audio, c, true) != expected)
                throw std::runtime_error("VibeVoice stream changed after interleaving and release");
        }, [](engine::runtime::AudioBuffer & input) {
            if (input.sample_rate != 24000 || input.samples.size() < 12800)
                throw std::invalid_argument("Supply at least 12800 samples of mono 24 kHz speech");
            input.samples.resize(12800);
        })},
#endif
#ifdef LIFECYCLE_NEUTTS
        {"fsq", [&] { fsq(suite, model, audio_path); }},
#endif
#ifdef LIFECYCLE_IRODORI_TTS
        {"modernbert", [&] { modernbert(suite, model, audio_path); }},
        {"semantic_dac_vae", [&] { semantic_dac_vae(suite, model, audio_path); }},
#endif
#ifdef LIFECYCLE_LONGCAT_AUDIODIT2
        {"wav_vae", [&] { wav_vae(suite, model, audio_path); }},
#endif
#ifdef LIFECYCLE_POCKET_TTS_SMALL
        {"mimi", [&] { mimi(suite, model, audio_path); }},
#endif
        {"campplus", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            using namespace engine::modules;
            CampplusEncoderOptions options;
            CampplusEncoderConfig config;
            if (minitts::cli::has_arg(argc, argv, "--fused")) options.weight_layout = CampplusEncoderWeightLayout::Fused;
            if (minitts::cli::has_arg(argc, argv, "--include-padding")) config.segment_mean = CampplusSegmentMean::IncludePadding;
            const auto make = [&] { return std::make_unique<CampplusEncoderRuntime>(*source, execution, config, options); };
            const auto features = [](const auto & input) {
                if (input.sample_rate != 16000) throw std::invalid_argument("CAMPPlus requires 16 kHz input");
                return engine::audio::ReferenceAudioFrontend::campplus_fbank_16k(input.samples).values;
            };
            const auto run = [&](auto & runtime, const auto & input) {
                auto out = runtime.embed_from_features(input, input.size() / config.feat_dim, config.feat_dim);
                if (runtime.cached_graph_count() != 1 || out.embedding.size() != static_cast<size_t>(config.embedding_size))
                    throw std::runtime_error("Unexpected CAMPPlus graph count or embedding size");
                return out.embedding;
            };
            suite.run<true>(make, run, features(audio), features(b), features(c), features(larger), [](auto & runtime) {
                runtime.release_runtime_graphs();
                if (runtime.cached_graph_count() != 0) throw std::runtime_error("CAMPPlus graph retained after release");
            }, "campplus graph execution failed");
        })},
        {"ecapa", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            using namespace engine::modules::ecapa_tdnn;
            EcapaConfig config;
            EcapaOptions options;
            options.prefix = "speaker_encoder.";
            config.embedding_dim = source->require_metadata(options.prefix + "fc.weight").shape.at(0);
            engine::audio::MelSpectrogramFrontendConfig mel;
            mel.sample_rate = 24000;
            mel.n_fft = mel.win_length = 1024;
            mel.hop_length = 256;
            mel.n_mels = config.feature_dim;
            mel.mel_fmax = 12000.0f;
            mel.magnitude_epsilon = 1e-9f;
            mel.waveform_padding = engine::audio::MelWaveformPadding::ReflectOrRepeatSingleton;
            mel.filterbank_projection = engine::audio::MelFilterbankProjection::DenseLongDouble;
            mel.resample_mode = engine::audio::MelResampleMode::Linear;
            const engine::audio::MelSpectrogramFrontend frontend(mel);
            const auto features = [&](const auto & input) {
                return frontend.extract_audio(input.samples, input.sample_rate, 1, 8).values;
            };
            const auto make = [&] { return std::make_unique<EcapaRuntime>(*source, execution, config, options); };
            const auto run = [&](auto & runtime, const auto & input) {
                auto result = runtime.embed_features(input, input.size() / config.feature_dim);
                if (runtime.cached_graph_count() != 1 || result.size() != static_cast<size_t>(config.embedding_dim))
                    throw std::runtime_error("Unexpected ECAPA graph count or embedding size");
                return result;
            };
            suite.run<true>(make, run, features(audio), features(b), features(c), features(larger), [](auto & runtime) {
                runtime.release_runtime_graphs();
                if (runtime.cached_graph_count() != 0) throw std::runtime_error("ECAPA graph retained after release");
            }, "ecapa graph execution failed");
        })},
        {"vocos", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            engine::modules::VocosVocoderConfig cfg;
            if (minitts::cli::has_arg(argc, argv, "--soulx")) cfg = {128, 1920, 480, false};
            engine::audio::MelSpectrogramFrontendConfig params;
            params.sample_rate = cfg.center_padding ? 24000 : 48000;
            params.n_fft = params.win_length = cfg.n_fft;
            params.hop_length = cfg.hop_length;
            params.n_mels = cfg.mel_bins;
            params.mel_fmax = params.sample_rate / 2;
            params.layout = engine::audio::MelOutputLayout::TimeMajor;
            params.resample_mode = engine::audio::MelResampleMode::Linear;
            const engine::audio::MelSpectrogramFrontend frontend(params);
            const auto features = [&](const auto & input) {
                return frontend.extract_audio(input.samples, input.sample_rate, 1, 8).values;
            };
            const auto make = [&] {
                if (minitts::cli::has_arg(argc, argv, "--checkpoint"))
                    return std::make_unique<engine::modules::VocosVocoder>(
                        find_arg(argc, argv, "--model").value(), execution);
                return std::make_unique<engine::modules::VocosVocoder>(source, execution, cfg);
            };
            const auto decode = [&](auto & runtime, const auto & input) {
                auto result = runtime.decode(input);
                if (runtime.cached_graph_count() != 1 ||
                    result.size() != (input.size() / cfg.mel_bins - cfg.center_padding) * cfg.hop_length)
                    throw std::runtime_error("Unexpected Vocos cache size or waveform length");
                return result;
            };
            suite.run(make, decode, features(audio), features(b), features(c), features(larger), [](auto & runtime) {
                runtime.release_runtime_graphs();
                if (runtime.cached_graph_count() != 0) throw std::runtime_error("Vocos graph retained after release");
            }, "vocos graph execution failed");
        })},
        {"qwen3", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            const auto attention = find_arg(argc, argv, "--attention").value_or("eager");
            if (attention != "eager" && attention != "flash") throw std::runtime_error("expected eager or flash attention");
            const auto make = [&] {
                return std::make_unique<engine::codecs::Qwen3SpeechTokenizerEncoderRuntime>(
                    source, execution, 16ull << 20, engine::assets::TensorStorageType::F32,
                    engine::assets::TensorStorageType::F32, attention == "flash");
            };
            const auto encode = [](auto & runtime, const auto & input) {
                auto output = runtime.encode(input);
                if (runtime.cached_graph_count() != 1) throw std::runtime_error("Qwen3 encoder graph missing after encode");
                return std::move(output.codes);
            };
            suite.run(make, encode, audio, b, c, larger, [](auto & runtime) {
                runtime.release_runtime_graph();
                if (runtime.cached_graph_count() != 0) throw std::runtime_error("Qwen3 encoder graph retained after release");
            }, "qwen3_tts.speech_tokenizer_encoder graph execution failed");
        })},
        {"s3", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            engine::modules::S3TokenizerConfig config;
            if (minitts::cli::has_arg(argc, argv, "--f32")) config.weight_storage_type = engine::assets::TensorStorageType::F32;
            const auto make = [&] {
                return std::make_unique<engine::modules::S3TokenizerRuntime>(execution, *source, config);
            };
            const auto encode = [](auto & runtime, const auto & input) {
                auto result = runtime.tokenize(input);
                if (runtime.cached_graph_count() != 1) throw std::runtime_error("Missing S3 tokenizer graph");
                return std::move(result.tokens);
            };
            suite.run(make, encode, audio, b, c, larger, [](auto & runtime) {
                runtime.release_graphs();
                if (runtime.cached_graph_count() != 0) throw std::runtime_error("S3 tokenizer graph retained after release");
            }, "s3_tokenizer graph execution failed");
        })},
        {"wav2vec2", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            auto config = engine::conditioners::MusicGenStyleConfig::mert_default().mert;
            config.release_graph_after_encode = false;
            engine::modules::Wav2Vec2EncoderWeightBinding binding;
            binding.layer.post_attention_layer_norm = "layer_norm";
            const auto make = [&] {
                return std::make_unique<engine::modules::Wav2Vec2EncoderRuntime>(
                    engine::modules::Wav2Vec2EncoderRuntime::load_from_tensor_source(source, execution.config(), config, binding));
            };
            const auto encode = [](auto & runtime, const auto & input) {
                return runtime.encode(input.samples, 1, static_cast<int64_t>(input.samples.size())).hidden_states;
            };
            suite.run(make, encode, audio, b, c, larger, [](auto & runtime) { runtime.release_runtime_graph(); },
                      "ggml_backend_graph_compute failed for Wav2Vec2 encoder", nullptr,
                      [](auto & runtime) { return runtime.weights()->execution_context->backend(); });
        }, mert)},
        {"clap", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            // CLAP pads every waveform to the same length. Vary batch instead
            // to exercise actual graph replacement rather than only padding.
            c = audio;
            c.channels = 2;
            c.samples.insert(c.samples.end(), b.samples.begin(), b.samples.end());
            larger = c;
            larger.channels = 3;
            larger.samples.insert(larger.samples.end(), audio.samples.begin(), audio.samples.end());
            const auto make = [&] {
                return std::make_unique<engine::conditioners::ClapAudioConditionerRuntime>(source, execution);
            };
            const auto encode = [](auto & runtime, const auto & input) {
                return runtime.encode_audio(input.samples, input.channels,
                    static_cast<int64_t>(input.samples.size() / input.channels)).values;
            };
            suite.run(make, encode, audio, b, c, larger, [](auto & runtime) { runtime.release_runtime_graphs(); },
                  "framework.clap_audio.encoder graph execution failed", "framework.clap_audio graph execution failed");
        })},
        {"musicgen_style", audio_case([&](const auto & source, auto & audio, auto & b, auto & c, auto & larger) {
            const auto auxiliary = engine::assets::open_tensor_source(
                std::filesystem::path(find_arg(argc, argv, "--model").value()),
                find_arg(argc, argv, "--aux-prefix").value());
            const auto make = [&] {
                return std::make_unique<engine::conditioners::MusicGenStyleConditionerRuntime>(source, auxiliary, execution);
            };
            const auto encode = [](auto & runtime, const auto & input) {
                return runtime.encode_audio(input.samples, 1, static_cast<int64_t>(input.samples.size())).values;
            };
            suite.run(make, encode, audio, b, c, larger, nullptr,
                  "MusicGen style graph compute failed");
        }, mert)},
    };
    for (const auto & runtime : runtimes) {
        if (name == runtime.name) return runtime.run();
    }
    throw std::invalid_argument("Unknown runtime component: " + name);
}
} // namespace

int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        using minitts::cli::find_arg;
        engine::debug::configure_logging({true, find_arg(argc, argv, "--log-file").value()});
        if (!minitts::cli::has_arg(argc, argv, "--log")) throw std::runtime_error("--log required");
        const auto component = find_arg(argc, argv, "--component").value();
        engine::core::ExecutionContext execution(minitts::cli::parse_backend_config_from_cli(argc, argv, 8));
        run_component(component, argc, argv, {execution});
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
