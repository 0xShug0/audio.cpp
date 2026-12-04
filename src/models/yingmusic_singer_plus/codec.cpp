#include "engine/models/yingmusic_singer_plus/codec.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/chunking.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::yingmusic_singer_plus {
namespace {
codecs::OobleckAudioVaeConfig codec_config() {
    codecs::OobleckAudioVaeConfig config;
    config.sample_rate = 44100;
    config.channels = 128;
    config.c_mults = {1, 2, 4, 8, 16};
    config.strides = {2, 4, 4, 8, 8};
    config.encoder_prefix = "vae.model.encoder";
    config.decoder_prefix = "vae.model.decoder";
    return config;
}
}
AudioCodec::AudioCodec(std::shared_ptr<const assets::TensorSource> source,
    core::ExecutionContext & execution, assets::TensorStorageType storage)
    : codec_(std::move(source), execution, codec_config(), {32 * 1024 * 1024, 8 * 1024 * 1024, storage, true}),
      sampling_(sampling::resolve_torch_cuda_sampling_policy(execution.backend_type(),
          execution.config().device, "yingmusic_singer_plus", "YingMusic-Singer-Plus")) {}

EncodedAudio AudioCodec::encode(const runtime::AudioBuffer & audio, double silence_seconds,
    uint64_t seed, uint64_t & noise_offset) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty() ||
        audio.samples.size() % static_cast<size_t>(audio.channels) != 0 ||
        !std::isfinite(silence_seconds) || silence_seconds < 0)
        throw std::invalid_argument("YingMusic requires nonempty audio and nonnegative reference silence");
    const int64_t samples = static_cast<int64_t>(audio.samples.size() / audio.channels);
    const auto input_frames = samples + static_cast<int64_t>(audio.sample_rate * silence_seconds);
    std::vector<float> planar;
    EncodedAudio result;
    int64_t frames = 0;
    for (int channel = 0; channel < std::min(audio.channels, 2); ++channel) {
        std::vector<float> lane(static_cast<size_t>(input_frames), 0);
        const int input_channel = audio.channels == 1 ? 0 : channel;
        for (int64_t t = 0; t < samples; ++t)
            lane[size_t(t)] = audio.samples[size_t(t * audio.channels + input_channel)];
        if (audio.sample_rate != 44100)
            lane = audio::resample_mono_torchaudio_sinc_hann(lane, audio.sample_rate, 44100,
                audio::torchaudio_sinc_hann_float32_options());
        frames = static_cast<int64_t>(lane.size());
        planar.insert(planar.end(), lane.begin(), lane.end());
    }
    if (audio.channels == 1) {
        planar.resize(size_t(2 * frames));
        std::copy_n(planar.begin(), size_t(frames), planar.begin() + frames);
    }
    // Melody features use unnormalized mono audio, unlike the VAE's -6 dB peak input.
    result.mono.resize(size_t(frames));
    if (audio.channels <= 2) {
        for (int64_t t = 0; t < frames; ++t)
            result.mono[size_t(t)] = (planar[size_t(t)] + planar[size_t(frames + t)]) * 0.5f;
    } else {
        std::vector<float> mono(size_t(input_frames), 0);
        for (int64_t t = 0; t < samples; ++t) for (int c = 0; c < audio.channels; ++c)
            mono[size_t(t)] += audio.samples[size_t(t * audio.channels + c)] / float(audio.channels);
        result.mono = audio.sample_rate == 44100 ? std::move(mono) :
            audio::resample_mono_torchaudio_sinc_hann(mono, audio.sample_rate, 44100,
                audio::torchaudio_sinc_hann_float32_options());
    }
    float peak = 0;
    for (float value : planar) peak = std::max(peak, std::abs(value));
    if (peak == 0) throw std::invalid_argument("YingMusic cannot peak-normalize silent conditioning audio");
    const float gain = std::pow(10.0f, -6.0f / 20.0f) / peak;
    for (float & value : planar) value *= gain;

    // The encoder has a 31,818-sample receptive field. Sixteen latent frames
    // (32,768 samples) on either side cover it. Keep windows on the 2048-sample
    // grid and preserve the real tail length, so retained outputs match whole
    // convolution without its recording-sized im2col workspace.
    constexpr int64_t stride = 2048, window = 128 * stride, hop = 96 * stride;
    const int64_t output_frames = frames / stride;
    if (output_frames == 0) throw std::invalid_argument("YingMusic reference is shorter than one codec frame");
    auto spans = audio::plan_audio_chunks(frames, {window, hop});
    const auto last = std::find_if(spans.begin(), spans.end(), [frames](const auto & span) {
        return span.output_start_sample + span.valid_samples == frames;
    });
    spans.erase(last + 1, spans.end());
    result.latents.resize(size_t(output_frames * 64));
    const size_t count_noise = size_t(output_frames * 64);
    const auto noise = sampling::generate_torch_cuda_tensor_iterator_randn(count_noise, seed, noise_offset, sampling_);
    noise_offset += sampling::torch_cuda_tensor_iterator_offset_blocks(count_noise, sampling_);
    for (size_t chunk = 0; chunk < spans.size(); ++chunk) {
        const auto & span = spans[chunk];
        const int64_t count = span.valid_samples;
        std::vector<float> input(size_t(2 * count));
        audio::copy_planar_chunk(input, planar, 2, frames, span, {count, count});
        const auto moments = codec_.encode_planar(input, count);
        const auto chunk_frames = static_cast<int64_t>(moments.size() / 128);
        const int64_t begin = chunk > 0 ? 16 : 0;
        const int64_t end = chunk_frames - (chunk + 1 < spans.size() ? 16 : 0);
        const int64_t destination = span.output_start_sample / stride;
        for (int64_t t = begin; t < end; ++t) for (int64_t channel = 0; channel < 64; ++channel) {
            const auto index = size_t(channel * chunk_frames + t);
            const float scale = moments[size_t((channel + 64) * chunk_frames + t)];
            const float stddev = (scale > 20 ? scale : std::log1p(std::exp(scale))) + 1e-4f;
            result.latents[size_t((destination + t) * 64 + channel)] =
                noise[size_t(channel * output_frames + destination + t)] * stddev + moments[index];
        }
    }
    result.frames = output_frames;
    return result;
}

runtime::AudioBuffer AudioCodec::decode(const std::vector<float> & latents, int64_t frames) {
    if (frames <= 0 || latents.size() != size_t(frames * 64))
        throw std::invalid_argument("YingMusic decoder requires T,64 latents");
    constexpr int64_t stride = 2048, window = 128, hop = 96;
    const bool chunked = frames > 138;
    std::vector<int64_t> starts;
    if (chunked) {
        for (int64_t start = 0; start + window <= frames; start += hop) starts.push_back(start);
        if (starts.back() + window != frames) starts.push_back(frames - window);
    } else starts.push_back(0);
    const int64_t output_frames = frames * stride;
    runtime::AudioBuffer result{44100, 2, std::vector<float>(size_t(2 * output_frames))};
    for (size_t chunk = 0; chunk < starts.size(); ++chunk) {
        const int64_t count = chunked ? window : frames;
        std::vector<float> input(size_t(64 * count));
        for (int64_t t = 0; t < count; ++t) for (int64_t channel = 0; channel < 64; ++channel)
            input[size_t(channel * count + t)] = latents[size_t((starts[chunk] + t) * 64 + channel)];
        const auto decoded = codec_.decode_planar(input, 1, count);
        const int64_t samples = static_cast<int64_t>(decoded.size() / 2);
        const int64_t begin = chunk > 0 ? 16 * stride : 0;
        const int64_t end = samples - (chunk + 1 < starts.size() ? 16 * stride : 0);
        const int64_t destination = chunk + 1 == starts.size() ? output_frames - samples : int64_t(chunk) * hop * stride;
        for (int64_t t = begin; t < end; ++t) for (int channel = 0; channel < 2; ++channel)
            result.samples[size_t((destination + t) * 2 + channel)] = decoded[size_t(channel * samples + t)];
    }
    const int64_t fade_samples = std::min<int64_t>(6615, output_frames);
    for (int64_t t = 0; t < fade_samples; ++t) {
        const float weight = (1 + std::cos(float(t) * float(3.14159265358979323846) / float(fade_samples - 1))) * 0.5f;
        for (int channel = 0; channel < 2; ++channel)
            result.samples[size_t((output_frames - fade_samples + t) * 2 + channel)] *= weight;
    }
    return result;
}
}
