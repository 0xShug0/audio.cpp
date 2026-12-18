#include "engine/models/yingmusic_singer_plus/pipeline.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/text/text_normalization.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace engine::models::yingmusic_singer_plus {
SingerPipeline::SingerPipeline(std::shared_ptr<const assets::TensorSource> source,
    const std::filesystem::path & vocabulary, core::ExecutionContext & execution, assets::TensorStorageType storage,
    std::filesystem::path espeak_library, std::filesystem::path espeak_data)
    : execution_(execution), frontend_(*source, vocabulary, execution, std::move(espeak_library), std::move(espeak_data)),
      codec_(source, execution, storage),
      melody_(execution, *source, storage), conditioning_(execution, *source, storage),
      denoiser_(execution, *source, storage), sampling_(sampling::resolve_torch_cuda_sampling_policy(
          execution.backend_type(), execution.config().device, "yingmusic_singer_plus", "YingMusic-Singer-Plus")) {}

runtime::AudioBuffer SingerPipeline::generate(const runtime::AudioBuffer & reference,
    const runtime::AudioBuffer & melody, const std::string & reference_text,
    const std::string & lyrics, const GenerationOptions & options) {
    if (reference_text.empty() || lyrics.empty())
        throw engine::runtime::InvalidRequestError("YingMusic requires reference_text and target lyrics");
    if (options.steps <= 0 || !std::isfinite(options.guidance_scale) || options.guidance_scale < 0 ||
        !std::isfinite(options.timestep_shift) || options.timestep_shift <= 0)
        throw engine::runtime::InvalidRequestError("YingMusic requires positive steps and timestep_shift, and nonnegative guidance_scale");
    if (!options.lyric_segments.empty()) return generate_aligned(reference, melody, reference_text, lyrics, options);
    const auto started = std::chrono::steady_clock::now();
    uint64_t offset = 0;
    auto prompt = codec_.encode(reference, options.reference_silence_sec, options.seed, offset);
    auto target = codec_.encode(melody, 1.0, options.seed, offset);
    const int64_t frames = prompt.frames + target.frames;
    if (frames > 4096) throw std::invalid_argument("YingMusic reference and melody exceed the upstream 4096-frame context");
    if (target.frames <= 21) throw std::invalid_argument("YingMusic melody is too short after removing its trailing silence");
    debug::timing_log_scalar("yingmusic_singer_plus.encode_ms", debug::elapsed_ms(started));
    auto phase = std::chrono::steady_clock::now();
    const auto pitch = melody_.encode_audio(prompt.mono, target.mono, static_cast<size_t>(execution_.config().threads));
    debug::timing_log_scalar("yingmusic_singer_plus.melody_ms", debug::elapsed_ms(phase));
    phase = std::chrono::steady_clock::now();
    const auto tokens = frontend_.align(reference_text, lyrics, prompt.frames, frames, options.lyric_alignment);
    prompt.latents.resize(size_t(frames * 64), 0);
    const auto conditions = conditioning_.encode(tokens, prompt.latents, pitch, frames, prompt.frames, options.guidance_scale >= 1e-5f);
    debug::timing_log_scalar("yingmusic_singer_plus.conditioning_ms", debug::elapsed_ms(phase));
    phase = std::chrono::steady_clock::now();
    const auto noise = sampling::generate_torch_cuda_tensor_iterator_randn(size_t(frames * 64), options.seed, 0, sampling_);
    std::vector<float> schedule(static_cast<size_t>(options.steps + 1));
    for (int64_t i = 0; i <= options.steps; ++i) {
        const float t = float(i) / float(options.steps);
        schedule[size_t(i)] = options.timestep_shift * t / (1 + (options.timestep_shift - 1) * t);
    }
    auto generated = denoiser_.sample(conditions, frames, noise, schedule, options.guidance_scale);
    debug::timing_log_scalar("yingmusic_singer_plus.denoise_ms", debug::elapsed_ms(phase));
    phase = std::chrono::steady_clock::now();
    const int64_t output_frames = target.frames - 21;
    std::vector<float> output_latents(generated.begin() + prompt.frames * 64,
                                     generated.begin() + (prompt.frames + output_frames) * 64);
    auto output = codec_.decode(output_latents, output_frames);
    debug::timing_log_scalar("yingmusic_singer_plus.decode_ms", debug::elapsed_ms(phase));
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
    return output;
}

runtime::AudioBuffer SingerPipeline::generate_aligned(const runtime::AudioBuffer & reference,
    const runtime::AudioBuffer & melody, const std::string & reference_text,
    const std::string & lyrics, const GenerationOptions & options) {
    const auto started = std::chrono::steady_clock::now();
    if (options.lyric_alignment != "sentence_level")
        throw std::invalid_argument("YingMusic timed lyrics require lyric_alignment=sentence_level");
    if (melody.sample_rate <= 0 || melody.channels <= 0 ||
        melody.samples.size() % size_t(melody.channels) ||
        !std::isfinite(options.audio_chunk_duration_sec) || options.audio_chunk_duration_sec <= 0)
        throw engine::runtime::InvalidRequestError("YingMusic aligned generation requires valid melody audio and a positive audio_chunk_duration_sec");
    const int64_t source_samples = int64_t(melody.samples.size() / melody.channels);
    std::string aligned_text;
    int64_t previous_end = 0;
    int64_t previous_line = -1;
    for (const auto & line : options.lyric_segments) {
        if (line.text.empty() || line.span.start_sample < previous_end || line.span.end_sample <= line.span.start_sample ||
            line.span.end_sample > source_samples || line.line < previous_line || line.line < 0)
            throw engine::runtime::InvalidRequestError("YingMusic lyric segments must be ordered, nonoverlapping and inside the melody");
        if (double(line.span.end_sample - line.span.start_sample) / melody.sample_rate > options.audio_chunk_duration_sec)
            throw engine::runtime::InvalidRequestError("YingMusic lyric segment exceeds audio_chunk_duration_sec; align shorter lyric phrases");
        aligned_text += (aligned_text.empty() ? "" : " ") + line.text;
        previous_end = line.span.end_sample;
        previous_line = line.line;
    }
    if (text::collapse_ascii_whitespace(text::replace_all(lyrics, "|", " ")) !=
        text::collapse_ascii_whitespace(aligned_text))
        throw engine::runtime::InvalidRequestError("YingMusic lyric segments do not match the requested lyrics");

    uint64_t offset = 0;
    const auto prompt = codec_.encode(reference, options.reference_silence_sec, options.seed, offset);
    const auto target = codec_.encode(melody, 1.0, options.seed, offset);
    debug::timing_log_scalar("yingmusic_singer_plus.encode_ms", debug::elapsed_ms(started));
    auto phase = std::chrono::steady_clock::now();
    const auto pitch = melody_.encode_audio(prompt.mono, target.mono, size_t(execution_.config().threads));
    debug::timing_log_scalar("yingmusic_singer_plus.melody_ms", debug::elapsed_ms(phase));
    constexpr int64_t stride = 2048, context = 8, tail = 22;
    const int64_t output_samples = int64_t(target.mono.size()) - 44100;
    const int64_t output_frames = (output_samples + stride - 1) / stride;
    const int64_t window_frames = int64_t(std::ceil(options.audio_chunk_duration_sec * 44100 / stride)) + 2 * context + tail + 1;
    const int64_t frames = prompt.frames + window_frames;
    if (frames > 4096 || output_frames <= 0)
        throw std::invalid_argument("YingMusic reference and generation window exceed the upstream context or melody is empty");
    // Each window sees identical reference latents and an identical reference
    // noise prefix. Overlapping target frames share their initial noise as well.
    const auto noise = sampling::generate_torch_cuda_tensor_iterator_randn(
        size_t((prompt.frames + output_frames + window_frames) * 64), options.seed, 0, sampling_);
    std::vector<float> schedule(size_t(options.steps + 1));
    for (int64_t i = 0; i <= options.steps; ++i) {
        const float t = float(i) / float(options.steps);
        schedule[size_t(i)] = options.timestep_shift * t / (1 + (options.timestep_shift - 1) * t);
    }
    std::vector<float> reference_latents(size_t(frames * 64), 0);
    std::copy(prompt.latents.begin(), prompt.latents.end(), reference_latents.begin());
    std::vector<float> accumulated(size_t(output_frames * 64), 0), weights(size_t(output_frames), 0);
    const int64_t teacher_frames = int64_t(pitch.size() / 128);
    const int64_t full_frames = prompt.frames + target.frames;
    size_t first = 0, windows = 0;
    phase = std::chrono::steady_clock::now();
    while (first < options.lyric_segments.size()) {
        size_t end = first + 1;
        while (end < options.lyric_segments.size()) {
            const auto & next = options.lyric_segments[end];
            const auto & previous = options.lyric_segments[end - 1];
            if (double(next.span.end_sample - options.lyric_segments[first].span.start_sample) / melody.sample_rate > options.audio_chunk_duration_sec ||
                double(next.span.start_sample - previous.span.end_sample) / melody.sample_rate > 0.8) break;
            ++end;
        }
        // Keep a lyric line intact when it fits; only split a genuinely long
        // line at word boundaries. A size limit should not cut the last word
        // group of an otherwise short phrase into the next window.
        if (end < options.lyric_segments.size() &&
            options.lyric_segments[end].line == options.lyric_segments[end - 1].line &&
            double(options.lyric_segments[end].span.end_sample - options.lyric_segments[first].span.start_sample) /
                melody.sample_rate > options.audio_chunk_duration_sec) {
            auto boundary = end;
            while (boundary > first && options.lyric_segments[boundary - 1].line == options.lyric_segments[end].line) --boundary;
            if (boundary > first) end = boundary;
        }
        const auto start_frame = std::max<int64_t>(0, int64_t(std::floor(
            double(options.lyric_segments[first].span.start_sample) * 44100 / melody.sample_rate / stride)) - context);
        const auto end_frame = std::min<int64_t>(output_frames, int64_t(std::ceil(
            double(options.lyric_segments[end - 1].span.end_sample) * 44100 / melody.sample_rate / stride)) + context);
        const auto count = end_frame - start_frame;
        if (count <= 0 || count + tail > window_frames)
            throw std::invalid_argument("YingMusic aligned window cannot contain its lyric interval");
        std::vector<std::pair<int64_t, std::string>> lines{{0, reference_text}};
        for (size_t i = first; i < end; ++i) {
            const auto & segment = options.lyric_segments[i];
            if (i == first || segment.line != options.lyric_segments[i - 1].line) {
                const auto frame = int64_t(double(segment.span.start_sample) * 44100 / melody.sample_rate / stride);
                lines.emplace_back(prompt.frames + frame - start_frame, segment.text);
            } else lines.back().second += " " + segment.text;
        }
        const auto tokens = frontend_.align(lines, frames);
        // Preserve the full song teacher's clock. Slice/interpolate logits before
        // conditioning; reference rows are ignored by the conditioning module.
        std::vector<float> window_pitch(size_t(frames * 128), 0);
        for (int64_t t = 0; t < window_frames; ++t) {
            if (t >= count) {
                std::copy_n(pitch.end() - 128, 128, window_pitch.begin() + (prompt.frames + t) * 128);
                continue;
            }
            const float position = std::max(0.0f, (float(prompt.frames + start_frame + t) + 0.5f) *
                float(teacher_frames) / float(full_frames) - 0.5f);
            const int64_t left = std::min<int64_t>(int64_t(position), teacher_frames - 1), right = std::min(left + 1, teacher_frames - 1);
            const float fraction = position - float(left);
            for (int64_t k = 0; k < 128; ++k) window_pitch[size_t((prompt.frames + t) * 128 + k)] =
                pitch[size_t(left * 128 + k)] * (1 - fraction) + pitch[size_t(right * 128 + k)] * fraction;
        }
        const auto conditions = conditioning_.encode(tokens, reference_latents, window_pitch, frames,
            prompt.frames, options.guidance_scale >= 1e-5f);
        std::vector<float> window_noise(size_t(frames * 64));
        std::copy_n(noise.begin(), size_t(prompt.frames * 64), window_noise.begin());
        std::copy_n(noise.begin() + (prompt.frames + start_frame) * 64, size_t(window_frames * 64),
            window_noise.begin() + prompt.frames * 64);
        const auto generated = denoiser_.sample(conditions, frames, window_noise, schedule, options.guidance_scale);
        std::vector<float> planar(size_t(count * 64));
        for (int64_t t = 0; t < count; ++t) for (int64_t c = 0; c < 64; ++c)
            planar[size_t(c * count + t)] = generated[size_t((prompt.frames + t) * 64 + c)];
        const auto fade = std::min<int64_t>(context * 2, count / 2);
        auto window = audio::make_linear_fade_window(count, fade);
        // Isolated regions still need their full edge frames. The final codec
        // decode supplies the waveform context; rests are masked after decode.
        if (first == 0 || options.lyric_segments[first].span.start_sample - options.lyric_segments[first - 1].span.end_sample >
                int64_t(2 * context * stride * double(melody.sample_rate) / 44100))
            std::fill_n(window.begin(), size_t(fade), 1.0f);
        if (end == options.lyric_segments.size() || options.lyric_segments[end].span.start_sample - options.lyric_segments[end - 1].span.end_sample >
                int64_t(2 * context * stride * double(melody.sample_rate) / 44100))
            std::fill(window.end() - fade, window.end(), 1.0f);
        audio::AudioChunkSpan span{int64_t(windows), start_frame, count, start_frame, 0};
        audio::overlap_add_planar_chunk(accumulated, weights, planar, 64, output_frames, span, window,
            audio::AudioChunkCounterMode::SharedAcrossLanes);
        first = end;
        ++windows;
    }
    audio::normalize_overlap_added_planar(accumulated, weights, 64, output_frames, audio::AudioChunkCounterMode::SharedAcrossLanes);
    std::vector<float> latents(size_t(output_frames * 64));
    for (int64_t t = 0; t < output_frames; ++t) for (int64_t c = 0; c < 64; ++c)
        latents[size_t(t * 64 + c)] = accumulated[size_t(c * output_frames + t)];
    debug::timing_log_scalar("yingmusic_singer_plus.denoise_ms", debug::elapsed_ms(phase));
    debug::timing_log_scalar("yingmusic_singer_plus.windows", int64_t(windows));
    phase = std::chrono::steady_clock::now();
    auto output = codec_.decode(latents, output_frames);
    output.samples.resize(size_t(output_samples * 2));
    for (int64_t t = 0; t < output_samples; ++t)
        if (weights[size_t(t / stride)] == 0) output.samples[size_t(t * 2)] = output.samples[size_t(t * 2 + 1)] = 0;
    debug::timing_log_scalar("yingmusic_singer_plus.decode_ms", debug::elapsed_ms(phase));
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
    return output;
}
}
