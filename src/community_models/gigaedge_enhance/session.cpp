#include "engine/community_models/gigaedge_enhance/session.h"

#include "engine/community_models/gigaedge_enhance/assets.h"
#include "engine/community_models/gigaedge_enhance/network.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/streaming_resampler.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/rknn/engine.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::community_models::gigaedge_enhance {
namespace {

constexpr float kMaskLimit = 9.9f;
constexpr float kMaskK = 10.0f;
constexpr double kPi = 3.141592653589793238462643383279502884;

class Processor {
public:
    Processor(Network & network, const Config & config, size_t threads)
        : network_(network), config_(config), threads_(std::max<size_t>(threads, 1)) {
        n_fft_ = config_.sampling_freq * config_.frame_size_ms / 1000;
        hop_ = config_.sampling_freq * config_.frame_stride_ms / 1000;
        bins_ = n_fft_ / 2 + 1;
        if (n_fft_ != 2 * hop_ || bins_ != config_.num_freqs) {
            throw std::runtime_error("GigaEdge Enhance requires 32 ms frames, 16 ms hop and matching bins");
        }
        window_.resize(n_fft_);
        window_ext_.assign(n_fft_ + 1, 0.0f);
        for (int64_t i = 0; i < n_fft_; ++i) {
            window_[i] = static_cast<float>(0.5 * (1.0 - std::cos(
                2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_fft_))));
            window_ext_[i] = window_[i];
        }
        window2_ext_.resize(n_fft_ + 1);
        for (int64_t i = 0; i <= n_fft_; ++i) window2_ext_[i] = window_ext_[i] * window_ext_[i];

        plan_ = audio::get_real_fft_plan(static_cast<size_t>(n_fft_));
        frame_.resize(n_fft_);
        spectrum_.resize(bins_);
        time_.resize(n_fft_);
        prev_spectrum_.resize(bins_);

        lookup_size_ = n_fft_ + hop_;
        normalize_valid_.assign(static_cast<size_t>(lookup_size_), 0);
        normalize_denominator_.assign(static_cast<size_t>(lookup_size_), 0.0f);
        for (int64_t pos = 0; pos < lookup_size_; ++pos) {
            const int64_t coeff_index = pos % (n_fft_ + 1);
            const int64_t periodic_index = pos % n_fft_;
            normalize_valid_[pos] = window_ext_[coeff_index] > 1.0e-5f;
            float addition = 0.0f;
            if (pos > hop_ && pos < lookup_size_ - hop_) {
                addition = window2_ext_[(pos - hop_) % (n_fft_ + 1)];
            }
            normalize_denominator_[pos] = window2_ext_[periodic_index] + addition;
        }
    }

    void reset() {
        network_.reset();
        has_prev_input_ = false;
        has_prev_spectrum_ = false;
        feature_count_ = 0;
        prev_input_.assign(static_cast<size_t>(hop_), 0.0f);
        prev_spectrum_.assign(static_cast<size_t>(bins_), std::complex<float>(0.0f, 0.0f));
    }

    std::vector<float> process_hop(const std::vector<float> & hop, bool allow_zero_shortcut = true) {
        if (hop.size() != static_cast<size_t>(hop_))
            throw std::runtime_error("GigaEdge Enhance hop size mismatch");
        if (config_.skip_zeroed_chunks && allow_zero_shortcut &&
            std::all_of(hop.begin(), hop.end(), [](float sample) { return sample == 0.0f; })) {
            prev_input_.assign(hop.begin(), hop.end());
            has_prev_input_ = true;
            return std::vector<float>(static_cast<size_t>(hop_), 0.0f);
        }
        waveform_.resize(static_cast<size_t>(n_fft_));
        if (!has_prev_input_) {
            std::fill(waveform_.begin(), waveform_.end(), 0.0f);
            std::reverse_copy(hop.begin(), hop.end(), waveform_.begin() + 1);
            std::copy(hop.begin() + 1, hop.end(), waveform_.begin() + hop_ + 1);
        } else {
            for (int64_t i = 0; i < hop_; ++i) waveform_[i] = prev_input_[i];
            for (int64_t i = 0; i < hop_; ++i) waveform_[hop_ + i] = hop[i];
        }
        prev_input_.assign(hop.begin(), hop.end());
        has_prev_input_ = true;

        for (int64_t i = 0; i < n_fft_; ++i) frame_[i] = waveform_[i] * window_[i];
        plan_->forward({static_cast<size_t>(n_fft_)}, {sizeof(float)},
            {sizeof(std::complex<float>)}, 0, frame_.data(), spectrum_.data(), 1.0f, threads_);

        std::vector<float> enhanced_ri;
        if (config_.hybrid) {
            std::vector<float> ri(static_cast<size_t>(bins_) * 2);
            std::vector<float> magnitude(static_cast<size_t>(bins_));
            for (size_t f = 0; f < static_cast<size_t>(bins_); ++f) {
                const float re = spectrum_[f].real();
                const float im = spectrum_[f].imag();
                ri[f * 2] = re;
                ri[f * 2 + 1] = im;
                magnitude[f] = std::sqrt(re * re + im * im);
            }
            network_.initialize_first_frame(magnitude, static_cast<int>(bins_));
            enhanced_ri = network_.run_complex(ri);
            std::vector<std::complex<float>> enhanced(static_cast<size_t>(bins_));
            for (size_t f = 0; f < static_cast<size_t>(bins_); ++f)
                enhanced[f] = std::complex<float>(enhanced_ri[f * 2], enhanced_ri[f * 2 + 1]);
            return finish_frame(enhanced);
        }

        std::vector<float> magnitude(static_cast<size_t>(bins_));
        for (size_t f = 0; f < static_cast<size_t>(bins_); ++f)
            magnitude[f] = std::sqrt(spectrum_[f].real() * spectrum_[f].real() +
                                     spectrum_[f].imag() * spectrum_[f].imag());
        network_.initialize_first_frame(magnitude, static_cast<int>(bins_));
        const auto mask = network_.run_magnitude(magnitude);
        std::vector<std::complex<float>> enhanced(static_cast<size_t>(bins_));
        for (size_t f = 0; f < static_cast<size_t>(bins_); ++f) {
            const auto decompress = [](float v) {
                const float clipped = std::max(-kMaskLimit, std::min(kMaskLimit, v));
                return -kMaskK * std::log((kMaskK - clipped) / (kMaskK + clipped));
            };
            float mask_real = decompress(mask[f * 2]);
            float mask_imag = decompress(mask[f * 2 + 1]);
            const float magnitude_mask = std::sqrt(mask_real * mask_real + mask_imag * mask_imag);
            if (config_.fast8) {
                const float multiplier = std::min(magnitude_mask, 1.0f);
                enhanced[f] = std::complex<float>(
                    spectrum_[f].real() * multiplier, spectrum_[f].imag() * multiplier);
                continue;
            }
            const float scale = std::max(magnitude_mask, 1.0f);
            mask_real /= scale;
            mask_imag /= scale;
            enhanced[f] = std::complex<float>(
                spectrum_[f].real() * mask_real - spectrum_[f].imag() * mask_imag,
                spectrum_[f].real() * mask_imag + spectrum_[f].imag() * mask_real);
        }
        return finish_frame(enhanced);
    }

private:
    std::vector<float> finish_frame(const std::vector<std::complex<float>> & enhanced) {
        const bool warming_up = feature_count_ < config_.model_input_ctx_len;
        ++feature_count_;
        if (warming_up) return std::vector<float>(static_cast<size_t>(hop_), 0.0f);
        if (!has_prev_spectrum_) {
            prev_spectrum_ = enhanced;
            has_prev_spectrum_ = true;
            return std::vector<float>(static_cast<size_t>(hop_), 0.0f);
        }
        auto output = istft_pair(prev_spectrum_, enhanced);
        prev_spectrum_ = enhanced;
        return output;
    }

    std::vector<float> istft_pair(const std::vector<std::complex<float>> & first,
                                  const std::vector<std::complex<float>> & second) {
        std::vector<float> lookup(static_cast<size_t>(lookup_size_), 0.0f);
        std::vector<std::complex<float>> frame(static_cast<size_t>(bins_));
        for (int frame_index = 0; frame_index < 2; ++frame_index) {
            const auto & source = frame_index == 0 ? first : second;
            for (size_t f = 0; f < static_cast<size_t>(bins_); ++f) frame[f] = source[f];
            frame[0].imag(0.0f);
            if (n_fft_ % 2 == 0) frame[static_cast<size_t>(bins_) - 1].imag(0.0f);
            plan_->inverse({static_cast<size_t>(n_fft_)}, {sizeof(std::complex<float>)},
                {sizeof(float)}, 0, frame.data(), time_.data(), 1.0f / static_cast<float>(n_fft_), threads_);
            for (int64_t i = 0; i < n_fft_; ++i)
                lookup[frame_index * hop_ + i] += time_[i] * window_[i];
        }
        for (int64_t pos = 0; pos < lookup_size_; ++pos) {
            if (normalize_valid_[pos]) lookup[pos] /= normalize_denominator_[pos];
        }
        std::vector<float> output(static_cast<size_t>(hop_));
        for (int64_t i = 0; i < hop_; ++i) output[i] = lookup[hop_ + i];
        return output;
    }

    Network & network_;
    Config config_;
    size_t threads_;
    int64_t n_fft_ = 0, hop_ = 0, bins_ = 0, lookup_size_ = 0;
    int64_t feature_count_ = 0;
    std::shared_ptr<audio::RealFFTPlan> plan_;
    std::vector<float> window_, window_ext_, window2_ext_;
    std::vector<uint8_t> normalize_valid_;
    std::vector<float> normalize_denominator_;
    std::vector<float> frame_, time_;
    std::vector<std::complex<float>> spectrum_, prev_spectrum_;
    std::vector<float> waveform_, prev_input_;
    bool has_prev_input_ = false;
    bool has_prev_spectrum_ = false;
};

class Session final : public runtime::RuntimeSessionBase,
                      public runtime::IOfflineVoiceTaskSession,
                      public runtime::IStreamingVoiceTaskSession {
public:
    Session(runtime::TaskSpec task, runtime::SessionOptions options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : runtime::RuntimeSessionBase(options), task_(task), assets_(std::move(assets)),
          contract_(std::move(contract)) {
        auto validation_options = options;
        // Older embedded GGUF contracts omit exec_plan; parse_exec_plan validates its value.
        if (contract_->session_option_keys.find("gigaedge_enhance.exec_plan") ==
            contract_->session_option_keys.end()) {
            validation_options.options.erase("gigaedge_enhance.exec_plan");
        }
        runtime::validate_spec_backed_session_options(
            validation_options, *contract_, "gigaedge_enhance", "GigaEdge Enhance");
        if (task_.task != runtime::VoiceTaskKind::SpeechToSpeech)
            throw std::runtime_error("GigaEdge Enhance supports the s2s task");
        const auto storage_option = runtime::find_option(options.options, {"gigaedge_enhance.weight_type"})
            .value_or("native");
        if (storage_option != "native" && storage_option != "f32")
            throw runtime::InvalidRequestError("GigaEdge Enhance supports weight_type native or f32");
        const auto exec_plan = runtime::parse_exec_plan(
            options.options,
            "gigaedge_enhance.exec_plan",
            {{"network", "ggml",
              {{"ggml", {options.backend.type}, {}, {}, {}},
               {"rknn", {}, {"main"}, {}, {}}}}});
            std::string rknn_model_path;
        if (exec_plan.at("network").impl == "rknn") {
            if (assets_->config.hybrid) {
                throw std::runtime_error("GigaEdge Enhance RKNN supports only the quality48 checkpoint");
            }
            rknn_model_path = engine::rknn::resolve_engine_path(
                exec_plan.at("network").artifacts.at("main"), assets_->resources.model_directory());
        }
        network_ = std::make_unique<Network>(
            assets_, execution_context(), assets::TensorStorageType::F32, std::move(rknn_model_path));
        processor_ = std::make_unique<Processor>(*network_, assets_->config, execution_context().config().threads);
    }

    std::string family() const override { return "gigaedge_enhance"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest &) override { mark_prepared(); }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("GigaEdge Enhance run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
            "GigaEdge Enhance");
        if (!request.audio_input) throw std::runtime_error("GigaEdge Enhance requires nonempty input audio");
        const auto started = std::chrono::steady_clock::now();
        const auto & input = *request.audio_input;
        if (input.sample_rate <= 0 || input.channels <= 0 || input.samples.empty() ||
            input.samples.size() % static_cast<size_t>(input.channels) != 0) {
            throw std::runtime_error("GigaEdge Enhance invalid input audio");
        }
        for (float sample : input.samples) {
            if (!std::isfinite(sample)) throw std::runtime_error("GigaEdge Enhance input audio contains non-finite samples");
        }
        auto mono = input.channels == 1 ? input.samples
            : audio::mixdown_interleaved_to_mono_average(input.samples, input.channels);
        const auto model_rate = assets_->config.sampling_freq;
        if (input.sample_rate != model_rate) {
            mono = audio::resample_mono_soxr_or_linear(mono, input.sample_rate, model_rate, {});
        }
        if (mono.empty()) throw std::runtime_error("GigaEdge Enhance empty audio after resampling");
        const int64_t hop = assets_->config.sampling_freq * assets_->config.frame_stride_ms / 1000;
        const size_t chunks = (mono.size() + static_cast<size_t>(hop) - 1) / static_cast<size_t>(hop);
        const size_t context_frames = static_cast<size_t>(assets_->config.model_input_ctx_len) + 1;
        std::vector<float> padded(mono.begin(), mono.end());
        padded.resize(chunks * static_cast<size_t>(hop), 0.0f);

        processor_->reset();
        std::vector<float> all;
        all.reserve((chunks + context_frames) * static_cast<size_t>(hop));
        for (size_t chunk = 0; chunk < chunks; ++chunk) {
            std::vector<float> hop_frame(padded.begin() + static_cast<std::ptrdiff_t>(chunk * hop),
                padded.begin() + static_cast<std::ptrdiff_t>((chunk + 1) * hop));
            auto out = processor_->process_hop(hop_frame, true);
            all.insert(all.end(), out.begin(), out.end());
        }
        for (size_t i = 0; i < context_frames; ++i) {
            std::vector<float> zeros(static_cast<size_t>(hop), 0.0f);
            auto out = processor_->process_hop(zeros, false);
            all.insert(all.end(), out.begin(), out.end());
        }
        const size_t latency = context_frames * static_cast<size_t>(hop);
        if (all.size() < latency + mono.size())
            throw std::runtime_error("GigaEdge Enhance offline framing produced too few samples");
        std::vector<float> result_samples(all.begin() + static_cast<std::ptrdiff_t>(latency),
            all.begin() + static_cast<std::ptrdiff_t>(latency + mono.size()));
        runtime::TaskResult result;
        result.audio_output = runtime::AudioBuffer{model_rate, 1, std::move(result_samples)};
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }

    runtime::StreamingPolicy streaming_policy() const override {
        return {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult, 0, 0.02};
    }

    void start_stream(const runtime::TaskRequest & request) override {
        require_prepared("GigaEdge Enhance start_stream");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
            "GigaEdge Enhance");
        started_ = std::chrono::steady_clock::now();
        reset();
        active_ = true;
    }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (failed_) throw std::runtime_error("GigaEdge Enhance stream failed; restart the stream");
        if (!active_) throw std::runtime_error("GigaEdge Enhance stream has not started");
        if (chunk.channels < 1 || chunk.sample_rate <= 0)
            throw std::runtime_error("GigaEdge Enhance streaming requires audio with sample rate and channels");
        if (chunk.samples.empty() || chunk.samples.size() % static_cast<size_t>(chunk.channels) != 0)
            throw std::runtime_error("GigaEdge Enhance streaming chunk sample count mismatch");
        for (float sample : chunk.samples) {
            if (!std::isfinite(sample)) throw std::runtime_error("GigaEdge Enhance streaming chunk contains non-finite samples");
        }
        if (stream_rate_ == 0) {
            stream_rate_ = chunk.sample_rate;
            if (stream_rate_ != assets_->config.sampling_freq) {
                try {
                    resampler_ = std::make_unique<audio::StreamingSoxrResampler>(stream_rate_, assets_->config.sampling_freq);
                } catch (const std::runtime_error &) {
                    linear_resampler_ = std::make_unique<audio::StreamingLinearResampler>(stream_rate_, assets_->config.sampling_freq);
                }
            }
        }
        if (chunk.sample_rate != stream_rate_)
            throw std::runtime_error("GigaEdge Enhance sample rate changed within a stream");
        auto mono = chunk.channels == 1 ? chunk.samples
            : audio::mixdown_interleaved_to_mono_average(chunk.samples, chunk.channels);
        std::vector<float> resampled;
        if (resampler_) resampled = resampler_->process(mono);
        else if (linear_resampler_) resampled = linear_resampler_->process(mono);
        else resampled = mono;
        model_samples_received_ += static_cast<int64_t>(resampled.size());
        pending_.insert(pending_.end(), resampled.begin(), resampled.end());

        const size_t hop = static_cast<size_t>(assets_->config.sampling_freq * assets_->config.frame_stride_ms / 1000);
        runtime::StreamEvent event;
        std::vector<float> emitted;
        drain_full_hops(emitted, hop);
        if (!emitted.empty()) {
            collected_.insert(collected_.end(), emitted.begin(), emitted.end());
            event.audio_output = runtime::AudioBuffer{assets_->config.sampling_freq, 1, std::move(emitted)};
        }
        return event;
    }

    void set_stream_event_sink(runtime::StreamEventCallback sink) override { sink_ = std::move(sink); }

    runtime::TaskResult finalize() override {
        if (failed_) throw std::runtime_error("GigaEdge Enhance stream failed; restart the stream");
        if (!active_) throw std::runtime_error("GigaEdge Enhance stream has not started");
        const size_t hop = static_cast<size_t>(assets_->config.sampling_freq * assets_->config.frame_stride_ms / 1000);
        const size_t context_frames = static_cast<size_t>(assets_->config.model_input_ctx_len) + 1;
        std::vector<float> final_outputs;
        std::vector<float> resampler_tail;
        if (resampler_) resampler_tail = resampler_->process({}, true);
        else if (linear_resampler_) resampler_tail = linear_resampler_->process({}, true);
        if (!resampler_tail.empty()) {
            model_samples_received_ += static_cast<int64_t>(resampler_tail.size());
            pending_.insert(pending_.end(), resampler_tail.begin(), resampler_tail.end());
        }
        drain_full_hops(final_outputs, hop);
        if (!pending_.empty()) {
            std::vector<float> frame(hop, 0.0f);
            std::copy(pending_.begin(), pending_.end(), frame.begin());
            pending_.clear();
            auto out = process_model_hop(frame, true);
            final_outputs.insert(final_outputs.end(), out.begin(), out.end());
        }
        for (size_t i = 0; i < context_frames; ++i) {
            std::vector<float> zeros(hop, 0.0f);
            auto out = process_model_hop(zeros, false);
            final_outputs.insert(final_outputs.end(), out.begin(), out.end());
        }
        auto target = static_cast<size_t>(std::max<int64_t>(model_samples_received_, 0));
        if (collected_.size() > target) collected_.resize(target);
        const size_t need = target - collected_.size();
        std::vector<float> tail;
        if (need > 0) {
            const size_t take = std::min(need, final_outputs.size());
            tail.assign(final_outputs.begin(), final_outputs.begin() + static_cast<std::ptrdiff_t>(take));
            collected_.insert(collected_.end(), tail.begin(), tail.end());
        }
        if (collected_.size() < target) collected_.resize(target, 0.0f);

        if (sink_) {
            runtime::StreamEvent event;
            if (!tail.empty())
                event.audio_output = runtime::AudioBuffer{assets_->config.sampling_freq, 1, std::move(tail)};
            event.is_final = true;
            sink_(event);
        }
        active_ = false;
        resampler_.reset();
        linear_resampler_.reset();
        stream_rate_ = 0;
        pending_.clear();
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started_));
        runtime::TaskResult result;
        result.audio_output = runtime::AudioBuffer{assets_->config.sampling_freq, 1, std::move(collected_)};
        collected_.clear();
        return result;
    }

    void reset() override {
        active_ = false;
        failed_ = false;
        if (processor_) processor_->reset();
        resampler_.reset();
        linear_resampler_.reset();
        stream_rate_ = 0;
        pending_.clear();
        collected_.clear();
        warm_outputs_remaining_ = static_cast<size_t>(assets_->config.model_input_ctx_len) + 1;
        model_samples_received_ = 0;
    }

private:
    void drain_full_hops(std::vector<float> & output, size_t hop) {
        const size_t count = pending_.size() / hop;
        for (size_t index = 0; index < count; ++index) {
            const auto first = pending_.begin() + static_cast<std::ptrdiff_t>(index * hop);
            auto frame = process_model_hop(std::vector<float>(first, first + static_cast<std::ptrdiff_t>(hop)), true);
            output.insert(output.end(), frame.begin(), frame.end());
        }
        pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(count * hop));
    }

    std::vector<float> process_model_hop(const std::vector<float> & hop, bool allow_zero_shortcut) {
        try {
            auto output = processor_->process_hop(hop, allow_zero_shortcut);
            if (warm_outputs_remaining_ > 0) {
                --warm_outputs_remaining_;
                return {};
            }
            return output;
        } catch (...) {
            failed_ = true;
            if (processor_) processor_->reset();
            throw;
        }
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Network> network_;
    std::unique_ptr<Processor> processor_;
    std::vector<float> pending_;
    std::vector<float> collected_;
    std::unique_ptr<audio::StreamingSoxrResampler> resampler_;
    std::unique_ptr<audio::StreamingLinearResampler> linear_resampler_;
    runtime::StreamEventCallback sink_;
    int stream_rate_ = 0;
    int64_t model_samples_received_ = 0;
    size_t warm_outputs_remaining_ = 0;
    bool active_ = false;
    bool failed_ = false;
    std::chrono::steady_clock::time_point started_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaedge_enhance_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "gigaedge_enhance";
    config.model_resources = [](const std::filesystem::path & path,
                                const std::unordered_map<std::string, std::string> & options) {
        const auto option = options.find("gigaedge_enhance.exec_plan");
        if (option == options.end()) {
            return runtime::ModelResourcePlan{};
        }
        std::string artifact;
        try {
            const auto plan = io::json::parse(option->second);
            const auto * network = plan.find("network");
            const auto * impl = network ? network->find("impl") : nullptr;
            if (!impl || impl->as_string() != "rknn") {
                return runtime::ModelResourcePlan{};
            }
            artifact = io::json::require_string(network->require("artifacts"), "main");
        } catch (const std::runtime_error &) {
            // Session loading reports invalid execution plans.
            return runtime::ModelResourcePlan{};
        }
        // This component is one engine, not a comma-separated ladder, and a Linux
        // filename may contain commas; account for the exact path the session loads.
        std::error_code ec;
        const auto root = std::filesystem::is_directory(path, ec) ? path : path.parent_path();
        const std::filesystem::path resolved_path =
            engine::rknn::resolve_engine_path(artifact, root);
        if (!std::filesystem::is_regular_file(resolved_path, ec)) {
            return runtime::ModelResourcePlan{};
        }
        const auto canonical = std::filesystem::weakly_canonical(resolved_path);
        const auto mib = engine::rknn::engine_memory_mib(resolved_path.string(), "model resources");
        const auto bytes = mib > 0
            ? static_cast<size_t>(mib) * (size_t{1024} * 1024)
            : static_cast<size_t>(std::filesystem::file_size(resolved_path));
        runtime::ModelResourcePlan resources;
        resources.engines.push_back({canonical, bytes});
        resources.resident_bytes = bytes;
        return resources;
    };
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                                std::shared_ptr<const Assets> assets,
                                std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::gigaedge_enhance
