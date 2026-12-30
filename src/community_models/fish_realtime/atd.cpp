#include "engine/community_models/fish_realtime/session.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "model.h"
#include "turn_decoder.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace engine::community_models::fish_realtime {
namespace {

using Json = io::json::Value;
constexpr size_t chunk_size = 5120;
constexpr size_t overlap = 240;
constexpr int64_t history_frames = 300;
constexpr int64_t chunk_frames = 32;

std::string name(TurnToken token) {
    return std::string(turn_names.at(static_cast<size_t>(token)));
}

struct TurnSequence {
    TurnSequence(modules::Qwen35DecoderRuntime & decoder, int preroll, int soft, int hard)
        : cache(decoder.create_decode_session(16000)), decision(preroll, soft, hard),
          remaining_preroll(preroll), pcm(preroll * chunk_size, 0.0F) {
        history.frames = history_frames;
        history.mel_bins = 128;
        history.encoder_tokens = modules::qwen3_audio_encoder_token_count(history.frames);
        history.values.resize(history.mel_bins * history.frames);
    }

    std::unique_ptr<modules::Qwen35DecoderRuntime::DecodeSession> cache;
    TurnDecoder decision;
    int remaining_preroll;
    std::vector<std::pair<double, double>> playback;
    std::vector<float> pcm;
    modules::Qwen3AudioFeatures history;
    int32_t prefix = 252230;
    Json::Array chunks;

    bool playing() const {
        if (remaining_preroll) return false;
        const double start = chunks.size() * 0.32;
        const double end = (chunks.size() + 1) * 0.32;
        // Both endpoints can round when subtracting timestamps exactly 160 ms apart.
        const double tolerance = 2 * std::numeric_limits<double>::epsilon() * end;
        for (const auto & span : playback) {
            if (std::min(span.second, end) - std::max(span.first, start) >= 0.16 - tolerance) return true;
        }
        return false;
    }

    void append_features(const std::vector<float> & window) {
        const auto next = log_mel(window);
        for (int64_t band = 0; band < history.mel_bins; ++band) {
            auto first = history.values.begin() + band * history_frames;
            std::move(first + chunk_frames, first + history_frames, first);
            std::copy_n(next.values.begin() + band * chunk_frames, chunk_frames,
                first + history_frames - chunk_frames);
        }
    }
};

class AtdSession final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession,
                         public runtime::IStreamingVoiceTaskSession {
public:
    AtdSession(runtime::RunMode mode, const runtime::SessionOptions & options, const Package & package,
        std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), mode_(mode), contract_(std::move(contract)),
          encoder_(make_encoder(package, execution_context())),
          decoder_(package.resources.open_tensor_source("weights"), package.text, execution_context(),
              512ull << 20, 128ull << 20, assets::TensorStorageType::Native) {
        const auto config = package.resources.parse_json("config");
        const auto & turn = config.require("turn_detection");
        const auto & ids = turn.require("turn_token_ids").as_array();
        const auto & names = turn.require("turn_token_names").as_array();
        if (names.size() != turn_names.size() || ids.size() != turn_names.size()) {
            throw std::invalid_argument("invalid Fish ATD turn vocabulary");
        }
        for (size_t i = 0; i < names.size(); ++i) {
            const auto id = ids[i].as_i64();
            if (names[i].as_string() != turn_names[i] || id < 0 || id >= package.text.vocab_size) {
                throw std::invalid_argument("unexpected Fish ATD turn token");
            }
            turn_ids_.push_back(static_cast<int32_t>(id));
        }
        // The tied head only needs the eight turn rows.
        readout_ = decoder_.token_embedding(turn_ids_);
    }

    std::string family() const override { return "fish_atd"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::TurnDetection; }
    runtime::RunMode run_mode() const override { return mode_; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Fish ATD");
        if (request.audio) validate_format(request.audio->sample_rate, request.audio->channels);
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        const auto wall_start = std::chrono::steady_clock::now();
        if (!request.audio_input) throw runtime::InvalidRequestError("Fish ATD requires audio");
        const auto & audio = *request.audio_input;
        validate_format(audio.sample_rate, audio.channels);
        auto sequence = begin(request);
        consume(*sequence, audio.samples);
        auto output = result(*sequence);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(wall_start));
        return output;
    }

    runtime::StreamingPolicy streaming_policy() const override {
        return {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult,
            chunk_size, 0.32};
    }

    void start_stream(const runtime::TaskRequest & request) override {
        reset();
        stream_ = begin(request);
    }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (!stream_) throw std::logic_error("Fish ATD stream has not started");
        validate_format(chunk.sample_rate, chunk.channels);
        runtime::StreamEvent event;
        auto text = consume(*stream_, chunk.samples);
        if (!text.empty()) event.partial_text = runtime::Transcript{std::move(text), {}};
        return event;
    }

    runtime::TaskResult finalize() override {
        if (!stream_) throw std::logic_error("Fish ATD stream has not started");
        auto sequence = std::move(stream_);
        return result(*sequence);
    }

    void reset() override { stream_.reset(); }

private:
    static void validate_format(int rate, int channels) {
        if (rate != 16000 || channels != 1) throw runtime::InvalidRequestError("Fish ATD requires 16 kHz mono PCM");
    }

    std::unique_ptr<TurnSequence> begin(const runtime::TaskRequest & request) {
        require_prepared("Fish ATD");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Fish ATD");
        const int preroll = runtime::parse_int_option(request.options, {"preroll_chunks"}).value_or(4);
        if (preroll < 0 || preroll > 32) throw runtime::InvalidRequestError("preroll_chunks must be in [0, 32]");
        const int soft = runtime::parse_int_option(request.options, {"soft_reset_chunks"}).value_or(906);
        const int hard = runtime::parse_int_option(request.options, {"hard_reset_chunks"}).value_or(2000);
        if (soft < 1 || soft >= hard || hard > 2000 || preroll >= hard) {
            throw runtime::InvalidRequestError("Fish ATD requires soft reset and preroll below the hard limit (max 2000)");
        }
        auto sequence = std::make_unique<TurnSequence>(decoder_, preroll, soft, hard);
        const auto playing = runtime::find_option(request.options, {"playing"});
        if (playing && runtime::parse_bool_option(*playing, "playing")) {
            sequence->playback.emplace_back(0, INFINITY);
        }
        if (const auto spans = runtime::find_option(request.options, {"reply_spans"})) {
            if (!sequence->playback.empty()) throw runtime::InvalidRequestError("use either playing or reply_spans");
            try {
                const auto intervals = io::json::parse(*spans);
                for (const auto & interval : intervals.as_array()) {
                    const auto & pair = interval.as_array();
                    if (pair.size() != 2) throw std::invalid_argument("expected a pair");
                    const auto start = pair[0].as_number();
                    const auto end = pair[1].as_number();
                    if (!(start >= 0 && end > start && std::isfinite(end))) throw std::invalid_argument("bad interval");
                    sequence->playback.emplace_back(start, end);
                }
            } catch (const std::exception &) {
                throw runtime::InvalidRequestError("reply_spans expects a JSON array of [start, end] pairs in seconds");
            }
        }
        return sequence;
    }

    static runtime::TaskResult result(TurnSequence & sequence) {
        if (sequence.chunks.empty()) throw runtime::InvalidRequestError("Fish ATD requires at least 5360 samples");
        runtime::TaskResult result;
        result.custom_schema_output = runtime::CustomSchemaOutput{"fish_atd.v1",
            Json::make_object({{"chunks", Json::make_array(std::move(sequence.chunks))}})};
        return result;
    }

    std::string consume(TurnSequence & sequence, const std::vector<float> & samples) {
        auto & buffer = sequence.pcm;
        buffer.insert(buffer.end(), samples.begin(), samples.end());
        std::string events;
        size_t offset = 0;
        while (buffer.size() - offset >= chunk_size + overlap) {
            const auto first = buffer.begin() + offset;
            sequence.append_features({first, first + chunk_size + overlap});
            const auto hidden = forward(sequence);
            if (sequence.remaining_preroll > 0) {
                --sequence.remaining_preroll;
            } else {
                const auto row = predict(sequence, hidden);
                events += io::json::stringify(row) + "\n";
                sequence.chunks.push_back(row);
            }
            offset += chunk_size;
        }
        buffer.erase(buffer.begin(), buffer.begin() + offset);
        return events;
    }

    std::vector<float> forward(TurnSequence & sequence) {
        const auto audio = encoder_.encode(sequence.history);
        const bool playing = sequence.playing();
        // The reference replaces four pad embeddings with encoder rows 35..38.
        const auto control = decoder_.token_embedding({sequence.prefix, 248070, 248071, playing ? 252235 : 252236});
        const auto width = audio.hidden_size;
        std::vector<float> hidden;
        for (int i = 0; i < 8; ++i) {
            const bool slot = i >= 2 && i < 6;
            const auto & source = slot ? audio.values : control;
            const int row = slot ? 35 + i - 2 : (i < 2 ? i : i - 4);
            auto start = source.begin() + row * width;
            hidden = sequence.cache->run_embedding_step({start, start + width});
        }
        sequence.prefix = 252237;
        return hidden;
    }

    Json predict(TurnSequence & sequence, const std::vector<float> & hidden) const {
        TurnDecoder::Probabilities probabilities;
        for (size_t i = 0; i < probabilities.size(); ++i) {
            probabilities[i] = std::inner_product(hidden.begin(), hidden.end(), readout_.begin() + i * hidden.size(), 0.0F);
            if (!std::isfinite(probabilities[i])) throw std::runtime_error("non-finite Fish ATD logit");
        }
        const auto best = std::max_element(probabilities.begin(), probabilities.end());
        const auto raw = static_cast<TurnToken>(best - probabilities.begin());
        const double maximum = *best;
        double total = 0;
        for (auto & p : probabilities) {
            p = std::exp(p - maximum);
            total += p;
        }
        Json::Object scores;
        for (size_t i = 0; i < probabilities.size(); ++i) {
            probabilities[i] = std::nearbyint(probabilities[i] / total * 100000.0) / 100000.0;
            scores.emplace(turn_names[i], Json::make_number(probabilities[i]));
        }
        const auto decision = sequence.decision.step(raw, probabilities);
        Json::Object row{
            {"chunk", Json::make_number(sequence.chunks.size())},
            {"state", Json::make_string(sequence.playing() ? "<|asst_playing|>" : "<|asst_idle|>")},
            {"t_end_s", Json::make_number((sequence.chunks.size() + 1) * 0.32)},
            {"raw", Json::make_string(name(raw))},
            {"aggregated", Json::make_string(name(decision.aggregated))},
            {"decoded", Json::make_string(name(decision.decoded))},
            {"probs", Json::make_object(std::move(scores))}};
        if (decision.reset != ContextReset::None) {
            sequence.cache->reset();
            sequence.prefix = turn_ids_.at(static_cast<size_t>(decision.reset_prefix));
            std::fill(sequence.history.values.begin(), sequence.history.values.end(), 0.0F);
            row.emplace("reset_reason", Json::make_string(decision.reset == ContextReset::Hard ? "hard" : "quiet"));
        }
        return Json::make_object(std::move(row));
    }

    runtime::RunMode mode_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    modules::Qwen3AudioEncoderRuntime encoder_;
    modules::Qwen35DecoderRuntime decoder_;
    std::vector<int32_t> turn_ids_;
    std::vector<float> readout_;
    std::unique_ptr<TurnSequence> stream_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_fish_atd_loader() {
    runtime::SpecBackedVoiceModelConfig<Package> config;
    config.family = "fish_atd";
    config.load_assets = [](const auto & path) { return load_package(path, "fish_atd"); };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                                std::shared_ptr<const Package> assets, auto contract) {
        if (task.task != runtime::VoiceTaskKind::TurnDetection) {
            throw runtime::InvalidRequestError("Fish ATD requires the turn task");
        }
        runtime::validate_spec_backed_session_options(options, *contract, "fish_atd", "Fish ATD");
        return std::make_unique<AtdSession>(task.mode, options, *assets, std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::fish_realtime
