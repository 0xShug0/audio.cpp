#include "engine/community_models/fish_realtime/session.h"

#include "engine/community_models/fish_drama3/backbone.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/moe_options.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/sampling/hf_sampler.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/tokenizers/llama_bpe.h"
#include "model.h"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <utility>

namespace engine::community_models::fish_realtime {
namespace {

namespace fish = engine::models::fish_drama3;
using Options = std::unordered_map<std::string, std::string>;
constexpr int64_t context = 16384;
constexpr size_t max_samples = 16000 * 120;

fish::Drama3BackboneDecoderConfig backbone_config(const Package & package, const Options & options) {
    const auto config = package.resources.parse_json("config");
    const auto & text = config.require("text_config");
    fish::Drama3BackboneDecoderConfig decoder;
    if (text.require("num_experts").as_i64() != decoder.experts ||
        text.require("num_experts_per_tok").as_i64() != decoder.experts_per_token ||
        text.require("shared_expert_intermediate_size").as_i64() != decoder.intermediate_size ||
        text.require("moe_intermediate_size").as_i64() != decoder.intermediate_size) {
        throw std::invalid_argument("unexpected Fish Thinker expert layout");
    }
    decoder.decode_cache_steps = context;
    decoder.moe = runtime::resolve_moe_options(options, "fish_realtime", decoder.moe, decoder.layers);
    return decoder;
}

struct Request {
    std::string system;
    std::string instruction;
    sampling::HfSamplingOptions sampling;
    uint32_t seed;
    bool thinking;
    int limit;
};

std::string prompt_text(const std::string & content) {
    if (content.find("<|") != std::string::npos) {
        throw runtime::InvalidRequestError("Fish Thinker prompt contains a reserved token");
    }
    namespace tn = engine::text::normalization;
    return tn::normalize_unicode(content, tn::UnicodeForm::NFC);
}

class ThinkerSession final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession,
                             public runtime::IStreamingVoiceTaskSession {
public:
    ThinkerSession(runtime::RunMode mode, const runtime::SessionOptions & options,
        std::shared_ptr<const Package> package, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), mode_(mode), contract_(std::move(contract)), package_(std::move(package)),
          tokenizer_({{}, {}, package_->resources.require_file("tokenizer_config"),
              package_->resources.require_file("tokenizer_json"), tokenizers::LlamaBpePreTokenizer::Qwen35}),
          encoder_(make_encoder(*package_, execution_context())),
          backbone_(package_->resources.open_tensor_source("weights"), backbone_config(*package_, options.options),
              execution_context(), 64ull << 20, 8ull << 20, assets::TensorStorageType::Native) {
        if (tokenizer_.find_token_id("<|audio_pad|>") != 248076 ||
            tokenizer_.find_token_id("<|im_end|>") != 248046) {
            throw std::invalid_argument("unexpected Fish Thinker special tokens");
        }
    }

    std::string family() const override { return "fish_realtime"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::Asr; }
    runtime::RunMode run_mode() const override { return mode_; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Fish Thinker");
        if (request.audio) validate_audio(request.audio->sample_rate, request.audio->channels, 0);
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        const auto wall_start = std::chrono::steady_clock::now();
        if (!request.audio_input) throw runtime::InvalidRequestError("Fish Thinker requires input audio");
        const auto & input = *request.audio_input;
        validate_audio(input.sample_rate, input.channels, input.samples.size());
        auto output = generate(parse_request(request), input.samples, {});
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(wall_start));
        return output;
    }

    runtime::StreamingPolicy streaming_policy() const override {
        return {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult, 16000, 1.0};
    }

    void set_stream_event_sink(runtime::StreamEventCallback sink) override { sink_ = std::move(sink); }

    void start_stream(const runtime::TaskRequest & request) override {
        reset();
        request_ = parse_request(request);
    }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (!request_) throw std::logic_error("Fish Thinker stream has not started");
        validate_audio(chunk.sample_rate, chunk.channels, pcm_.size() + chunk.samples.size());
        pcm_.insert(pcm_.end(), chunk.samples.begin(), chunk.samples.end());
        return {};
    }

    runtime::TaskResult finalize() override {
        if (!request_) throw std::logic_error("Fish Thinker stream has not started");
        const auto request = std::exchange(request_, std::nullopt);
        return generate(*request, std::exchange(pcm_, {}), sink_);
    }

    void reset() override {
        request_.reset();
        pcm_.clear();
    }

private:
    static void validate_audio(int rate, int channels, size_t samples) {
        if (rate != 16000 || channels != 1 || samples > max_samples) {
            throw runtime::InvalidRequestError("Fish Thinker expects up to 120 seconds of 16 kHz mono audio");
        }
    }

    Request parse_request(const runtime::TaskRequest & request) const {
        require_prepared("Fish Thinker");
        const auto & options = request.options;
        runtime::validate_spec_backed_request_options(options, request.option_arrays, *contract_, "Fish Thinker");
        Request out;
        out.system = prompt_text(runtime::find_option(options, {"system_prompt"}).value_or(""));
        out.instruction = prompt_text(runtime::find_option(options, {"instruct"}).value_or(
            request.text_input ? request.text_input->text : ""));
        const auto thinking = runtime::find_option(options, {"enable_thinking"});
        out.thinking = !thinking || runtime::parse_bool_option(*thinking, "enable_thinking");
        out.limit = runtime::parse_int_option(options, {"max_tokens"}).value_or(512);
        out.sampling.temperature = runtime::parse_finite_float_option(options, {"temperature"}).value_or(0.6F);
        out.sampling.do_sample = out.sampling.temperature > 0;
        out.sampling.top_p = runtime::parse_finite_float_option(options, {"top_p"}).value_or(0.9F);
        out.sampling.top_k = runtime::parse_int_option(options, {"top_k"}).value_or(30);
        if (out.limit < 1 || out.limit > 2048 || out.sampling.temperature < 0 || out.sampling.temperature > 2 ||
            out.sampling.top_p <= 0 || out.sampling.top_p > 1 || out.sampling.top_k < 0) {
            throw runtime::InvalidRequestError("invalid Fish Thinker generation options");
        }
        const auto seed = runtime::parse_u32_option(options, {"seed"});
        out.seed = seed ? *seed : std::random_device{}();
        return out;
    }

    std::vector<int32_t> prompt_ids(const Request & request, int64_t tokens) const {
        std::string prompt;
        if (!request.system.empty()) prompt = "<|im_start|>system\n" + request.system + "<|im_end|>\n";
        prompt += "<|im_start|>user\n" + request.instruction;
        for (int64_t i = 0; i < tokens; ++i) {
            if (i % 13 == 0) prompt += "<|audio_start|>";
            prompt += "<|audio_pad|>";
            if (i % 13 == 12 || i + 1 == tokens) prompt += "<|audio_end|>";
        }
        prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        if (!request.thinking) prompt += "\n</think>\n\n";
        auto ids = tokenizer_.encode(prompt, true);
        if (std::count(ids.begin(), ids.end(), 248076) != tokens) {
            throw std::runtime_error("Fish Thinker audio token count mismatch");
        }
        if (ids.size() + request.limit > context) throw runtime::InvalidRequestError("Fish Thinker context exceeded");
        return ids;
    }

    runtime::TaskResult generate(const Request & request, std::vector<float> pcm,
        const runtime::StreamEventCallback & sink) {
        if (pcm.empty()) throw runtime::InvalidRequestError("Fish Thinker requires nonempty audio");
        pcm.resize((pcm.size() + 639) / 640 * 640);
        const auto features = log_mel(pcm);
        const auto ids = prompt_ids(request, features.encoder_tokens);
        const auto audio = encoder_.encode(features);
        auto embeddings = backbone_.token_embedding(ids);
        const auto width = audio.hidden_size;
        auto row = audio.values.begin();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == 248076) {
                std::copy_n(row, width, embeddings.begin() + i * width);
                row += width;
            }
        }
        auto cache = backbone_.create_decode_session(context);
        const auto prefill = cache->prefill_embeddings(embeddings, static_cast<int64_t>(ids.size()));
        std::vector<float> hidden(prefill.hidden.end() - width, prefill.hidden.end());
        std::mt19937 rng(request.seed);
        sampling::HfSamplerScratch scratch;
        std::string pending;
        std::string reply;
        bool reasoning = request.thinking;
        bool finished = false;
        for (int i = 0; i < request.limit; ++i) {
            const auto logits = backbone_.lm_head(hidden);
            const auto token = sampling::HfSampler{}.sample(logits, {}, request.sampling, scratch, rng, nullptr, "Fish Thinker");
            if (token == 248046) {
                finished = true;
                break;
            }
            const auto piece = tokenizer_.decode({token});
            if (reasoning) {
                if (piece == "</think>") reasoning = false;
            } else {
                pending += piece;
                auto delta = text::consume_utf8_prefix(pending);
                if (reply.empty()) delta.erase(0, delta.find_first_not_of(" \t\r\n"));
                reply += delta;
                if (sink && !delta.empty()) {
                    runtime::StreamEvent event;
                    event.partial_text = runtime::Transcript{std::move(delta), {}};
                    sink(event);
                }
            }
            if (i + 1 < request.limit) hidden = cache->run_embedding_step(backbone_.token_embedding({token}));
        }
        runtime::TaskResult result;
        result.text_output = runtime::Transcript{std::move(reply), {}};
        using Json = io::json::Value;
        result.custom_schema_output = runtime::CustomSchemaOutput{"fish_realtime.v1", Json::make_object({
            {"finish_reason", Json::make_string(finished ? "stop" : "length")},
            {"audio_tokens", Json::make_number(audio.tokens)}
        })};
        return result;
    }

    runtime::RunMode mode_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::shared_ptr<const Package> package_;
    tokenizers::LlamaBpeTokenizer tokenizer_;
    modules::Qwen3AudioEncoderRuntime encoder_;
    fish::Drama3BackboneDecoderRuntime backbone_;
    std::optional<Request> request_;
    std::vector<float> pcm_;
    runtime::StreamEventCallback sink_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_fish_realtime_loader() {
    runtime::SpecBackedVoiceModelConfig<Package> config;
    config.family = "fish_realtime";
    config.load_assets = [](const auto & path) { return load_package(path, "fish_realtime"); };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                                std::shared_ptr<const Package> assets, auto contract) {
        if (task.task != runtime::VoiceTaskKind::Asr) {
            throw runtime::InvalidRequestError("Fish Thinker requires the asr task");
        }
        runtime::validate_spec_backed_session_options(options, *contract, "fish_realtime", "Fish Thinker");
        return std::make_unique<ThinkerSession>(task.mode, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::fish_realtime
