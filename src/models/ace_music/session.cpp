#include "engine/models/ace_music/loader.h"
#include "engine/models/ace_music/decoder.h"
#include "engine/models/ace_music/language_model.h"
#include "engine/models/ace_music/render.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/io/json.h"
#include "engine/framework/io/yaml.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_audio.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/framework/sampling/hf_sampler.h"
#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <regex>
#include <sstream>
#include <string_view>
#include <thread>

namespace engine::models::ace_music {
namespace {

constexpr const char * kFamily = "ace_music";
constexpr int64_t kMaxWindowFrames = 768;

// One renderer, with at most one outstanding window per song.
class RenderWorker {
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::packaged_task<void()>> jobs_;
    bool stopping_ = false;
    std::thread thread_;

public:
    RenderWorker() : thread_([this] {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
            if (jobs_.empty())
                return;
            auto job = std::move(jobs_.front());
            jobs_.pop_front();
            lock.unlock();
            job();
        }
    }) {}

    ~RenderWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        thread_.join();
    }

    std::future<void> submit(std::packaged_task<void()> job) {
        auto done = job.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            jobs_.push_back(std::move(job));
        }
        ready_.notify_one();
        return done;
    }
};

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession,
                      public runtime::IBatchedOfflineVoiceTaskSession, public runtime::StreamingTtsSessionBase {
    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<core::ExecutionContext> encoder_execution_;
    int64_t kv_cache_alignment_ = 1;
    std::unique_ptr<LanguageModel> lm_;
    std::unique_ptr<TextEncoders> encoders_;
    std::unique_ptr<core::ExecutionContext> render_execution_;
    bool stage_release_ = false;
    std::function<void()> prepare_renderer_;
    std::unique_ptr<Denoiser> dit_;
    std::unique_ptr<Decoder> decoder_;
    std::vector<float> silence_;
    std::unique_ptr<RenderWorker> render_worker_;
    sampling::TorchCudaSamplingPolicy sampling_policy_;
    sampling::HfSamplerScratch scratch_;
    int32_t music_first_ = 0, music_last_ = 0, think_end_ = 0, eos_ = 0, im_end_ = 0, text_limit_ = 0;

    int32_t token(const std::string & name) const {
        const auto id = assets_->lm_tokenizer->find_token_id(name);
        if (!id)
            throw std::runtime_error("ACE Music tokenizer is missing " + name);
        return *id;
    }

    int32_t sample(std::vector<float> & scores, const std::vector<int32_t> & generated,
                   const std::string & stage, uint64_t seed, std::mt19937 & random, int32_t offset) {
        sampling::HfSamplingOptions options;
        options.temperature = stage == "abc" ? .7F : 1.0F;
        options.top_k = stage == "music" ? 100 : 30;
        options.top_p = stage == "music" ? .95F : .9F;
        const auto penalty = stage == "music" ? 1.2F : stage == "abc" ? 1.005F : 1.0F;
        const size_t window = stage == "music" ? 50 : stage == "abc" ? 100 : 0;
        if (stage == "music") {
            for (size_t id = 0; id < scores.size(); ++id) {
                const auto original_id = static_cast<int32_t>(id) + offset;
                if ((original_id < music_first_ || original_id > music_last_) &&
                    original_id != eos_ && original_id != im_end_)
                    scores[id] = -std::numeric_limits<float>::infinity();
            }
        } else if (stage == "abc") {
            std::fill(scores.begin() + text_limit_, scores.end(), -std::numeric_limits<float>::infinity());
        }
        // ACE Music applies the penalty once per occurrence in its sliding
        // window, rather than HF's once-per-distinct-token convention.
        for (size_t j = generated.size() > window ? generated.size() - window : 0;
             window && j < generated.size(); ++j) {
            auto & value = scores[static_cast<size_t>(generated[j] - offset)];
            value = value < 0 ? value * penalty : value / penalty;
        }
        sampling::HfTorchSamplingState state;
        state.policy = &sampling_policy_;
        state.seed = seed;
        state.call_index = generated.size();
        state.population_size = assets_->language_model.vocab_size;
        state.token_index_offset = offset;
        return sampling::HfSampler().sample(scores, {}, options, scratch_, random,
            sampling_policy_.cuda_fast_path ? &state : nullptr, "ACE Music " + stage) + offset;
    }

    std::vector<int32_t> sample_stage(const std::string & prefix, const std::string & stage,
                                     uint64_t seed, int64_t depth, int64_t maximum,
                                     const std::function<void(int32_t, bool)> & consume = {}) {
        auto ids = assets_->lm_tokenizer->encode(prefix, true);
        if (static_cast<int64_t>(ids.size()) + maximum > 24576)
            throw runtime::InvalidRequestError("ACE Music prompt and generation exceed the 24576-token context");
        const auto offset = stage == "music" ? std::min({music_first_, eos_, im_end_}) : 0;
        const auto count = stage == "music" ? std::max({music_last_, eos_, im_end_}) - offset + 1 : 0;
        const auto required = static_cast<int64_t>(ids.size()) + maximum;
        // Align only storage. The attention mask and generation limit exclude padding.
        const auto capacity = (required + kv_cache_alignment_ - 1) / kv_cache_alignment_ * kv_cache_alignment_;
        if (capacity > 24576)
            throw runtime::InvalidRequestError("ACE Music kv_cache_alignment exceeds the 24576-token context after padding");
        auto scores = lm_->prefill(ids, depth, capacity, offset, count);
        std::vector<int32_t> generated;
        std::mt19937 random(static_cast<uint32_t>(seed));
        for (int64_t i = 0; i < maximum; ++i) {
            const auto selected = sample(scores, generated, stage, seed, random, offset);
            generated.push_back(selected);
            const bool finished = selected == eos_ || selected == im_end_ ||
                                  (stage == "plan" && selected == think_end_) || i + 1 == maximum;
            if (consume)
                consume(selected, finished);
            if (finished)
                break;
            if (stage == "abc" && assets_->lm_tokenizer->decode(generated).find("</abc>") != std::string::npos)
                break;
            if (i + 1 < maximum)
                scores = lm_->step(selected);
        }
        debug::trace_log_scalar("ace_music." + stage + ".tokens", generated.size());
        return generated;
    }

public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, kFamily, "ACE Music");
        if (task.task != runtime::VoiceTaskKind::AudioGeneration)
            throw runtime::InvalidRequestError("ACE Music requires the gen task");
    }
    std::string family() const override { return "ace_music"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest &) override {
        if (!lm_) {
            auto & execution = execution_context();
            // BackendType::Cuda also covers MUSA, which does not build the CUDA kernels.
            const bool cuda = execution.backend_type() == core::BackendType::Cuda &&
                std::string_view(ggml_backend_name(execution.backend())).rfind("CUDA", 0) == 0;
            const bool cuda_hip = cuda || execution.backend_type() == core::BackendType::Hip;
            const int default_alignment = (cuda_hip || execution.backend_type() == core::BackendType::Vulkan) ? 256 :
                execution.backend_type() == core::BackendType::Metal ? 64 : 1;
            kv_cache_alignment_ = runtime::parse_positive_i64_option(
                options().options, {"ace_music.kv_cache_alignment", "kv_cache_alignment"}, default_alignment);
            if (kv_cache_alignment_ > 24576)
                throw runtime::InvalidRequestError("ACE Music kv_cache_alignment must not exceed 24576");
            const auto llm_storage = assets::parse_tensor_storage_type(
                runtime::find_option(options().options, {"ace_music.llm_weight_type", "llm_weight_type"}).value_or("native"));
            const auto dit_storage = assets::parse_tensor_storage_type(
                runtime::find_option(options().options, {"ace_music.dit_weight_type", "dit_weight_type"}).value_or("native"));
            const auto encoder_storage = assets::parse_tensor_storage_type(
                runtime::find_option(options().options, {"ace_music.text_encoder_weight_type", "text_encoder_weight_type"}).value_or("native"));
            const auto vae_option = runtime::find_option_match(
                options().options, {"ace_music.vae_weight_type", "vae_weight_type"});
            const auto vae_storage = runtime::parse_tensor_storage_option(
                options().options, vae_option ? vae_option->key : "ace_music.vae_weight_type", assets::TensorStorageType::Native,
                {assets::TensorStorageType::Native, assets::TensorStorageType::F16, assets::TensorStorageType::F32});
            const char * decoder_default = "ggml";
#ifdef GGML_CUDA_CUDNN_CONV2D
            if (execution.backend_type() == core::BackendType::Cuda)
                decoder_default = "cudnn";
#endif
            const auto plan_option = runtime::find_option_match(options().options, {"ace_music.exec_plan", "exec_plan"});
            const char * vae_key = "vae";
            if (plan_option && plan_option->key == "exec_plan") {
                // Released clients named the VAE component "decoder". Accept only one component name.
                try {
                    if (io::json::parse(plan_option->value).find("decoder"))
                        vae_key = "decoder";
                } catch (const std::runtime_error & error) {
                    throw runtime::InvalidRequestError(plan_option->key + ": " + error.what());
                }
            }
            const auto plan = runtime::parse_exec_plan(options().options, plan_option ? plan_option->key : "ace_music.exec_plan",
                {{vae_key, decoder_default, {{"ggml", {execution.backend_type()}, {}, {}, {}},
                                               {"cudnn", {core::BackendType::Cuda}, {}, {}, {}},
#ifdef ENGINE_ACE_MUSIC_ANE
                                               {"ane", {core::BackendType::Metal}, {}, {}, {}},
#endif
                                               }},
                 {"text_embedding", "ggml", {{"ggml", {core::BackendType::Cpu, execution.backend_type()}, {}, {}, {}}}},
                 {"text_encoder", "ggml", {{"ggml", {execution.backend_type(), core::BackendType::Cpu}, {}, {}, {}}}}});
            const auto legacy_saver = runtime::find_option(options().options, {"ace_music.mem_saver", "mem_saver"});
            const auto level = runtime::parse_int_option(options().options, {"ace_music.mem_saver_level", "mem_saver_level"});
            if (legacy_saver && level)
                throw runtime::InvalidRequestError("ace_music.mem_saver and ace_music.mem_saver_level are mutually exclusive");
            const int memory_level = legacy_saver ? runtime::parse_bool_option(*legacy_saver, "ace_music.mem_saver")
                                                  : level.value_or(0);
            const bool implicit_gemm = runtime::parse_bool_option(
                runtime::find_option(options().options,
                    {"ace_music.vae_implicit_gemm", "vae_implicit_gemm", "decoder_implicit_gemm"}).value_or("true"),
                "ace_music.vae_implicit_gemm");
            const auto direct_output_conv = runtime::parse_bool_option(
                runtime::find_option(options().options,
                    {"ace_music.vae_direct_output_conv", "vae_direct_output_conv", "decoder_direct_output_conv"}).value_or("false"),
                "ace_music.vae_direct_output_conv");
            auto tile_frames = runtime::parse_int_option(options().options,
                {"ace_music.vae_tile_frames", "vae_tile_frames", "decoder_tile_frames"})
                .value_or(assets_->decoder_chunk_frames);
            if (tile_frames <= assets_->decoder_chunk_overlap || tile_frames > assets_->decoder_chunk_frames)
                throw runtime::InvalidRequestError("ACE Music vae_tile_frames must exceed the decoder overlap and not exceed its checkpoint chunk_frames");
            std::unique_ptr<core::ExecutionContext> encoder_execution;
            const auto encoder_backend = memory_level >= 1 ? core::BackendType::Cpu :
                plan.at("text_encoder").backend.value_or(execution.backend_type());
            const auto embedding_backend = plan.at("text_embedding").backend.value_or(
                cuda_hip ? core::BackendType::Cpu : encoder_backend);
            if (embedding_backend != encoder_backend && embedding_backend != core::BackendType::Cpu)
                throw runtime::InvalidRequestError("ACE Music text_embedding.backend must match the text encoder or be cpu");
            if (embedding_backend == core::BackendType::Cpu && execution.backend_type() != core::BackendType::Cpu)
                encoder_execution = std::make_unique<core::ExecutionContext>(
                    core::BackendConfig{core::BackendType::Cpu, 0, execution.config().threads});
            if (memory_level >= 1)
                tile_frames = std::min<int64_t>(tile_frames, 64);
            const auto perf_mode = runtime::find_option(options().options, {"ace_music.perf_mode", "perf_mode"}).value_or("off");
            if (perf_mode != "off" && perf_mode != "cuda_perf")
                throw runtime::InvalidRequestError("ACE Music perf_mode must be off or cuda_perf");
            const bool cuda_perf = perf_mode == "cuda_perf";
            const bool offline = task_.mode == runtime::RunMode::Offline;
            const auto overlap_option = runtime::find_option(options().options, {"ace_music.pipeline_overlap", "pipeline_overlap"});
            const bool explicit_overlap = overlap_option && runtime::parse_bool_option(*overlap_option, "ace_music.pipeline_overlap");
            const bool release_default =
                memory_level >= 2 && offline && !explicit_overlap;
            stage_release_ = runtime::parse_bool_option(
                runtime::find_option(options().options, {"ace_music.stage_release", "stage_release"}).value_or(release_default ? "true" : "false"),
                "ace_music.stage_release");
            if (stage_release_ && !offline)
                throw runtime::InvalidRequestError("ACE Music stage_release requires offline inference");
            const bool packed_projections = runtime::parse_bool_option(
                runtime::find_option(options().options, {"ace_music.packed_projections", "packed_projections"}).value_or(cuda_perf ? "true" : "false"),
                "ace_music.packed_projections");
            const bool pipeline_overlap = overlap_option ? explicit_overlap : cuda_perf && offline && !stage_release_;
            if (pipeline_overlap && !offline)
                throw runtime::InvalidRequestError("ACE Music pipeline_overlap requires offline inference");
            if (pipeline_overlap && stage_release_)
                throw runtime::InvalidRequestError("ACE Music pipeline_overlap and stage_release cannot both be enabled");
            auto lm_assets = assets_;
            const auto adapter = runtime::find_option(options().options, {"ace_music.lora", "lora"});
            const float strength = runtime::parse_finite_float_option(options().options,
                {"ace_music.lora_scale", "lora_scale"}).value_or(1.0F);
            if (adapter && !adapter->empty() && strength != 0.0F) {
                auto adapted = std::make_shared<Assets>(*assets_);
                adapted->lm = load_lm_adapter(assets_->lm, assets_->resources.model_root() /
                    std::filesystem::u8path(*adapter), strength);
                lm_assets = std::move(adapted);
            }
            auto lm = std::make_unique<LanguageModel>(execution, std::move(lm_assets), llm_storage, packed_projections, stage_release_);
            auto & tower = encoder_execution && encoder_backend == core::BackendType::Cpu ? *encoder_execution : execution;
            auto encoders = std::make_unique<TextEncoders>(tower, assets_, encoder_storage,
                embedding_backend != encoder_backend ? encoder_execution.get() : nullptr);
            if (pipeline_overlap)
                render_execution_ = std::make_unique<core::ExecutionContext>(execution.config());
            const auto impl = plan.at(vae_key).impl == "ane" ? DecoderImpl::Ane :
                plan.at(vae_key).impl == "cudnn" ? DecoderImpl::Cudnn : DecoderImpl::Ggml;
            prepare_renderer_ = [this, dit_storage, impl, tile_frames, direct_output_conv, vae_storage, implicit_gemm] {
                auto & renderer = render_execution_ ? *render_execution_ : execution_context();
                if (!dit_)
                    dit_ = std::make_unique<Denoiser>(renderer, assets_, dit_storage, stage_release_);
                else
                    dit_->restore_weights();
                if (!decoder_)
                    decoder_ = std::make_unique<Decoder>(renderer, assets_, impl, tile_frames,
                        direct_output_conv, vae_storage, implicit_gemm, stage_release_);
            };
            if (!stage_release_) prepare_renderer_();
            silence_ = assets_->dit->require_f32("silence_latents", {1, 10000, 128});
            sampling_policy_ = sampling::resolve_torch_cuda_sampling_policy(execution.backend_type(),
                execution.config().device, "ace_music.rng", "ACE Music",
                sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault);
            music_first_ = token("<|00000|>");
            music_last_ = token("<|32767|>");
            if (music_last_ - music_first_ + 1 != 32768)
                throw std::runtime_error("ACE Music requires 32768 contiguous music token IDs");
            think_end_ = token("</think>");
            eos_ = text_limit_ = token("<|endoftext|>");
            im_end_ = token("<|im_end|>");
            if (pipeline_overlap)
                render_worker_ = std::make_unique<RenderWorker>();
            lm_ = std::move(lm);
            encoder_execution_ = std::move(encoder_execution);
            encoders_ = std::move(encoders);
        }
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (task_.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("ACE Music run requires an offline session");
        return generate(request, false);
    }

    std::vector<runtime::TaskResult> run_batch(const std::vector<runtime::TaskRequest> & requests) override {
        std::vector<runtime::TaskResult> results(requests.size());
        run_batch(requests, [&](size_t i, runtime::TaskResult result) { results[i] = std::move(result); });
        return results;
    }

    void run_batch(const std::vector<runtime::TaskRequest> & requests, const ResultCallback & on_result) override {
        if (task_.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("ACE Music batching requires offline mode");
        std::vector<size_t> order(requests.size());
        std::iota(order.begin(), order.end(), 0);
        const auto depth = [&](size_t i) {
            return runtime::parse_int_option(requests[i].options, {"loop_depth"}).value_or(assets_->default_loop_depth);
        };
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return depth(a) < depth(b); });
        for (size_t first = 0; first < order.size();) {
            const auto started = std::chrono::steady_clock::now();
            std::vector<Song> songs;
            const auto group_depth = depth(order[first]);
            std::vector<size_t> indices;
            while (first < order.size() && songs.size() < LanguageModel::max_batch_size && depth(order[first]) == group_depth) {
                const auto index = order[first++];
                auto song = plan_song(requests[index]);
                if (song.score_only) {
                    on_result(index, std::move(song.result));
                } else {
                    indices.push_back(index);
                    songs.push_back(std::move(song));
                }
            }
            if (songs.empty()) continue;
            generate_music(songs, false, started);
            for (size_t i = 0; i < songs.size(); ++i)
                on_result(indices[i], std::move(songs[i].result));
        }
    }

private:
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override { return generate(request, true); }
    void reset_stream_state() override {}

    struct Song {
        std::string prefix, solver;
        bool score_only = false;
        bool semantic_only = false;
        bool export_semantic = false;
        uint32_t seed;
        int64_t depth, maximum, steps;
        TextConditioning text;
        runtime::TaskResult result;
        std::vector<int32_t> codes;
        std::vector<float> retained, pending;
        int64_t committed = 0;
        int64_t rendered = 0;
    };

    runtime::TaskResult generate(const runtime::TaskRequest & request, bool streaming) {
        const auto started = std::chrono::steady_clock::now();
        std::vector<Song> songs;
        const auto policy = streaming
            ? runtime::parse_streaming_audio_chunk_policy(
                  runtime::find_option(request.options, {"stream_chunk_policy"}).value_or("fixed"))
            : runtime::StreamingAudioChunkPolicy::Fixed;
        const auto frames = streaming
            ? runtime::parse_int_option(request.options, {"stream_frames_per_event"}).value_or(kMaxWindowFrames)
            : kMaxWindowFrames;
        if (frames < 32 || frames > kMaxWindowFrames)
            throw runtime::InvalidRequestError("ACE Music stream_frames_per_event must be between 32 and 768");
        songs.push_back(plan_song(request, streaming));
        if (songs.front().score_only)
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        else
            generate_music(songs, streaming, started, policy, frames);
        return std::move(songs.front().result);
    }

    Song plan_song(const runtime::TaskRequest & request, bool streaming = false) {
        require_prepared("ACE Music generation");
        if (stage_release_) {
            if (dit_) dit_->release_buffers();
            if (decoder_) decoder_->release_buffers();
            lm_->restore_weights();
        }
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "ACE Music");
        if (!request.text_input || request.text_input->text.empty() || request.audio_input)
            throw runtime::InvalidRequestError("ACE Music requires a caption as text and does not accept audio input");
        const auto seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(42);
        Song song;
        const auto stop_after = runtime::find_option(request.options, {"stop_after"}).value_or("audio");
        if (stop_after != "audio" && stop_after != "semantic" && stop_after != "abc")
            throw runtime::InvalidRequestError("ACE Music stop_after must be abc, semantic or audio, got '" + stop_after + "'");
        song.score_only = stop_after == "abc";
        song.semantic_only = stop_after == "semantic";
        if (streaming && (song.score_only || song.semantic_only))
            throw runtime::InvalidRequestError("ACE Music stop_after=" + stop_after + " requires offline mode");
        song.export_semantic = song.semantic_only || runtime::parse_bool_option(
            runtime::find_option(request.options, {"export_semantic"}).value_or("false"), "export_semantic");
        const auto duration = runtime::parse_positive_finite_float_option(request.options, {"duration_sec"}).value_or(30);
        const auto depth = runtime::parse_int_option(request.options, {"loop_depth"}).value_or(assets_->default_loop_depth);
        const auto steps = runtime::parse_int_option(request.options, {"num_inference_steps"}).value_or(15);
        const auto solver = runtime::find_option(request.options, {"sampler_mode"}).value_or("ab3");
        auto abc = runtime::find_option(request.options, {"abc"}).value_or("");
        if (const auto path = runtime::find_option(request.options, {"abc_file"})) {
            if (!abc.empty())
                throw runtime::InvalidRequestError("ACE Music accepts only one of abc and abc_file");
            if (!io::is_existing_file(*path))
                throw runtime::InvalidRequestError("ACE Music abc_file does not exist: " + *path);
            abc = io::read_text_file(*path);
        }
        if (request.options.count("abc") || request.options.count("abc_file")) {
            if (song.score_only)
                throw runtime::InvalidRequestError("ACE Music stop_after=abc requires generating a new score");
            if (abc.find_first_not_of(" \t\r\n") == std::string::npos ||
                abc.find("<abc>") != std::string::npos || abc.find("</abc>") != std::string::npos)
                throw runtime::InvalidRequestError("ACE Music expects nonempty ABC notation without <abc> tags");
        }
        const bool generate_score = runtime::parse_bool_option(
            runtime::find_option(request.options, {"generate_score"}).value_or("false"), "generate_score");
        const bool score = generate_score || song.score_only || !abc.empty();
        if (duration > 600 || duration < .08 || steps < 1)
            throw runtime::InvalidRequestError("ACE Music duration_sec must be 0.08–600 and num_inference_steps must be positive");
        auto lyrics = runtime::find_option(request.options, {"lyrics"}).value_or("");
        if (lyrics.empty())
            lyrics = "[Instrumental]";
        const std::string user = "# Caption\n" + request.text_input->text + "\n\n# Lyric\n" + lyrics + "\n";
        if (text::count_codepoints(user) > 4096)
            throw runtime::InvalidRequestError("ACE Music caption and lyrics must fit a 4096-character prompt");
        const auto chat = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
            "<|im_start|>user\n" + user + "\n\n# Reference\nnone\nuse_abc: " + (score ? "true" : "false") +
            "<|im_end|>\n<|im_start|>assistant\n";
        std::string plan;
        io::ConfigMap metadata;
        const auto duration_text = io::json::stringify_number(duration);
        for (int attempt = 0; attempt < 5; ++attempt) {
            const auto tokens = sample_stage(chat + plan, "plan", seed, depth, 1024);
            plan += assets_->lm_tokenizer->decode(tokens);
            const auto end = plan.find("</think>");
            if (end == std::string::npos)
                throw std::runtime_error("ACE Music language model did not close its plan");
            plan.resize(end + 8);
            const std::regex duration_line(R"((^|\n)duration:[^\n]*)");
            std::smatch match;
            if (!std::regex_search(plan, match, duration_line) ||
                std::regex_replace(match.str(), std::regex(R"(^\s*duration:\s*)"), "") != duration_text) {
                size_t cut = match.empty() ? plan.find("</think>") : static_cast<size_t>(match.position());
                if (!match.empty() && plan[cut] == '\n')
                    ++cut;
                plan = plan.substr(0, cut) + "duration: " + duration_text + "\n";
                continue;
            }
            auto body = plan.substr(0, plan.size() - 8);
            if (body.rfind("<think>", 0) == 0)
                body.erase(0, 7);
            metadata = io::yaml::parse_scalar_mapping(body);
            break;
        }
        if (metadata.empty())
            throw std::runtime_error("ACE Music failed to produce a complete duration-conditioned plan");
        const auto field = [&](const std::string & key) {
            const auto found = metadata.find(key);
            return found == metadata.end() || found->second.empty() || found->second == "unknown" ? "N/A" : found->second;
        };
        const auto caption = field("caption") == "N/A" ? request.text_input->text : field("caption");
        auto language = runtime::find_option(request.options, {"language"}).value_or("auto");
        if (language == "auto")
            language = field("language");
        language = assets_->lyric_language->resolve(language, lyrics);
        const auto prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n" +
            caption + "\n\n# Metas\n- bpm: " + field("bpm") + "\n- timesignature: " + field("timesignature") +
            "\n- keyscale: " + field("keyscale") + "\n- duration: " +
            std::to_string(static_cast<int64_t>(std::ceil(duration))) + " seconds\n<|endoftext|>\n";
        const auto lyric = "# Languages\n" + language + "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n";
        auto prefix = chat + plan;
        if (score && abc.empty()) {
            const auto tokens = sample_stage(prefix + "\n<abc>\n", "abc", seed, depth, 8192);
            abc = assets_->lm_tokenizer->decode(tokens);
            const auto end = abc.find("</abc>");
            if (end == std::string::npos)
                throw std::runtime_error("ACE Music language model did not close its ABC score");
            abc.resize(end);
            song.result.output_artifacts.push_back(runtime::make_text_artifact(
                runtime::ArtifactKind::Custom, "score", abc,
                {{"mime", "text/vnd.abc"}, {"format", "abc"}, {"extension", "abc"}, {"source", "generated"}}));
            if (song.score_only) return song;
        }
        if (score) prefix += "\n<abc>\n" + abc + "</abc>";
        prefix += "\n\n";
        const auto maximum = static_cast<int64_t>(std::floor(duration * 25));
        song.prefix = std::move(prefix);
        song.solver = solver;
        song.seed = seed;
        song.depth = depth;
        song.maximum = maximum;
        song.steps = steps;
        if (!song.semantic_only) {
            song.text = encoders_->encode(prompt, lyric);
            song.result.audio_output = runtime::AudioBuffer{48000, 2, {}};
        }
        return song;
    }

    void generate_music(std::vector<Song> & songs, bool streaming, std::chrono::steady_clock::time_point started,
                        runtime::StreamingAudioChunkPolicy policy = runtime::StreamingAudioChunkPolicy::Fixed,
                        int64_t window_frames = kMaxWindowFrames) {
        const auto max_overlap = std::min<int64_t>(256, window_frames / 2);
        bool first_audio = true;
        const auto publish = [&](Song & song, std::vector<float> samples, bool final) {
            if (samples.empty())
                return;
            if (song.committed == 0 && first_audio) {
                debug::timing_log_scalar("session.ttfa_ms", debug::elapsed_ms(started));
                first_audio = false;
            }
            runtime::AudioBuffer packet{48000, 2, std::move(samples)};
            runtime::append_audio_buffer(*song.result.audio_output, packet);
            if (streaming && stream_event_sink()) {
                runtime::StreamEvent event;
                event.audio_output = std::move(packet);
                event.is_final = final;
                stream_event_sink()(event);
            }
        };
        const auto render = [&](Song & song, const RenderRequest & window, int64_t start, int64_t end, bool final) {
            auto & committed = song.committed;
            auto & pending = song.pending;
            auto & retained = song.retained;
            const auto latent = render_latents(*dit_, song.text, silence_, window);
            // Keep half of a short window for the next crossfade.
            const auto holdback = std::min(max_overlap, (end - start) / 2);
            const auto stable_end = final ? end : end - holdback;
            const auto stable_samples = static_cast<size_t>((stable_end * 1920 - committed) * 2);
            const auto fade = pending.size() / 2;
            size_t offset = 0;
            std::vector<float> next_pending;
            decoder_->decode(latent, committed - start * 1920, [&](const std::vector<float> & piece) {
                auto pcm = piece;
                for (size_t i = 0; i < pcm.size() / 2 && offset / 2 + i < fade; ++i) {
                    const auto frame = offset / 2 + i;
                    const auto weight = fade == 1 ? 0.0F : static_cast<float>(frame) / static_cast<float>(fade - 1);
                    for (size_t channel = 0; channel < 2; ++channel)
                        pcm[2 * i + channel] = (1 - weight) * pending[2 * frame + channel] + weight * pcm[2 * i + channel];
                }
                const auto count = std::min(pcm.size(), offset < stable_samples ? stable_samples - offset : size_t{0});
                publish(song, {pcm.begin(), pcm.begin() + count}, final && offset + count == stable_samples);
                next_pending.insert(next_pending.end(), pcm.begin() + count, pcm.end());
                offset += pcm.size();
            });
            pending = std::move(next_pending);
            committed = stable_end * 1920;
            retained.resize(static_cast<size_t>(start * 128));
            retained.insert(retained.end(), latent.begin(), latent.end());
        };
        // A packaged-task future does not wait on destruction. Drain before
        // request-owned buffers disappear if token generation throws.
        struct PendingRender {
            std::future<void> done;
            ~PendingRender() {
                if (done.valid())
                    done.wait();
            }
        };
        std::vector<PendingRender> pending_renders(songs.size());
        const auto consume = [&](Song & song, int32_t id, bool final) {
            auto & codes = song.codes;
            if (id >= music_first_ && id <= music_last_)
                codes.push_back(id);
            if (final && codes.size() < 2)
                throw std::runtime_error("ACE Music language model generated fewer than two music frames");
            if (song.semantic_only) return;
            const auto previous = song.rendered;
            const auto overlap = std::min(previous, max_overlap);
            const auto start = previous - overlap;
            // Grow cumulative render boundaries, then advance by the window minus its overlap.
            const auto target = policy == runtime::StreamingAudioChunkPolicy::Grow && previous < window_frames
                ? std::min(window_frames, previous == 0 ? 32 : previous * 2)
                : start + window_frames;
            if (!final && static_cast<int64_t>(codes.size()) < target)
                return;
            auto & done = pending_renders[&song - songs.data()].done;
            if (done.valid()) done.get();
            if (static_cast<int64_t>(codes.size()) == previous) {
                if (final) {
                    publish(song, std::move(song.pending), true);
                    song.pending.clear();
                }
                return;
            }
            const auto end = std::min<int64_t>(static_cast<int64_t>(codes.size()), target);
            RenderRequest window;
            window.music_tokens.assign(codes.begin() + start, codes.begin() + end);
            for (auto & token : window.music_tokens) token -= music_first_;
            window.reference.assign(song.retained.begin() + start * 128, song.retained.end());
            window.redo = std::min<int64_t>(overlap, 16);
            window.seed = song.seed;
            window.steps = song.steps;
            window.solver = song.solver;
            song.rendered = end;
            if (render_worker_ && (!final || songs.size() > 1)) {
                done = render_worker_->submit(std::packaged_task<void()>(
                    [&, window = std::move(window), start, end, final] { render(song, window, start, end, final); }));
            } else {
                render(song, window, start, end, final);
            }
        };
        if (stage_release_) {
            // Batch sampling reads song.codes as its repetition history. Keep the
            // final token too, so replay preserves EOS at a window boundary.
            if (songs.size() == 1) {
                auto & song = songs.front();
                song.codes = sample_stage(song.prefix, "music", uint64_t(song.seed) + 1, song.depth, song.maximum);
            } else {
                decode_batch(songs, [](Song & song, int32_t id, bool) { song.codes.push_back(id); });
            }
            lm_->release_buffers();
            if (std::any_of(songs.begin(), songs.end(), [](const Song & song) { return !song.semantic_only; }))
                prepare_renderer_();
            for (auto & song : songs) {
                auto tokens = std::move(song.codes);
                song.codes.clear();
                for (size_t i = 0; i < tokens.size(); ++i)
                    consume(song, tokens[i], i + 1 == tokens.size());
            }
        } else if (songs.size() == 1) {
            auto & song = songs.front();
            sample_stage(song.prefix, "music", uint64_t(song.seed) + 1, song.depth, song.maximum,
                         [&](int32_t id, bool final) { consume(song, id, final); });
        } else {
            decode_batch(songs, consume);
        }
        for (auto & pending : pending_renders)
            if (pending.done.valid()) pending.done.get();
        for (auto & song : songs) {
            if (!song.export_semantic) continue;
            std::ostringstream json;
            json << '[';
            for (size_t i = 0; i < song.codes.size(); ++i) {
                if (i) json << ',';
                json << song.codes[i] - music_first_;
            }
            json << ']';
            song.result.output_artifacts.push_back(runtime::make_text_artifact(
                runtime::ArtifactKind::Custom, "semantic", json.str(),
                {{"mime", "application/vnd.ace-music.semantic+json"}, {"extension", "json"},
                 {"frames", std::to_string(song.codes.size())}}));
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        for (const auto & song : songs)
            debug::trace_log_scalar("ace_music.audio.frames", song.codes.size());
    }

    void decode_batch(std::vector<Song> & songs, const std::function<void(Song &, int32_t, bool)> & consume) {
        const auto offset = std::min({music_first_, eos_, im_end_});
        const auto count = std::max({music_last_, eos_, im_end_}) - offset + 1;
        const auto batch = songs.size();
        std::vector<std::vector<int32_t>> prompts;
        std::vector<std::mt19937> random;
        int64_t common = 24576, limit = 0;
        for (const auto & song : songs) {
            prompts.push_back(assets_->lm_tokenizer->encode(song.prefix, true));
            const auto length = static_cast<int64_t>(prompts.back().size());
            common = std::min(common, length);
            limit = std::max(limit, length + song.maximum);
            random.emplace_back(song.seed + 1);
        }
        const auto capacity = (limit + kv_cache_alignment_ - 1) / kv_cache_alignment_ * kv_cache_alignment_;
        if (capacity > 24576)
            throw runtime::InvalidRequestError("ACE Music batch exceeds the 24576-token context");
        // All lanes share positions. Complete longer prompts by teacher forcing their suffixes.
        std::vector<int32_t> tokens;
        for (const auto & prompt : prompts)
            tokens.insert(tokens.end(), prompt.begin(), prompt.begin() + common);
        debug::trace_log_scalar("ace_music.lm.batch_size", batch);
        auto logits = lm_->prefill(tokens, songs.front().depth, capacity, offset, count, batch);
        std::vector<int32_t> next(batch, eos_);
        std::vector<bool> finished(batch);
        std::vector<float> scores(count);
        size_t remaining = batch;
        for (int64_t pos = common; remaining; ++pos) {
            for (size_t i = 0; i < batch; ++i) {
                if (finished[i]) continue;
                if (pos < static_cast<int64_t>(prompts[i].size())) {
                    next[i] = prompts[i][pos];
                    continue;
                }
                auto & song = songs[i];
                std::copy_n(logits.begin() + i * count, count, scores.begin());
                next[i] = sample(scores, song.codes, "music", uint64_t(song.seed) + 1, random[i], offset);
                finished[i] = next[i] == eos_ || next[i] == im_end_ ||
                              static_cast<int64_t>(song.codes.size()) + 1 == song.maximum;
                consume(song, next[i], finished[i]);
                if (finished[i]) --remaining;
            }
            if (remaining) logits = lm_->step(next);
        }
    }
};

} // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_ace_music_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "ace_music";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

} // namespace engine::models::ace_music
