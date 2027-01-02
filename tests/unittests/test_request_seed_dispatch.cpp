// Test the opaque C handles against a tiny recording session. Including the
// facade here exposes its private handle definitions only to this test binary;
// no test hook or extra symbol is added to the public C API.
#include "../../src/capi/audiocpp.cpp"
#include "../../app/workflow/execution.h"
#include "../../app/workflow/workflow.h"
#include "../../app/recipe/cli_recipe.h"
#include "test_assert.h"
#include "engine/framework/audio/wav_writer.h"

#include <chrono>
#include <fstream>
#include <iostream>

namespace {
using engine::test::require;
using engine::test::require_eq;
using Options = std::unordered_map<std::string, std::string>;

struct Record {
    std::vector<Options> prepared, executed;
    bool forward = false;
    size_t loads = 0, created = 0, live = 0;
    std::vector<size_t> live_at_load;
    bool fail_prepare = false, fail_run = false;
    bool output_audio = false;
};

class RecordingSession final : public rt::IOfflineVoiceTaskSession,
                               public rt::IStreamingVoiceTaskSession {
public:
    RecordingSession(std::shared_ptr<Record> record, rt::RunMode mode)
        : record_(std::move(record)), mode_(mode) {
        ++record_->created;
        ++record_->live;
    }
    ~RecordingSession() override { --record_->live; }
    std::string family() const override { return "seed_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Tts; }
    rt::RunMode run_mode() const override { return mode_; }
    void prepare(const rt::SessionPreparationRequest & request) override {
        record_->prepared.push_back(request.options);
        if (record_->fail_prepare) throw std::runtime_error("controlled preparation failure");
        prepared_options_ = request.options;
    }
    rt::TaskResult run(const rt::TaskRequest & request) override {
        record_->executed.push_back(request.options);
        if (record_->fail_run) throw std::runtime_error("controlled execution failure");
        rt::TaskResult out;
        if (record_->output_audio) out.audio_output = rt::AudioBuffer{24000, 1, {0.25f, -0.5f}};
        if (record_->forward) {
            const rt::AudioBuffer audio{24000, 1, {0.1234567f, -0.7654321f}};
            if (record_->executed.size() == 1) {
                out.audio_output = audio;
                out.named_audio_outputs.push_back({"voice", {16000, 1, {0.333333f}}, {}});
                out.artifact_output = rt::make_text_artifact(rt::ArtifactKind::Custom, "test", "payload");
            } else {
                require(request.audio_input && request.audio_input->samples == audio.samples, "exact float audio");
                require(request.voice && request.voice->speaker && request.voice->speaker->audio &&
                    request.voice->speaker->audio->samples == std::vector<float>{0.333333f}, "named reference");
                require(request.input_artifacts.size() == 1 &&
                    request.input_artifacts.front().payload == rt::bytes_from_string("payload"), "artifact payload");
            }
        }
        const auto seed = prepared_options_.find("seed");
        out.text_output = rt::Transcript{seed == prepared_options_.end() ? "omitted" : seed->second, "en"};
        return out;
    }
    rt::StreamingPolicy streaming_policy() const override { return {}; }
    void start_stream(const rt::TaskRequest & request) override { (void)run(request); }
    void reset() override {}
    rt::StreamEvent process_audio_chunk(const rt::AudioChunk &) override { return {}; }
    rt::TaskResult finalize() override { return {}; }
private:
    std::shared_ptr<Record> record_;
    rt::RunMode mode_;
    Options prepared_options_;
};

class Model final : public rt::ILoadedVoiceModel {
public:
    explicit Model(std::shared_ptr<Record> record) : record_(std::move(record)) { metadata_.family = "seed_fixture"; }
    const rt::ModelMetadata & metadata() const noexcept override { return metadata_; }
    const rt::CapabilitySet & capabilities() const noexcept override { return capabilities_; }
    std::unique_ptr<rt::IVoiceTaskSession> create_task_session(const rt::TaskSpec & task, const rt::SessionOptions &) const override {
        return std::make_unique<RecordingSession>(record_, task.mode);
    }
private:
    std::shared_ptr<Record> record_;
    rt::ModelMetadata metadata_;
    rt::CapabilitySet capabilities_;
};

class Loader final : public rt::IVoiceModelLoader {
public:
    explicit Loader(std::shared_ptr<Record> record) : record_(std::move(record)) {}
    std::string family() const override { return "seed_fixture"; }
    bool can_load(const rt::ModelLoadRequest &) const override { return true; }
    rt::ModelInspection inspect(const rt::ModelLoadRequest &) const override { return {}; }
    std::unique_ptr<rt::ILoadedVoiceModel> load(const rt::ModelLoadRequest &) const override {
        ++record_->loads;
        record_->live_at_load.push_back(record_->live);
        return std::make_unique<Model>(record_);
    }
private:
    std::shared_ptr<Record> record_;
};

uint32_t resolved(const Options & options) {
    const auto value = rt::parse_u32_option(options, {"seed"});
    require(value && *value <= 2147483647U, "seed resolved within common range");
    return *value;
}

size_t draws = 0;
void capture(engine::debug::LogLevel, const char * text, void *) {
    if (std::string(text).find("request.seed ") != std::string::npos) ++draws;
    std::cerr << text;
}

audiocpp_session handle(const std::shared_ptr<Record> & record, rt::RunMode mode) {
    audiocpp_session out;
    out.mode = mode;
    out.session = std::make_unique<RecordingSession>(record, mode);
    return out;
}

void capi_prepare_and_run() {
    auto record = std::make_shared<Record>();
    auto session = handle(record, rt::RunMode::Offline);
    std::unique_ptr<audiocpp_request> request(audiocpp_request_create());
    require(audiocpp_request_set_option(request.get(), "seed", "-1") == AUDIOCPP_OK, "set sentinel");
    const auto before = draws;
    require(audiocpp_session_prepare(&session, request.get()) == AUDIOCPP_OK, "explicit prepare");
    const auto prepared = resolved(record->prepared.back());
    audiocpp_result * result = nullptr;
    require(audiocpp_session_run(&session, request.get(), &result) == AUDIOCPP_OK, "run prepared request");
    audiocpp_result_free(result);
    require_eq(resolved(record->executed.back()), prepared, "prepare/run share seed");
    require_eq(draws, before + 1, "prepare/run draw once");
    require_eq(request->request.options.at("seed"), std::string("-1"), "raw sentinel restored");
    require(audiocpp_session_run(&session, request.get(), &result) == AUDIOCPP_OK, "repeat raw request");
    audiocpp_result_free(result);
    require_eq(draws, before + 2, "new invocation draws again, irrespective of collisions");
    require(record->prepared.back() == record->executed.back(), "second invocation prepare/run aligned");

    require(audiocpp_session_prepare(&session, request.get()) == AUDIOCPP_OK, "prepare before mutation");
    const auto changed = draws;
    require(audiocpp_request_set_text(request.get(), "changed", nullptr) == AUDIOCPP_OK, "request mutation");
    require(audiocpp_session_run(&session, request.get(), &result) == AUDIOCPP_OK, "mutated request run");
    audiocpp_result_free(result);
    require_eq(draws, changed + 1, "mutation invalidates pending resolution");
    require_eq(request->request.options.at("seed"), std::string("-1"), "mutated request stays raw");

    require(audiocpp_session_prepare(&session, request.get()) == AUDIOCPP_OK, "prepare before failure");
    record->fail_run = true;
    require(audiocpp_session_run(&session, request.get(), &result) != AUDIOCPP_OK, "controlled failure propagated");
    require_eq(request->request.options.at("seed"), std::string("-1"), "exception restores sentinel");
    record->fail_run = false;
    const auto failed = draws;
    require(audiocpp_session_run(&session, request.get(), &result) == AUDIOCPP_OK, "retry after failure");
    audiocpp_result_free(result);
    require_eq(draws, failed + 1, "failed invocation cannot retain pending seed");
    record->fail_prepare = true;
    require(audiocpp_session_prepare(&session, request.get()) != AUDIOCPP_OK, "explicit prepare failure propagated");
    record->fail_prepare = false;
    const auto prepare_failed = draws;
    require(audiocpp_session_run(&session, request.get(), &result) == AUDIOCPP_OK, "run after failed preparation");
    audiocpp_result_free(result);
    require_eq(draws, prepare_failed + 1, "failed preparation cannot retain seed");

    require(audiocpp_session_prepare(&session, request.get()) == AUDIOCPP_OK, "prepare before fixed seed");
    require(audiocpp_request_set_option(request.get(), "seed", "42") == AUDIOCPP_OK, "set explicit seed");
    const auto fixed = draws;
    require(audiocpp_session_run(&session, request.get(), &result) == AUDIOCPP_OK, "explicit request run");
    audiocpp_result_free(result);
    require_eq(record->executed.back().at("seed"), std::string("42"), "explicit seed untouched");
    require_eq(draws, fixed, "explicit seed never draws");
    require(audiocpp_session_run(&session, nullptr, &result) == AUDIOCPP_OK, "omitted request");
    audiocpp_result_free(result);
    require(record->executed.back().empty(), "omitted seed stays absent");
}

void capi_identity_stream_and_sessions() {
    auto record = std::make_shared<Record>();
    auto stream = handle(record, rt::RunMode::Streaming);
    auto other = handle(record, rt::RunMode::Offline);
    std::unique_ptr<audiocpp_request> request(audiocpp_request_create());
    require(audiocpp_request_set_option(request.get(), "seed", "-1") == AUDIOCPP_OK, "set stream seed");
    require(audiocpp_session_prepare(&stream, request.get()) == AUDIOCPP_OK, "prepare stream");
    const auto stream_seed = resolved(record->prepared.back());
    require(audiocpp_session_prepare(&other, request.get()) == AUDIOCPP_OK, "prepare independent session");
    const auto other_seed = resolved(record->prepared.back());
    const auto before = draws;
    require(audiocpp_stream_start(&stream, request.get()) == AUDIOCPP_OK, "start prepared stream");
    require_eq(resolved(record->executed.back()), stream_seed, "stream retains its own prepared seed");
    audiocpp_result * result = nullptr;
    require(audiocpp_session_run(&other, request.get(), &result) == AUDIOCPP_OK, "run independent session");
    audiocpp_result_free(result);
    require_eq(resolved(record->executed.back()), other_seed, "other session retains own seed");
    require_eq(draws, before, "independent pending resolutions do not redraw");
    require(audiocpp_stream_finish(&stream, &result) == AUDIOCPP_OK, "finish stream");
    audiocpp_result_free(result);
    require(audiocpp_session_prepare(&stream, request.get()) == AUDIOCPP_OK, "prepare before reset");
    require(audiocpp_stream_reset(&stream) == AUDIOCPP_OK, "reset stream");
    const auto reset = draws;
    require(audiocpp_stream_start(&stream, request.get()) == AUDIOCPP_OK, "stream after reset");
    require_eq(draws, reset + 1, "reset invalidates pending resolution");
    require(audiocpp_stream_reset(&stream) == AUDIOCPP_OK, "stop test stream");
    require(audiocpp_session_prepare(&other, request.get()) == AUDIOCPP_OK, "prepare request to release");
    request.reset();
    request.reset(audiocpp_request_create());
    require(audiocpp_request_set_option(request.get(), "seed", "-1") == AUDIOCPP_OK, "new handle seed");
    const auto released = draws;
    require(audiocpp_session_run(&other, request.get(), &result) == AUDIOCPP_OK, "new request after freed handle");
    audiocpp_result_free(result);
    require_eq(draws, released + 1, "freed request identity never matches new handle");
}

void application_dispatch(const std::filesystem::path & root) {
    auto record = std::make_shared<Record>();
    RecordingSession session(record, rt::RunMode::Offline);
    minitts::app::AppBatchRequest batch;
    for (const char * value : {"-1", "42", "-1", ""}) {
        rt::TaskRequest request;
        if (*value) request.options["seed"] = value;
        batch.requests.push_back({std::to_string(batch.requests.size()), std::move(request)});
    }
    const auto before = draws;
    const auto results = minitts::app::run_offline_batch(session, session, batch, minitts::app::AudioMergeMode::None);
    require_eq(draws, before + 2, "batch resolves only sentinel items");
    require(record->prepared.front() == record->executed.front(), "batch first preparation aligned");
    require_eq(record->prepared.size(), size_t{4}, "each item after randomization gets matching preparation");
    require(record->prepared == record->executed, "mixed batch preparation matches every invocation");
    require_eq(results.results[1].result.text_output->text, std::string("42"), "fixed item restores prepared seed");
    require_eq(results.results[3].result.text_output->text, std::string("omitted"), "omitted item cannot inherit random preparation");
    resolved(record->executed[0]); resolved(record->executed[2]);
    require_eq(record->executed[1].at("seed"), std::string("42"), "fixed batch neighbor preserved");
    require(record->executed[3].empty(), "omitted batch neighbor preserved");

    rt::ModelRegistry registry;
    registry.register_loader(std::make_shared<Loader>(record));
    minitts::app::CliRecipeOptions config;
    config.model_paths["tts"] = root;
    config.model_families["tts"] = "seed_fixture";
    minitts::app::CliRecipeModelExecutor executor(registry, std::move(config));
    rt::TaskRequest recipe;
    recipe.options = minitts::app::options_for_recipe_role({{"seed", "42"}, {"tts.seed", "-1"}}, "tts", {"tts"}, true);
    (void)executor.run("tts", {rt::VoiceTaskKind::Tts, rt::RunMode::Offline}, recipe);
    resolved(record->executed.back());
    require(record->prepared.back() == record->executed.back(), "recipe preparation aligned after role overrides");

    const auto workflow = root / "workflow.json";
    std::ofstream(workflow) << "{\"steps\":[{\"id\":\"one\",\"type\":\"model\",\"family\":\"seed_fixture\",\"model\":\".\",\"task\":\"tts\",\"request\":{\"text\":\"hello\",\"seed\":-1}}]}";
    minitts::app::WorkflowRunOptions options;
    options.workflow_path = workflow;
    options.output_dir = root / "outputs";
    options.backend.type = engine::core::BackendType::Cpu;
    minitts::app::run_json_workflow(registry, options);
    resolved(record->executed.back());
    require(record->prepared.back() == record->executed.back(), "workflow preparation aligned");
}

void batch_audio_lifetime() {
    auto record = std::make_shared<Record>();
    record->output_audio = true;
    RecordingSession session(record, rt::RunMode::Offline);
    minitts::app::AppBatchRequest batch;
    batch.requests.push_back({"one", {}});
    batch.requests.push_back({"two", {}});
    const auto complete = minitts::app::run_offline_batch(session, session, batch, minitts::app::AudioMergeMode::None);
    require_eq(complete.results[0].result.audio_output->samples.size(), size_t{2}, "default retains samples");
    const auto no_callback = minitts::app::run_offline_batch(session, session, batch, minitts::app::AudioMergeMode::None, {}, true);
    require_eq(no_callback.results[0].result.audio_output->samples.size(), size_t{2}, "no callback retains samples");
    size_t callbacks = 0;
    const auto callback = [&](size_t, const minitts::app::AppRequestResult & item) {
        require_eq(item.result.audio_output->samples.size(), size_t{2}, "callback sees complete samples");
        ++callbacks;
    };
    const auto released = minitts::app::run_offline_batch(session, session, batch, minitts::app::AudioMergeMode::None, callback, true);
    require_eq(callbacks, size_t{2}, "callback sees both items");
    require(released.results[0].result.audio_output->samples.empty(), "completed samples released");
    require_eq(*released.results[0].released_audio_samples, size_t{2}, "sample count retained");
    const auto merged = minitts::app::run_offline_batch(session, session, batch, minitts::app::AudioMergeMode::Concat, callback, true);
    require_eq(merged.merged_audio->samples.size(), size_t{4}, "concatenation retains audio");
    require_eq(merged.chapters[1].start_sample, int64_t{2}, "chapter boundaries retained");
}
void mixed_batch_seed_restoration(const std::filesystem::path & root) {
    for (const auto & seeds : {std::vector<std::string>{"42", "42", "42"},
                              std::vector<std::string>{"42", "-1", "42"},
                              std::vector<std::string>{"-1", "42", "42"}}) {
        auto record = std::make_shared<Record>();
        RecordingSession session(record, rt::RunMode::Offline);
        minitts::app::AppBatchRequest batch;
        for (const auto & seed : seeds) {
            rt::TaskRequest request;
            request.options["seed"] = seed;
            batch.requests.push_back({std::to_string(batch.requests.size()), std::move(request)});
        }
        const auto results = minitts::app::run_offline_batch(session, session, batch, minitts::app::AudioMergeMode::None);
        require_eq(results.results.back().result.text_output->text, std::string("42"), "final output uses restored prepared seed");
        if (seeds.front() == "42") {
            require_eq(results.results.front().result.text_output->text, results.results.back().result.text_output->text,
                       "fixed first/last outputs match across an intervening random item");
        }
        require_eq(record->prepared.size(), seeds[1] == "42" && seeds[0] == "42" ? size_t{1} : size_t{3},
                   "fixed-only batches preserve prepare-once; randomized batches stay request-aligned");
    }

    auto record = std::make_shared<Record>();
    rt::ModelRegistry registry;
    registry.register_loader(std::make_shared<Loader>(record));
    std::filesystem::create_directories(root / "seeds");
    std::ofstream(root / "seeds/01.txt") << "42";
    std::ofstream(root / "seeds/02.txt") << "-1";
    std::ofstream(root / "seeds/03.txt") << "42";
    minitts::app::WorkflowRunOptions options;
    options.workflow_path = root / "mixed.json";
    options.output_dir = root / "mixed-output";
    options.backend.type = engine::core::BackendType::Cpu;
    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"seeds","type":"batch_inputs","text_dir":"seeds"},
        {"id":"each","type":"model","foreach":"${seeds.items}","model":".","family":"seed_fixture","task":"tts",
         "request":{"text":"test","options":{"seed":"${item.text}"}}}]})";
    minitts::app::run_json_workflow(registry, options);
    require_eq(record->executed.size(), size_t{3}, "workflow tested all mixed items");
    require(record->prepared == record->executed, "workflow cannot retain middle item's prepared seed");
}

void workflow_output_failures(const std::filesystem::path & root) {
    using namespace minitts::app;
    rt::ModelRegistry registry;
    WorkflowRunOptions options;
    options.workflow_path = root / "subtitles.json";
    options.output_dir = root / "subtitles";
    std::ofstream(root / "words.json") << R"([{"word":"hello","start_sample":0,"end_sample":500}])";
    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"srt","type":"format_subtitles","words":"words.json","format":"srt",
         "sample_rate":1000,"output":"${out_dir}/captions.srt"}]})";

    const auto captions = options.output_dir / "captions.srt";
    const auto manifest = options.output_dir / "workflow_manifest.json";
    for (const auto & path : {captions, manifest}) {
        std::filesystem::create_directories(path);
        bool rejected = false;
        try {
            run_json_workflow(registry, options);
        } catch (const std::runtime_error & error) {
            rejected = std::string(error.what()).find(path.filename().string()) != std::string::npos;
        }
        require(rejected, "workflow must report the unwritable output path");
        std::filesystem::remove(path);
    }
    run_json_workflow(registry, options);
    require(std::filesystem::file_size(captions) > 0, "workflow wrote subtitles");
    require(std::filesystem::file_size(manifest) > 0, "workflow wrote manifest");
}

void workflow_custom_handlers(const std::filesystem::path & root) {
    using namespace minitts::app;
    WorkflowRunOptions options;
    options.workflow_path = root / "custom.json";
    options.output_dir = root / "custom";
    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"first","type":"message","greeting":"hello"},
        {"id":"second","type":"inspect","inputs":{"caption":"first.message"}},
        {"id":"third","type":"inspect","inputs":{"caption":"first.message"}},
        {"id":"last","type":"verify_release"}]})";
    int seen = 0;
    WorkflowHandlers handlers;
    handlers["message"].produces_result = true;
    handlers["message"].run = [](const auto & step, WorkflowContext & context) {
        auto & output = context.outputs.at(step.require("id").as_string());
        require(output.fields.count("message") == 1, "custom requested field");
        output.result.text_output = rt::Transcript{step.require("greeting").as_string(), "en"};
    };
    handlers["inspect"].run = [&](const auto & step, WorkflowContext & context) {
        const auto & ref = step.require("inputs").require("caption").as_string();
        const auto & result = context.outputs.at(ref.substr(0, ref.find('.'))).result;
        require(result.text_output && result.text_output->text == "hello", "custom handler input");
        ++seen;
    };
    handlers["verify_release"].run = [&](const auto &, WorkflowContext & context) {
        require(context.outputs.empty(), "release after last custom consumer");
        ++seen;
    };
    rt::ModelRegistry registry;
    run_json_workflow(registry, options, handlers);
    require_eq(seen, 3, "all custom consumers ran");

    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"repeat","type":"verify_release"},
        {"id":"repeat","type":"verify_release"}]})";
    run_json_workflow(registry, options, handlers);
    require_eq(seen, 5, "legacy steps may reuse an ID without typed links");

    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"repeat","type":"message","greeting":"hello"},
        {"id":"repeat","type":"message","greeting":"again"},
        {"id":"read","type":"inspect","inputs":{"caption":"repeat.message"}}]})";
    bool ambiguous = false;
    try {
        run_json_workflow(registry, options, handlers);
    } catch (const std::runtime_error & error) {
        ambiguous = std::string(error.what()).find("ambiguous workflow input source") != std::string::npos;
    }
    require(ambiguous, "typed links require a unique producer");
}

void workflow_bounded_batches(const std::filesystem::path & root) {
    using namespace minitts::app;
    WorkflowRunOptions options;
    options.workflow_path = root / "bounded.json";
    options.output_dir = root / "bounded";
    options.backend.type = engine::core::BackendType::Cpu;
    auto record = std::make_shared<Record>();
    rt::ModelRegistry registry;
    registry.register_loader(std::make_shared<Loader>(record));
    WorkflowHandlers handlers;
    std::vector<size_t> observed;
    int finished = 0;
    handlers["source"].run = [](const auto &, WorkflowContext & ctx) {
        for (int i = 0; i < 5; ++i) ctx.batches["input"].push_back({{"id", std::to_string(i)}});
    };
    handlers["observe"].run = [&](const auto &, WorkflowContext & ctx) {
        require_eq(ctx.values.at("item.id"), std::to_string(observed.size()), "preserve order");
        observed.push_back(record->executed.size());
    };
    handlers["observe"].finish = [&](const auto &, auto &) { ++finished; };
    handlers["collect"].handles_foreach = true;
    handlers["collect"].run = [&](const auto &, WorkflowContext & ctx) {
        require_eq(ctx.batches.at("generated").size(), size_t{5}, "branch retains complete batch");
        require_eq(ctx.values.at("observed.count"), std::string("5"), "aggregate item count");
        require_eq(record->live, size_t{0}, "release model before full batch handler");
        ++finished;
    };
    for (const auto size : {0, 1, 2, 5, 8}) {
        *record = {};
        observed.clear();
        finished = 0;
        std::ofstream(options.workflow_path) << R"({"batch_size":)" << size << R"(,"steps":[
            {"id":"input","type":"source"},
            {"id":"generated","type":"model","model":".","family":"seed_fixture","task":"tts",
             "foreach":"input.items","request":{"text":"${item.id}","seed":42}},
            {"id":"observed","type":"observe","foreach":"${generated.items}"},
            {"id":"all","type":"collect","foreach":"generated.items"}]})";
        run_json_workflow(registry, options, handlers);
        const std::vector<size_t> expected = size == 1 ? std::vector<size_t>{1,2,3,4,5} :
            size == 2 ? std::vector<size_t>{2,2,4,4,5} : std::vector<size_t>{5,5,5,5,5};
        require(observed == expected && finished == 2, "bounded order and single finish");
        require(record->created == 1 && record->prepared.size() == 1, "reuse across slices");
    }
    *record = {};
    std::ofstream(options.workflow_path) << R"({"batch_size":2,"steps":[
        {"id":"input","type":"source"},
        {"id":"first","type":"model","session_id":"shared","model":".","family":"seed_fixture",
         "task":"tts","foreach":"input.items","request":{"text":"first","seed":12}},
        {"id":"second","type":"model","session_id":"shared","foreach":"first.items",
         "request":{"text":"second","seed":24}}]})";
    run_json_workflow(registry, options, handlers);
    require(record->created == 1 && record->prepared.size() == 2 && record->executed.size() == 10,
            "reuse one session with separate preparations");
    for (size_t i = 0; i < 10; ++i) {
        require(record->executed[i] == record->prepared[i / 5], "shared session steps must not interleave");
    }
    for (const auto * value : {"-1", "1.5", "true"}) {
        std::ofstream(options.workflow_path) << R"({"batch_size":)" << value << R"(,"steps":[]})";
        bool rejected = false;
        try {
            run_json_workflow(registry, options);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "invalid workflow batch size");
    }
}

void workflow_session_reuse(const std::filesystem::path & root) {
    auto record = std::make_shared<Record>();
    rt::ModelRegistry registry;
    registry.register_loader(std::make_shared<Loader>(record));
    minitts::app::WorkflowRunOptions options;
    options.workflow_path = root / "reuse.json";
    options.output_dir = root / "reuse";
    options.backend.type = engine::core::BackendType::Cpu;
    std::filesystem::create_directories(root / "prompts");
    std::ofstream(root / "prompts/a.txt") << "first";
    std::ofstream(root / "prompts/b.txt") << "second";
    engine::audio::write_pcm16_wav(root / "two.wav", 16000, 1, std::vector<float>(32000, 0.1f));
    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"start","type":"model","session_id":"shared","model":".","family":"seed_fixture","task":"tts",
         "request":{"text":"start","seed":12}},
        {"id":"inputs","type":"batch_inputs","text_dir":"prompts"},
        {"id":"each","type":"model","session_id":"shared","foreach":"${inputs.items}",
         "request":{"text":"${item.text}","seed":-1}},
        {"id":"other","type":"model","model":".","family":"seed_fixture","task":"tts","request":{"text":"other"}},
        {"id":"chunks","type":"chunked_model","session_id":"shared","chunk_seconds":1,
         "request":{"text":"test","audio":"two.wav","seed":-1}},
        {"id":"last","type":"model","model":".","family":"seed_fixture","task":"tts","request":{"text":"last"}}
    ]})";
    minitts::app::run_json_workflow(registry, options);
    require_eq(record->loads, size_t{3}, "one shared and two independent loads");
    require_eq(record->created, size_t{3}, "reuse session across single, foreach and chunked requests");
    require(record->live_at_load == std::vector<size_t>{0, 1, 0}, "release immediately after last use");
    require_eq(record->executed.size(), size_t{7}, "all requests executed");
    require(record->prepared == record->executed, "fresh preparation for reused requests");
    record->fail_run = true;
    bool failed = false;
    try {
        minitts::app::run_json_workflow(registry, options);
    } catch (const std::runtime_error & e) {
        failed = std::string(e.what()) == "controlled execution failure";
    }
    require(failed && record->live == 0 && record->loads == 4, "fresh workflow releases session on error");

    for (const auto * field : {"task", "model", "session_options", "backend"}) {
        std::ofstream(options.workflow_path) << R"({"steps":[
            {"id":"one","type":"model","session_id":"shared","model":".","task":"tts","request":{}},
            {"id":"two","type":"model","session_id":"shared",")" << field << R"(":"changed","request":{}}]})";
        bool rejected = false;
        try {
            minitts::app::run_json_workflow(registry, options);
        } catch (const std::runtime_error & e) {
            rejected = std::string(e.what()).find("cannot override") != std::string::npos;
        }
        require(rejected && record->loads == 4, "reject session overrides before loading");
    }
    record = std::make_shared<Record>();
    record->forward = true;
    rt::ModelRegistry forwarding;
    forwarding.register_loader(std::make_shared<Loader>(record));
    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"source","type":"model","session_id":"one","model":".","family":"seed_fixture","task":"tts",
         "request":{"text":"test"}},
        {"id":"inputs","type":"batch_inputs","text_dir":"prompts"},
        {"id":"consume","type":"model","session_id":"one","foreach":"${inputs.items}",
         "inputs":{"audio":"source.audio","voice_ref":"source.outputs.voice","artifacts":"source.artifacts"},
         "request":{"text":"${item.text}"}}]})";
    minitts::app::run_json_workflow(forwarding, options);
    require(record->loads == 1 && record->executed.size() == 3, "forward to both consumers");
    require(!std::filesystem::exists(options.output_dir / "source"), "no intermediate files");
}

void workflow_loops_and_recipe_stream(const std::filesystem::path & root) {
    auto record = std::make_shared<Record>();
    rt::ModelRegistry registry;
    registry.register_loader(std::make_shared<Loader>(record));
    minitts::app::WorkflowRunOptions options;
    options.workflow_path = root / "loops.json";
    options.output_dir = root / "outputs";
    options.backend.type = engine::core::BackendType::Cpu;
    std::filesystem::create_directories(root / "texts");
    std::ofstream(root / "texts/one.txt") << "one";
    std::ofstream(root / "texts/two.txt") << "two";
    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"inputs","type":"batch_inputs","text_dir":"texts"},
        {"id":"each","type":"model","foreach":"${inputs.items}","model":".","family":"seed_fixture","task":"tts",
         "request":{"text":"${item.text}","seed":-1}}]})";
    const auto before = draws;
    minitts::app::run_json_workflow(registry, options);
    require_eq(draws, before + 2, "foreach resolves each expanded invocation");
    require_eq(record->prepared.size(), size_t{2}, "foreach prepares each fresh seed");
    require(record->prepared == record->executed, "foreach preparation/execution options aligned");
    record->prepared.clear(); record->executed.clear();

    engine::audio::write_pcm16_wav(root / "input.wav", 16000, 1, std::vector<float>(32000, 0.1f));
    std::ofstream(options.workflow_path) << R"({"steps":[
        {"id":"chunks","type":"chunked_model","model":".","family":"seed_fixture","task":"tts","chunk_seconds":1,
         "request":{"text":"test","audio":"input.wav","seed":-1}}]})";
    const auto chunked = draws;
    minitts::app::run_json_workflow(registry, options);
    require_eq(draws, chunked + 2, "workflow chunks resolve once per model invocation");
    require_eq(record->executed.size(), size_t{2}, "workflow used two audio chunks");
    require(record->prepared == record->executed, "workflow chunk preparation/execution seeds aligned");

    minitts::app::CliRecipeOptions config;
    config.model_paths["tts"] = root;
    config.model_families["tts"] = "seed_fixture";
    minitts::app::CliRecipeModelExecutor executor(registry, std::move(config));
    rt::TaskRequest request;
    request.options = {{"seed", "-1"}};
    const auto streaming = draws;
    (void)executor.stream("tts", {rt::VoiceTaskKind::Tts, rt::RunMode::Streaming}, request, {});
    require_eq(draws, streaming + 1, "streaming recipe resolves once");
    require(record->prepared.back() == record->executed.back(), "streaming recipe prepares resolved request");
}

} // namespace

int main(int argc, char ** argv) {
    engine::debug::configure_logging({true});
    engine::debug::set_log_callback(capture, nullptr);
    const auto start = std::chrono::steady_clock::now();
    const auto root = std::filesystem::temp_directory_path() /
        ("audiocpp-seed-" + std::to_string(start.time_since_epoch().count()));
    std::filesystem::create_directories(root);
    try {
        const bool batch_only = argc > 1 && std::string(argv[1]) == "batch-seed";
        const bool additional_only = batch_only || (argc > 1 && std::string(argv[1]) == "loops");
        if (!additional_only) {
            capi_prepare_and_run();
            capi_identity_stream_and_sessions();
            application_dispatch(root);
        }
        if (!batch_only) {
            workflow_loops_and_recipe_stream(root);
            workflow_session_reuse(root);
            workflow_custom_handlers(root);
            workflow_output_failures(root);
            workflow_bounded_batches(root);
        }
        mixed_batch_seed_restoration(root);
        batch_audio_lifetime();
        std::filesystem::remove_all(root);
        engine::debug::timing_log_scalar("session.wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        std::cout << "request seed dispatch passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::filesystem::remove_all(root);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
