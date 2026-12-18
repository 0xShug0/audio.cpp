#include "engine/models/dbs/session.h"
#include "engine/models/dbs/runtime.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace engine::models::dbs {
namespace {
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(runtime::TaskSpec task, runtime::SessionOptions options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "dbs", "DBS");
        if (task.task != runtime::VoiceTaskKind::SourceSeparation || task.mode != runtime::RunMode::Offline)
            throw std::runtime_error("DBS supports offline source separation");
        const auto backend = execution_context().backend_type();
        const char * default_lstm = "ggml";
#ifdef ENGINE_DBS_CUDNN
        if (backend == core::BackendType::Cuda) default_lstm = "cudnn";
#endif
        const auto plan = runtime::parse_exec_plan(options.options, "dbs.exec_plan",
            {{"lstm", default_lstm, {{"ggml", {backend}, {}, {}, {}},
                                     {"cudnn", {core::BackendType::Cuda}, {}, {}, {}}}}});
        const auto & lstm = plan.at("lstm");
        if (lstm.backend && *lstm.backend != backend)
            throw std::runtime_error("dbs.exec_plan.lstm: must use the session backend");
        const bool cudnn_lstm = lstm.impl == "cudnn";
        if (cudnn_lstm && backend != core::BackendType::Cuda)
            throw std::runtime_error("dbs.exec_plan.lstm: cudnn requires the CUDA session backend");
#ifndef ENGINE_DBS_CUDNN
        if (cudnn_lstm) throw std::runtime_error("dbs.exec_plan.lstm: cuDNN support was not compiled");
#endif
        debug::trace_log_scalar("dbs.lstm.impl", lstm.impl);
        runtime_ = std::make_unique<Runtime>(assets_, execution_context(), cudnn_lstm);
    }
    std::string family() const override { return "dbs"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        if (!request.audio || request.audio->sample_rate != assets_->config.sample_rate || request.audio->channels < 1)
            throw std::runtime_error("DBS requires 44.1 kHz audio");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("DBS run");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "DBS");
        if (!request.audio_input) throw engine::runtime::InvalidRequestError("DBS requires audio input");
        const auto start = std::chrono::steady_clock::now();
        const auto & input = *request.audio_input;
        const auto & c = assets_->config;
        if (input.sample_rate != c.sample_rate || input.channels < 1 || input.samples.empty() ||
            input.samples.size() % input.channels != 0) throw std::runtime_error("Invalid DBS input audio");
        auto mono = audio::mixdown_interleaved_to_mono_average(input.samples, input.channels);
        const auto length = static_cast<int64_t>(mono.size());
        std::vector<float> output;
        if (length <= c.chunk_samples && length > c.chunk_samples / 2) {
            output = runtime_->separate(mono);
        } else {
            output.assign(static_cast<size_t>(3 * length), 0);
            std::vector<float> counter(static_cast<size_t>(length), 0);
            const audio::AudioChunkSpec spec{c.chunk_samples, c.hop_samples, audio::AudioChunkPadMode::Zero};
            std::vector<float> chunk(static_cast<size_t>(c.chunk_samples));
            for (int64_t offset = 0, index = 0;; offset += c.hop_samples, ++index) {
                const auto valid = std::min(c.chunk_samples, length - offset);
                const audio::AudioChunkSpan span{index, offset, valid, offset, 0};
                audio::copy_planar_chunk(chunk, mono, 1, length, span, spec);
                auto separated = runtime_->separate(chunk);
                audio::overlap_add_planar_chunk(output, counter, separated, 3, length, span,
                    std::vector<float>(static_cast<size_t>(c.chunk_samples), 1), audio::AudioChunkCounterMode::SharedAcrossLanes);
                if (offset + c.chunk_samples >= length) break;
            }
            audio::normalize_overlap_added_planar(output, counter, 3, length, audio::AudioChunkCounterMode::SharedAcrossLanes);
        }
        runtime::TaskResult result;
        const char * names[] = {"music", "sfx", "speech"};
        for (int i = 0; i < 3; ++i) {
            runtime::AudioBuffer stem{c.sample_rate, 1,
                std::vector<float>(output.begin() + i * length, output.begin() + (i + 1) * length)};
            result.named_audio_outputs.push_back({names[i], std::move(stem), {}});
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
        return result;
    }
private:
    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Runtime> runtime_;
};
}
std::shared_ptr<runtime::IVoiceModelLoader> make_dbs_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "dbs";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const Assets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
}
