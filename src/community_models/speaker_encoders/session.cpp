#include "engine/community_models/speaker_encoders/session.h"

#include "graph.h"
#include "engine/framework/core/execution_context.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <ggml-cpp.h>

#include <chrono>
#include <cmath>
#include <cstring>

namespace engine::community_models::speaker_encoders {
namespace {

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
    std::shared_ptr<const Assets> model_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<core::BackendWeightStore> weights_;
    std::unique_ptr<Encoder> encoder_;
    ggml_gallocr_ptr allocator_;

  public:
    Session(const runtime::SessionOptions & options, std::shared_ptr<const Assets> model,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), model_(std::move(model)), contract_(std::move(contract)),
          allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution_context().backend()))) {}
    std::string family() const override { return model_->family; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::SpeakerRecognition; }
    runtime::RunMode run_mode() const override { return runtime::RunMode::Offline; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      family());
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("speaker embedding");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      family());
        const auto started = std::chrono::steady_clock::now();
        if (!request.audio_input) throw runtime::InvalidRequestError("speaker embedding requires audio");
        const auto & audio = *request.audio_input;
        if (audio.channels <= 0 || audio.sample_rate <= 0 || audio.samples.empty() ||
            audio.samples.size() % audio.channels)
            throw runtime::InvalidRequestError("invalid speaker audio");
        const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            audio.samples, audio.sample_rate, audio.channels, 16000);
        if (mono.size() < 2000 || mono.size() > 480000)
            throw runtime::InvalidRequestError("speaker embeddings require a 0.125 to 30 second clip");
        auto & exec = execution_context();
        ggml_context_ptr ctx(ggml_init({8 << 20, nullptr, true}));
        auto c = ctx.get();
        if (!encoder_) {
            auto store = std::make_unique<core::BackendWeightStore>(exec.backend(), exec.backend_type(), family(), 2 << 20);
            auto encoder = family() == "redimnet" ? bind_redimnet(*store, *model_->source, exec.backend_type())
                                                  : bind_wespeaker(*store, *model_->source);
            store->upload();
            weights_ = std::move(store);
            encoder_ = std::move(encoder);
        }
        ModuleBuildContext build{c, nullptr, exec.backend_type(), true};
        const auto data = encoder_->features(mono);
        const auto width = encoder_->feature_width;
        auto input = core::make_tensor(build, GGML_TYPE_F32,
                                       TensorShape::from_dims({static_cast<int64_t>(data.size()) / width, width}));
        ggml_set_input(input.tensor);
        const auto pooled = encoder_->build(build, input);
        const auto & head = encoder_->head;
        auto out = modules::LinearModule({pooled.shape.last_dim(), head.weight.shape.at(0)})
                       .build(build, pooled, head).tensor;
        auto gf = ggml_new_graph_custom(c, 8192, false);
        ggml_build_forward_expand(gf, out);
        core::validate_backend_graph_supported(exec.backend(), gf, model_->family.c_str());
        if (!ggml_gallocr_alloc_graph(allocator_.get(), gf))
            throw std::runtime_error("speaker graph allocation failed");
        core::write_tensor_f32(input, data);
        if (core::compute_backend_graph(exec.backend(), gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("speaker graph execution failed");
        auto embedding = core::read_tensor_f32(out);
        double sum = 0;
        for (float v : embedding)
            sum += double(v) * v;
        if (!(sum > 0) || !std::isfinite(sum)) throw std::runtime_error("invalid speaker embedding");
        const float scale = 1.f / std::sqrt(sum);
        for (auto & v : embedding)
            v *= scale;
        std::vector<std::byte> bytes(ggml_nbytes(out));
        std::memcpy(bytes.data(), embedding.data(), bytes.size());
        runtime::TaskResult result;
        result.output_artifacts.push_back(runtime::make_voice_artifact(
            runtime::ArtifactKind::SpeakerEmbedding, "speaker_embedding", std::move(bytes),
            {{"source_family", family()},
             {"embedding_dim", std::to_string(embedding.size())},
             {"normalization", "l2"},
             {"extension", "f32"},
             {"mime", "application/octet-stream"}}));
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }
};

std::shared_ptr<runtime::IVoiceModelLoader> loader(const std::string & family) {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = family;
    config.load_assets = [family](const std::filesystem::path & path) {
        auto m = std::make_shared<Assets>();
        m->family = family;
        m->resources = model_spec::load_resource_bundle_for_family(path, family);
        m->source = m->resources.open_tensor_source("weights");
        return m;
    };
    config.create_session = [family](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                                     std::shared_ptr<const Assets> m,
                                     std::shared_ptr<const model_spec::ModelContract> contract) {
        if (task.task != runtime::VoiceTaskKind::SpeakerRecognition || task.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError(family + " supports offline speaker embeddings only");
        runtime::validate_spec_backed_session_options(options, *contract, family, family);
        return std::make_unique<Session>(options, std::move(m), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace
std::shared_ptr<runtime::IVoiceModelLoader> make_redimnet_loader() {
    return loader("redimnet");
}
std::shared_ptr<runtime::IVoiceModelLoader> make_wespeaker_loader() {
    return loader("wespeaker");
}
} // namespace engine::community_models::speaker_encoders
