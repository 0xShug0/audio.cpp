#include "engine/community_models/kitten_tts/predictor.h"

#include "engine/community_models/kitten_tts/assets.h"
#include "engine/community_models/kitten_tts/plbert.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"
#include "engine/framework/modules/lookup_modules.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::kitten_tts {

namespace core = engine::core;
namespace modules = engine::modules;

namespace {

using engine::debug::measure_ms;

int64_t checked_capacity(int64_t value, int64_t max_value) {
    if (value <= 0 || max_value <= 0) {
        throw std::runtime_error("kitten capacity must be positive");
    }
    if (value > max_value) {
        throw std::runtime_error("kitten requested capacity exceeds maximum");
    }
    return value;
}

struct PredictorPreTailOutputs {
    std::vector<int32_t> durations;
    const ggml_tensor * duration_tokens = nullptr;
    const ggml_tensor * text_tokens = nullptr;
    int64_t expanded_encoder_rows = 0;
};

class PredictorPreTailGraphRuntime {
  public:
    PredictorPreTailGraphRuntime(const KittenWeights &weights, ggml_backend_t backend, int n_threads,
                                 bool use_device_backend, KittenPredictorGraphConfig graph_config)
        : weights_(&weights), backend_(backend), duration_backend_(backend), text_backend_(backend),
          n_threads_(std::max(1, n_threads)), graph_config_(graph_config) {
        (void)use_device_backend;
    }

    ~PredictorPreTailGraphRuntime() = default;

    PredictorPreTailOutputs run(const ggml_tensor * hidden, const std::vector<int32_t> & input_ids,
                                const std::vector<float> & style_predictor, float speed, int64_t token_capacity) {
        const auto count = static_cast<int64_t>(input_ids.size());
        if (count <= 0 || count > token_capacity) throw std::runtime_error("Kitten input exceeds predictor capacity");
        auto & prepared = session_for_capacity(token_capacity, true);
        auto & duration = duration_session(prepared);
        auto & text = text_session(prepared);
        PredictorPreTailOutputs out;
        duration.run(hidden, count, style_predictor, speed, out.durations);
        std::vector<int32_t> padded_ids(static_cast<size_t>(token_capacity), 0);
        std::copy(input_ids.begin(), input_ids.end(), padded_ids.begin());
        text.run(padded_ids, count);
        out.durations.resize(static_cast<size_t>(count));
        out.expanded_encoder_rows = std::accumulate(out.durations.begin(), out.durations.end(), int64_t{0});
        out.duration_tokens = duration.duration_features_tc.tensor;
        out.text_tokens = text.text_features_tc.tensor;
        return out;
    }

    void prepare_capacity(int64_t count) {
        auto & prepared = session_for_capacity(count, true);
        (void)duration_session(prepared);
        (void)text_session(prepared);
    }

  private:
    struct DurationSession {
        const KittenWeights *weights = nullptr;
        int64_t token_count = 0;
        int n_threads = 1;
        KittenPredictorGraphConfig graph_config = {};
        ggml_backend_t backend = nullptr;
        ggml_context *ctx = nullptr;
        ggml_cgraph *graph = nullptr;
        ggml_gallocr_t gallocr = nullptr;
        ggml_backend_graph_plan_t plan = nullptr;
        core::TensorValue plbert_hidden_tc = {};
        modules::StyleTts2PredictorModule predictor{modules::LSTMConcatOrder::Balanced};
        core::TensorValue style_predictor = {};
        core::TensorValue speed = {};
        core::TensorValue durations_scaled = {};
        core::TensorValue duration_features_tc = {};

        DurationSession(const KittenWeights &weights_in, ggml_backend_t backend_in, int64_t token_count_in,
                        bool use_valid_mask_in, int n_threads_in, KittenPredictorGraphConfig graph_config_in)
            : weights(&weights_in), token_count(token_count_in),
              n_threads(n_threads_in), graph_config(graph_config_in), backend(backend_in) {
            ggml_init_params params = {};
            params.mem_size = graph_config.duration_graph_bytes;
            params.mem_buffer = nullptr;
            params.no_alloc = true;
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize ggml context for Kitten predictor pre-tail");
            }

            try {

                core::ModuleBuildContext build_ctx = {};
                build_ctx.ggml = ctx;
                build_ctx.backend_type = core::backend_type(backend);
                build_ctx.module_instance_name = "kitten_predictor_pretail";

                plbert_hidden_tc = core::make_tensor(build_ctx, GGML_TYPE_F32,
                                                     core::TensorShape::from_dims({token_count, weights->hidden_dim}));
                if (use_valid_mask_in) {
                    predictor.prepare_mask(build_ctx, token_count);
                }
                style_predictor =
                    core::make_tensor(build_ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, weights->style_dim}));
                speed = core::make_tensor(build_ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1}));
                ggml_set_input(plbert_hidden_tc.tensor);
                ggml_set_input(style_predictor.tensor);
                ggml_set_input(speed.tensor);

                const auto result = predictor.duration(build_ctx, *weights, plbert_hidden_tc, style_predictor,
                                                       speed);
                duration_features_tc = result.features;
                durations_scaled = result.scaled;
                ggml_set_output(durations_scaled.tensor);
                if (durations_scaled.tensor->view_src != nullptr) {
                    ggml_set_output(durations_scaled.tensor->view_src);
                }
                ggml_set_output(duration_features_tc.tensor);
                if (duration_features_tc.tensor->view_src != nullptr) {
                    ggml_set_output(duration_features_tc.tensor->view_src);
                }

                graph = ggml_new_graph_custom(ctx, graph_config.graph_node_capacity, false);
                ggml_build_forward_expand(graph, durations_scaled.tensor);
                ggml_build_forward_expand(graph, duration_features_tc.tensor);

                core::set_backend_threads(backend, n_threads);
                const double alloc_ms = measure_ms([&]() {
                    gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    if (gallocr == nullptr || !ggml_gallocr_reserve(gallocr, graph) ||
                        !ggml_gallocr_alloc_graph(gallocr, graph)) {
                        throw std::runtime_error("failed to allocate Kitten predictor pre-tail graph tensors");
                    }
                });
                if (engine::core::uses_host_graph_plan(backend)) {
                    plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                    if (!plan) {
                        throw std::runtime_error("failed to create Kitten predictor pre-tail plan");
                    }
                }
                const double zero_state_upload_ms = measure_ms([&]() { predictor.initialize_states(); });
                const double input_init_ms = measure_ms([&]() {
                    std::vector<float> hidden(static_cast<size_t>(token_count * weights->hidden_dim), 0.0f);
                    std::vector<float> style(static_cast<size_t>(weights->style_dim), 0.0f);
                    float speed_value = 1.0f;
                    core::write_tensor_f32(plbert_hidden_tc, hidden);
                    predictor.set_valid_tokens(token_count);
                    core::write_tensor_f32(style_predictor, style);
                    core::write_tensor_f32(speed, &speed_value, 1);
                });
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_duration_alloc_ms", alloc_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_duration_zero_state_upload_ms",
                                                 zero_state_upload_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_duration_input_init_ms", input_init_ms);
            } catch (...) {
                core::release_backend_graph_resources(backend, graph);
                if (gallocr) {
                    ggml_gallocr_free(gallocr);
                    gallocr = nullptr;
                }
                if (ctx) {
                    ggml_free(ctx);
                }
                ctx = nullptr;
                throw;
            }
        }

        ~DurationSession() {
            if (plan) {
                engine::core::free_backend_graph_plan(backend, plan);
            }
            core::release_backend_graph_resources(backend, graph);
            if (gallocr) {
                ggml_gallocr_free(gallocr);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        void run(const ggml_tensor * hidden_tensor, int64_t valid_token_count,
                 const std::vector<float> &style_predictor_host, float speed_host, std::vector<int32_t> &durations_out) {
            if (valid_token_count <= 0 || valid_token_count > token_count) {
                throw std::runtime_error("kitten predictor duration valid token count "
                                         "exceeds prepared capacity");
            }
            const double input_upload_ms = measure_ms([&]() {
                ggml_backend_tensor_copy(hidden_tensor, plbert_hidden_tc.tensor);
                predictor.set_valid_tokens(valid_token_count);
                core::write_tensor_f32(style_predictor, style_predictor_host);
                core::write_tensor_f32(speed, &speed_host, 1);
            });
            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            const double graph_compute_ms =
                measure_ms([&]() { status = core::compute_backend_graph(backend, graph, plan); });
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kitten predictor pre-tail compute failed: ") +
                                         ggml_status_to_string(status));
            }

            std::vector<float> durations_f;
            const double duration_read_ms =
                measure_ms([&]() { durations_f = core::read_tensor_f32(durations_scaled.tensor); });
            durations_out.resize(static_cast<size_t>(token_count), 1);
            for (int64_t i = 0; i < token_count; ++i) {
                const auto rounded = static_cast<int32_t>(std::nearbyint(durations_f[static_cast<size_t>(i)]));
                durations_out[static_cast<size_t>(i)] =
                    std::clamp<int32_t>(rounded, 1, static_cast<int32_t>(weights->max_dur));
            }
            engine::debug::timing_log_scalar("kitten.predictor_duration.input_upload_ms", input_upload_ms);
            engine::debug::timing_log_scalar("kitten.predictor_duration.graph.compute_ms", graph_compute_ms);
            engine::debug::timing_log_scalar("kitten.predictor_duration.duration_read_ms", duration_read_ms);
        }
    };

    struct TextSession {
        const KittenWeights *weights = nullptr;
        int64_t token_count = 0;
        int n_threads = 1;
        KittenPredictorGraphConfig graph_config = {};
        ggml_backend_t backend = nullptr;
        ggml_context *ctx = nullptr;
        ggml_cgraph *graph = nullptr;
        ggml_gallocr_t gallocr = nullptr;
        ggml_backend_graph_plan_t plan = nullptr;
        core::TensorValue input_ids = {};
        modules::StyleTts2PredictorModule predictor{modules::LSTMConcatOrder::Balanced};
        core::TensorValue text_features_tc = {};

        TextSession(const KittenWeights &weights_in, ggml_backend_t backend_in, int64_t token_count_in,
                    bool use_valid_mask_in, int n_threads_in, KittenPredictorGraphConfig graph_config_in)
            : weights(&weights_in), token_count(token_count_in),
              n_threads(n_threads_in), graph_config(graph_config_in), backend(backend_in) {
            ggml_init_params params = {};
            params.mem_size = graph_config.text_graph_bytes;
            params.mem_buffer = nullptr;
            params.no_alloc = true;
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize ggml context for Kitten predictor text path");
            }

            try {

                core::ModuleBuildContext build_ctx = {};
                build_ctx.ggml = ctx;
                build_ctx.backend_type = core::backend_type(backend);
                build_ctx.module_instance_name = "kitten_predictor_text";

                input_ids = core::make_tensor(build_ctx, GGML_TYPE_I32, core::TensorShape::from_dims({token_count}));
                ggml_set_input(input_ids.tensor);
                if (use_valid_mask_in) {
                    predictor.prepare_mask(build_ctx, token_count);
                }

                const auto text_lstm_sequence = predictor.text(
                    build_ctx, weights->text_encoder, input_ids);
                text_features_tc = text_lstm_sequence;
                ggml_set_output(text_features_tc.tensor);

                graph = ggml_new_graph_custom(ctx, graph_config.graph_node_capacity, false);
                ggml_build_forward_expand(graph, text_features_tc.tensor);

                core::set_backend_threads(backend, n_threads);
                const double alloc_ms = measure_ms([&]() {
                    gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    if (gallocr == nullptr || !ggml_gallocr_reserve(gallocr, graph) ||
                        !ggml_gallocr_alloc_graph(gallocr, graph)) {
                        throw std::runtime_error("failed to allocate Kitten predictor text graph tensors");
                    }
                });
                if (engine::core::uses_host_graph_plan(backend)) {
                    plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                    if (!plan) {
                        throw std::runtime_error("failed to create Kitten predictor text plan");
                    }
                }
                const double zero_state_upload_ms = measure_ms([&]() { predictor.initialize_states(); });
                const double input_init_ms = measure_ms([&]() {
                    std::vector<int32_t> ids(static_cast<size_t>(token_count), 0);
                    core::write_tensor_i32(input_ids, ids);
                    predictor.set_valid_tokens(token_count);
                });
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_text_alloc_ms", alloc_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_text_zero_state_upload_ms",
                                                 zero_state_upload_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_text_input_init_ms", input_init_ms);
            } catch (...) {
                core::release_backend_graph_resources(backend, graph);
                if (gallocr) {
                    ggml_gallocr_free(gallocr);
                    gallocr = nullptr;
                }
                if (ctx) {
                    ggml_free(ctx);
                }
                ctx = nullptr;
                throw;
            }
        }

        ~TextSession() {
            if (plan) {
                engine::core::free_backend_graph_plan(backend, plan);
            }
            core::release_backend_graph_resources(backend, graph);
            if (gallocr) {
                ggml_gallocr_free(gallocr);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        void run(const std::vector<int32_t> &input_ids_host, int64_t valid_token_count) {
            if (valid_token_count <= 0 || valid_token_count > token_count) {
                throw std::runtime_error("kitten predictor text valid token count "
                                         "exceeds prepared capacity");
            }
            const double input_upload_ms = measure_ms([&]() {
                core::write_tensor_i32(input_ids, input_ids_host);
                predictor.set_valid_tokens(valid_token_count);
            });
            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            const double graph_compute_ms =
                measure_ms([&]() { status = core::compute_backend_graph(backend, graph, plan); });
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kitten predictor text compute failed: ") +
                                         ggml_status_to_string(status));
            }
            engine::debug::timing_log_scalar("kitten.predictor_text.input_upload_ms", input_upload_ms);
            engine::debug::timing_log_scalar("kitten.predictor_text.graph.compute_ms", graph_compute_ms);
        }
    };

    const KittenWeights *weights_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_t duration_backend_ = nullptr;
    ggml_backend_t text_backend_ = nullptr;
    int n_threads_ = 1;
    KittenPredictorGraphConfig graph_config_ = {};

    struct PreparedPreTailSession {
        int64_t token_count = 0;
        bool use_valid_mask = false;
        std::unique_ptr<DurationSession> duration;
        std::unique_ptr<TextSession> text;
    };

    PreparedPreTailSession session_;

    PreparedPreTailSession &session_for_capacity(int64_t token_count, bool use_valid_mask) {
        if (token_count <= 0) {
            throw std::runtime_error("kitten predictor pre-tail capacity must be positive");
        }
        if (session_.token_count == token_count && session_.use_valid_mask == use_valid_mask) {
            return session_;
        }
        PreparedPreTailSession session;
        session.token_count = token_count;
        session.use_valid_mask = use_valid_mask;
        session_ = std::move(session);
        return session_;
    }

    DurationSession &duration_session(PreparedPreTailSession &prepared) {
        if (!prepared.duration) {
            const double build_ms = measure_ms([&]() {
                prepared.duration =
                    std::make_unique<DurationSession>(*weights_, duration_backend_, prepared.token_count,
                                                      prepared.use_valid_mask, n_threads_, graph_config_);
            });
            engine::debug::timing_log_scalar("kitten.graph.build.predictor_duration_ms", build_ms);
        }
        return *prepared.duration;
    }

    TextSession &text_session(PreparedPreTailSession &prepared) {
        if (!prepared.text) {
            const double build_ms = measure_ms([&]() {
                prepared.text = std::make_unique<TextSession>(*weights_, text_backend_, prepared.token_count,
                                                              prepared.use_valid_mask, n_threads_, graph_config_);
            });
            engine::debug::timing_log_scalar("kitten.graph.build.predictor_text_ms", build_ms);
        }
        return *prepared.text;
    }
};

class PredictorTailGraphRuntime {
  public:
    PredictorTailGraphRuntime(const KittenWeights &weights, ggml_backend_t backend, int n_threads,
                              bool use_device_backend, KittenPredictorGraphConfig graph_config)
        : weights_(&weights), backend_(backend), n_threads_(std::max(1, n_threads)),
          use_device_backend_(use_device_backend), graph_config_(graph_config) {}

    PredictorOutputs run(const PredictorPreTailOutputs &pre_tail, const std::vector<float> &style_predictor,
                         const std::vector<float> &style_decoder) {
        return session_for(pre_tail.expanded_encoder_rows, pre_tail.duration_tokens->ne[1])
            .run(pre_tail, style_predictor, style_decoder);
    }

  private:
    struct Session {
        const KittenWeights *weights = nullptr;
        int64_t frames = 0;
        int64_t token_count = 0;
        int n_threads = 1;
        bool use_device_backend = false;
        KittenPredictorGraphConfig graph_config = {};
        ggml_context *ctx = nullptr;
        ggml_tensor * encoder_tokens = nullptr;
        ggml_tensor * text_tokens = nullptr;
        ggml_tensor * frame_ids = nullptr;
        ggml_tensor *shared_in = nullptr;
        ggml_tensor *asr_in = nullptr;
        ggml_tensor *style_predictor_in = nullptr;
        ggml_tensor *style_decoder_in = nullptr;
        ggml_tensor *f0_out = nullptr;
        ggml_tensor *decoder_x_out = nullptr;
        ggml_cgraph *graph = nullptr;
        ggml_backend_t backend = nullptr;
        ggml_gallocr_t gallocr = nullptr;
        ggml_backend_graph_plan_t plan = nullptr;

        Session(const KittenWeights &weights_in, ggml_backend_t backend_in, int64_t frames_in, int n_threads_in,
                bool use_device_backend_in, KittenPredictorGraphConfig graph_config_in, int64_t token_count_in)
            : weights(&weights_in), frames(frames_in), token_count(token_count_in), n_threads(n_threads_in),
              use_device_backend(use_device_backend_in), graph_config(graph_config_in), backend(backend_in) {
            ggml_init_params params{
                /*.mem_size   =*/graph_config.tail_graph_bytes,
                /*.mem_buffer =*/nullptr,
                /*.no_alloc   =*/true,
            };
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize ggml context for Kitten predictor tail");
            }

            try {
                double define_prosody_ms = 0.0;
                double define_decoder_ms = 0.0;
                double define_expand_ms = 0.0;
                modules::StyleTts2PredictorModule predictor(modules::LSTMConcatOrder::Balanced);
                const double define_ms = measure_ms([&]() {
                    encoder_tokens = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights->predictor.shared.input_size, token_count);
                    text_tokens = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights->hidden_dim, token_count);
                    frame_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, frames);
                    ggml_set_input(encoder_tokens);
                    ggml_set_input(text_tokens);
                    ggml_set_input(frame_ids);
                    style_predictor_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights->style_dim, 1);
                    style_decoder_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights->style_dim, 1);
                    ggml_set_input(style_predictor_in);
                    ggml_set_input(style_decoder_in);
                    core::ModuleBuildContext build_ctx = {};
                    build_ctx.ggml = ctx;
                build_ctx.backend_type = core::backend_type(backend);
                    const auto style_predictor = core::wrap_tensor(
                        style_predictor_in, core::TensorShape::from_dims({1, weights->style_dim}), GGML_TYPE_F32);
                    const auto style_decoder = core::wrap_tensor(
                        style_decoder_in, core::TensorShape::from_dims({1, weights->style_dim}), GGML_TYPE_F32);

                    const auto ids = core::wrap_tensor(frame_ids, core::TensorShape::from_dims({frames}), GGML_TYPE_I32);
                    const auto encoded = modules::EmbeddingModule({token_count, weights->predictor.shared.input_size}).build(
                        build_ctx, ids, core::wrap_tensor(encoder_tokens,
                            core::TensorShape::from_dims({token_count, weights->predictor.shared.input_size}), GGML_TYPE_F32));
                    const auto shared = predictor.bidirectional(build_ctx, encoded, weights->predictor.shared, nullptr);
                    shared_in = ggml_cont(ctx, ggml_transpose(ctx, shared.tensor));
                    const auto asr = modules::EmbeddingModule({token_count, weights->hidden_dim}).build(
                        build_ctx, ids, core::wrap_tensor(text_tokens,
                            core::TensorShape::from_dims({token_count, weights->hidden_dim}), GGML_TYPE_F32));
                    asr_in = ggml_cont(ctx, ggml_transpose(ctx, asr.tensor));
                    const modules::StyleTts2PredictorTailModule tail{
                        modules::StyleTts2GeneratorConfig::Normalization::GgmlNorm, nullptr};
                    const auto result = tail.build(build_ctx, *weights, shared_in, asr_in, style_predictor, style_decoder);
                    f0_out = result.f0;
                    decoder_x_out = ggml_cont(ctx, result.decoder);
                    define_prosody_ms = result.prosody_ms;
                    define_decoder_ms = result.decoder_ms;
                    define_expand_ms = measure_ms([&]() {
                        for (ggml_tensor *output_tensor : {f0_out, decoder_x_out}) {
                            ggml_set_output(output_tensor);
                            for (ggml_tensor *backing = output_tensor->view_src; backing != nullptr;
                                 backing = backing->view_src) {
                                ggml_set_output(backing);
                            }
                        }
                        graph = ggml_new_graph_custom(ctx, graph_config.graph_node_capacity, false);
                        ggml_build_forward_expand(graph, f0_out);
                        ggml_build_forward_expand(graph, decoder_x_out);
                    });
                });

                core::set_backend_threads(backend, n_threads);
                const double alloc_ms = measure_ms([&]() {
                    gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    if (gallocr == nullptr || !ggml_gallocr_reserve(gallocr, graph) ||
                        !ggml_gallocr_alloc_graph(gallocr, graph)) {
                        throw std::runtime_error("failed to allocate Kitten predictor tail graph tensors");
                    }
                });
                if (engine::core::uses_host_graph_plan(backend)) {
                    plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                    if (!plan) {
                        throw std::runtime_error("failed to create Kitten predictor tail plan");
                    }
                }
                const double materialize_ms = measure_ms([&]() {
                    predictor.initialize_states();
                });
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_tail_define_ms", define_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_tail_define_prosody_ms",
                                                 define_prosody_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_tail_define_decoder_ms",
                                                 define_decoder_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_tail_define_expand_ms",
                                                 define_expand_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_tail_alloc_ms", alloc_ms);
                engine::debug::timing_log_scalar("kitten.graph.build.predictor_tail_materialize_ms", materialize_ms);
            } catch (...) {
                core::release_backend_graph_resources(backend, graph);
                if (gallocr) {
                    ggml_gallocr_free(gallocr);
                    gallocr = nullptr;
                }
                if (ctx) {
                    ggml_free(ctx);
                }
                ctx = nullptr;
                throw;
            }
        }

        ~Session() {
            if (plan) {
                engine::core::free_backend_graph_plan(backend, plan);
            }
            core::release_backend_graph_resources(backend, graph);
            if (gallocr) {
                ggml_gallocr_free(gallocr);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        PredictorOutputs run(const PredictorPreTailOutputs & input, const std::vector<float> & style_predictor,
                             const std::vector<float> & style_decoder) {
            const auto expanded_encoder_rows = input.expanded_encoder_rows;
            const auto & durations = input.durations;
            if (expanded_encoder_rows != frames || static_cast<int64_t>(durations.size()) > token_count)
                throw std::runtime_error("Kitten tail input does not match its prepared shape");
            std::vector<int32_t> indices;
            indices.reserve(static_cast<size_t>(frames));
            for (size_t token = 0; token < durations.size(); ++token)
                indices.insert(indices.end(), static_cast<size_t>(durations[token]), static_cast<int32_t>(token));
            const double upload_ms = measure_ms([&]() {
                ggml_backend_tensor_copy(input.duration_tokens, encoder_tokens);
                ggml_backend_tensor_copy(input.text_tokens, text_tokens);
                ggml_backend_tensor_set(frame_ids, indices.data(), 0, indices.size() * sizeof(int32_t));
                ggml_backend_tensor_set(style_predictor_in, style_predictor.data(), 0, style_predictor.size() * sizeof(float));
                ggml_backend_tensor_set(style_decoder_in, style_decoder.data(), 0, style_decoder.size() * sizeof(float));
            });
            engine::debug::timing_log_scalar("kitten.predictor_tail.input_upload_ms", upload_ms);
            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            const double compute_ms = measure_ms([&]() { status = core::compute_backend_graph(backend, graph, plan); });
            engine::debug::timing_log_scalar("kitten.predictor_tail.compute_ms", compute_ms);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kitten predictor tail compute failed: ") +
                                         ggml_status_to_string(status));
            }
            std::vector<float> f0_curve;
            const int64_t decoder_x_capacity_cols = decoder_x_out->ne[0];
            if (decoder_x_capacity_cols <= 0 || decoder_x_capacity_cols % frames != 0) {
                throw std::runtime_error("kitten predictor tail decoder output capacity is inconsistent");
            }
            const int64_t decoder_frame_scale = decoder_x_capacity_cols / frames;
            const int64_t decoder_x_cols = expanded_encoder_rows * decoder_frame_scale;
            if (decoder_x_cols <= 0 || decoder_x_cols > decoder_x_capacity_cols) {
                throw std::runtime_error("kitten predictor tail decoder output length is inconsistent");
            }
            const double output_read_ms = measure_ms([&]() { f0_curve = core::read_tensor_f32(f0_out); });
            if (static_cast<int64_t>(f0_curve.size()) < decoder_x_cols) {
                throw std::runtime_error("kitten predictor tail f0 output is shorter than decoder output");
            }
            if (static_cast<int64_t>(f0_curve.size()) > decoder_x_cols) {
                f0_curve.resize(static_cast<size_t>(decoder_x_cols));
            }
            engine::debug::timing_log_scalar("kitten.predictor_tail.output_read_ms", output_read_ms);
            PredictorOutputs result;
            result.durations = durations;
            result.f0_curve = std::move(f0_curve);
            result.decoder_x = std::vector<float>{};
            result.decoder_x_rows = decoder_x_out->ne[1];
            result.decoder_x_cols = decoder_x_cols;
            result.decoder_x_tensor = decoder_x_out;
            result.decoder_x_on_backend = true;
            return result;
        }
    };

    Session &session_for(int64_t frames, int64_t token_count) {
        if (session_ && session_->weights == weights_ && session_->frames == frames && session_->token_count == token_count &&
            session_->n_threads == n_threads_ && session_->use_device_backend == use_device_backend_) {
            return *session_;
        }
        session_.reset();
        const double build_ms = measure_ms([&]() {
            session_ =
                std::make_unique<Session>(*weights_, backend_, frames, n_threads_, use_device_backend_, graph_config_, token_count);
        });
        engine::debug::timing_log_scalar("kitten.graph.build.predictor_tail_ms", build_ms);
        return *session_;
    }

    const KittenWeights *weights_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    int n_threads_ = 1;
    bool use_device_backend_ = false;
    KittenPredictorGraphConfig graph_config_ = {};
    std::unique_ptr<Session> session_;
};

} // namespace

struct KittenPredictorRuntime::Impl {
    std::shared_ptr<const KittenWeights> weights;
    int n_threads = 1;
    bool use_device_backend = false;
    ggml_backend_t backend = nullptr;
    int64_t pre_tail_token_capacity = 0;
    KittenPredictorGraphConfig graph_config = {};
    KittenPlbertRuntime plbert;
    PredictorPreTailGraphRuntime pre_tail_graph;
    PredictorTailGraphRuntime tail_graph;

    Impl(std::shared_ptr<const KittenWeights> weights_in, ggml_backend_t backend_in, int n_threads_in,
         bool use_device_backend_in, int64_t plbert_fixed_token_capacity, int64_t pre_tail_token_capacity_in,
         KittenPredictorGraphConfig graph_config_in)
        : weights(std::move(weights_in)), n_threads(std::max(1, n_threads_in)),
          use_device_backend(use_device_backend_in), backend(backend_in),
          pre_tail_token_capacity(std::max(pre_tail_token_capacity_in, plbert_fixed_token_capacity)), graph_config(graph_config_in),
          plbert(weights, backend, n_threads, use_device_backend, std::max(plbert_fixed_token_capacity, pre_tail_token_capacity_in)),
          pre_tail_graph(*weights, backend, n_threads, use_device_backend, graph_config),
          tail_graph(*weights, backend, n_threads, use_device_backend, graph_config) {
        if (std::max(plbert_fixed_token_capacity, pre_tail_token_capacity_in) > 0) plbert.prepare(true);
        if (pre_tail_token_capacity > 0) {
            pre_tail_graph.prepare_capacity(pre_tail_token_capacity);
        }
    }
};

KittenPredictorRuntime::KittenPredictorRuntime(std::shared_ptr<const KittenWeights> weights, ggml_backend_t backend,
                                               int n_threads, bool use_device_backend,
                                               int64_t plbert_fixed_token_capacity, int64_t pre_tail_token_capacity,
                                               KittenPredictorGraphConfig graph_config)
    : impl_(std::make_unique<Impl>(std::move(weights), backend, n_threads, use_device_backend,
                                   plbert_fixed_token_capacity, pre_tail_token_capacity, graph_config)) {}

KittenPredictorRuntime::~KittenPredictorRuntime() = default;

PredictorOutputs KittenPredictorRuntime::predict(const std::vector<int32_t> &input_ids, const std::vector<float> &ref_s,
                                                 float speed) {
    if (input_ids.empty()) {
        throw std::runtime_error("kitten_predict requires non-empty input_ids");
    }
    if (static_cast<int64_t>(ref_s.size()) != 256) {
        throw std::runtime_error("kitten_predict requires ref_s with 256 elements");
    }
    const int64_t token_count = static_cast<int64_t>(input_ids.size());
    const std::vector<float> style_decoder(ref_s.begin(), ref_s.begin() + 128);
    const std::vector<float> style_predictor(ref_s.begin() + 128, ref_s.end());
    const ggml_tensor * plbert_tensor = nullptr;
    const double plbert_ms = measure_ms([&]() {
        plbert_tensor = impl_->plbert.encode_tensor(input_ids, true);
    });
    engine::debug::timing_log_scalar("kitten.predictor.plbert_ms", plbert_ms);

    const int64_t pre_tail_capacity =
        checked_capacity(std::max(token_count, impl_->pre_tail_token_capacity), impl_->weights->context_length);
    PredictorPreTailOutputs pre_tail;
    const double pretail_ms = measure_ms([&]() {
        pre_tail = impl_->pre_tail_graph.run(plbert_tensor, input_ids, style_predictor, speed, pre_tail_capacity);
    });
    engine::debug::timing_log_scalar("kitten.predictor.pretail_ms", pretail_ms);
    PredictorOutputs output;
    const double tail_ms =
        measure_ms([&]() { output = impl_->tail_graph.run(pre_tail, style_predictor, style_decoder); });
    engine::debug::timing_log_scalar("kitten.predictor.tail_ms", tail_ms);
    return output;
}

} // namespace engine::models::kitten_tts
