#include "engine/models/kokoro_tts/predictor.h"
#include "cpu_kernels.h"

#include "engine/models/kokoro_tts/plbert.h"
#include "engine/models/kokoro_tts/assets.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/debug/trace.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace kokoro_ggml {

namespace core = engine::core;
namespace modules = engine::modules;

namespace {

using engine::debug::measure_ms;

int64_t checked_capacity(int64_t value, int64_t max_value) {
    if (value <= 0 || max_value <= 0) {
        throw std::runtime_error("kokoro capacity must be positive");
    }
    if (value > max_value) {
        throw std::runtime_error("kokoro requested capacity exceeds maximum");
    }
    return value;
}

std::vector<float> expand_tc_by_durations(
    const std::vector<float> & values,
    int64_t rows,
    int64_t cols,
    const std::vector<int32_t> & durations,
    int64_t total_rows) {
    if (rows != static_cast<int64_t>(durations.size())) {
        throw std::runtime_error("kokoro predictor tc expansion shape mismatch");
    }
    std::vector<float> out(static_cast<size_t>(total_rows * cols), 0.0f);
    int64_t dst_row = 0;
    for (int64_t src_row = 0; src_row < rows; ++src_row) {
        const int32_t repeat = durations[static_cast<size_t>(src_row)];
        const float * src = values.data() + static_cast<ptrdiff_t>(src_row * cols);
        for (int32_t i = 0; i < repeat; ++i) {
            std::memcpy(
                out.data() + static_cast<ptrdiff_t>(dst_row * cols),
                src,
                static_cast<size_t>(cols) * sizeof(float));
            ++dst_row;
        }
    }
    if (dst_row != total_rows) {
        throw std::runtime_error("kokoro predictor tc expansion produced unexpected frame count");
    }
    return out;
}

std::vector<float> expand_ct_by_durations(
    const std::vector<float> & values,
    int64_t rows,
    int64_t cols,
    const std::vector<int32_t> & durations,
    int64_t total_cols) {
    if (cols != static_cast<int64_t>(durations.size())) {
        throw std::runtime_error("kokoro predictor ct expansion shape mismatch");
    }
    std::vector<float> out(static_cast<size_t>(rows * total_cols), 0.0f);
    for (int64_t row = 0; row < rows; ++row) {
        const float * src_row = values.data() + static_cast<ptrdiff_t>(row * cols);
        float * dst_row = out.data() + static_cast<ptrdiff_t>(row * total_cols);
        int64_t dst_col = 0;
        for (int64_t src_col = 0; src_col < cols; ++src_col) {
            const float value = src_row[src_col];
            const int32_t repeat = durations[static_cast<size_t>(src_col)];
            for (int32_t i = 0; i < repeat; ++i) {
                dst_row[dst_col++] = value;
            }
        }
        if (dst_col != total_cols) {
            throw std::runtime_error("kokoro predictor ct expansion produced unexpected frame count");
        }
    }
    return out;
}

struct PredictorPreTailOutputs {
    std::vector<int32_t> durations;
    std::vector<float> expanded_encoder_tc;
    int64_t expanded_encoder_rows = 0;
    int64_t expanded_encoder_cols = 0;
    std::vector<float> asr_ct;
    int64_t asr_rows = 0;
    int64_t asr_cols = 0;
};

class PredictorPreTailGraphRuntime {
public:
    PredictorPreTailGraphRuntime(
        const KokoroWeights & weights,
        ggml_backend_t backend,
        int n_threads,
        bool use_device_backend,
        KokoroPredictorGraphConfig graph_config)
        : weights_(&weights),
        backend_(backend),
        duration_backend_(backend),
        text_backend_(backend),
        n_threads_(std::max(1, n_threads)),
        graph_config_(graph_config) {
        (void)use_device_backend;
    }

    ~PredictorPreTailGraphRuntime() = default;

    PredictorPreTailOutputs run(
        const std::vector<float> & plbert_hidden_tc,
        const std::vector<int32_t> & input_ids,
        const std::vector<float> & style_predictor,
        float speed,
        int64_t token_capacity) {
        const int64_t valid_token_count = static_cast<int64_t>(input_ids.size());
        if (valid_token_count <= 0 || valid_token_count > token_capacity) {
            throw std::runtime_error("kokoro predictor pre-tail input length exceeds prepared capacity");
        }
        auto & prepared = session_for_capacity(token_capacity, token_capacity != valid_token_count);
        const int64_t graph_token_count = prepared.token_count;
        const int64_t predictor_feature_cols = weights_->predictor.lstm.input_size;
        const int64_t text_feature_rows = weights_->text_encoder.lstm.hidden_size * 2;

        std::vector<float> padded_hidden;
        const std::vector<float> * hidden_for_graph = &plbert_hidden_tc;
        if (valid_token_count != graph_token_count) {
            padded_hidden.assign(static_cast<size_t>(graph_token_count * weights_->hidden_dim), 0.0f);
            std::memcpy(
                padded_hidden.data(),
                plbert_hidden_tc.data(),
                static_cast<size_t>(valid_token_count * weights_->hidden_dim) * sizeof(float));
            hidden_for_graph = &padded_hidden;
        }
        std::vector<int32_t> padded_ids;
        const std::vector<int32_t> * ids_for_graph = &input_ids;
        if (valid_token_count != graph_token_count) {
            padded_ids.assign(static_cast<size_t>(graph_token_count), 0);
            std::memcpy(
                padded_ids.data(),
                input_ids.data(),
                static_cast<size_t>(valid_token_count) * sizeof(int32_t));
            ids_for_graph = &padded_ids;
        }

        PredictorPreTailOutputs out = {};
        std::vector<float> duration_features_tc;
        auto & duration = duration_session(prepared);
        const double duration_ms = measure_ms([&]() {
            duration.run(*hidden_for_graph, valid_token_count, style_predictor, speed, out.durations, duration_features_tc);
        });
        engine::debug::timing_log_scalar("kokoro.predictor.duration_compute_ms", duration_ms);
        auto & text = text_session(prepared);
        std::vector<float> text_features_ct;
        const double text_ms = measure_ms([&]() {
            text_features_ct = text.run(*ids_for_graph, valid_token_count);
        });
        engine::debug::timing_log_scalar("kokoro.predictor.text_compute_ms", text_ms);
        if (valid_token_count != graph_token_count) {
            out.durations.resize(static_cast<size_t>(valid_token_count));
            std::vector<float> valid_duration_features(static_cast<size_t>(valid_token_count * predictor_feature_cols), 0.0f);
            for (int64_t row = 0; row < valid_token_count; ++row) {
                std::memcpy(
                    valid_duration_features.data() + static_cast<ptrdiff_t>(row * predictor_feature_cols),
                    duration_features_tc.data() + static_cast<ptrdiff_t>(row * predictor_feature_cols),
                    static_cast<size_t>(predictor_feature_cols) * sizeof(float));
            }
            duration_features_tc = std::move(valid_duration_features);
            std::vector<float> valid_text_features(static_cast<size_t>(text_feature_rows * valid_token_count), 0.0f);
            for (int64_t row = 0; row < text_feature_rows; ++row) {
                std::memcpy(
                    valid_text_features.data() + static_cast<ptrdiff_t>(row * valid_token_count),
                    text_features_ct.data() + static_cast<ptrdiff_t>(row * graph_token_count),
                    static_cast<size_t>(valid_token_count) * sizeof(float));
            }
            text_features_ct = std::move(valid_text_features);
        }

        int64_t total_frames = 0;
        for (int32_t duration : out.durations) {
            total_frames += duration;
        }
        const int64_t max_output_frames = valid_token_count * weights_->max_dur;
        if (total_frames > max_output_frames) {
            throw std::runtime_error("kokoro predictor produced durations beyond prepared capacity");
        }

        const double expand_ms = measure_ms([&]() {
            out.expanded_encoder_tc = expand_tc_by_durations(
                duration_features_tc,
                valid_token_count,
                weights_->predictor.lstm.input_size,
                out.durations,
                total_frames);
            out.asr_ct = expand_ct_by_durations(
                text_features_ct,
                text_feature_rows,
                valid_token_count,
                out.durations,
                total_frames);
        });
        engine::debug::timing_log_scalar("kokoro.predictor.expand_ms", expand_ms);
        out.expanded_encoder_rows = total_frames;
        out.expanded_encoder_cols = predictor_feature_cols;
        out.asr_rows = text_feature_rows;
        out.asr_cols = total_frames;
        return out;
    }

    int64_t token_count() const {
        return session_.token_count;
    }

    void prepare_capacity(int64_t token_count) {
        auto & prepared = session_for_capacity(token_count, true);
        (void) duration_session(prepared);
        (void) text_session(prepared);
    }

private:
    struct DurationSession {
        const KokoroWeights * weights = nullptr;
        int64_t token_count = 0;
        int n_threads = 1;
        KokoroPredictorGraphConfig graph_config = {};
        ggml_backend_t backend = nullptr;
        ggml_context * ctx = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_backend_graph_plan_t plan = nullptr;
        core::TensorValue plbert_hidden_tc = {};
        modules::StyleTts2PredictorModule predictor{modules::LSTMConcatOrder::Sequential};
        core::TensorValue style_predictor = {};
        core::TensorValue speed = {};
        core::TensorValue durations_clamped = {};
        core::TensorValue duration_features_tc = {};

        DurationSession(
            const KokoroWeights & weights_in,
            ggml_backend_t backend_in,
            int64_t token_count_in,
            bool use_valid_mask_in,
            int n_threads_in,
            KokoroPredictorGraphConfig graph_config_in)
            : weights(&weights_in),
              token_count(token_count_in),
              n_threads(n_threads_in),
              graph_config(graph_config_in),
              backend(backend_in) {
            ggml_init_params params = {};
            params.mem_size = graph_config.duration_graph_bytes;
            params.mem_buffer = nullptr;
            params.no_alloc = true;
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize ggml context for Kokoro predictor pre-tail");
            }

            try {

                core::ModuleBuildContext build_ctx = {};
                build_ctx.ggml = ctx;
                build_ctx.module_instance_name = "kokoro_predictor_pretail";

                plbert_hidden_tc = core::make_tensor(
                    build_ctx,
                    GGML_TYPE_F32,
                    core::TensorShape::from_dims({token_count, weights->hidden_dim}));
                if (use_valid_mask_in) {
                    predictor.prepare_mask(build_ctx, token_count);
                }
                style_predictor = core::make_tensor(
                    build_ctx,
                    GGML_TYPE_F32,
                    core::TensorShape::from_dims({1, weights->style_dim}));
                speed = core::make_tensor(build_ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1}));
                ggml_set_input(plbert_hidden_tc.tensor);
                ggml_set_input(style_predictor.tensor);
                ggml_set_input(speed.tensor);

                const auto result = predictor.duration(build_ctx, *weights, plbert_hidden_tc, style_predictor,
                                                       speed);
                duration_features_tc = result.features;
                const auto scaled = result.scaled;
                auto rounded = core::wrap_tensor(ggml_round(ctx, scaled.tensor), scaled.shape, GGML_TYPE_F32);
                durations_clamped = core::wrap_tensor(
                    ggml_clamp(ctx, rounded.tensor, 1.0f, static_cast<float>(weights->max_dur)),
                    rounded.shape,
                    GGML_TYPE_F32);

                graph = ggml_new_graph_custom(ctx, graph_config.graph_node_capacity, false);
                ggml_build_forward_expand(graph, durations_clamped.tensor);
                ggml_build_forward_expand(graph, duration_features_tc.tensor);

                core::set_backend_threads(backend, n_threads);
                const double alloc_ms = measure_ms([&]() {
                    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                });
                if (!buffer) {
                    throw std::runtime_error("failed to allocate Kokoro predictor pre-tail tensors");
                }
                if (engine::core::uses_host_graph_plan(backend)) {
                    plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                    if (!plan) {
                        throw std::runtime_error("failed to create Kokoro predictor pre-tail plan");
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
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_duration_alloc_ms", alloc_ms);
                engine::debug::timing_log_scalar(
                    "kokoro.graph.build.predictor_duration_zero_state_upload_ms",
                    zero_state_upload_ms);
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_duration_input_init_ms", input_init_ms);
            } catch (...) {
                if (buffer) {
                    ggml_backend_buffer_free(buffer);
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
            if (buffer) {
                ggml_backend_buffer_free(buffer);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        void run(
            const std::vector<float> & plbert_hidden_tc_host,
            int64_t valid_token_count,
            const std::vector<float> & style_predictor_host,
            float speed_host,
            std::vector<int32_t> & durations_out,
            std::vector<float> & duration_features_out) {
            if (valid_token_count <= 0 || valid_token_count > token_count) {
                throw std::runtime_error("kokoro predictor duration valid token count exceeds prepared capacity");
            }
            const double input_upload_ms = measure_ms([&]() {
                core::write_tensor_f32(plbert_hidden_tc, plbert_hidden_tc_host);
                predictor.set_valid_tokens(valid_token_count);
                core::write_tensor_f32(style_predictor, style_predictor_host);
                core::write_tensor_f32(speed, &speed_host, 1);
            });
            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            const double graph_compute_ms = measure_ms([&]() {
                status = core::compute_backend_graph(backend, graph, plan);
            });
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kokoro predictor pre-tail compute failed: ") + ggml_status_to_string(status));
            }

            std::vector<float> durations_f;
            const double duration_read_ms = measure_ms([&]() {
                durations_f = core::read_tensor_f32(durations_clamped.tensor);
            });
            durations_out.resize(static_cast<size_t>(token_count), 1);
            for (int64_t i = 0; i < token_count; ++i) {
                const int32_t duration = std::max<int32_t>(1, static_cast<int32_t>(std::lround(durations_f[static_cast<size_t>(i)])));
                durations_out[static_cast<size_t>(i)] = duration;
            }
            const double feature_read_ms = measure_ms([&]() {
                duration_features_out = core::read_tensor_f32(duration_features_tc.tensor);
            });
            engine::debug::timing_log_scalar("kokoro.predictor_duration.input_upload_ms", input_upload_ms);
            engine::debug::timing_log_scalar("kokoro.predictor_duration.graph.compute_ms", graph_compute_ms);
            engine::debug::timing_log_scalar("kokoro.predictor_duration.duration_read_ms", duration_read_ms);
            engine::debug::timing_log_scalar("kokoro.predictor_duration.feature_read_ms", feature_read_ms);
        }
    };

    struct TextSession {
        const KokoroWeights * weights = nullptr;
        int64_t token_count = 0;
        int n_threads = 1;
        KokoroPredictorGraphConfig graph_config = {};
        ggml_backend_t backend = nullptr;
        ggml_context * ctx = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_backend_graph_plan_t plan = nullptr;
        core::TensorValue input_ids = {};
        modules::StyleTts2PredictorModule predictor{modules::LSTMConcatOrder::Sequential};
        core::TensorValue text_features_ct = {};

        TextSession(
            const KokoroWeights & weights_in,
            ggml_backend_t backend_in,
            int64_t token_count_in,
            bool use_valid_mask_in,
            int n_threads_in,
            KokoroPredictorGraphConfig graph_config_in)
            : weights(&weights_in),
              token_count(token_count_in),
              n_threads(n_threads_in),
              graph_config(graph_config_in),
              backend(backend_in) {
            ggml_init_params params = {};
            params.mem_size = graph_config.text_graph_bytes;
            params.mem_buffer = nullptr;
            params.no_alloc = true;
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize ggml context for Kokoro predictor text path");
            }

            try {

                core::ModuleBuildContext build_ctx = {};
                build_ctx.ggml = ctx;
                build_ctx.module_instance_name = "kokoro_predictor_text";

                input_ids = core::make_tensor(
                    build_ctx,
                    GGML_TYPE_I32,
                    core::TensorShape::from_dims({token_count}));
                ggml_set_input(input_ids.tensor);
                if (use_valid_mask_in) {
                    predictor.prepare_mask(build_ctx, token_count);
                }

                const auto text_lstm_sequence = predictor.text(
                    build_ctx, weights->text_encoder, input_ids);
                text_features_ct = modules::TransposeModule({{1, 0, 2, 3}, 2}).build(build_ctx, text_lstm_sequence);

                graph = ggml_new_graph_custom(ctx, graph_config.graph_node_capacity, false);
                ggml_build_forward_expand(graph, text_features_ct.tensor);

                core::set_backend_threads(backend, n_threads);
                const double alloc_ms = measure_ms([&]() {
                    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                });
                if (!buffer) {
                    throw std::runtime_error("failed to allocate Kokoro predictor text tensors");
                }
                if (engine::core::uses_host_graph_plan(backend)) {
                    plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                    if (!plan) {
                        throw std::runtime_error("failed to create Kokoro predictor text plan");
                    }
                }
                const double zero_state_upload_ms = measure_ms([&]() { predictor.initialize_states(); });
                const double input_init_ms = measure_ms([&]() {
                    std::vector<int32_t> ids(static_cast<size_t>(token_count), 0);
                    core::write_tensor_i32(input_ids, ids);
                    predictor.set_valid_tokens(token_count);
                });
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_text_alloc_ms", alloc_ms);
                engine::debug::timing_log_scalar(
                    "kokoro.graph.build.predictor_text_zero_state_upload_ms",
                    zero_state_upload_ms);
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_text_input_init_ms", input_init_ms);
            } catch (...) {
                if (buffer) {
                    ggml_backend_buffer_free(buffer);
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
            if (buffer) {
                ggml_backend_buffer_free(buffer);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        std::vector<float> run(const std::vector<int32_t> & input_ids_host, int64_t valid_token_count) {
            if (valid_token_count <= 0 || valid_token_count > token_count) {
                throw std::runtime_error("kokoro predictor text valid token count exceeds prepared capacity");
            }
            const double input_upload_ms = measure_ms([&]() {
                core::write_tensor_i32(input_ids, input_ids_host);
                predictor.set_valid_tokens(valid_token_count);
            });
            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            const double graph_compute_ms = measure_ms([&]() {
                status = core::compute_backend_graph(backend, graph, plan);
            });
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kokoro predictor text compute failed: ") + ggml_status_to_string(status));
            }
            std::vector<float> text_features;
            const double output_read_ms = measure_ms([&]() {
                text_features = core::read_tensor_f32(text_features_ct.tensor);
            });
            engine::debug::timing_log_scalar("kokoro.predictor_text.input_upload_ms", input_upload_ms);
            engine::debug::timing_log_scalar("kokoro.predictor_text.graph.compute_ms", graph_compute_ms);
            engine::debug::timing_log_scalar("kokoro.predictor_text.output_read_ms", output_read_ms);
            return text_features;
        }
    };

    const KokoroWeights * weights_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_t duration_backend_ = nullptr;
    ggml_backend_t text_backend_ = nullptr;
    int n_threads_ = 1;
    KokoroPredictorGraphConfig graph_config_ = {};

    struct PreparedPreTailSession {
        int64_t token_count = 0;
        bool use_valid_mask = false;
        std::unique_ptr<DurationSession> duration;
        std::unique_ptr<TextSession> text;
    };

    PreparedPreTailSession session_;

    PreparedPreTailSession & session_for_capacity(int64_t token_count, bool use_valid_mask) {
        if (token_count <= 0) {
            throw std::runtime_error("kokoro predictor pre-tail capacity must be positive");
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

    DurationSession & duration_session(PreparedPreTailSession & prepared) {
        if (!prepared.duration) {
            const double build_ms = measure_ms([&]() {
                prepared.duration = std::make_unique<DurationSession>(
                    *weights_,
                    duration_backend_,
                    prepared.token_count,
                    prepared.use_valid_mask,
                    n_threads_,
                    graph_config_);
            });
            engine::debug::timing_log_scalar("kokoro.graph.build.predictor_duration_ms", build_ms);
        }
        return *prepared.duration;
    }

    TextSession & text_session(PreparedPreTailSession & prepared) {
        if (!prepared.text) {
            const double build_ms = measure_ms([&]() {
                prepared.text = std::make_unique<TextSession>(
                    *weights_,
                    text_backend_,
                    prepared.token_count,
                    prepared.use_valid_mask,
                    n_threads_,
                    graph_config_);
            });
            engine::debug::timing_log_scalar("kokoro.graph.build.predictor_text_ms", build_ms);
        }
        return *prepared.text;
    }
};

class TailSharedLstmBlockRuntime {
public:
    TailSharedLstmBlockRuntime(
        const KokoroWeights & weights,
        ggml_backend_t backend,
        int n_threads,
        KokoroPredictorGraphConfig graph_config)
        : weights_(&weights),
          backend_(backend),
          n_threads_(std::max(1, n_threads)),
          graph_config_(graph_config) {}

    std::vector<float> run(
        const std::vector<float> & encoder_tc,
        int64_t frames,
        int64_t cols) {
        if (frames <= 0) {
            throw std::runtime_error("kokoro tail shared LSTM requires positive frame count");
        }
        if (cols != weights_->predictor.shared.input_size) {
            throw std::runtime_error("kokoro tail shared LSTM input width changed");
        }
        const int64_t hidden_size = weights_->predictor.shared.hidden_size;
        std::vector<float> forward(static_cast<size_t>(frames * hidden_size), 0.0f);
        std::vector<float> reverse(static_cast<size_t>(frames * hidden_size), 0.0f);
        run_direction(false, encoder_tc, frames, cols, forward);
        run_direction(true, encoder_tc, frames, cols, reverse);

        std::vector<float> shared_ct(static_cast<size_t>(2 * hidden_size * frames), 0.0f);
        for (int64_t t = 0; t < frames; ++t) {
            for (int64_t h = 0; h < hidden_size; ++h) {
                shared_ct[static_cast<size_t>(h * frames + t)] =
                    forward[static_cast<size_t>(t * hidden_size + h)];
                shared_ct[static_cast<size_t>((hidden_size + h) * frames + t)] =
                    reverse[static_cast<size_t>(t * hidden_size + h)];
            }
        }
        return shared_ct;
    }

private:
    static constexpr int64_t kBlockFrames = 64;

    struct DirectionResult {
        std::vector<float> sequence;
        std::vector<float> hidden;
        std::vector<float> cell;
    };

    struct DirectionSession {
        const KokoroWeights * weights = nullptr;
        ggml_backend_t backend = nullptr;
        int n_threads = 1;
        bool reverse = false;
        KokoroPredictorGraphConfig graph_config = {};
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_backend_graph_plan_t plan = nullptr;
        ggml_cgraph * graph = nullptr;
        core::TensorValue input = {};
        core::TensorValue valid_mask = {};
        core::TensorValue hidden_in = {};
        core::TensorValue cell_in = {};
        core::TensorValue sequence_out = {};
        core::TensorValue hidden_out = {};
        core::TensorValue cell_out = {};

        DirectionSession(
            const KokoroWeights & weights_in,
            ggml_backend_t backend_in,
            int n_threads_in,
            bool reverse_in,
            KokoroPredictorGraphConfig graph_config_in)
            : weights(&weights_in),
              backend(backend_in),
              n_threads(n_threads_in),
              reverse(reverse_in),
              graph_config(graph_config_in) {
            ggml_init_params params{
                /*.mem_size   =*/ graph_config.tail_graph_bytes,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize Kokoro tail shared LSTM block context");
            }
            try {
                core::ModuleBuildContext build_ctx = {};
                build_ctx.ggml = ctx;
                input = core::make_tensor(
                    build_ctx,
                    GGML_TYPE_F32,
                    core::TensorShape::from_dims({kBlockFrames, weights->predictor.shared.input_size}));
                valid_mask = core::make_tensor(
                    build_ctx,
                    GGML_TYPE_F32,
                    core::TensorShape::from_dims({kBlockFrames, 1}));
                hidden_in = core::make_tensor(
                    build_ctx,
                    GGML_TYPE_F32,
                    core::TensorShape::from_dims({1, weights->predictor.shared.hidden_size}));
                cell_in = core::make_tensor(
                    build_ctx,
                    GGML_TYPE_F32,
                    core::TensorShape::from_dims({1, weights->predictor.shared.hidden_size}));
                ggml_set_input(input.tensor);
                ggml_set_input(valid_mask.tensor);
                ggml_set_input(hidden_in.tensor);
                ggml_set_input(cell_in.tensor);

                const auto outputs = modules::build_combined_bias_lstm(
                    build_ctx, input, weights->predictor.shared, reverse, hidden_in, cell_in, &valid_mask,
                    modules::LSTMPadding::Carry, modules::LSTMConcatOrder::Sequential);
                sequence_out = outputs.sequence;
                hidden_out = outputs.hidden;
                cell_out = outputs.cell;
                graph = ggml_new_graph_custom(ctx, graph_config.graph_node_capacity, false);
                ggml_build_forward_expand(graph, sequence_out.tensor);
                ggml_build_forward_expand(graph, hidden_out.tensor);
                ggml_build_forward_expand(graph, cell_out.tensor);

                core::set_backend_threads(backend, n_threads);
                buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (!buffer) {
                    throw std::runtime_error("failed to allocate Kokoro tail shared LSTM block tensors");
                }
                if (engine::core::uses_host_graph_plan(backend)) {
                    plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                    if (!plan) {
                        throw std::runtime_error("failed to create Kokoro tail shared LSTM block plan");
                    }
                }
                std::vector<float> zeros_input(static_cast<size_t>(kBlockFrames * weights->predictor.shared.input_size), 0.0f);
                std::vector<float> zeros_mask(static_cast<size_t>(kBlockFrames), 0.0f);
                std::vector<float> zeros_state(static_cast<size_t>(weights->predictor.shared.hidden_size), 0.0f);
                core::write_tensor_f32(input, zeros_input);
                core::write_tensor_f32(valid_mask, zeros_mask);
                core::write_tensor_f32(hidden_in, zeros_state);
                core::write_tensor_f32(cell_in, zeros_state);
            } catch (...) {
                if (plan) {
                    engine::core::free_backend_graph_plan(backend, plan);
                    plan = nullptr;
                }
                if (buffer) {
                    ggml_backend_buffer_free(buffer);
                    buffer = nullptr;
                }
                if (ctx) {
                    ggml_free(ctx);
                    ctx = nullptr;
                }
                throw;
            }
        }

        ~DirectionSession() {
            if (plan) {
                engine::core::free_backend_graph_plan(backend, plan);
            }
            if (buffer) {
                ggml_backend_buffer_free(buffer);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        DirectionResult run(
            const std::vector<float> & block,
            int64_t valid_frames,
            const std::vector<float> & hidden,
            const std::vector<float> & cell) {
            if (valid_frames <= 0 || valid_frames > kBlockFrames) {
                throw std::runtime_error("kokoro tail shared LSTM block valid frame count is out of range");
            }
            std::vector<float> mask(static_cast<size_t>(kBlockFrames), 0.0f);
            std::fill(mask.begin(), mask.begin() + valid_frames, 1.0f);
            core::write_tensor_f32(input, block);
            core::write_tensor_f32(valid_mask, mask);
            core::write_tensor_f32(hidden_in, hidden);
            core::write_tensor_f32(cell_in, cell);

            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            status = core::compute_backend_graph(backend, graph, plan);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kokoro tail shared LSTM block compute failed: ") + ggml_status_to_string(status));
            }
            return {
                core::read_tensor_f32(sequence_out.tensor),
                core::read_tensor_f32(hidden_out.tensor),
                core::read_tensor_f32(cell_out.tensor),
            };
        }
    };

    DirectionSession & direction_session(bool reverse) {
        auto & session = reverse ? reverse_session_ : forward_session_;
        if (!session) {
            const double build_ms = measure_ms([&]() {
                session = std::make_unique<DirectionSession>(
                    *weights_,
                    backend_,
                    n_threads_,
                    reverse,
                    graph_config_);
            });
            engine::debug::timing_log_scalar(
                reverse ? "kokoro.graph.build.predictor_tail_shared_lstm_reverse_ms"
                        : "kokoro.graph.build.predictor_tail_shared_lstm_forward_ms",
                build_ms);
        }
        return *session;
    }

    void run_direction(
        bool reverse,
        const std::vector<float> & encoder_tc,
        int64_t frames,
        int64_t cols,
        std::vector<float> & output_tc) {
        DirectionSession & session = direction_session(reverse);
        const int64_t hidden_size = weights_->predictor.shared.hidden_size;
        std::vector<float> hidden(static_cast<size_t>(hidden_size), 0.0f);
        std::vector<float> cell(static_cast<size_t>(hidden_size), 0.0f);
        const int64_t chunks = (frames + kBlockFrames - 1) / kBlockFrames;

        for (int64_t chunk_index = 0; chunk_index < chunks; ++chunk_index) {
            const int64_t logical_chunk = reverse ? (chunks - 1 - chunk_index) : chunk_index;
            const int64_t start = logical_chunk * kBlockFrames;
            const int64_t valid = std::min<int64_t>(kBlockFrames, frames - start);
            std::vector<float> block(static_cast<size_t>(kBlockFrames * cols), 0.0f);
            for (int64_t t = 0; t < valid; ++t) {
                std::memcpy(
                    block.data() + static_cast<ptrdiff_t>(t * cols),
                    encoder_tc.data() + static_cast<ptrdiff_t>((start + t) * cols),
                    static_cast<size_t>(cols) * sizeof(float));
            }
            DirectionResult result = session.run(block, valid, hidden, cell);
            hidden = std::move(result.hidden);
            cell = std::move(result.cell);
            for (int64_t t = 0; t < valid; ++t) {
                std::memcpy(
                    output_tc.data() + static_cast<ptrdiff_t>((start + t) * hidden_size),
                    result.sequence.data() + static_cast<ptrdiff_t>(t * hidden_size),
                    static_cast<size_t>(hidden_size) * sizeof(float));
            }
        }
    }

    const KokoroWeights * weights_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    int n_threads_ = 1;
    KokoroPredictorGraphConfig graph_config_ = {};
    std::unique_ptr<DirectionSession> forward_session_;
    std::unique_ptr<DirectionSession> reverse_session_;
};

class PredictorTailGraphRuntime {
public:
    PredictorTailGraphRuntime(
        const KokoroWeights & weights,
        ggml_backend_t backend,
        int n_threads,
        bool use_device_backend,
        KokoroPredictorGraphConfig graph_config)
        : weights_(&weights),
          backend_(backend),
          n_threads_(std::max(1, n_threads)),
          use_device_backend_(use_device_backend),
          graph_config_(graph_config),
          shared_lstm_(weights, backend, n_threads, graph_config) {}

    PredictorOutputs run(
        const PredictorPreTailOutputs & pre_tail,
        const std::vector<float> & style_predictor,
        const std::vector<float> & style_decoder) {
        std::vector<float> shared_ct;
        const double shared_lstm_ms = measure_ms([&]() {
            shared_ct = shared_lstm_.run(
                pre_tail.expanded_encoder_tc,
                pre_tail.expanded_encoder_rows,
                pre_tail.expanded_encoder_cols);
        });
        engine::debug::timing_log_scalar("kokoro.predictor_tail.shared_lstm_block_ms", shared_lstm_ms);
        return session_for(pre_tail.expanded_encoder_rows).run(
            shared_ct,
            pre_tail.expanded_encoder_rows,
            pre_tail.asr_ct,
            pre_tail.asr_rows,
            pre_tail.asr_cols,
            pre_tail.durations,
            style_predictor,
            style_decoder);
    }

private:
    struct Session {
        const KokoroWeights * weights = nullptr;
        int64_t frames = 0;
        int n_threads = 1;
        bool use_device_backend = false;
        KokoroPredictorGraphConfig graph_config = {};
        ggml_context * ctx = nullptr;
        ggml_tensor * shared_in = nullptr;
        ggml_tensor * asr_in = nullptr;
        ggml_tensor * style_predictor_in = nullptr;
        ggml_tensor * style_decoder_in = nullptr;
        ggml_tensor * f0_out = nullptr;
        ggml_tensor * decoder_x_out = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_t backend = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_backend_graph_plan_t plan = nullptr;

        Session(
            const KokoroWeights & weights_in,
            ggml_backend_t backend_in,
            int64_t frames_in,
            int n_threads_in,
            bool use_device_backend_in,
            KokoroPredictorGraphConfig graph_config_in)
            : weights(&weights_in),
              frames(frames_in),
              n_threads(n_threads_in),
              use_device_backend(use_device_backend_in),
              graph_config(graph_config_in),
              backend(backend_in) {
            ggml_init_params params{
                /*.mem_size   =*/ graph_config.tail_graph_bytes,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize ggml context for Kokoro predictor tail");
            }

            try {
                double define_prosody_ms = 0.0;
                double define_decoder_ms = 0.0;
                double define_expand_ms = 0.0;
                const double define_ms = measure_ms([&]() {
                    shared_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, frames, weights->predictor.shared.hidden_size * 2);
                    asr_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, frames, 512);
                    style_predictor_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights->style_dim, 1);
                    style_decoder_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights->style_dim, 1);
                    ggml_set_input(shared_in);
                    ggml_set_input(asr_in);
                    ggml_set_input(style_predictor_in);
                    ggml_set_input(style_decoder_in);
                    core::ModuleBuildContext build_ctx = {};
                    build_ctx.ggml = ctx;
                    const auto style_predictor = core::wrap_tensor(
                        style_predictor_in,
                        core::TensorShape::from_dims({1, weights->style_dim}),
                        GGML_TYPE_F32);
                    const auto style_decoder = core::wrap_tensor(
                        style_decoder_in,
                        core::TensorShape::from_dims({1, weights->style_dim}),
                        GGML_TYPE_F32);

                    const modules::StyleTts2PredictorTailModule tail{
                        modules::StyleTts2GeneratorConfig::Normalization::ExplicitMoments,
                        use_device_backend ? nullptr : cpu_detail::kokoro_adain_cpu};
                    const auto result = tail.build(build_ctx, *weights, shared_in, asr_in, style_predictor, style_decoder);
                    f0_out = result.f0;
                    decoder_x_out = result.decoder;
                    define_prosody_ms = result.prosody_ms;
                    define_decoder_ms = result.decoder_ms;
                    define_expand_ms = measure_ms([&]() {
                        graph = ggml_new_graph_custom(ctx, graph_config.graph_node_capacity, false);
                        ggml_build_forward_expand(graph, f0_out);
                        ggml_build_forward_expand(graph, decoder_x_out);
                    });
                });

                core::set_backend_threads(backend, n_threads);
                const double alloc_ms = measure_ms([&]() {
                    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                });
                if (!buffer) {
                    throw std::runtime_error("failed to allocate Kokoro predictor tail tensors");
                }
                if (engine::core::uses_host_graph_plan(backend)) {
                    plan = engine::core::create_backend_graph_plan_if_host(backend, graph);
                    if (!plan) {
                        throw std::runtime_error("failed to create Kokoro predictor tail plan");
                    }
                }
                const double materialize_ms = measure_ms([&]() {
                    std::vector<float> shared(
                        static_cast<size_t>(weights->predictor.shared.hidden_size * 2 * frames),
                        0.0f);
                    std::vector<float> asr(static_cast<size_t>(512 * frames), 0.0f);
                    std::vector<float> style_predictor(static_cast<size_t>(weights->style_dim), 0.0f);
                    std::vector<float> style_decoder(static_cast<size_t>(weights->style_dim), 0.0f);
                    ggml_backend_tensor_set(shared_in, shared.data(), 0, ggml_nbytes(shared_in));
                    ggml_backend_tensor_set(asr_in, asr.data(), 0, ggml_nbytes(asr_in));
                    ggml_backend_tensor_set(style_predictor_in, style_predictor.data(), 0, ggml_nbytes(style_predictor_in));
                    ggml_backend_tensor_set(style_decoder_in, style_decoder.data(), 0, ggml_nbytes(style_decoder_in));
                });
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_tail_define_ms", define_ms);
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_tail_define_prosody_ms", define_prosody_ms);
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_tail_define_decoder_ms", define_decoder_ms);
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_tail_define_expand_ms", define_expand_ms);
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_tail_alloc_ms", alloc_ms);
                engine::debug::timing_log_scalar("kokoro.graph.build.predictor_tail_materialize_ms", materialize_ms);
            } catch (...) {
                if (buffer) {
                    ggml_backend_buffer_free(buffer);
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
            if (buffer) {
                ggml_backend_buffer_free(buffer);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        PredictorOutputs run(
            const std::vector<float> & shared_ct,
            int64_t expanded_encoder_rows,
            const std::vector<float> & asr_ct,
            int64_t asr_rows,
            int64_t asr_cols,
            const std::vector<int32_t> & durations,
            const std::vector<float> & style_predictor,
            const std::vector<float> & style_decoder) {
            if (expanded_encoder_rows <= 0 || expanded_encoder_rows > frames || asr_cols != expanded_encoder_rows) {
                throw std::runtime_error("kokoro predictor tail input frame count exceeds prepared capacity");
            }
            if (static_cast<int64_t>(shared_ct.size()) != weights->predictor.shared.hidden_size * 2 * expanded_encoder_rows ||
                asr_rows != 512) {
                throw std::runtime_error("kokoro predictor tail input shape changed");
            }
            const double upload_ms = measure_ms([&]() {
                std::vector<float> padded_shared(static_cast<size_t>(weights->predictor.shared.hidden_size * 2 * frames), 0.0f);
                const int64_t shared_rows = weights->predictor.shared.hidden_size * 2;
                for (int64_t row = 0; row < shared_rows; ++row) {
                    std::memcpy(
                        padded_shared.data() + static_cast<ptrdiff_t>(row * frames),
                        shared_ct.data() + static_cast<ptrdiff_t>(row * expanded_encoder_rows),
                        static_cast<size_t>(expanded_encoder_rows) * sizeof(float));
                }
                std::vector<float> padded_asr(static_cast<size_t>(512 * frames), 0.0f);
                for (int64_t row = 0; row < 512; ++row) {
                    std::memcpy(
                        padded_asr.data() + static_cast<ptrdiff_t>(row * frames),
                        asr_ct.data() + static_cast<ptrdiff_t>(row * expanded_encoder_rows),
                        static_cast<size_t>(expanded_encoder_rows) * sizeof(float));
                }
                ggml_backend_tensor_set(shared_in, padded_shared.data(), 0, ggml_nbytes(shared_in));
                ggml_backend_tensor_set(asr_in, padded_asr.data(), 0, ggml_nbytes(asr_in));
                ggml_backend_tensor_set(style_predictor_in, style_predictor.data(), 0, ggml_nbytes(style_predictor_in));
                ggml_backend_tensor_set(style_decoder_in, style_decoder.data(), 0, ggml_nbytes(style_decoder_in));
            });
            engine::debug::timing_log_scalar("kokoro.predictor_tail.input_upload_ms", upload_ms);
            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            const double compute_ms = measure_ms([&]() {
                status = core::compute_backend_graph(backend, graph, plan);
            });
            engine::debug::timing_log_scalar("kokoro.predictor_tail.compute_ms", compute_ms);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kokoro predictor tail compute failed: ") + ggml_status_to_string(status));
            }
            std::vector<float> f0_curve;
            const int64_t decoder_x_capacity_cols = decoder_x_out->ne[0];
            if (decoder_x_capacity_cols <= 0 || decoder_x_capacity_cols % frames != 0) {
                throw std::runtime_error("kokoro predictor tail decoder output capacity is inconsistent");
            }
            const int64_t decoder_frame_scale = decoder_x_capacity_cols / frames;
            const int64_t decoder_x_cols = expanded_encoder_rows * decoder_frame_scale;
            if (decoder_x_cols <= 0 || decoder_x_cols > decoder_x_capacity_cols) {
                throw std::runtime_error("kokoro predictor tail decoder output length is inconsistent");
            }
            const double output_read_ms = measure_ms([&]() {
                f0_curve = core::read_tensor_f32(f0_out);
            });
            if (static_cast<int64_t>(f0_curve.size()) < decoder_x_cols) {
                throw std::runtime_error("kokoro predictor tail f0 output is shorter than decoder output");
            }
            if (static_cast<int64_t>(f0_curve.size()) > decoder_x_cols) {
                f0_curve.resize(static_cast<size_t>(decoder_x_cols));
            }
            engine::debug::timing_log_scalar("kokoro.predictor_tail.output_read_ms", output_read_ms);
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

    Session & session_for(int64_t frames) {
        if (session_ &&
            session_->weights == weights_ &&
            session_->frames == frames &&
            session_->n_threads == n_threads_ &&
            session_->use_device_backend == use_device_backend_) {
            return *session_;
        }
        session_.reset();
        const double build_ms = measure_ms([&]() {
            session_ = std::make_unique<Session>(
                *weights_,
                backend_,
                frames,
                n_threads_,
                use_device_backend_,
                graph_config_);
        });
        engine::debug::timing_log_scalar("kokoro.graph.build.predictor_tail_ms", build_ms);
        return *session_;
    }

    const KokoroWeights * weights_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    int n_threads_ = 1;
    bool use_device_backend_ = false;
    KokoroPredictorGraphConfig graph_config_ = {};
    TailSharedLstmBlockRuntime shared_lstm_;
    std::unique_ptr<Session> session_;
};

}  // namespace

struct KokoroPredictorRuntime::Impl {
    std::shared_ptr<const KokoroWeights> weights;
    int n_threads = 1;
    bool use_device_backend = false;
    ggml_backend_t backend = nullptr;
    int64_t pre_tail_token_capacity = 0;
    KokoroPredictorGraphConfig graph_config = {};
    KokoroPlbertRuntime plbert;
    PredictorPreTailGraphRuntime pre_tail_graph;
    PredictorTailGraphRuntime tail_graph;

    Impl(
        std::shared_ptr<const KokoroWeights> weights_in,
        ggml_backend_t backend_in,
        int n_threads_in,
        bool use_device_backend_in,
        int64_t plbert_fixed_token_capacity,
        int64_t pre_tail_token_capacity_in,
        KokoroPredictorGraphConfig graph_config_in)
        : weights(std::move(weights_in)),
          n_threads(std::max(1, n_threads_in)),
          use_device_backend(use_device_backend_in),
          backend(backend_in),
          pre_tail_token_capacity(pre_tail_token_capacity_in),
          graph_config(graph_config_in),
          plbert(weights, backend, n_threads, use_device_backend, plbert_fixed_token_capacity),
          pre_tail_graph(*weights, backend, n_threads, use_device_backend, graph_config),
          tail_graph(*weights, backend, n_threads, use_device_backend, graph_config) {
        if (pre_tail_token_capacity > 0) {
            pre_tail_graph.prepare_capacity(pre_tail_token_capacity);
        }
    }
};

KokoroPredictorRuntime::KokoroPredictorRuntime(
    std::shared_ptr<const KokoroWeights> weights,
    ggml_backend_t backend,
    int n_threads,
    bool use_device_backend,
    int64_t plbert_fixed_token_capacity,
    int64_t pre_tail_token_capacity,
    KokoroPredictorGraphConfig graph_config)
    : impl_(std::make_unique<Impl>(
          std::move(weights),
          backend,
          n_threads,
          use_device_backend,
          plbert_fixed_token_capacity,
          pre_tail_token_capacity,
          graph_config)) {}

KokoroPredictorRuntime::~KokoroPredictorRuntime() = default;

PredictorOutputs KokoroPredictorRuntime::predict(
    const std::vector<int32_t> & input_ids,
    const std::vector<float> & ref_s,
    float speed) {
    if (input_ids.empty()) {
        throw std::runtime_error("kokoro_predict requires non-empty input_ids");
    }
    if (static_cast<int64_t>(ref_s.size()) != 256) {
        throw std::runtime_error("kokoro_predict requires ref_s with 256 elements");
    }
    const int64_t token_count = static_cast<int64_t>(input_ids.size());
    const std::vector<float> style_decoder(ref_s.begin(), ref_s.begin() + 128);
    const std::vector<float> style_predictor(ref_s.begin() + 128, ref_s.end());
    std::vector<float> plbert_hidden_tc;
    const double plbert_ms = measure_ms([&]() {
        plbert_hidden_tc = impl_->plbert.encode(input_ids);
    });
    engine::debug::timing_log_scalar("kokoro.predictor.plbert_ms", plbert_ms);

    const int64_t pre_tail_capacity =
        checked_capacity(std::max(token_count, impl_->pre_tail_token_capacity), impl_->weights->context_length);
    PredictorPreTailOutputs pre_tail;
    const double pretail_ms = measure_ms([&]() {
        pre_tail = impl_->pre_tail_graph.run(plbert_hidden_tc, input_ids, style_predictor, speed, pre_tail_capacity);
    });
    engine::debug::timing_log_scalar("kokoro.predictor.pretail_ms", pretail_ms);
    PredictorOutputs output;
    const double tail_ms = measure_ms([&]() {
        output = impl_->tail_graph.run(pre_tail, style_predictor, style_decoder);
    });
    engine::debug::timing_log_scalar("kokoro.predictor.tail_ms", tail_ms);
    return output;
}

}  // namespace kokoro_ggml
