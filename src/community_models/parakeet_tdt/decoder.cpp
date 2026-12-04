#include "engine/community_models/parakeet_tdt/decoder.h"
#include "engine/community_models/parakeet_tdt/word_timestamps.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "unicode.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::community_models::parakeet_tdt {
namespace {

using Clock = std::chrono::steady_clock;
struct GgmlDeleter { void operator()(ggml_context* c) const noexcept { if (c) ggml_free(c); } };

int32_t argmax_vocab(const std::vector<float>& v, int64_t vocab_sz) {
    return static_cast<int32_t>(std::distance(v.begin(),
        std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(vocab_sz))));
}

int32_t argmax_dur(const std::vector<float>& v, int64_t vocab_sz, int64_t n_dur) {
    auto s = v.begin() + static_cast<std::ptrdiff_t>(vocab_sz);
    return static_cast<int32_t>(std::distance(s, std::max_element(s, s + static_cast<std::ptrdiff_t>(n_dur))));
}

}  // namespace

struct ParakeetTDTDecoderRuntime::StepGraph {
    // The CUDA/Vulkan decoder path keeps predictor state on the device.
    // These tensors have independent storage: the graph allocator must never
    // recycle them as temporary activations between decoder steps.
    std::unique_ptr<ggml_context, GgmlDeleter> state_ggml;
    ggml_backend_buffer_t state_buffer = nullptr;
    engine::core::TensorValue resident_pred_cache;
    std::unique_ptr<ggml_context, GgmlDeleter> ggml;
    ggml_cgraph* graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    engine::core::HostGraphPlan plan;
    ggml_backend_t backend = nullptr;
    engine::core::TensorValue token_id, enc_frame;
    std::vector<engine::core::TensorValue> h_in, c_in, h_out, c_out;
    engine::core::TensorValue pred_cache, logits;
    ~StepGraph() {
        plan.reset();
        engine::core::release_backend_graph_resources(backend, graph, true);
        if (alloc) ggml_gallocr_free(alloc);
        if (state_buffer) ggml_backend_buffer_free(state_buffer);
    }
};

struct ParakeetTDTDecoderRuntime::JointGraph {
    std::unique_ptr<ggml_context, GgmlDeleter> ggml;
    ggml_cgraph* graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    engine::core::HostGraphPlan plan;
    ggml_backend_t backend = nullptr;
    engine::core::TensorValue enc_frame, pred_cache, logits;
    ~JointGraph() {
        plan.reset();
        engine::core::release_backend_graph_resources(backend, graph, true);
        if (alloc) ggml_gallocr_free(alloc);
    }
};

ParakeetTDTDecoderRuntime::ParakeetTDTDecoderRuntime(
    std::shared_ptr<const ParakeetTDTAssets> a, std::shared_ptr<const ParakeetWeights> w,
    engine::core::ExecutionContext& ec, size_t arena)
    : assets_(std::move(a)), weights_(std::move(w)), execution_context_(&ec), graph_arena_bytes_(arena) {
    if (!assets_ || !weights_) throw std::runtime_error("decoder requires assets/weights");
    state_widths_ = weights_->decoder.predictor->state_widths();
}
ParakeetTDTDecoderRuntime::~ParakeetTDTDecoderRuntime() = default;
void ParakeetTDTDecoderRuntime::prepare() { ensure_step_graph(); ensure_joint_graph(); }

void ParakeetTDTDecoderRuntime::ensure_step_graph() {
    if (step_graph_) return;
    const auto t0 = Clock::now();
    const auto& cfg = assets_->config; const auto& dw = weights_->decoder;
    auto g = std::make_unique<StepGraph>();
    g->backend = execution_context_->backend();
    ggml_init_params p{graph_arena_bytes_, nullptr, true};
    g->ggml.reset(ggml_init(p));
    engine::core::ModuleBuildContext ctx{g->ggml.get(), "parakeet.decoder", execution_context_->backend_type()};

    const bool resident_state = dw.predictor->requires_resident_state() ||
        execution_context_->backend_type() == engine::core::BackendType::Vulkan ||
        execution_context_->backend_type() == engine::core::BackendType::Cuda;
    if (resident_state) {
        g->state_ggml.reset(ggml_init({65536, nullptr, true}));
        if (!g->state_ggml) throw std::runtime_error("decoder state context allocation failed");
    }
    engine::core::ModuleBuildContext state_ctx{
        resident_state ? g->state_ggml.get() : g->ggml.get(),
        "parakeet.decoder.state", execution_context_->backend_type()};

    g->token_id = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1}));
    g->enc_frame = engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, cfg.encoder.hidden_size}));
    for (int64_t l = 0; l < cfg.decoder_layers; ++l) {
        g->h_in.push_back(engine::core::make_tensor(state_ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, state_widths_[0]})));
        g->c_in.push_back(engine::core::make_tensor(state_ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, state_widths_[1]})));
    }
    if (resident_state) {
        g->resident_pred_cache = engine::core::make_tensor(state_ctx, GGML_TYPE_F32,
            engine::core::TensorShape::from_dims({1, cfg.decoder_hidden_size}));
        g->state_buffer = ggml_backend_alloc_ctx_tensors(g->state_ggml.get(), execution_context_->backend());
        if (!g->state_buffer) throw std::runtime_error("decoder state buffer allocation failed");
        ggml_backend_buffer_clear(g->state_buffer, 0);
    }
    ggml_set_input(g->token_id.tensor); ggml_set_input(g->enc_frame.tensor);
    for (int64_t l = 0; l < cfg.decoder_layers; ++l) { ggml_set_input(g->h_in[static_cast<size_t>(l)].tensor); ggml_set_input(g->c_in[static_cast<size_t>(l)].tensor); }

    auto h = engine::modules::EmbeddingModule({cfg.vocab_size, cfg.decoder_hidden_size}).build(ctx, g->token_id, dw.embedding);
    h = engine::core::reshape_tensor(ctx, h, engine::core::TensorShape::from_dims({1, cfg.decoder_hidden_size}));
    auto prediction = dw.predictor->build(ctx, h, g->h_in, g->c_in);
    h = prediction.hidden;
    g->h_out = std::move(prediction.recurrent);
    g->c_out = std::move(prediction.auxiliary);
    auto pred = engine::modules::LinearModule({cfg.decoder_hidden_size, cfg.decoder_hidden_size, true}).build(ctx, h, dw.decoder_projector);
    g->pred_cache = pred;
    auto proj_enc = engine::modules::LinearModule({cfg.encoder.hidden_size, cfg.decoder_hidden_size, true}).build(ctx, g->enc_frame, dw.joint_enc);
    auto joint = engine::modules::AddModule().build(ctx, proj_enc, g->pred_cache);
    joint = engine::modules::ReluModule().build(ctx, joint);
    g->logits = engine::modules::LinearModule({cfg.decoder_hidden_size, static_cast<int64_t>(cfg.vocab_size + cfg.durations.size()), true}).build(ctx, joint, dw.joint_head);

    ggml_set_output(g->logits.tensor); ggml_set_output(g->pred_cache.tensor);
    for (size_t l = 0; l < g->h_out.size(); ++l) { ggml_set_output(g->h_out[l].tensor); ggml_set_output(g->c_out[l].tensor); }

    g->graph = ggml_new_graph(g->ggml.get());
    ggml_build_forward_expand(g->graph, g->logits.tensor); ggml_build_forward_expand(g->graph, g->pred_cache.tensor);
    for (size_t l = 0; l < g->h_out.size(); ++l) { ggml_build_forward_expand(g->graph, g->h_out[l].tensor); ggml_build_forward_expand(g->graph, g->c_out[l].tensor); }
    if (resident_state) {
        // Append updates after the complete logits/predictor computation. All
        // consumers of the old recurrent state therefore run before overwriting
        // it, including consumers in the next LSTM layer.
        for (size_t l = 0; l < g->h_out.size(); ++l) {
            ggml_build_forward_expand(g->graph, ggml_cpy(ctx.ggml, g->h_out[l].tensor, g->h_in[l].tensor));
            ggml_build_forward_expand(g->graph, ggml_cpy(ctx.ggml, g->c_out[l].tensor, g->c_in[l].tensor));
        }
        ggml_build_forward_expand(g->graph,
            ggml_cpy(ctx.ggml, g->pred_cache.tensor, g->resident_pred_cache.tensor));
    }

    g->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution_context_->backend()));
    if (!g->alloc || !ggml_gallocr_alloc_graph(g->alloc, g->graph)) throw std::runtime_error("step graph alloc failed");
    engine::core::validate_backend_graph_supported(execution_context_->backend(), g->graph, "Parakeet decoder");
    engine::core::prepare_host_graph_plan(*execution_context_, g->graph, g->plan);

    size_t vt = static_cast<size_t>(cfg.vocab_size + cfg.durations.size());
    logits_scratch_.assign(vt, 0.f);
    hidden_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[0]), 0.f);
    cell_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[1]), 0.f);
    decoder_cache_scratch_.assign(static_cast<size_t>(cfg.decoder_hidden_size), 0.f);
    hidden_read_scratch_.assign(static_cast<size_t>(state_widths_[0]), 0.f);
    cell_read_scratch_.assign(static_cast<size_t>(state_widths_[1]), 0.f);
    step_graph_ = std::move(g);
    debug::timing_log_scalar("parakeet.decoder.graph_build_ms", engine::debug::elapsed_ms(t0, Clock::now()));
}

void ParakeetTDTDecoderRuntime::ensure_joint_graph() {
    if (joint_graph_) return;
    const auto t0 = Clock::now(); const auto& cfg = assets_->config;
    auto g = std::make_unique<JointGraph>();
    g->backend = execution_context_->backend();
    ggml_init_params p{graph_arena_bytes_, nullptr, true};
    g->ggml.reset(ggml_init(p));
    engine::core::ModuleBuildContext ctx{g->ggml.get(), "parakeet.decoder_joint", execution_context_->backend_type()};
    g->enc_frame = engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, cfg.encoder.hidden_size}));
    g->pred_cache = step_graph_ && step_graph_->state_buffer
        ? step_graph_->resident_pred_cache
        : engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, cfg.decoder_hidden_size}));
    ggml_set_input(g->enc_frame.tensor); ggml_set_input(g->pred_cache.tensor);
    auto proj_enc = engine::modules::LinearModule({cfg.encoder.hidden_size, cfg.decoder_hidden_size, true}).build(ctx, g->enc_frame, weights_->decoder.joint_enc);
    auto joint = engine::modules::AddModule().build(ctx, proj_enc, g->pred_cache);
    joint = engine::modules::ReluModule().build(ctx, joint);
    g->logits = engine::modules::LinearModule({cfg.decoder_hidden_size, static_cast<int64_t>(cfg.vocab_size + cfg.durations.size()), true}).build(ctx, joint, weights_->decoder.joint_head);
    ggml_set_output(g->logits.tensor);
    g->graph = ggml_new_graph(g->ggml.get()); ggml_build_forward_expand(g->graph, g->logits.tensor);
    g->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution_context_->backend()));
    if (!g->alloc || !ggml_gallocr_alloc_graph(g->alloc, g->graph)) throw std::runtime_error("joint graph alloc failed");
    engine::core::validate_backend_graph_supported(execution_context_->backend(), g->graph, "Parakeet decoder joint");
    engine::core::prepare_host_graph_plan(*execution_context_, g->graph, g->plan);
    joint_graph_ = std::move(g);
    debug::timing_log_scalar("parakeet.decoder.joint_graph_build_ms", engine::debug::elapsed_ms(t0, Clock::now()));
}

int32_t ParakeetTDTDecoderRuntime::run_joint_step(const float* enc, int32_t* out_dur_id) {
    auto& g = *joint_graph_;
    const auto& cfg = assets_->config;
    engine::core::write_tensor_f32(g.enc_frame, enc, static_cast<size_t>(cfg.encoder.hidden_size));
    if (!step_graph_->state_buffer) engine::core::write_tensor_f32(g.pred_cache, decoder_cache_scratch_);
    if (engine::core::compute_graph(*execution_context_, g.graph, g.plan, "Parakeet joint") != GGML_STATUS_SUCCESS)
        throw std::runtime_error("joint compute failed");
    engine::core::read_tensor_f32_into(g.logits.tensor, logits_scratch_);
    if (out_dur_id) *out_dur_id = argmax_dur(logits_scratch_, assets_->config.vocab_size, static_cast<int64_t>(assets_->config.durations.size()));
    return select_token();
}

int32_t ParakeetTDTDecoderRuntime::run_step(int32_t tok, const float* enc, bool pred_valid, int32_t* out_dur_id) {
    auto& g = *step_graph_;
    const auto& cfg = assets_->config;
    const int32_t blank = static_cast<int32_t>(cfg.blank_token_id);
    if (!pred_valid || tok != blank) {
        engine::core::write_tensor_i32(g.token_id, &tok, 1);
        engine::core::write_tensor_f32(g.enc_frame, enc, static_cast<size_t>(cfg.encoder.hidden_size));
        for (int64_t l = 0; !g.state_buffer && l < cfg.decoder_layers; ++l) {
            const auto h_off = static_cast<size_t>(l * state_widths_[0]);
            const auto c_off = static_cast<size_t>(l * state_widths_[1]);
            engine::core::write_tensor_f32(g.h_in[static_cast<size_t>(l)], hidden_scratch_.data() + h_off, static_cast<size_t>(state_widths_[0]));
            engine::core::write_tensor_f32(g.c_in[static_cast<size_t>(l)], cell_scratch_.data() + c_off, static_cast<size_t>(state_widths_[1]));
        }
        if (engine::core::compute_graph(*execution_context_, g.graph, g.plan, "Parakeet step") != GGML_STATUS_SUCCESS)
            throw std::runtime_error("step compute failed");
        engine::core::read_tensor_f32_into(g.logits.tensor, logits_scratch_);
        if (!g.state_buffer) engine::core::read_tensor_f32_into(g.pred_cache.tensor, decoder_cache_scratch_);
        for (int64_t l = 0; !g.state_buffer && l < cfg.decoder_layers; ++l) {
            const auto h_off = static_cast<size_t>(l * state_widths_[0]);
            const auto c_off = static_cast<size_t>(l * state_widths_[1]);
            engine::core::read_tensor_f32_into(g.h_out[static_cast<size_t>(l)].tensor, hidden_read_scratch_);
            std::copy(hidden_read_scratch_.begin(), hidden_read_scratch_.end(), hidden_scratch_.begin() + static_cast<std::ptrdiff_t>(h_off));
            engine::core::read_tensor_f32_into(g.c_out[static_cast<size_t>(l)].tensor, cell_read_scratch_);
            std::copy(cell_read_scratch_.begin(), cell_read_scratch_.end(), cell_scratch_.begin() + static_cast<std::ptrdiff_t>(c_off));
        }
    } else {
        return run_joint_step(enc, out_dur_id);
    }
    if (out_dur_id) *out_dur_id = argmax_dur(logits_scratch_, assets_->config.vocab_size, static_cast<int64_t>(assets_->config.durations.size()));
    return select_token();
}

int32_t ParakeetTDTDecoderRuntime::select_token() {
    if (!hotwords_) return argmax_vocab(logits_scratch_, assets_->config.vocab_size);
    const auto token = hotwords_->select(logits_scratch_, hotword_state_);
    hotword_state_ = hotwords_->step(hotword_state_, token);
    return token;
}

std::string ParakeetTDTDecoderRuntime::decode_text(const std::vector<int32_t>& ids, bool keep_tags) const {
    std::vector<int32_t> f; f.reserve(ids.size());
    for (auto id : ids) {
        if (id == static_cast<int32_t>(assets_->config.blank_token_id) || id == static_cast<int32_t>(assets_->config.pad_token_id)) continue;
        if (!keep_tags && id >= 0 && id < static_cast<int32_t>(assets_->special_token_ids.size()) && assets_->special_token_ids[static_cast<size_t>(id)]) continue;
        f.push_back(id);
    }
    return assets_->tokenizer->decode_ids(f);
}

std::vector<runtime::WordTimestamp> ParakeetTDTDecoderRuntime::build_word_timestamps(
    const std::vector<int32_t>& ids,
    const std::vector<int32_t>& frame_indices,
    const std::vector<int32_t>& durs,
    int64_t audio_end_frame,
    int64_t audio_end_sample,
    ParakeetWordEnd word_end,
    std::vector<size_t> * word_token_ends) const {
    std::vector<runtime::WordTimestamp> out;
    const int64_t spf = assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor;
    const size_t count = std::min({ids.size(), frame_indices.size(), durs.size()});
    constexpr const char* kSentencePieceSpace = "\xE2\x96\x81";

    if (assets_->config.word_timestamp_mode == "token_duration") {
        std::vector<TimestampPiece> pieces;
        std::vector<size_t> piece_token_ends;
        pieces.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto tid = ids[i];
            if (tid < 0 || tid >= static_cast<int32_t>(assets_->tokenizer->id_to_token().size()) ||
                tid == assets_->config.blank_token_id || tid == assets_->config.pad_token_id ||
                (tid < static_cast<int32_t>(assets_->special_token_ids.size()) &&
                 assets_->special_token_ids[static_cast<size_t>(tid)])) continue;
            auto text = assets_->tokenizer->id_to_token()[static_cast<size_t>(tid)];
            size_t pos = 0;
            while ((pos = text.find(kSentencePieceSpace, pos)) != std::string::npos) {
                text.replace(pos, 3, " ");
                ++pos;
            }
            const auto & punctuation = assets_->config.punctuation_token_ids;
            pieces.push_back({std::move(text), frame_indices[i] * spf,
                              std::max<int32_t>(durs[i], 0) * spf,
                              std::binary_search(punctuation.begin(), punctuation.end(), tid)});
            if (word_end == ParakeetWordEnd::TokenDuration && pieces.size() > 1 && pieces.back().punctuation) {
                // NeMo TDT: delayed punctuation has zero duration at the previous token end.
                auto & piece = pieces.back();
                const auto & previous = pieces[pieces.size() - 2];
                piece.start_sample = previous.start_sample + previous.duration_samples;
                piece.duration_samples = 0;
            }
            if (word_token_ends) piece_token_ends.push_back(i + 1);
        }
        auto words = token_duration_word_timestamps(
            pieces, audio_end_sample >= 0 ? audio_end_sample : audio_end_frame * spf,
            word_token_ends);
        if (word_token_ends) {
            for (auto & end : *word_token_ends) end = piece_token_ends.at(end - 1);
        }
        return words;
    }

    std::vector<int32_t> current_word_ids;
    int64_t current_start_frame = 0;
    int64_t current_natural_end_frame = 0;
    size_t current_token_end = 0;
    int64_t previous_token_end_frame = 0;
    bool has_previous_token = false;
    bool pending_word_start = false;

    auto flush_word = [&](int64_t boundary_frame) {
        if (current_word_ids.empty()) return;
        const int64_t end_frame = std::clamp(
            boundary_frame,
            current_start_frame,
            audio_end_frame);
        runtime::WordTimestamp ts;
        ts.span.start_sample = current_start_frame * spf;
        ts.span.end_sample = end_frame * spf;
        // Decode together so byte-fallback pieces form valid UTF-8.
        ts.word = assets_->tokenizer->decode_ids(current_word_ids);
        ts.confidence = 0.f;
        out.push_back(std::move(ts));
        if (word_token_ends) word_token_ends->push_back(current_token_end);
        current_word_ids.clear();
    };

    for (size_t i = 0; i < count; ++i) {
        const int32_t tid = ids[i];
        if (tid == static_cast<int32_t>(assets_->config.blank_token_id) || tid == static_cast<int32_t>(assets_->config.pad_token_id)) continue;
        if (tid >= 0 && tid < static_cast<int32_t>(assets_->special_token_ids.size()) && assets_->special_token_ids[static_cast<size_t>(tid)]) continue;
        if (tid < 0 || tid >= static_cast<int32_t>(assets_->tokenizer->id_to_token().size())) continue;

        std::string piece = assets_->tokenizer->id_to_token()[static_cast<size_t>(tid)];
        bool starts_word = piece.rfind(kSentencePieceSpace, 0) == 0;
        if (starts_word) {
            piece.erase(0, 3);
        }
        if (piece.empty()) {
            // A lone space token, as SentencePiece writes before a digit, starts the next word.
            pending_word_start = pending_word_start || starts_word;
            continue;
        }
        starts_word = starts_word || pending_word_start;
        pending_word_start = false;

        int64_t token_start = std::clamp<int64_t>(
            frame_indices[i],
            0,
            audio_end_frame);
        int64_t token_end = std::clamp<int64_t>(
            frame_indices[i] + std::max<int32_t>(
                durs[i], word_end == ParakeetWordEnd::TokenDuration ? 0 : 1),
            token_start,
            audio_end_frame);

        bool punctuation = false;
        if (word_end == ParakeetWordEnd::TokenDuration) {
            size_t offset = 0;
            punctuation = unicode_cpt_flags_from_cpt(unicode_cpt_from_utf8(piece, offset)).is_punctuation;
            if (punctuation && has_previous_token) {
                // Match NeMo's _refine_timestamps_tdt before forming words or selecting midpoints.
                token_start = token_end = previous_token_end_frame;
            }
            previous_token_end_frame = token_end;
            has_previous_token = true;
        }

        if (starts_word && !punctuation && !current_word_ids.empty()) {
            // A word ends at the emission boundary of the next word. This
            // keeps adjacent spans non-overlapping even when a token predicts
            // a longer duration than the next observed boundary.
            flush_word(word_end == ParakeetWordEnd::TokenDuration
                ? current_natural_end_frame : token_start);
        }
        if (current_word_ids.empty()) {
            current_start_frame = token_start;
            current_natural_end_frame = token_end;
        } else {
            current_natural_end_frame = std::max(current_natural_end_frame, token_end);
        }
        current_word_ids.push_back(tid);
        current_token_end = i + 1;
    }
    flush_word(std::max(current_natural_end_frame, current_start_frame));
    return out;
}

void ParakeetTDTDecoderRuntime::reset_state() {
    hotword_state_ = 0;
    hotwords_.reset();
    const auto& cfg = assets_->config;
    hidden_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[0]), 0.f);
    cell_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[1]), 0.f);
    decoder_cache_scratch_.assign(static_cast<size_t>(cfg.decoder_hidden_size), 0.f);
    if (step_graph_ && step_graph_->state_buffer) {
        ggml_backend_buffer_clear(step_graph_->state_buffer, 0);
    }
    pending_input_token_ = static_cast<int32_t>(cfg.blank_token_id);
    predictor_cache_valid_ = false;
    state_initialized_ = true;
}

ParakeetDecodedText ParakeetTDTDecoderRuntime::decode_incremental(
    const ParakeetEncodedAudio& enc,
    const ParakeetDecodeOptions& opts,
    int64_t frame_offset) {
    if (enc.valid_frames <= 0 || enc.hidden_size != assets_->config.encoder.hidden_size)
        throw std::runtime_error("decoder requires encoded frames");
    if (!state_initialized_) {
        throw std::runtime_error("incremental decoder state must be reset before decoding");
    }
    if (frame_offset < 0) {
        throw std::runtime_error("incremental decoder frame offset must be non-negative");
    }
    const auto t0 = Clock::now(); ensure_step_graph();
    hotwords_ = opts.hotwords;
    engine::core::set_backend_threads(execution_context_->backend(), execution_context_->config().threads);
    const auto& cfg = assets_->config;
    const int64_t max_tok = opts.max_tokens > 0
        ? opts.max_tokens
        : (enc.valid_frames * cfg.max_symbols_per_step);

    ParakeetDecodedText out;
    out.token_ids.reserve(static_cast<size_t>(std::min(max_tok, int64_t{4096})));
    out.token_frame_indices.reserve(out.token_ids.capacity());
    out.durations.reserve(out.token_ids.capacity());

    const int32_t blank = static_cast<int32_t>(cfg.blank_token_id);

    // TDT decode loop with duration-based frame skipping
    int64_t fi = 0;
    int64_t last_label_frame = -1;
    int64_t labels_at_current_frame = 0;
    while (fi < enc.valid_frames && static_cast<int64_t>(out.token_ids.size()) < max_tok) {
        const float* f = enc.values.data() + static_cast<std::ptrdiff_t>(fi * enc.hidden_size);
        int32_t dur_id = 0;
        const int32_t tok = run_step(
            pending_input_token_,
            f,
            predictor_cache_valid_,
            &dur_id);
        predictor_cache_valid_ = true;
        pending_input_token_ = tok;

        int32_t duration = cfg.durations.at(static_cast<size_t>(dur_id));
        if (tok == blank) {
            // A zero-duration blank must still make progress.
            fi += duration == 0 ? 1 : duration;
            continue;
        }

        out.token_ids.push_back(tok);
        out.token_frame_indices.push_back(static_cast<int32_t>(frame_offset + fi));
        out.durations.push_back(duration);

        if (fi == last_label_frame) {
            ++labels_at_current_frame;
        } else {
            last_label_frame = fi;
            labels_at_current_frame = 1;
        }

        fi += duration;
        if (labels_at_current_frame >= cfg.max_symbols_per_step && fi == last_label_frame) {
            ++fi;
        }
    }
    out = format_tokens(
        std::move(out.token_ids),
        std::move(out.token_frame_indices),
        std::move(out.durations),
        opts,
        frame_offset + enc.valid_frames);
    debug::timing_log_scalar("parakeet.decoder_ms", engine::debug::elapsed_ms(t0, Clock::now()));
    return out;
}

ParakeetDecodedText ParakeetTDTDecoderRuntime::format_tokens(
    std::vector<int32_t> token_ids,
    std::vector<int32_t> token_frame_indices,
    std::vector<int32_t> durations,
    const ParakeetDecodeOptions& opts,
    int64_t audio_end_frame) const {
    ParakeetDecodedText out;
    out.token_ids = std::move(token_ids);
    out.token_frame_indices = std::move(token_frame_indices);
    out.durations = std::move(durations);
    out.text = decode_text(out.token_ids, opts.keep_language_tags);
    out.word_timestamps = build_word_timestamps(
        out.token_ids,
        out.token_frame_indices,
        out.durations,
        audio_end_frame,
        opts.audio_end_sample,
        opts.word_end,
        opts.word_end == ParakeetWordEnd::TokenDuration ? &out.word_token_ends : nullptr);
    return out;
}

ParakeetDecodedText ParakeetTDTDecoderRuntime::decode(
    const ParakeetEncodedAudio& enc,
    const ParakeetDecodeOptions& opts) {
    reset_state();
    return decode_incremental(enc, opts);
}

}  // namespace engine::community_models::parakeet_tdt
