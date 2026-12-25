#include "engine/community_models/minimax_music3/ar_runtime.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/transformers/causal_decoder_runtime.h"
#include "engine/framework/sampling/hf_sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace engine::models::minimax_music3 {
namespace {

using Clock = std::chrono::steady_clock;

struct ArBranchState {
    std::vector<float> hidden;
};

struct ArStepState {
    std::vector<float> logits;
    ArBranchState cond;
    ArBranchState uncond;
};

float top_k_threshold(
    const std::vector<float> & values,
    std::vector<float> & window,
    int64_t offset,
    int64_t vocab_size,
    int64_t start,
    int64_t count,
    int64_t end_token,
    int64_t top_k) {
    if (offset < 0 || vocab_size <= 0 || static_cast<int64_t>(values.size()) < offset + vocab_size) {
        throw std::runtime_error("MiniMax Music 3 AR logits shape mismatch");
    }
    const int64_t allowed = count + (end_token >= 0 ? 1 : 0);
    if (top_k <= 0 || top_k >= allowed) {
        return -std::numeric_limits<float>::infinity();
    }
    window.clear();
    window.reserve(static_cast<size_t>(allowed));
    for (int64_t i = 0; i < count; ++i) {
        window.push_back(values[static_cast<size_t>(offset + start + i)]);
    }
    if (end_token >= 0 && end_token < vocab_size) {
        window.push_back(values[static_cast<size_t>(offset + end_token)]);
    }
    std::nth_element(
        window.begin(),
        window.begin() + static_cast<std::ptrdiff_t>(top_k - 1),
        window.end(),
        std::greater<float>());
    return window[static_cast<size_t>(top_k - 1)];
}

std::vector<int32_t> semantic_logits_readback_token_ids(const MiniMaxMusic3Prompt & prompt) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(prompt.semantic_vocab_size + 1));
    for (int64_t i = 0; i < prompt.semantic_vocab_size; ++i) {
        out.push_back(static_cast<int32_t>(prompt.audio_code_offset + i));
    }
    out.push_back(prompt.audio_end_token_id);
    return out;
}

int32_t compact_semantic_token_id(const MiniMaxMusic3Prompt & prompt, int64_t compact_index) {
    if (compact_index < 0 || compact_index > prompt.semantic_vocab_size) {
        throw std::runtime_error("MiniMax Music 3 compact semantic token index mismatch");
    }
    if (compact_index == prompt.semantic_vocab_size) {
        return prompt.audio_end_token_id;
    }
    return static_cast<int32_t>(prompt.audio_code_offset + compact_index);
}

int32_t sample_compact_semantic_token(
    const MiniMaxMusic3Prompt & prompt,
    const std::vector<float> & batch2_logits,
    int64_t vocab_size,
    std::vector<float> & logits,
    std::vector<float> & topk_window,
    std::vector<int32_t> & candidates,
    std::vector<double> & weights,
    const MiniMaxMusic3Request & request,
    uint64_t & sample_call_index,
    uint64_t & rng_offset_blocks,
    const sampling::TorchCudaSamplingPolicy & sampling_policy,
    std::mt19937 & fallback_rng) {
    const int64_t compact_size = prompt.semantic_vocab_size + 1;
    if (vocab_size <= 0 || static_cast<int64_t>(batch2_logits.size()) != 2 * compact_size) {
        throw std::runtime_error("MiniMax Music 3 compact AR logits branch size mismatch");
    }
    logits.assign(static_cast<size_t>(compact_size), -std::numeric_limits<float>::infinity());
    constexpr int64_t kCondRow = 0;
    const int64_t uncond_row = compact_size;
    const float threshold = top_k_threshold(
        batch2_logits,
        topk_window,
        kCondRow,
        compact_size,
        0,
        prompt.semantic_vocab_size,
        compact_size - 1,
        request.top_k);
    for (int64_t index = 0; index < compact_size; ++index) {
        const float cond = batch2_logits[static_cast<size_t>(index)];
        if (cond >= threshold) {
            const float uncond = batch2_logits[static_cast<size_t>(uncond_row + index)];
            logits[static_cast<size_t>(index)] = uncond + (cond - uncond) * request.ar_guidance_scale;
        }
    }
    const float combined_threshold = top_k_threshold(
        logits,
        topk_window,
        0,
        compact_size,
        0,
        compact_size,
        -1,
        request.top_k);
    candidates.clear();
    candidates.reserve(logits.size());
    weights.clear();
    float max_score = -std::numeric_limits<float>::infinity();
    for (size_t index = 0; index < logits.size(); ++index) {
        if (std::isfinite(logits[index]) && logits[index] >= combined_threshold) {
            candidates.push_back(static_cast<int32_t>(index));
            max_score = std::max(max_score, logits[index]);
        }
    }
    if (candidates.empty() || !std::isfinite(max_score)) {
        throw std::runtime_error("MiniMax Music 3 compact semantic sampler has no finite logits");
    }
    weights.reserve(candidates.size());
    for (const int32_t index : candidates) {
        weights.push_back(std::exp(static_cast<double>(logits[static_cast<size_t>(index)] - max_score)));
    }

    int32_t selected_compact = -1;
    if (sampling_policy.cuda_fast_path) {
        double best_rank = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < candidates.size(); ++i) {
            const int32_t global_token = compact_semantic_token_id(prompt, candidates[i]);
            const float exponential = sampling::torch_cuda_tensor_iterator_exponential_element_at_offset(
                request.seed,
                static_cast<uint64_t>(vocab_size),
                static_cast<uint64_t>(global_token),
                rng_offset_blocks,
                sampling_policy.multiprocessor_count,
                sampling_policy.max_threads_per_multiprocessor);
            const double rank = weights[i] / static_cast<double>(exponential);
            if (rank > best_rank) {
                best_rank = rank;
                selected_compact = candidates[i];
            }
        }
    } else {
        std::discrete_distribution<size_t> distribution(weights.begin(), weights.end());
        selected_compact = candidates[distribution(fallback_rng)];
    }
    if (selected_compact < 0) {
        throw std::runtime_error("MiniMax Music 3 compact semantic sampler failed to select a token");
    }
    ++sample_call_index;
    rng_offset_blocks += sampling::torch_cuda_tensor_iterator_offset_blocks(
        static_cast<uint64_t>(vocab_size),
        sampling_policy);
    return compact_semantic_token_id(prompt, selected_compact);
}

int32_t sample_semantic_token(
    const MiniMaxMusic3Prompt & prompt,
    const std::vector<float> & batch2_logits,
    int64_t vocab_size,
    std::vector<float> & logits,
    std::vector<float> & topk_window,
    std::vector<int32_t> & compact_candidates,
    const MiniMaxMusic3Request & request,
    uint64_t & sample_call_index,
    uint64_t & rng_offset_blocks,
    const sampling::TorchCudaSamplingPolicy & sampling_policy,
    sampling::HfSamplerScratch & scratch,
    std::vector<double> & weights,
    std::mt19937 & fallback_rng) {
    const int64_t compact_size = prompt.semantic_vocab_size + 1;
    if (static_cast<int64_t>(batch2_logits.size()) == 2 * compact_size) {
        return sample_compact_semantic_token(
            prompt,
            batch2_logits,
            vocab_size,
            logits,
            topk_window,
            compact_candidates,
            weights,
            request,
            sample_call_index,
            rng_offset_blocks,
            sampling_policy,
            fallback_rng);
    }
    if (vocab_size <= 0 || static_cast<int64_t>(batch2_logits.size()) != 2 * vocab_size) {
        throw std::runtime_error("MiniMax Music 3 AR logits branch size mismatch");
    }
    logits.assign(static_cast<size_t>(vocab_size), -std::numeric_limits<float>::infinity());
    const int64_t start = prompt.audio_code_offset;
    const int64_t count = prompt.semantic_vocab_size;
    constexpr int64_t kCondRow = 0;
    const int64_t uncond_row = vocab_size;
    const float threshold = top_k_threshold(
        batch2_logits,
        topk_window,
        kCondRow,
        vocab_size,
        start,
        count,
        prompt.audio_end_token_id,
        request.top_k);
    for (int64_t i = 0; i < count; ++i) {
        const int64_t token = start + i;
        const float cond = batch2_logits[static_cast<size_t>(token)];
        if (cond >= threshold) {
            const float uncond = batch2_logits[static_cast<size_t>(uncond_row + token)];
            logits[static_cast<size_t>(token)] = uncond + (cond - uncond) * request.ar_guidance_scale;
        }
    }
    if (prompt.audio_end_token_id >= 0 && prompt.audio_end_token_id < vocab_size) {
        const float cond = batch2_logits[static_cast<size_t>(prompt.audio_end_token_id)];
        const float uncond = batch2_logits[static_cast<size_t>(uncond_row + prompt.audio_end_token_id)];
        if (cond >= threshold) {
            logits[static_cast<size_t>(prompt.audio_end_token_id)] =
                uncond + (cond - uncond) * request.ar_guidance_scale;
        }
    }
    sampling::HfLogitsProcessor::apply_top_k(logits, request.top_k, 1, scratch);
    const sampling::HfTorchSamplingState torch_state{
        &sampling_policy,
        request.seed,
        sample_call_index,
        rng_offset_blocks,
        true,
    };
    const int32_t token = sampling::HfTokenSampler::sample_from_processed_scores(
        logits,
        scratch,
        fallback_rng,
        sampling_policy.cuda_fast_path ? &torch_state : nullptr,
        "MiniMax Music 3 semantic",
        false);
    ++sample_call_index;
    rng_offset_blocks += sampling::torch_cuda_tensor_iterator_offset_blocks(
        static_cast<uint64_t>(logits.size()),
        sampling_policy);
    return token;
}

void assign_batch_row(const std::vector<float> & values, int64_t row, int64_t width, std::vector<float> & out) {
    if (row < 0 || width <= 0 || static_cast<int64_t>(values.size()) < (row + 1) * width) {
        throw std::runtime_error("MiniMax Music 3 batch output shape mismatch");
    }
    out.assign(
        values.begin() + static_cast<std::ptrdiff_t>(row * width),
        values.begin() + static_cast<std::ptrdiff_t>((row + 1) * width));
}

void assign_batch2_row(const std::vector<float> & values, int64_t row, int64_t width, std::vector<float> & out) {
    if (row < 0 || row >= 2 || width <= 0 || static_cast<int64_t>(values.size()) != 2 * width) {
        throw std::runtime_error("MiniMax Music 3 batch-2 output shape mismatch");
    }
    out.assign(
        values.begin() + static_cast<std::ptrdiff_t>(row * width),
        values.begin() + static_cast<std::ptrdiff_t>((row + 1) * width));
}

void duplicate_feedback_batch2(const std::vector<float> & feedback, std::vector<float> & out) {
    out.resize(feedback.size() * 2);
    std::copy(feedback.begin(), feedback.end(), out.begin());
    std::copy(feedback.begin(), feedback.end(), out.begin() + static_cast<std::ptrdiff_t>(feedback.size()));
}

std::vector<int32_t> batch2_prompt_ids(const MiniMaxMusic3Prompt & prompt) {
    if (prompt.conditional_ids.empty() ||
        prompt.conditional_ids.size() != prompt.unconditional_ids.size()) {
        throw std::runtime_error("MiniMax Music 3 prompt branch token shape mismatch");
    }
    std::vector<int32_t> out;
    out.reserve(prompt.conditional_ids.size() + prompt.unconditional_ids.size());
    out.insert(out.end(), prompt.conditional_ids.begin(), prompt.conditional_ids.end());
    out.insert(out.end(), prompt.unconditional_ids.begin(), prompt.unconditional_ids.end());
    return out;
}

}  // namespace

struct MiniMaxMusic3ArRuntime::Impl {
    Impl(
        std::shared_ptr<const MiniMaxMusic3Assets> input_assets,
        core::ExecutionContext & input_execution,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType storage_type,
        bool input_evict_cuda_graph_cache_on_release,
        MiniMaxMusic3PerfOptions perf)
        : assets(std::move(input_assets)),
          execution(input_execution),
          evict_cuda_graph_cache_on_release(input_evict_cuda_graph_cache_on_release),
          kv_cache_alignment(perf.kv_cache_alignment),
          prompt_builder(assets),
          global_weights(load_minimax_music3_global_lm_weights(*assets, execution, weight_context_bytes, storage_type)),
          depth(std::make_unique<MiniMaxMusic3DepthDecoderRuntime>(
              assets,
              global_weights.token_embedding,
              execution,
              graph_arena_bytes,
              weight_context_bytes,
              storage_type,
              evict_cuda_graph_cache_on_release)),
          sampling_policy(sampling::resolve_torch_cuda_sampling_policy(
              execution.backend_type(),
              execution.config().device,
              "minimax_music3.ar.sampling",
              "MiniMax Music 3 AR",
              sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault)) {
        if (assets == nullptr) {
            throw std::runtime_error("MiniMax Music 3 AR runtime requires assets");
        }
        auto qwen_config = make_minimax_music3_global_lm_runtime_config(
            assets->config,
            global_weights.lm_head_layout,
            execution.backend_type(),
            graph_arena_bytes,
            graph_arena_bytes);
        qwen_config.evict_cuda_graph_cache_on_release = evict_cuda_graph_cache_on_release;
        qwen_config.batched_attention_alignment = kv_cache_alignment > 1 ? kv_cache_alignment : 0;
        qwen_config.reuse_batched_decode_scratch =
            execution.backend_type() == core::BackendType::Cuda || execution.backend_type() == core::BackendType::Vulkan ||
            execution.backend_type() == core::BackendType::Metal;
        qwen_config.return_hidden = true;
        if (global_weights.lm_head_layout == MiniMaxMusic3LmHeadLayout::FullVocab) {
            qwen_config.logits_readback_token_ids = semantic_logits_readback_token_ids(MiniMaxMusic3Prompt{});
        }
        global_runtime = std::make_unique<modules::CausalDecoderRuntime>(
            execution,
            qwen_config,
            global_weights.qwen);
        semantic_scratch.reserve_vocab(static_cast<size_t>(assets->config.qwen.vocab_size));
    }

    MiniMaxMusic3Prompt prompt_from_request(const MiniMaxMusic3Request & request) const {
        return prompt_builder.build(request.prompt, request.lyrics);
    }

    void assign_step_outputs(
        std::vector<float> logits,
        const std::vector<float> & hidden,
        ArStepState & state) const {
        const int64_t compact_size = MiniMaxMusic3Prompt{}.semantic_vocab_size + 1;
        const int64_t logits_width = static_cast<int64_t>(logits.size()) / 2;
        if (logits.size() % 2 != 0 ||
            (logits_width != assets->config.qwen.vocab_size && logits_width != compact_size)) {
            throw std::runtime_error("MiniMax Music 3 AR logits batch shape mismatch");
        }
        state.logits = std::move(logits);
        assign_batch2_row(hidden, 0, assets->config.qwen.hidden_size, state.cond.hidden);
        assign_batch2_row(hidden, 1, assets->config.qwen.hidden_size, state.uncond.hidden);
    }

    int64_t decode_capacity(int64_t required) const {
        // Pad storage to a full attention bucket without extending generation.
        return (required + kv_cache_alignment - 1) / kv_cache_alignment * kv_cache_alignment;
    }

    void generate_frame_hiddens_into(
        const MiniMaxMusic3Request & request,
        int64_t target_frames,
        uint64_t & rng_offset_blocks,
        std::vector<float> & frame_hiddens,
        const std::function<void(int64_t)> * progress) {
        const auto ar_start = Clock::now();
        const auto prompt = prompt_from_request(request);
        const int64_t prompt_steps = static_cast<int64_t>(prompt.conditional_ids.size());
        const int64_t required_cache_steps = decode_capacity(prompt_steps + target_frames);
        auto prefill = global_runtime->prefill_tokens_batched(batch2_prompt_ids(prompt), 2, prompt_steps);
        global_runtime->start_decode_embeddings_batched(prefill.state, required_cache_steps);

        ArStepState state;
        assign_step_outputs(std::move(prefill.logits), prefill.hidden, state);

        frame_hiddens.clear();
        frame_hiddens.reserve(static_cast<size_t>(
            target_frames * assets->config.condition.condition_layers * assets->config.qwen.hidden_size));
        uint64_t sample_call_index = 0;
        std::mt19937 fallback_rng(static_cast<uint32_t>(request.seed));
        double semantic_ms = 0.0;
        double depth_ms = 0.0;
        double feedback_ms = 0.0;
        double lm_ms = 0.0;
        for (int64_t frame = 0; frame <= target_frames; ++frame) {
            const auto t_sem = Clock::now();
            const int32_t token = sample_semantic_token(
                prompt,
                state.logits,
                assets->config.qwen.vocab_size,
                semantic_logits,
                topk_window,
                compact_candidates,
                request,
                sample_call_index,
                rng_offset_blocks,
                sampling_policy,
                semantic_scratch,
                semantic_weights,
                fallback_rng);
            if (token == prompt.audio_end_token_id) {
                break;
            }
            if (token < prompt.audio_code_offset ||
                token >= prompt.audio_code_offset + prompt.semantic_vocab_size) {
                throw std::runtime_error("MiniMax Music 3 sampled token outside semantic audio range");
            }
            semantic_ms += engine::debug::elapsed_ms(t_sem, Clock::now());
            const int32_t semantic_code = token - prompt.audio_code_offset;
            const auto t_depth = Clock::now();
            auto depth_codes = depth->generate(
                state.cond.hidden,
                state.uncond.hidden,
                semantic_code,
                request.ar_guidance_scale,
                request.top_k,
                request.seed,
                sample_call_index,
                rng_offset_blocks);
            depth_ms += engine::debug::elapsed_ms(t_depth, Clock::now());
            if (frame > 0) {
                frame_hiddens.insert(frame_hiddens.end(), state.cond.hidden.begin(), state.cond.hidden.end());
                frame_hiddens.insert(frame_hiddens.end(), depth_codes.hidden.begin(), depth_codes.hidden.end());
                if (progress != nullptr && *progress) {
                    (*progress)(frame);
                }
            }
            if (frame == target_frames) {
                break;
            }
            const auto t_fb = Clock::now();
            const auto feedback = depth->feedback_embedding(depth_codes.codes);
            duplicate_feedback_batch2(feedback, feedback_batch);
            feedback_ms += engine::debug::elapsed_ms(t_fb, Clock::now());
            const auto t_lm = Clock::now();
            auto step = global_runtime->decode_embeddings_batched(feedback_batch, 2);
            assign_step_outputs(std::move(step.logits), step.hidden, state);
            lm_ms += engine::debug::elapsed_ms(t_lm, Clock::now());
        }
        engine::debug::timing_log_scalar("minimax_music3.ar.semantic_ms", semantic_ms);
        engine::debug::timing_log_scalar("minimax_music3.ar.depth_ms", depth_ms);
        engine::debug::timing_log_scalar("minimax_music3.ar.feedback_ms", feedback_ms);
        engine::debug::timing_log_scalar("minimax_music3.ar.lm_decode_ms", lm_ms);
        engine::debug::timing_log_scalar(
            "minimax_music3.ar.total_ms",
            engine::debug::elapsed_ms(ar_start, Clock::now()));
    }

    std::vector<std::vector<float>> generate_frame_hiddens_ensemble(
        const MiniMaxMusic3Request & request,
        int64_t target_frames,
        const std::vector<uint64_t> & take_seeds,
        std::vector<uint64_t> & rng_offset_blocks,
        int64_t prefix_frames = 0) {
        const auto ar_start = Clock::now();
        const int64_t takes = static_cast<int64_t>(take_seeds.size());
        if (takes <= 0 || static_cast<int64_t>(rng_offset_blocks.size()) != takes) {
            throw std::runtime_error("MiniMax Music 3 AR ensemble take shape mismatch");
        }
        const auto prompt = prompt_from_request(request);
        const int64_t prompt_steps = static_cast<int64_t>(prompt.conditional_ids.size());
        const int64_t required_cache_steps = decode_capacity(prompt_steps + target_frames);
        const int64_t rows = 2 * takes;
        const int64_t hidden_size = assets->config.qwen.hidden_size;
        const int64_t prefix = std::min(std::max<int64_t>(0, prefix_frames), std::max<int64_t>(0, target_frames - 1));

        // Intro-lock: run the shared prefix once at batch 2, then replicate
        // the decode KV to all pairs so the takes fork mid-song. Take 0 keeps
        // the master seed and counters, so it continues the master exactly.
        std::vector<float> master_logits;
        std::vector<float> master_hidden;
        std::vector<float> master_frame_hiddens;
        uint64_t master_call = 0;
        uint64_t master_offset = 0;
        int64_t forked_at = 0;
        bool master_finished = false;
        if (prefix > 0 && takes > 1) {
            MiniMaxMusic3Request master_request = request;
            master_request.seed = take_seeds[0];
            auto prefill2 = global_runtime->prefill_tokens_batched(batch2_prompt_ids(prompt), 2, prompt_steps);
            global_runtime->start_decode_embeddings_batched(prefill2.state, required_cache_steps);
            ArStepState state;
            assign_step_outputs(std::move(prefill2.logits), prefill2.hidden, state);
            std::mt19937 master_rng(static_cast<uint32_t>(master_request.seed));
            for (int64_t frame = 0; frame < prefix; ++frame) {
                const int32_t token = sample_semantic_token(
                    prompt, state.logits, assets->config.qwen.vocab_size,
                    semantic_logits, topk_window, compact_candidates,
                    master_request, master_call, master_offset,
                    sampling_policy, semantic_scratch, semantic_weights, master_rng);
                if (token == prompt.audio_end_token_id) {
                    master_finished = true;
                    break;
                }
                if (token < prompt.audio_code_offset ||
                    token >= prompt.audio_code_offset + prompt.semantic_vocab_size) {
                    throw std::runtime_error("MiniMax Music 3 sampled token outside semantic audio range");
                }
                auto depth_codes = depth->generate(
                    state.cond.hidden, state.uncond.hidden,
                    token - prompt.audio_code_offset,
                    master_request.ar_guidance_scale, master_request.top_k,
                    master_request.seed, master_call, master_offset);
                if (frame > 0) {
                    master_frame_hiddens.insert(
                        master_frame_hiddens.end(), state.cond.hidden.begin(), state.cond.hidden.end());
                    master_frame_hiddens.insert(
                        master_frame_hiddens.end(), depth_codes.hidden.begin(), depth_codes.hidden.end());
                }
                const auto feedback = depth->feedback_embedding(depth_codes.codes);
                duplicate_feedback_batch2(feedback, feedback_batch);
                auto step = global_runtime->decode_embeddings_batched(feedback_batch, 2);
                assign_step_outputs(std::move(step.logits), step.hidden, state);
                forked_at = frame + 1;
            }
            if (master_finished) {
                engine::debug::timing_log_scalar("minimax_music3.ar.prefix_eos", 1.0);
            } else {
                master_logits = state.logits;
                master_hidden.clear();
                master_hidden.reserve(static_cast<size_t>(2 * hidden_size));
                master_hidden.insert(master_hidden.end(), state.cond.hidden.begin(), state.cond.hidden.end());
                master_hidden.insert(master_hidden.end(), state.uncond.hidden.begin(), state.uncond.hidden.end());
                auto master_state = global_runtime->export_batched_decode_state();
                runtime::TransformerBatchedKVState forked;
                forked.batch_size = rows;
                forked.current_end = master_state.current_end;
                forked.layers.resize(master_state.layers.size());
                for (size_t layer = 0; layer < master_state.layers.size(); ++layer) {
                    const auto & src = master_state.layers[layer];
                    auto & dst = forked.layers[layer];
                    dst.valid_steps = src.valid_steps;
                    const size_t pair_elems = src.key.size() / 2;
                    dst.key.resize(pair_elems * static_cast<size_t>(rows));
                    dst.value.resize(pair_elems * static_cast<size_t>(rows));
                    for (int64_t row = 0; row < rows; ++row) {
                        const size_t src_off = static_cast<size_t>(row % 2) * pair_elems;
                        const size_t dst_off = static_cast<size_t>(row) * pair_elems;
                        std::copy(src.key.begin() + src_off, src.key.begin() + src_off + pair_elems,
                                  dst.key.begin() + dst_off);
                        std::copy(src.value.begin() + src_off, src.value.begin() + src_off + pair_elems,
                                  dst.value.begin() + dst_off);
                    }
                }
                global_runtime->start_decode_embeddings_batched(forked, required_cache_steps);
                engine::debug::timing_log_scalar("minimax_music3.ar.prefix_forked_frames", static_cast<double>(forked_at));
            }
        }
        const bool forked = prefix > 0 && takes > 1 && !master_finished && forked_at > 0;
        if (!forked) {
            const auto pair_ids = batch2_prompt_ids(prompt);
            std::vector<int32_t> prompt_ids;
            prompt_ids.reserve(pair_ids.size() * static_cast<size_t>(takes));
            for (int64_t take = 0; take < takes; ++take) {
                prompt_ids.insert(prompt_ids.end(), pair_ids.begin(), pair_ids.end());
            }
            auto prefill = global_runtime->prefill_tokens_batched(prompt_ids, rows, prompt_steps);
            global_runtime->start_decode_embeddings_batched(prefill.state, required_cache_steps);
            master_logits = std::move(prefill.logits);
            master_hidden = std::move(prefill.hidden);
            forked_at = 0;
            master_call = 0;
            master_offset = 0;
        }

        // Per-take state. The shared graph advances every take each frame;
        // takes that already sampled EOS keep occupying their rows (frozen
        // feedback, discarded samples with restored counters) so graph shapes
        // stay stable for CUDA-graph reuse.
        struct TakeState {
            MiniMaxMusic3Request request;
            uint64_t sample_call_index = 0;
            std::mt19937 fallback_rng;
            std::vector<float> cond_hidden;
            std::vector<float> uncond_hidden;
            std::vector<float> frame_hiddens;
            std::vector<float> last_feedback;
            int32_t semantic_code = 0;
            bool finished = false;
        };
        std::vector<TakeState> take_states(static_cast<size_t>(takes));
        for (int64_t take = 0; take < takes; ++take) {
            auto & ts = take_states[static_cast<size_t>(take)];
            ts.request = request;
            ts.request.seed = take_seeds[static_cast<size_t>(take)];
            ts.fallback_rng.seed(static_cast<uint32_t>(ts.request.seed));
            ts.frame_hiddens.reserve(static_cast<size_t>(
                target_frames * assets->config.condition.condition_layers * hidden_size));
        }

        std::vector<float> batch_logits;
        std::vector<float> batch_hidden;
        if (forked) {
            // Tile the master pair's outputs to every take: all takes see the
            // same logits/hidden at the fork frame, then diverge by sampling.
            const size_t pair_logits_elems = master_logits.size();
            const size_t pair_hidden_elems = master_hidden.size();
            batch_logits.resize(pair_logits_elems * static_cast<size_t>(takes));
            batch_hidden.resize(pair_hidden_elems * static_cast<size_t>(takes));
            for (int64_t take = 0; take < takes; ++take) {
                std::copy(master_logits.begin(), master_logits.end(),
                          batch_logits.begin() + static_cast<std::ptrdiff_t>(take * pair_logits_elems));
                std::copy(master_hidden.begin(), master_hidden.end(),
                          batch_hidden.begin() + static_cast<std::ptrdiff_t>(take * pair_hidden_elems));
            }
            for (int64_t take = 0; take < takes; ++take) {
                rng_offset_blocks[static_cast<size_t>(take)] = master_offset;
                take_states[static_cast<size_t>(take)].sample_call_index = master_call;
                take_states[static_cast<size_t>(take)].frame_hiddens = master_frame_hiddens;
            }
        } else {
            batch_logits = std::move(master_logits);
            batch_hidden = std::move(master_hidden);
        }
        const int64_t logits_width = static_cast<int64_t>(batch_logits.size()) / rows;
        if (static_cast<int64_t>(batch_logits.size()) != rows * logits_width ||
            static_cast<int64_t>(batch_hidden.size()) != rows * hidden_size) {
            throw std::runtime_error("MiniMax Music 3 AR ensemble prefill shape mismatch");
        }

        std::vector<float> pair_logits;
        std::vector<float> depth_hiddens(static_cast<size_t>(rows * hidden_size));
        std::vector<int32_t> depth_semantic(static_cast<size_t>(takes));
        std::vector<uint64_t> depth_calls(static_cast<size_t>(takes));
        std::vector<uint64_t> depth_offsets(static_cast<size_t>(takes));

        for (int64_t frame = forked_at; frame <= target_frames; ++frame) {
            for (int64_t take = 0; take < takes; ++take) {
                auto & ts = take_states[static_cast<size_t>(take)];
                assign_batch_row(batch_hidden, 2 * take, hidden_size, ts.cond_hidden);
                assign_batch_row(batch_hidden, 2 * take + 1, hidden_size, ts.uncond_hidden);
                if (ts.finished) {
                    continue;
                }
                pair_logits.resize(static_cast<size_t>(2 * logits_width));
                std::copy_n(
                    batch_logits.begin() + static_cast<std::ptrdiff_t>(2 * take * logits_width),
                    static_cast<size_t>(2 * logits_width),
                    pair_logits.begin());
                const int32_t token = sample_semantic_token(
                    prompt,
                    pair_logits,
                    assets->config.qwen.vocab_size,
                    semantic_logits,
                    topk_window,
                    compact_candidates,
                    ts.request,
                    ts.sample_call_index,
                    rng_offset_blocks[static_cast<size_t>(take)],
                    sampling_policy,
                    semantic_scratch,
                    semantic_weights,
                    ts.fallback_rng);
                if (token == prompt.audio_end_token_id) {
                    ts.finished = true;
                    continue;
                }
                if (token < prompt.audio_code_offset ||
                    token >= prompt.audio_code_offset + prompt.semantic_vocab_size) {
                    throw std::runtime_error("MiniMax Music 3 sampled token outside semantic audio range");
                }
                ts.semantic_code = token - prompt.audio_code_offset;
            }
            bool any_active = false;
            for (const auto & ts : take_states) {
                any_active = any_active || !ts.finished;
            }
            if (!any_active) {
                break;
            }
            for (int64_t take = 0; take < takes; ++take) {
                const auto & ts = take_states[static_cast<size_t>(take)];
                std::copy(
                    ts.cond_hidden.begin(), ts.cond_hidden.end(),
                    depth_hiddens.begin() + static_cast<std::ptrdiff_t>((2 * take) * hidden_size));
                std::copy(
                    ts.uncond_hidden.begin(), ts.uncond_hidden.end(),
                    depth_hiddens.begin() + static_cast<std::ptrdiff_t>((2 * take + 1) * hidden_size));
                depth_semantic[static_cast<size_t>(take)] = ts.semantic_code;
                depth_calls[static_cast<size_t>(take)] = ts.sample_call_index;
                depth_offsets[static_cast<size_t>(take)] = rng_offset_blocks[static_cast<size_t>(take)];
            }
            auto depth_codes = depth->generate_batch(
                depth_hiddens,
                takes,
                depth_semantic,
                request.ar_guidance_scale,
                request.top_k,
                take_seeds,
                depth_calls,
                depth_offsets);
            for (int64_t take = 0; take < takes; ++take) {
                auto & ts = take_states[static_cast<size_t>(take)];
                if (ts.finished) {
                    continue;  // discard the row's output, counters stay frozen
                }
                ts.sample_call_index = depth_calls[static_cast<size_t>(take)];
                rng_offset_blocks[static_cast<size_t>(take)] = depth_offsets[static_cast<size_t>(take)];
                if (frame > 0) {
                    auto & take_codes = depth_codes[static_cast<size_t>(take)];
                    ts.frame_hiddens.insert(
                        ts.frame_hiddens.end(), ts.cond_hidden.begin(), ts.cond_hidden.end());
                    ts.frame_hiddens.insert(
                        ts.frame_hiddens.end(), take_codes.hidden.begin(), take_codes.hidden.end());
                }
            }
            if (frame == target_frames) {
                break;
            }
            feedback_batch.resize(static_cast<size_t>(rows * hidden_size));
            for (int64_t take = 0; take < takes; ++take) {
                auto & ts = take_states[static_cast<size_t>(take)];
                if (!ts.finished) {
                    ts.last_feedback = depth->feedback_embedding(depth_codes[static_cast<size_t>(take)].codes);
                }
                if (ts.last_feedback.empty()) {
                    ts.last_feedback.assign(static_cast<size_t>(hidden_size), 0.0F);
                }
                std::copy(
                    ts.last_feedback.begin(), ts.last_feedback.end(),
                    feedback_batch.begin() + static_cast<std::ptrdiff_t>((2 * take) * hidden_size));
                std::copy(
                    ts.last_feedback.begin(), ts.last_feedback.end(),
                    feedback_batch.begin() + static_cast<std::ptrdiff_t>((2 * take + 1) * hidden_size));
            }
            auto step = global_runtime->decode_embeddings_batched(feedback_batch, rows);
            batch_logits = std::move(step.logits);
            batch_hidden = std::move(step.hidden);
            if (static_cast<int64_t>(batch_logits.size()) != rows * logits_width ||
                static_cast<int64_t>(batch_hidden.size()) != rows * hidden_size) {
                throw std::runtime_error("MiniMax Music 3 AR ensemble step shape mismatch");
            }
        }
        if (prefix > 0 && takes > 1 && master_finished) {
            for (int64_t take = 0; take < takes; ++take) {
                take_states[static_cast<size_t>(take)].frame_hiddens = master_frame_hiddens;
                rng_offset_blocks[static_cast<size_t>(take)] = master_offset;
            }
        }
        engine::debug::timing_log_scalar(
            "minimax_music3.ar.ensemble_total_ms",
            engine::debug::elapsed_ms(ar_start, Clock::now()));
        std::vector<std::vector<float>> out;
        out.reserve(static_cast<size_t>(takes));
        for (auto & ts : take_states) {
            out.push_back(std::move(ts.frame_hiddens));
        }
        return out;
    }

    std::vector<float> generate_frame_hiddens(
        const MiniMaxMusic3Request & request,
        int64_t target_frames,
        uint64_t & rng_offset_blocks) {
        std::vector<float> frame_hiddens;
        generate_frame_hiddens_into(request, target_frames, rng_offset_blocks, frame_hiddens, nullptr);
        return frame_hiddens;
    }

    void release_runtime_graphs() {
        if (global_runtime != nullptr) {
            global_runtime->release_runtime_graphs();
        }
        if (depth != nullptr) {
            depth->release_runtime_graphs();
        }
    }

    std::shared_ptr<const MiniMaxMusic3Assets> assets;
    core::ExecutionContext & execution;
    bool evict_cuda_graph_cache_on_release = false;
    int64_t kv_cache_alignment;
    MiniMaxMusic3PromptBuilder prompt_builder;
    MiniMaxMusic3Qwen3GlobalLMWeights global_weights;
    std::unique_ptr<modules::CausalDecoderRuntime> global_runtime;
    std::unique_ptr<MiniMaxMusic3DepthDecoderRuntime> depth;
    sampling::TorchCudaSamplingPolicy sampling_policy;
    sampling::HfSamplerScratch semantic_scratch;
    std::vector<float> semantic_logits;
    std::vector<float> topk_window;
    std::vector<int32_t> compact_candidates;
    std::vector<double> semantic_weights;
    std::vector<float> feedback_batch;
};

MiniMaxMusic3ArRuntime::MiniMaxMusic3ArRuntime(
    std::shared_ptr<const MiniMaxMusic3Assets> assets,
    core::ExecutionContext & execution,
    size_t graph_arena_bytes,
    size_t weight_context_bytes,
    assets::TensorStorageType storage_type,
    bool evict_cuda_graph_cache_on_release,
    MiniMaxMusic3PerfOptions perf)
    : impl_(std::make_unique<Impl>(
          std::move(assets),
          execution,
          graph_arena_bytes,
          weight_context_bytes,
          storage_type,
          evict_cuda_graph_cache_on_release,
          perf)) {}

MiniMaxMusic3ArRuntime::~MiniMaxMusic3ArRuntime() = default;

std::vector<float> MiniMaxMusic3ArRuntime::generate_frame_hiddens(
    const MiniMaxMusic3Request & request,
    int64_t target_frames,
    uint64_t & rng_offset_blocks) {
    return impl_->generate_frame_hiddens(request, target_frames, rng_offset_blocks);
}

void MiniMaxMusic3ArRuntime::generate_frame_hiddens_into(
    const MiniMaxMusic3Request & request,
    int64_t target_frames,
    uint64_t & rng_offset_blocks,
    std::vector<float> & frame_hiddens,
    const std::function<void(int64_t)> * progress) {
    impl_->generate_frame_hiddens_into(request, target_frames, rng_offset_blocks, frame_hiddens, progress);
}

std::vector<std::vector<float>> MiniMaxMusic3ArRuntime::generate_frame_hiddens_ensemble(
    const MiniMaxMusic3Request & request,
    int64_t target_frames,
    const std::vector<uint64_t> & take_seeds,
    std::vector<uint64_t> & rng_offset_blocks,
    int64_t prefix_frames) {
    return impl_->generate_frame_hiddens_ensemble(
        request, target_frames, take_seeds, rng_offset_blocks, prefix_frames);
}

void MiniMaxMusic3ArRuntime::release_runtime_graphs() {
    if (impl_ != nullptr) {
        impl_->release_runtime_graphs();
    }
}

}  // namespace engine::models::minimax_music3
