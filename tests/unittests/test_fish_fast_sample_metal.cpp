#include "metal_fast_kernels.h"
#include "discrete_sampling.h"

#include <ggml.h>
#include <ggml-backend.h>


#include "engine/framework/core/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Differential tests for the Fish Audio model-local Metal fast-AR sampler:
//   - matches logits_to_distribution + sample_discrete_with_uniform bit-for-bit
//     across vocab sizes, top_k, top_p, temperature, ties, extreme and
//     non-finite logits and boundary uniforms
//   - keeps the strict top_p < 1.0 host gate justified (at top_p == 1.0 the host
//     float-probability cumulative sum can trim a tail candidate the kernel keeps)
//   - prepares the next decoder input, position and causal mask on the GPU from
//     a known code (the step 0 to 1 handoff after the cache-only init graph)
//   - gathers sampled embedding rows and writes position/mask into Metal buffers
//     with non-zero byte offsets
//   - queues a prepare plus 9 asynchronous steps back-to-back with one final wait

namespace {
bool (*tensor_buffer)(const ggml_tensor *, void **, size_t *) = nullptr;

using engine::models::fish_audio::detail::kMetalFastSamplerMaxTopK;
using engine::models::fish_audio::detail::kMetalFastSamplerMaxVocab;

struct MetalBufferView {
    void * buffer = nullptr;
    size_t offset = 0;
};

struct MetalTensorArena {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    explicit MetalTensorArena(size_t mem_size = 1 << 20) {
        ctx = ggml_init({mem_size, nullptr, true});
        if (ctx == nullptr) {
            throw std::runtime_error("ggml_init failed");
        }
    }

    ~MetalTensorArena() {
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }

    void allocate(ggml_backend_t backend) {
        if (buffer != nullptr) {
            throw std::runtime_error("arena already allocated");
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buffer == nullptr) {
            throw std::runtime_error("ggml_backend_alloc_ctx_tensors failed");
        }
    }
};

struct MetalSampler {
    void * workspace = nullptr;

    MetalSampler(void * queue, int32_t vocab, int32_t dim, int32_t max_steps) {
        workspace = engine::models::fish_audio::detail::metal_fast_sampler_create(
            queue, vocab, dim, max_steps);
        if (workspace == nullptr) {
            throw std::runtime_error("metal_fast_sampler_create failed");
        }
    }

    ~MetalSampler() {
        engine::models::fish_audio::detail::metal_fast_sampler_destroy(workspace);
    }

    MetalSampler(const MetalSampler &) = delete;
    MetalSampler & operator=(const MetalSampler &) = delete;
};

MetalBufferView resolve_view(const ggml_tensor * tensor, const char * what) {
    MetalBufferView view;
    if (!tensor_buffer(tensor, &view.buffer, &view.offset)) {
        throw std::runtime_error(std::string("ggml_backend_metal_get_tensor_buffer failed for ") + what);
    }
    return view;
}

// Mirrors logits_to_distribution(..., metal_deterministic_ties = true) plus
// sampling::sample_discrete_with_uniform. Returns 0 when no logit is finite.
// gate_top_p_at_one mirrors the MSL kernel's top_p < 1.0 nucleus gate; passing
// false reproduces the host logits_to_distribution condition verbatim.
int32_t cpu_reference(
    const std::vector<float> & logits,
    int top_k,
    float temperature,
    float top_p,
    double u,
    bool gate_top_p_at_one = true) {
    std::vector<int32_t> order;
    order.reserve(logits.size());
    float max_logit = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        if (!std::isfinite(logit)) {
            continue;
        }
        order.push_back(static_cast<int32_t>(i));
        max_logit = std::max(max_logit, logit);
    }
    if (order.empty()) {
        return 0;
    }
    double denom = 0.0;
    for (const int32_t index : order) {
        denom += std::exp(logits[static_cast<size_t>(index)] - max_logit);
    }
    if (!(denom > 0.0)) {
        return 0;
    }
    const size_t candidate_count =
        std::min(order.size(), static_cast<size_t>(std::max(top_k, 1)));
    const auto by_logit_desc = [&](int32_t lhs, int32_t rhs) {
        const float a = logits[static_cast<size_t>(lhs)];
        const float b = logits[static_cast<size_t>(rhs)];
        return a > b || (a == b && lhs < rhs);
    };
    if (candidate_count < order.size()) {
        std::partial_sort(
            order.begin(),
            order.begin() + static_cast<std::ptrdiff_t>(candidate_count),
            order.end(),
            by_logit_desc);
        order.resize(candidate_count);
    } else {
        std::sort(order.begin(), order.end(), by_logit_desc);
    }
    struct Candidate {
        int32_t index;
        float probability;
    };
    std::vector<Candidate> kept;
    kept.reserve(order.size());
    double cumulative = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
        const int32_t index = order[i];
        const float logit = logits[static_cast<size_t>(index)];
        const float prob = static_cast<float>(std::exp(logit - max_logit) / denom);
        cumulative += prob;
        const bool remove = gate_top_p_at_one
            ? (top_p < 1.0F && cumulative > static_cast<double>(top_p) && i != 0)
            : (cumulative > static_cast<double>(top_p) && i != 0);
        if (!remove) {
            kept.push_back({index, 0.0F});
        }
    }
    const float temperature_scale = std::max(temperature, 1.0e-5F);
    float filtered_max = -std::numeric_limits<float>::infinity();
    for (const auto & candidate : kept) {
        filtered_max = std::max(filtered_max, logits[static_cast<size_t>(candidate.index)] / temperature_scale);
    }
    double filtered_denom = 0.0;
    for (auto & candidate : kept) {
        candidate.probability =
            std::exp(logits[static_cast<size_t>(candidate.index)] / temperature_scale - filtered_max);
        filtered_denom += candidate.probability;
    }
    if (!(filtered_denom > 0.0)) {
        return 0;
    }
    std::vector<float> weights(kept.size());
    for (size_t i = 0; i < kept.size(); ++i) {
        kept[i].probability =
            static_cast<float>(static_cast<double>(kept[i].probability) / filtered_denom);
        weights[i] = kept[i].probability;
    }
    const size_t picked =
        engine::sampling::sample_discrete_with_uniform(weights.data(), weights.size(), u);
    return kept[picked].index;
}

struct LogitsRunner {
    ggml_backend_t backend = nullptr;
    MetalTensorArena arena;
    ggml_tensor * logits_tensor = nullptr;
    MetalBufferView logits_view;
    MetalSampler sampler;
    int32_t vocab = 0;
    int32_t dim = 8;

    LogitsRunner(
        ggml_backend_t b,
        void * queue,
        int32_t vocab_size,
        int32_t table_dim)
        : backend(b),
          sampler(queue, vocab_size, table_dim, 1),
          vocab(vocab_size),
          dim(table_dim) {
        logits_tensor = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, vocab);
        arena.allocate(backend);
        logits_view = resolve_view(logits_tensor, "logits");
        std::vector<float> table(static_cast<size_t>(vocab) * static_cast<size_t>(dim), 0.0F);
        engine::models::fish_audio::detail::metal_fast_sampler_upload_embeddings(
            sampler.workspace, table.data());
    }

    int32_t sample(
        const std::vector<float> & logits,
        int top_k,
        float temperature,
        float top_p,
        double u) {
        if (static_cast<int32_t>(logits.size()) != vocab) {
            throw std::runtime_error("logits size mismatch");
        }
        ggml_backend_tensor_set(
            logits_tensor, logits.data(), 0, logits.size() * sizeof(float));
        if (!engine::models::fish_audio::detail::metal_fast_sampler_enqueue_step(
                sampler.workspace,
                logits_view.buffer,
                logits_view.offset,
                top_k,
                temperature,
                top_p,
                u,
                0,
                false,
                nullptr,
                0,
                nullptr,
                0,
                0,
                nullptr,
                0,
                0)) {
            throw std::runtime_error("metal_fast_sampler_enqueue_step failed");
        }
        int32_t code = -1;
        if (!engine::models::fish_audio::detail::metal_fast_sampler_finish(
                sampler.workspace, 1, &code)) {
            throw std::runtime_error("metal_fast_sampler_finish failed");
        }
        return code;
    }
};

void check_sample(
    LogitsRunner & runner,
    const std::vector<float> & logits,
    int top_k,
    float temperature,
    float top_p,
    double u,
    const char * label) {
    const int32_t ref = cpu_reference(logits, top_k, temperature, top_p, u);
    const int32_t got = runner.sample(logits, top_k, temperature, top_p, u);
    if (ref != got) {
        std::cerr << label << " mismatch vocab=" << logits.size() << " top_k=" << top_k
                  << " top_p=" << top_p << " temperature=" << temperature
                  << " u=" << std::hexfloat << u << std::defaultfloat
                  << " ref=" << ref << " got=" << got << '\n';
        throw std::runtime_error(std::string(label) + " mismatch vs CPU reference");
    }
}

void check_full_grid(ggml_backend_t metal, void * queue) {
    const int top_ks[] = {1, 30, 256, 0};
    const float top_ps[] = {0.0F, 0.8F, 0.9F, 1.0F};
    const float temperatures[] = {0.0F, 0.1F, 0.7F, 1.0F, 1.5F};
    const double uniforms[] = {0.0, 1.0e-7, 0.5, 1.0 - 1.0e-7};
    for (int vocab : {1, 17, 1024, 4096}) {
        LogitsRunner runner(metal, queue, vocab, 8);
        for (int top_k : top_ks) {
            for (float top_p : top_ps) {
                for (float temperature : temperatures) {
                    for (double u : uniforms) {
                        std::vector<float> logits(static_cast<size_t>(vocab));
                        for (int i = 0; i < vocab; ++i) {
                            logits[static_cast<size_t>(i)] =
                                std::sin(float(i) * 0.19F + float(vocab) * 0.01F) * 4.5F;
                        }
                        check_sample(
                            runner, logits, top_k, temperature, top_p, u, "grid");
                    }
                }
            }
        }
    }
}

void check_top_p_boundary(ggml_backend_t metal, void * queue) {
    const int vocab = 3;
    LogitsRunner runner(metal, queue, vocab, 8);
    const std::vector<float> logits(3, 0.0F);
    const double u = 0.99;

    // Three equal logits round each marginal probability up to 0.33333334, so
    // the host's float-probability cumulative sum ends at 1.00000003 > 1.0 and
    // drops the third candidate at top_p == 1.0. The MSL kernel treats top_p >=
    // 1.0 as disabling nucleus truncation and keeps all three. This documents
    // why ar.cpp must gate the Metal sampler on strict top_p < 1.0F.
    const int32_t host = cpu_reference(logits, 3, 1.0F, 1.0F, u, false);
    const int32_t gated = cpu_reference(logits, 3, 1.0F, 1.0F, u, true);
    const int32_t got = runner.sample(logits, 3, 1.0F, 1.0F, u);
    if (host != 1 || gated != 2 || got != 2) {
        std::cerr << "top_p boundary host=" << host << " gated=" << gated
                  << " got=" << got << '\n';
        throw std::runtime_error("top_p == 1.0 boundary mismatch");
    }

    // Immediately below 1.0 the host and the kernel drop the same tail
    // candidate and agree on every boundary uniform.
    const float just_below_one = std::nextafter(1.0F, 0.0F);
    for (int top_k : {1, 3}) {
        for (double boundary_u : {0.0, 1.0e-7, 0.5, 1.0 - 1.0e-7}) {
            const int32_t host_below =
                cpu_reference(logits, top_k, 1.0F, just_below_one, boundary_u, false);
            const int32_t gated_below =
                cpu_reference(logits, top_k, 1.0F, just_below_one, boundary_u, true);
            const int32_t got_below =
                runner.sample(logits, top_k, 1.0F, just_below_one, boundary_u);
            if (host_below != got_below || gated_below != got_below) {
                std::cerr << "top_p just-below-1.0 top_k=" << top_k
                          << " u=" << std::hexfloat << boundary_u << std::defaultfloat
                          << " host=" << host_below << " gated=" << gated_below
                          << " got=" << got_below << '\n';
                throw std::runtime_error("top_p just-below-1.0 boundary mismatch");
            }
        }
    }
}

void check_ties_extremes_and_non_finite(ggml_backend_t metal, void * queue) {
    const int vocab = 300;
    LogitsRunner runner(metal, queue, vocab, 8);
    const double uniforms[] = {0.0, 1.0e-7, 0.5, 1.0 - 1.0e-7};

    std::vector<float> all_bad(static_cast<size_t>(vocab), -std::numeric_limits<float>::infinity());
    all_bad[5] = std::numeric_limits<float>::quiet_NaN();
    all_bad[9] = std::numeric_limits<float>::infinity();
    bool all_bad_failed = false;
    try {
        (void) runner.sample(all_bad, 30, 0.8F, 0.8F, 0.5);
    } catch (const std::runtime_error &) {
        all_bad_failed = true;
    }
    if (!all_bad_failed) {
        throw std::runtime_error("all-non-finite logits must fail metal_fast_sampler_finish");
    }

    std::vector<float> mixed = all_bad;
    for (int i = 0; i < vocab; ++i) {
        mixed[static_cast<size_t>(i)] = std::sin(float(i) * 0.5F);
    }
    mixed[3] = std::numeric_limits<float>::quiet_NaN();
    mixed[11] = -std::numeric_limits<float>::infinity();
    mixed[12] = std::numeric_limits<float>::infinity();
    for (int top_k : {1, 30, 256}) {
        for (double u : uniforms) {
            check_sample(runner, mixed, top_k, 0.8F, 0.9F, u, "non-finite");
        }
    }

    std::vector<float> ties(300, -10.0F);
    ties[42] = 2.5F;
    ties[199] = 2.5F;
    ties[260] = 2.5F;
    for (int top_k : {1, 3, 256}) {
        for (float top_p : {0.8F, 1.0F}) {
            for (double u : uniforms) {
                check_sample(runner, ties, top_k, 0.8F, top_p, u, "ties");
            }
        }
    }
    if (runner.sample(ties, 1, 0.8F, 0.8F, 0.0) != 42) {
        throw std::runtime_error("top_k=1 tie must pick the lowest index");
    }

    // Slightly skewed extreme magnitudes: exact +/-1e4 still dominates, while
    // avoiding a knife-edge equal-weight 0.5 CDF boundary between IEEE double
    // host arithmetic and the GPU double-float accumulator.
    std::vector<float> extremes(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        extremes[static_cast<size_t>(i)] = (i % 3 == 0)
            ? (1.0e4F + static_cast<float>(i % 17))
            : ((i % 3 == 1) ? (-1.0e4F - static_cast<float>(i % 17)) : 0.0F);
    }
    for (int top_k : {1, 30, 256}) {
        for (float top_p : {0.8F, 0.9F, 1.0F}) {
            for (float temperature : {0.1F, 0.7F, 1.0F, 1.5F}) {
                for (double u : uniforms) {
                    check_sample(runner, extremes, top_k, temperature, top_p, u, "extremes");
                }
            }
        }
    }
}

void check_prepare_from_code(ggml_backend_t metal, void * queue) {
    const int32_t vocab = 64;
    const int32_t dim = 32;
    const int32_t mask_length = 12;
    const int32_t steps = 9;
    const int32_t float_pad = 8;
    const int32_t int_pad = 2;
    const int32_t half_pad = 8;

    std::vector<float> table(static_cast<size_t>(vocab * dim));
    for (int32_t row = 0; row < vocab; ++row) {
        for (int32_t col = 0; col < dim; ++col) {
            table[static_cast<size_t>(row * dim + col)] =
                static_cast<float>(row * 1000 + col) * 0.25F;
        }
    }

    MetalSampler sampler(queue, vocab, dim, steps);
    engine::models::fish_audio::detail::metal_fast_sampler_upload_embeddings(
        sampler.workspace, table.data());

    MetalTensorArena arena(2 << 20);
    ggml_tensor * input_base =
        ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, dim + 2 * float_pad);
    ggml_tensor * position_base =
        ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, 1 + 2 * int_pad);
    ggml_tensor * mask_base =
        ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F16, mask_length + 2 * half_pad);
    arena.allocate(metal);

    ggml_tensor * input_view = ggml_view_1d(
        arena.ctx, input_base, dim, static_cast<size_t>(float_pad) * sizeof(float));
    ggml_tensor * position_view = ggml_view_1d(
        arena.ctx, position_base, 1, static_cast<size_t>(int_pad) * sizeof(int32_t));
    ggml_tensor * mask_view = ggml_view_1d(
        arena.ctx, mask_base, mask_length, static_cast<size_t>(half_pad) * sizeof(ggml_fp16_t));

    const MetalBufferView input_buf = resolve_view(input_view, "prepare input view");
    const MetalBufferView position_buf = resolve_view(position_view, "prepare position view");
    const MetalBufferView mask_buf = resolve_view(mask_view, "prepare mask view");
    if (input_buf.offset < static_cast<size_t>(float_pad) * sizeof(float) ||
        position_buf.offset < static_cast<size_t>(int_pad) * sizeof(int32_t) ||
        mask_buf.offset < static_cast<size_t>(half_pad) * sizeof(ggml_fp16_t)) {
        throw std::runtime_error("prepare view buffer offsets were not applied");
    }

    // Guard bytes around the views must stay untouched.
    const float float_guard = -777.0F;
    std::vector<float> input_base_init(static_cast<size_t>(dim + 2 * float_pad), float_guard);
    std::vector<int32_t> position_base_init(static_cast<size_t>(1 + 2 * int_pad), -99);
    std::vector<ggml_fp16_t> mask_base_init(
        static_cast<size_t>(mask_length + 2 * half_pad), ggml_fp32_to_fp16(-42.0F));
    ggml_backend_tensor_set(input_base, input_base_init.data(), 0,
        input_base_init.size() * sizeof(float));
    ggml_backend_tensor_set(position_base, position_base_init.data(), 0,
        position_base_init.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask_base, mask_base_init.data(), 0,
        mask_base_init.size() * sizeof(ggml_fp16_t));

    const int32_t code = 37;
    const int32_t next_position = 1;
    if (!engine::models::fish_audio::detail::metal_fast_sampler_enqueue_prepare_from_code(
            sampler.workspace,
            code,
            input_buf.buffer,
            input_buf.offset,
            position_buf.buffer,
            position_buf.offset,
            next_position,
            mask_buf.buffer,
            mask_buf.offset,
            mask_length)) {
        throw std::runtime_error("prepare_from_code enqueue failed");
    }
    int32_t ignored_code = -1;
    if (!engine::models::fish_audio::detail::metal_fast_sampler_finish(
            sampler.workspace, 1, &ignored_code)) {
        throw std::runtime_error("prepare_from_code finish failed");
    }

    std::vector<float> input_out(static_cast<size_t>(dim));
    ggml_backend_tensor_get(input_view, input_out.data(), 0, input_out.size() * sizeof(float));
    for (int32_t col = 0; col < dim; ++col) {
        const float expected = table[static_cast<size_t>(code * dim + col)];
        if (input_out[static_cast<size_t>(col)] != expected) {
            throw std::runtime_error("prepare_from_code embedding gather row mismatch");
        }
    }

    int32_t position_out = -1;
    ggml_backend_tensor_get(position_view, &position_out, 0, sizeof(position_out));
    if (position_out != next_position) {
        throw std::runtime_error("prepare_from_code position mismatch");
    }

    std::vector<ggml_fp16_t> mask_out(static_cast<size_t>(mask_length));
    ggml_backend_tensor_get(mask_view, mask_out.data(), 0, mask_out.size() * sizeof(ggml_fp16_t));
    for (int32_t j = 0; j < mask_length; ++j) {
        const ggml_fp16_t expected =
            (j <= next_position) ? ggml_fp32_to_fp16(0.0F) : ggml_fp32_to_fp16(-INFINITY);
        if (mask_out[static_cast<size_t>(j)] != expected) {
            throw std::runtime_error("prepare_from_code mask row mismatch");
        }
    }

    std::vector<float> input_base_out(input_base_init.size());
    ggml_backend_tensor_get(input_base, input_base_out.data(), 0,
        input_base_out.size() * sizeof(float));
    for (int32_t i = 0; i < float_pad; ++i) {
        if (input_base_out[static_cast<size_t>(i)] != float_guard ||
            input_base_out[static_cast<size_t>(dim + float_pad + i)] != float_guard) {
            throw std::runtime_error("prepare_from_code wrote outside the input view");
        }
    }
    std::vector<int32_t> position_base_out(position_base_init.size());
    ggml_backend_tensor_get(position_base, position_base_out.data(), 0,
        position_base_out.size() * sizeof(int32_t));
    for (int32_t i = 0; i < int_pad; ++i) {
        if (position_base_out[static_cast<size_t>(i)] != -99 ||
            position_base_out[static_cast<size_t>(1 + int_pad + i)] != -99) {
            throw std::runtime_error("prepare_from_code wrote outside the position view");
        }
    }
    std::vector<ggml_fp16_t> mask_base_out(mask_base_init.size());
    ggml_backend_tensor_get(mask_base, mask_base_out.data(), 0,
        mask_base_out.size() * sizeof(ggml_fp16_t));
    const ggml_fp16_t mask_guard = ggml_fp32_to_fp16(-42.0F);
    for (int32_t i = 0; i < half_pad; ++i) {
        if (mask_base_out[static_cast<size_t>(i)] != mask_guard ||
            mask_base_out[static_cast<size_t>(mask_length + half_pad + i)] != mask_guard) {
            throw std::runtime_error("prepare_from_code wrote outside the mask view");
        }
    }

    // Invalid inputs are rejected without enqueueing work.
    if (engine::models::fish_audio::detail::metal_fast_sampler_enqueue_prepare_from_code(
            sampler.workspace, -1, input_buf.buffer, input_buf.offset,
            position_buf.buffer, position_buf.offset, 1,
            mask_buf.buffer, mask_buf.offset, mask_length) ||
        engine::models::fish_audio::detail::metal_fast_sampler_enqueue_prepare_from_code(
            sampler.workspace, vocab, input_buf.buffer, input_buf.offset,
            position_buf.buffer, position_buf.offset, 1,
            mask_buf.buffer, mask_buf.offset, mask_length) ||
        engine::models::fish_audio::detail::metal_fast_sampler_enqueue_prepare_from_code(
            sampler.workspace, code, nullptr, 0,
            position_buf.buffer, position_buf.offset, 1,
            mask_buf.buffer, mask_buf.offset, mask_length) ||
        engine::models::fish_audio::detail::metal_fast_sampler_enqueue_prepare_from_code(
            sampler.workspace, code, input_buf.buffer, input_buf.offset,
            position_buf.buffer, position_buf.offset, 1,
            mask_buf.buffer, mask_buf.offset, 0)) {
        throw std::runtime_error("prepare_from_code must reject invalid arguments");
    }
}

void check_prepare_and_offset(ggml_backend_t metal, void * queue) {
    const int32_t vocab = 64;
    const int32_t dim = 32;
    const int32_t mask_length = 12;
    const int32_t steps = 9;
    const int32_t float_pad = 8;
    const int32_t int_pad = 2;
    const int32_t half_pad = 8;

    std::vector<float> table(static_cast<size_t>(vocab * dim));
    for (int32_t row = 0; row < vocab; ++row) {
        for (int32_t col = 0; col < dim; ++col) {
            table[static_cast<size_t>(row * dim + col)] =
                static_cast<float>(row * 1000 + col) * 0.25F;
        }
    }

    MetalSampler sampler(queue, vocab, dim, steps);
    engine::models::fish_audio::detail::metal_fast_sampler_upload_embeddings(
        sampler.workspace, table.data());

    MetalTensorArena arena(2 << 20);
    ggml_tensor * logits_base =
        ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, vocab + 2 * float_pad);
    ggml_tensor * input_base =
        ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, dim + 2 * float_pad);
    ggml_tensor * position_base =
        ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, 1 + 2 * int_pad);
    ggml_tensor * mask_base =
        ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F16, mask_length + 2 * half_pad);
    arena.allocate(metal);

    ggml_tensor * logits_view = ggml_view_1d(
        arena.ctx, logits_base, vocab, static_cast<size_t>(float_pad) * sizeof(float));
    ggml_tensor * input_view = ggml_view_1d(
        arena.ctx, input_base, dim, static_cast<size_t>(float_pad) * sizeof(float));
    ggml_tensor * position_view = ggml_view_1d(
        arena.ctx, position_base, 1, static_cast<size_t>(int_pad) * sizeof(int32_t));
    ggml_tensor * mask_view = ggml_view_1d(
        arena.ctx, mask_base, mask_length, static_cast<size_t>(half_pad) * sizeof(ggml_fp16_t));

    const MetalBufferView logits_buf = resolve_view(logits_view, "logits view");
    const MetalBufferView input_buf = resolve_view(input_view, "input view");
    const MetalBufferView position_buf = resolve_view(position_view, "position view");
    const MetalBufferView mask_buf = resolve_view(mask_view, "mask view");
    if (logits_buf.offset < static_cast<size_t>(float_pad) * sizeof(float) ||
        input_buf.offset < static_cast<size_t>(float_pad) * sizeof(float) ||
        position_buf.offset < static_cast<size_t>(int_pad) * sizeof(int32_t) ||
        mask_buf.offset < static_cast<size_t>(half_pad) * sizeof(ggml_fp16_t)) {
        throw std::runtime_error("view buffer offsets were not applied");
    }

    // Guard bytes around the views must stay untouched.
    const float float_guard = -777.0F;
    std::vector<float> logits_base_init(static_cast<size_t>(vocab + 2 * float_pad), float_guard);
    std::vector<float> input_base_init(static_cast<size_t>(dim + 2 * float_pad), float_guard);
    std::vector<int32_t> position_base_init(static_cast<size_t>(1 + 2 * int_pad), -99);
    std::vector<ggml_fp16_t> mask_base_init(
        static_cast<size_t>(mask_length + 2 * half_pad), ggml_fp32_to_fp16(-42.0F));
    ggml_backend_tensor_set(logits_base, logits_base_init.data(), 0,
        logits_base_init.size() * sizeof(float));
    ggml_backend_tensor_set(input_base, input_base_init.data(), 0,
        input_base_init.size() * sizeof(float));
    ggml_backend_tensor_set(position_base, position_base_init.data(), 0,
        position_base_init.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask_base, mask_base_init.data(), 0,
        mask_base_init.size() * sizeof(ggml_fp16_t));

    std::vector<float> logits(static_cast<size_t>(vocab));
    for (int32_t i = 0; i < vocab; ++i) {
        logits[static_cast<size_t>(i)] = std::sin(float(i) * 0.43F) * 3.0F;
    }
    ggml_backend_tensor_set(logits_view, logits.data(), 0, logits.size() * sizeof(float));

    const double u = 0.37123456789;
    const int32_t expected_code = cpu_reference(logits, 30, 0.7F, 0.8F, u);
    const int32_t next_position = 7;
    if (!engine::models::fish_audio::detail::metal_fast_sampler_enqueue_step(
            sampler.workspace,
            logits_buf.buffer,
            logits_buf.offset,
            30,
            0.7F,
            0.8F,
            u,
            0,
            true,
            input_buf.buffer,
            input_buf.offset,
            position_buf.buffer,
            position_buf.offset,
            next_position,
            mask_buf.buffer,
            mask_buf.offset,
            mask_length)) {
        throw std::runtime_error("prepare enqueue failed");
    }
    int32_t code = -1;
    if (!engine::models::fish_audio::detail::metal_fast_sampler_finish(
            sampler.workspace, 1, &code)) {
        throw std::runtime_error("prepare finish failed");
    }
    if (code != expected_code) {
        throw std::runtime_error("prepare step sampled code mismatch");
    }

    std::vector<float> input_out(static_cast<size_t>(dim));
    ggml_backend_tensor_get(input_view, input_out.data(), 0, input_out.size() * sizeof(float));
    for (int32_t col = 0; col < dim; ++col) {
        const float expected = table[static_cast<size_t>(code * dim + col)];
        if (input_out[static_cast<size_t>(col)] != expected) {
            throw std::runtime_error("embedding gather row mismatch");
        }
    }

    int32_t position_out = -1;
    ggml_backend_tensor_get(position_view, &position_out, 0, sizeof(position_out));
    if (position_out != next_position) {
        throw std::runtime_error("prepared position mismatch");
    }

    std::vector<ggml_fp16_t> mask_out(static_cast<size_t>(mask_length));
    ggml_backend_tensor_get(mask_view, mask_out.data(), 0, mask_out.size() * sizeof(ggml_fp16_t));
    for (int32_t j = 0; j < mask_length; ++j) {
        const ggml_fp16_t expected =
            (j <= next_position) ? ggml_fp32_to_fp16(0.0F) : ggml_fp32_to_fp16(-INFINITY);
        if (mask_out[static_cast<size_t>(j)] != expected) {
            throw std::runtime_error("prepared mask row mismatch");
        }
    }

    // Check the surrounding base storage kept its guard values.
    std::vector<float> input_base_out(input_base_init.size());
    ggml_backend_tensor_get(input_base, input_base_out.data(), 0,
        input_base_out.size() * sizeof(float));
    for (int32_t i = 0; i < float_pad; ++i) {
        if (input_base_out[static_cast<size_t>(i)] != float_guard) {
            throw std::runtime_error("prepare wrote before the input view");
        }
    }
    for (int32_t i = 0; i < float_pad; ++i) {
        if (input_base_out[static_cast<size_t>(dim + float_pad + i)] != float_guard) {
            throw std::runtime_error("prepare wrote after the input view");
        }
    }
    std::vector<int32_t> position_base_out(position_base_init.size());
    ggml_backend_tensor_get(position_base, position_base_out.data(), 0,
        position_base_out.size() * sizeof(int32_t));
    for (int32_t i = 0; i < int_pad; ++i) {
        if (position_base_out[static_cast<size_t>(i)] != -99 ||
            position_base_out[static_cast<size_t>(1 + int_pad + i)] != -99) {
            throw std::runtime_error("prepare wrote outside the position view");
        }
    }
    std::vector<ggml_fp16_t> mask_base_out(mask_base_init.size());
    ggml_backend_tensor_get(mask_base, mask_base_out.data(), 0,
        mask_base_out.size() * sizeof(ggml_fp16_t));
    const ggml_fp16_t mask_guard = ggml_fp32_to_fp16(-42.0F);
    for (int32_t i = 0; i < half_pad; ++i) {
        if (mask_base_out[static_cast<size_t>(i)] != mask_guard ||
            mask_base_out[static_cast<size_t>(mask_length + half_pad + i)] != mask_guard) {
            throw std::runtime_error("prepare wrote outside the mask view");
        }
    }
    std::vector<float> logits_base_out(logits_base_init.size());
    ggml_backend_tensor_get(logits_base, logits_base_out.data(), 0,
        logits_base_out.size() * sizeof(float));
    for (int32_t i = 0; i < float_pad; ++i) {
        if (logits_base_out[static_cast<size_t>(i)] != float_guard ||
            logits_base_out[static_cast<size_t>(vocab + float_pad + i)] != float_guard) {
            throw std::runtime_error("logits view offset read outside the view");
        }
    }
}

void check_multi_step_chaining(ggml_backend_t metal, void * queue) {
    const int32_t vocab = 128;
    const int32_t dim = 16;
    const int32_t mask_length = 10;
    const int32_t steps = 9;

    std::vector<float> table(static_cast<size_t>(vocab * dim));
    for (int32_t row = 0; row < vocab; ++row) {
        for (int32_t col = 0; col < dim; ++col) {
            table[static_cast<size_t>(row * dim + col)] =
                static_cast<float>(row * 256 + col) * 0.5F;
        }
    }

    MetalSampler sampler(queue, vocab, dim, steps);
    engine::models::fish_audio::detail::metal_fast_sampler_upload_embeddings(
        sampler.workspace, table.data());

    MetalTensorArena arena(4 << 20);
    ggml_tensor * initial_input = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, dim);
    ggml_tensor * initial_position = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, 1);
    ggml_tensor * initial_mask = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F16, mask_length);
    std::vector<ggml_tensor *> logits_tensors;
    std::vector<ggml_tensor *> input_tensors;
    std::vector<ggml_tensor *> position_tensors;
    std::vector<ggml_tensor *> mask_tensors;
    for (int32_t k = 0; k < steps; ++k) {
        logits_tensors.push_back(ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, vocab));
        input_tensors.push_back(ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, dim));
        position_tensors.push_back(ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, 1));
        mask_tensors.push_back(ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F16, mask_length));
    }
    arena.allocate(metal);

    std::vector<std::vector<float>> logits_by_step(static_cast<size_t>(steps));
    std::mt19937 rng(777u);
    std::vector<double> uniforms(static_cast<size_t>(steps));
    const int top_k = 30;
    const float temperature = 0.7F;
    const float top_p = 0.8F;
    for (int32_t k = 0; k < steps; ++k) {
        logits_by_step[static_cast<size_t>(k)].resize(static_cast<size_t>(vocab));
        for (int32_t i = 0; i < vocab; ++i) {
            logits_by_step[static_cast<size_t>(k)][static_cast<size_t>(i)] =
                std::cos(float(i) * 0.11F + float(k) * 0.37F) * 3.0F;
        }
        ggml_backend_tensor_set(
            logits_tensors[static_cast<size_t>(k)],
            logits_by_step[static_cast<size_t>(k)].data(),
            0,
            static_cast<size_t>(vocab) * sizeof(float));
        uniforms[static_cast<size_t>(k)] =
            engine::sampling::mt19937_canonical_uniform(rng);
    }

    // Queue the step 0 to 1 prepare followed by every sampling step back-to-back
    // without waiting, and wait only once at the end. The prepare command buffer
    // precedes all step command buffers on the serial queue, so the final wait
    // covers it too.
    const int32_t initial_code = 91;
    const MetalBufferView initial_input_buf = resolve_view(initial_input, "initial input");
    const MetalBufferView initial_position_buf = resolve_view(initial_position, "initial position");
    const MetalBufferView initial_mask_buf = resolve_view(initial_mask, "initial mask");
    if (!engine::models::fish_audio::detail::metal_fast_sampler_enqueue_prepare_from_code(
            sampler.workspace,
            initial_code,
            initial_input_buf.buffer,
            initial_input_buf.offset,
            initial_position_buf.buffer,
            initial_position_buf.offset,
            1,
            initial_mask_buf.buffer,
            initial_mask_buf.offset,
            mask_length)) {
        throw std::runtime_error("multi-step initial prepare enqueue failed");
    }

    for (int32_t k = 0; k < steps; ++k) {
        const MetalBufferView logits_buf =
            resolve_view(logits_tensors[static_cast<size_t>(k)], "multi-step logits");
        const MetalBufferView input_buf =
            resolve_view(input_tensors[static_cast<size_t>(k)], "multi-step input");
        const MetalBufferView position_buf =
            resolve_view(position_tensors[static_cast<size_t>(k)], "multi-step position");
        const MetalBufferView mask_buf =
            resolve_view(mask_tensors[static_cast<size_t>(k)], "multi-step mask");
        const bool prepare_next = k + 1 < steps;
        if (!engine::models::fish_audio::detail::metal_fast_sampler_enqueue_step(
                sampler.workspace,
                logits_buf.buffer,
                logits_buf.offset,
                top_k,
                temperature,
                top_p,
                uniforms[static_cast<size_t>(k)],
                k,
                prepare_next,
                input_buf.buffer,
                input_buf.offset,
                position_buf.buffer,
                position_buf.offset,
                k + 2,
                mask_buf.buffer,
                mask_buf.offset,
                mask_length)) {
            throw std::runtime_error("multi-step enqueue failed");
        }
    }

    std::vector<int32_t> codes(static_cast<size_t>(steps), -1);
    if (!engine::models::fish_audio::detail::metal_fast_sampler_finish(
            sampler.workspace, steps, codes.data())) {
        throw std::runtime_error("multi-step finish failed");
    }

    std::vector<float> initial_input_out(static_cast<size_t>(dim));
    ggml_backend_tensor_get(
        initial_input, initial_input_out.data(), 0,
        initial_input_out.size() * sizeof(float));
    for (int32_t col = 0; col < dim; ++col) {
        const float expected_embedding =
            table[static_cast<size_t>(initial_code * dim + col)];
        if (initial_input_out[static_cast<size_t>(col)] != expected_embedding) {
            throw std::runtime_error("multi-step initial prepare embedding mismatch");
        }
    }
    int32_t initial_position_out = -1;
    ggml_backend_tensor_get(
        initial_position, &initial_position_out, 0, sizeof(initial_position_out));
    if (initial_position_out != 1) {
        throw std::runtime_error("multi-step initial prepare position mismatch");
    }
    std::vector<ggml_fp16_t> initial_mask_out(static_cast<size_t>(mask_length));
    ggml_backend_tensor_get(
        initial_mask, initial_mask_out.data(), 0,
        initial_mask_out.size() * sizeof(ggml_fp16_t));
    for (int32_t j = 0; j < mask_length; ++j) {
        const ggml_fp16_t expected_mask =
            (j <= 1) ? ggml_fp32_to_fp16(0.0F) : ggml_fp32_to_fp16(-INFINITY);
        if (initial_mask_out[static_cast<size_t>(j)] != expected_mask) {
            throw std::runtime_error("multi-step initial prepare mask row mismatch");
        }
    }

    for (int32_t k = 0; k < steps; ++k) {
        const int32_t expected = cpu_reference(
            logits_by_step[static_cast<size_t>(k)],
            top_k,
            temperature,
            top_p,
            uniforms[static_cast<size_t>(k)]);
        if (codes[static_cast<size_t>(k)] != expected) {
            std::cerr << "multi-step mismatch step=" << k
                      << " expected=" << expected
                      << " got=" << codes[static_cast<size_t>(k)] << '\n';
            throw std::runtime_error("multi-step sampled code mismatch");
        }
        if (k + 1 >= steps) {
            continue;
        }
        std::vector<float> input_out(static_cast<size_t>(dim));
        ggml_backend_tensor_get(
            input_tensors[static_cast<size_t>(k)], input_out.data(), 0,
            input_out.size() * sizeof(float));
        for (int32_t col = 0; col < dim; ++col) {
            const float expected_embedding =
                table[static_cast<size_t>(codes[static_cast<size_t>(k)] * dim + col)];
            if (input_out[static_cast<size_t>(col)] != expected_embedding) {
                throw std::runtime_error("multi-step embedding gather mismatch");
            }
        }
        int32_t position_out = -1;
        ggml_backend_tensor_get(
            position_tensors[static_cast<size_t>(k)], &position_out, 0, sizeof(position_out));
        if (position_out != k + 2) {
            throw std::runtime_error("multi-step position mismatch");
        }
        std::vector<ggml_fp16_t> mask_out(static_cast<size_t>(mask_length));
        ggml_backend_tensor_get(
            mask_tensors[static_cast<size_t>(k)], mask_out.data(), 0,
            mask_out.size() * sizeof(ggml_fp16_t));
        for (int32_t j = 0; j < mask_length; ++j) {
            const ggml_fp16_t expected_mask =
                (j <= k + 2) ? ggml_fp32_to_fp16(0.0F) : ggml_fp32_to_fp16(-INFINITY);
            if (mask_out[static_cast<size_t>(j)] != expected_mask) {
                throw std::runtime_error("multi-step mask row mismatch");
            }
        }
    }
}

void check_guards(ggml_backend_t metal, void * queue) {
    // Unsupported configurations fall back cleanly.
    if (engine::models::fish_audio::detail::metal_fast_sampler_create(
            queue, kMetalFastSamplerMaxVocab + 1, 8, 1) != nullptr) {
        throw std::runtime_error("vocab above the kernel limit must fail to create");
    }
    if (engine::models::fish_audio::detail::metal_fast_sampler_create(
            nullptr, 16, 8, 1) != nullptr) {
        throw std::runtime_error("null queue must fail to create");
    }
    {
        LogitsRunner runner(metal, queue, 16, 8);
        std::vector<float> logits(16, 0.0F);
        ggml_backend_tensor_set(
            runner.logits_tensor, logits.data(), 0, logits.size() * sizeof(float));
        if (engine::models::fish_audio::detail::metal_fast_sampler_enqueue_step(
                runner.sampler.workspace,
                runner.logits_view.buffer,
                runner.logits_view.offset,
                kMetalFastSamplerMaxTopK + 1,
                0.8F,
                0.8F,
                0.5,
                0,
                false,
                nullptr,
                0,
                nullptr,
                0,
                0,
                nullptr,
                0,
                0)) {
            throw std::runtime_error("top_k above the kernel limit must be rejected");
        }
    }
    void * buf = nullptr;
    size_t offs = 0;
    if (tensor_buffer(nullptr, &buf, &offs)) {
        throw std::runtime_error("null tensor must not resolve a Metal buffer");
    }
    ggml_backend_t cpu = nullptr;
    try {
        cpu = engine::core::init_backend({engine::core::BackendType::Cpu, 0, 1});
    } catch (...) {
        cpu = nullptr;
    }
    if (cpu != nullptr) {
        MetalTensorArena arena;
        ggml_tensor * t = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_F32, 4);
        arena.allocate(cpu);
        if (tensor_buffer(t, &buf, &offs)) {
            throw std::runtime_error("CPU tensor must not resolve a Metal buffer");
        }
        ggml_backend_free(cpu);
    }
}

}  // namespace

int main() {
    engine::core::ensure_backends_loaded();
    ggml_backend_t metal = nullptr;
    try {
        metal = engine::core::init_backend({engine::core::BackendType::Metal, 0, 1});
    } catch (...) {
        metal = nullptr;
    }
    if (metal == nullptr) {
        std::cout << "SKIP: Metal backend unavailable\n";
        return 77;
    }
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(metal));
    auto get_queue = reinterpret_cast<void *(*)(ggml_backend_t)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_get_queue"));
    tensor_buffer = reinterpret_cast<decltype(tensor_buffer)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_get_tensor_buffer"));
    void * queue = get_queue ? get_queue(metal) : nullptr;
    if (!tensor_buffer || queue == nullptr) {
        std::cerr << "fish_fast_sample_metal_test failed: missing Metal bindings\n";
        ggml_backend_free(metal);
        return 1;
    }
    try {
        check_guards(metal, queue);
        check_top_p_boundary(metal, queue);
        check_ties_extremes_and_non_finite(metal, queue);
        check_prepare_from_code(metal, queue);
        check_prepare_and_offset(metal, queue);
        check_multi_step_chaining(metal, queue);
        check_full_grid(metal, queue);
        ggml_backend_free(metal);
    } catch (const std::exception & error) {
        std::cerr << "fish_fast_sample_metal_test failed: " << error.what() << '\n';
        ggml_backend_free(metal);
        return 1;
    }
    std::cout << "fish_fast_sample_metal_test passed\n";
    return 0;
}
