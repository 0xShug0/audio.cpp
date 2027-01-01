#include "metal_fast_sampler.h"
#include "metal_fast_kernels.h"
#include "engine/framework/core/backend.h"
#include <cmath>
#include <stdexcept>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstring>

namespace {

const char * kMetalFastSamplerSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct fish_fast_sample_args {
    int32_t n_vocab;
    int32_t top_k;
    float temperature;
    float top_p;
    float u_hi;
    float u_lo;
};

struct fish_fast_prepare_args {
    int32_t n_vocab;
    int32_t dim;
    int32_t position;
    int32_t mask_length;
    int32_t fixed_code;
};

// One threadgroup loads the vocabulary, selects exact top-k (ties pick lowest
// index), applies top-p and temperature softmax with double-float (hi/lo)
// arithmetic, and draws against the same cumulative distribution as
// sample_discrete_with_uniform (host-precomputed uniform).
struct fish_dd {
    float hi;
    float lo;
};

static inline fish_dd fish_dd_two_sum(float a, float b) {
#pragma METAL fp math_mode(safe)
    const float s  = a + b;
    const float bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

static inline fish_dd fish_dd_add(fish_dd a, fish_dd b) {
#pragma METAL fp math_mode(safe)
    const fish_dd s = fish_dd_two_sum(a.hi, b.hi);
    const float lo  = s.lo + a.lo + b.lo;
    return fish_dd_two_sum(s.hi, lo);
}

static inline fish_dd fish_dd_mul(fish_dd a, fish_dd b) {
#pragma METAL fp math_mode(safe)
    const float p = a.hi * b.hi;
    float e = precise::fma(a.hi, b.hi, -p);
    e += a.hi * b.lo + a.lo * b.hi;
    const float hi = p + e;
    return {hi, e - (hi - p)};
}

static inline fish_dd fish_dd_div(fish_dd a, fish_dd b) {
#pragma METAL fp math_mode(safe)
    const float q1 = precise::divide(a.hi, b.hi);
    fish_dd r = fish_dd_add(a, fish_dd_mul({-q1, 0.0f}, b));
    const float q2 = precise::divide(r.hi, b.hi);
    r = fish_dd_add(r, fish_dd_mul({-q2, 0.0f}, b));
    const float q3 = precise::divide(r.hi, b.hi);
    return fish_dd_add(fish_dd_two_sum(q1, q2), {q3, 0.0f});
}

kernel void kernel_fish_fast_sample_f32(
        constant fish_fast_sample_args & args,
        device const float * logits,
        device int32_t * dst,
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup float tg_wv[2][8], tg_red_val[8], tg_red_cnt[8], tg_dd[2 * 256];
    threadgroup float tg_logit[256], tg_prob[256], tg_w[256], tg_pn_hi[256], tg_pn_lo[256], tg_scalar[4];
    threadgroup int   tg_wi[2][8], tg_order[256];

    const int n_vocab = args.n_vocab;
    const uint tid = tpitg.x;
    const uint nt = ntg.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint nsg = nt >> 5;

    // Load the vocabulary into registers; non-finite values become -inf.
    float vals[16];
    float lmax = -INFINITY;
    float lfinite = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const int i = (int) tid + j * 256;
        float v = -INFINITY;
        if (i < n_vocab) {
            v = logits[i];
            if (isfinite(v)) {
                lfinite += 1.0f;
            } else {
                v = -INFINITY;
            }
        }
        vals[j] = v;
        lmax = max(lmax, v);
    }

    const float lwmax = simd_max(lmax);
    const float lwcnt = simd_sum(lfinite);
    if (lane == 0) { tg_red_val[sg] = lwmax; tg_red_cnt[sg] = lwcnt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = simd_max((lane < nsg) ? tg_red_val[lane] : -INFINITY);
    const int finite_count = (int) simd_sum((lane < nsg) ? tg_red_cnt[lane] : 0.0f);
    if (finite_count <= 0) {
        if (tid == 0) dst[0] = -1;
        return;
    }

    // Double-float denominator sum of exp(logit - max).
    fish_dd acc = {0.0f, 0.0f};
    for (int j = 0; j < 16; ++j) {
        if (vals[j] > -INFINITY) {
            const float d = vals[j] - gmax;
            acc = fish_dd_add(acc, {(d < -87.0f) ? 0.0f : precise::exp(d), 0.0f});
        }
    }
    tg_dd[2 * tid] = acc.hi; tg_dd[2 * tid + 1] = acc.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            acc = fish_dd_add(acc, {tg_dd[2 * (tid + s)], tg_dd[2 * (tid + s) + 1]});
            tg_dd[2 * tid] = acc.hi; tg_dd[2 * tid + 1] = acc.lo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { tg_scalar[0] = acc.hi; tg_scalar[1] = acc.lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const fish_dd denom = {tg_scalar[0], tg_scalar[1]};

    // Descending top-k selection (ties pick the lowest index).
    const int top_k = args.top_k;
    const int candidate_count = min(finite_count, min(max(top_k, 1), 256));
    for (int k = 0; k < candidate_count; ++k) {
        const int buf = k & 1;
        float bv = vals[0];
        int bi = (int) tid;
        for (int j = 1; j < 16; ++j) {
            if (vals[j] > bv) {
                bv = vals[j];
                bi = (int) tid + j * 256;
            }
        }
        const float wmax = simd_max(bv);
        const int wi = simd_min((bv == wmax) ? bi : 0x7fffffff);
        if (lane == 0) { tg_wv[buf][sg] = wmax; tg_wi[buf][sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v = (lane < nsg) ? tg_wv[buf][lane] : -INFINITY;
        const int ii = (lane < nsg) ? tg_wi[buf][lane] : 0x7fffffff;
        const float gm = simd_max(v);
        const int gi = simd_min((v == gm) ? ii : 0x7fffffff);
        if ((gi & 255) == (int) tid && (gi >> 8) < 16) {
            vals[gi >> 8] = -INFINITY;
        }
        if (tid == 0) { tg_order[k] = gi; tg_logit[k] = gm; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float temperature = args.temperature;
    const float top_p = args.top_p;

    // Per-candidate marginal probabilities in parallel.
    if ((int) tid < candidate_count) {
        const float d = tg_logit[tid] - gmax;
        const fish_dd pdiv = fish_dd_div({(d < -87.0f) ? 0.0f : precise::exp(d), 0.0f}, denom);
        tg_prob[tid] = pdiv.hi + pdiv.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        fish_dd cumulative = {0.0f, 0.0f};
        const fish_dd top_p_dd = {top_p, 0.0f};
        int kept = 0;
        for (int i = 0; i < candidate_count; ++i) {
            cumulative = fish_dd_add(cumulative, {tg_prob[i], 0.0f});
            const fish_dd over = fish_dd_add(cumulative, {-top_p_dd.hi, -top_p_dd.lo});
            // top_p == 1.0 disables nucleus truncation regardless of float sum rounding.
            // The host logits_to_distribution instead drops a tail candidate when its
            // double cumulative of float probabilities exceeds 1.0, so callers gate on
            // top_p < 1.0 to stay identical to the host sampler.
            const bool remove = top_p < 1.0f && i != 0 && (over.hi > 0.0f || (over.hi == 0.0f && over.lo > 0.0f));
            if (!remove) kept = i + 1;
        }
        const float temp_scale = max(temperature, 1.0e-5f);
        tg_scalar[0] = (float) kept;
        tg_scalar[1] = temp_scale;
        tg_scalar[2] = precise::divide(tg_logit[0], temp_scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int kept = (int) tg_scalar[0];
    const float temp_scale = tg_scalar[1];
    const float fmax = tg_scalar[2];

    // Temperature-scaled weights in parallel, then double-float normalization.
    if ((int) tid < kept) {
        const float arg = precise::divide(tg_logit[tid], temp_scale) - fmax;
        tg_w[tid] = (arg < -87.0f) ? 0.0f : precise::exp(arg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        fish_dd fdenom = {0.0f, 0.0f};
        for (int j = 0; j < kept; ++j) {
            fdenom = fish_dd_add(fdenom, {tg_w[j], 0.0f});
        }
        tg_scalar[0] = fdenom.hi; tg_scalar[1] = fdenom.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const fish_dd fdenom = {tg_scalar[0], tg_scalar[1]};
    if ((int) tid < kept) {
        const fish_dd pdiv = fish_dd_div({tg_w[tid], 0.0f}, fdenom);
        tg_w[tid] = pdiv.hi + pdiv.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        fish_dd total = {0.0f, 0.0f};
        for (int j = 0; j < kept; ++j) {
            total = fish_dd_add(total, {tg_w[j], 0.0f});
        }
        tg_scalar[0] = total.hi; tg_scalar[1] = total.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const fish_dd total = {tg_scalar[0], tg_scalar[1]};
    if ((int) tid + 1 < kept) {
        const fish_dd pn = fish_dd_div({tg_w[tid], 0.0f}, total);
        tg_pn_hi[tid] = pn.hi;
        tg_pn_lo[tid] = pn.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const fish_dd u = {args.u_hi, args.u_lo};
        int slot = kept - 1;
        fish_dd prefix = {0.0f, 0.0f};
        for (int j = 0; j + 1 < kept; ++j) {
            const fish_dd pn = {tg_pn_hi[j], tg_pn_lo[j]};
            prefix = (j == 0) ? pn : fish_dd_add(prefix, pn);
            const fish_dd d = fish_dd_add(prefix, {-u.hi, -u.lo});
            if (d.hi > 0.0f || (d.hi == 0.0f && d.lo > 0.0f)) {
                slot = j;
                break;
            }
        }
        dst[0] = (kept > 0) ? tg_order[slot] : -1;
    }
}

// Gathers the sampled embedding row into the next decoder input and writes the
// next position and causal mask row.
kernel void kernel_fish_fast_prepare_next(
        constant fish_fast_prepare_args & args,
        device const int32_t * code,
        device const float * embeddings,
        device float * next_input,
        device int32_t * next_position,
        device half * next_mask,
        ushort tid [[thread_position_in_threadgroup]],
        ushort nt [[threads_per_threadgroup]]) {
    const int32_t c = (args.fixed_code >= 0) ? args.fixed_code : code[0];
    if (tid == 0) {
        next_position[0] = args.position;
        for (int32_t j = 0; j < args.mask_length; ++j) {
            next_mask[j] = (j <= args.position) ? (half) 0.0f : (half) (-INFINITY);
        }
    }
    if (c >= 0 && c < args.n_vocab) {
        device const float * row = embeddings + (uint64_t) c * (uint64_t) args.dim;
        for (int32_t i = (int32_t) tid; i < args.dim; i += (int32_t) nt) {
            next_input[i] = row[i];
        }
    }
}
)MSL";

struct FastSampleArgs {
    int32_t n_vocab;
    int32_t top_k;
    float temperature;
    float top_p;
    float u_hi;
    float u_lo;
};

struct FastPrepareArgs {
    int32_t n_vocab;
    int32_t dim;
    int32_t position;
    int32_t mask_length;
    int32_t fixed_code;
};

struct MetalFastSampler {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> sample_pipeline;
    id<MTLComputePipelineState> prepare_pipeline;
    id<MTLBuffer> embeddings;
    id<MTLBuffer> codes;
    id<MTLCommandBuffer> pending;
    int32_t vocab_size = 0;
    int32_t dim = 0;
    int32_t max_steps = 0;
};

MetalFastSampler * as_sampler(void * workspace) {
    return static_cast<MetalFastSampler *>(workspace);
}

void encode_prepare(
        id<MTLComputeCommandEncoder> encoder,
        MetalFastSampler * ws,
        id<MTLBuffer> code_buffer,
        NSUInteger code_offset,
        int32_t fixed_code,
        void * next_input_buffer,
        size_t next_input_offset,
        void * next_position_buffer,
        size_t next_position_offset,
        int32_t next_position,
        void * next_mask_buffer,
        size_t next_mask_offset,
        int32_t mask_length) {
    FastPrepareArgs prepare_args = {
        /*.n_vocab     =*/ ws->vocab_size,
        /*.dim         =*/ ws->dim,
        /*.position    =*/ next_position,
        /*.mask_length =*/ mask_length,
        /*.fixed_code  =*/ fixed_code,
    };
    [encoder setComputePipelineState:ws->prepare_pipeline];
    [encoder setBytes:&prepare_args length:sizeof(prepare_args) atIndex:0];
    [encoder setBuffer:code_buffer offset:code_offset atIndex:1];
    [encoder setBuffer:ws->embeddings offset:0 atIndex:2];
    [encoder setBuffer:(__bridge id<MTLBuffer>) next_input_buffer offset:next_input_offset atIndex:3];
    [encoder setBuffer:(__bridge id<MTLBuffer>) next_position_buffer offset:next_position_offset atIndex:4];
    [encoder setBuffer:(__bridge id<MTLBuffer>) next_mask_buffer offset:next_mask_offset atIndex:5];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

}  // namespace

namespace engine::models::fish_audio::detail {

void * metal_fast_sampler_create(
    void * queue_handle,
    int32_t vocab_size,
    int32_t dim,
    int32_t max_steps) {
    if (queue_handle == nullptr || vocab_size <= 0 ||
        vocab_size > kMetalFastSamplerMaxVocab || dim <= 0 || max_steps <= 0) {
        return nullptr;
    }

    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) queue_handle;
        id<MTLDevice> device = [queue device];

        NSString * source = [[NSString alloc] initWithBytes:kMetalFastSamplerSource
                                                     length:strlen(kMetalFastSamplerSource)
                                                   encoding:NSUTF8StringEncoding];
        if (source == nil) {
            return nullptr;
        }

        NSError * error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (library == nil) {
            if (error != nil) {
                fprintf(stderr, "metal_fast_sampler: shader compile failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            }
            return nullptr;
        }

        id<MTLFunction> sample_function = [library newFunctionWithName:@"kernel_fish_fast_sample_f32"];
        id<MTLFunction> prepare_function = [library newFunctionWithName:@"kernel_fish_fast_prepare_next"];
        if (sample_function == nil || prepare_function == nil) {
            return nullptr;
        }

        id<MTLComputePipelineState> sample_pipeline =
            [device newComputePipelineStateWithFunction:sample_function error:&error];
        if (sample_pipeline == nil) {
            if (error != nil) {
                fprintf(stderr, "metal_fast_sampler: sample pipeline failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            }
            return nullptr;
        }

        id<MTLComputePipelineState> prepare_pipeline =
            [device newComputePipelineStateWithFunction:prepare_function error:&error];
        if (prepare_pipeline == nil) {
            if (error != nil) {
                fprintf(stderr, "metal_fast_sampler: prepare pipeline failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            }
            return nullptr;
        }

        const NSUInteger embedding_bytes =
            (NSUInteger) vocab_size * (NSUInteger) dim * sizeof(float);
        id<MTLBuffer> embeddings =
            [device newBufferWithLength:embedding_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> codes =
            [device newBufferWithLength:(NSUInteger) max_steps * sizeof(int32_t)
                                options:MTLResourceStorageModeShared];
        if (embeddings == nil || codes == nil) {
            return nullptr;
        }

        MetalFastSampler * ws = new MetalFastSampler();
        ws->queue = queue;
        ws->sample_pipeline = sample_pipeline;
        ws->prepare_pipeline = prepare_pipeline;
        ws->embeddings = embeddings;
        ws->codes = codes;
        ws->vocab_size = vocab_size;
        ws->dim = dim;
        ws->max_steps = max_steps;
        return ws;
    }
}

void metal_fast_sampler_destroy(void * workspace) {
    MetalFastSampler * ws = as_sampler(workspace);
    if (ws == nullptr) {
        return;
    }
    @autoreleasepool {
        if (ws->pending != nil) {
            [ws->pending waitUntilCompleted];
            ws->pending = nil;
        }
    }
    delete ws;
}

void metal_fast_sampler_upload_embeddings(void * workspace, const float * host_embeddings) {
    MetalFastSampler * ws = as_sampler(workspace);
    if (ws == nullptr || host_embeddings == nullptr) {
        return;
    }
    const size_t bytes = static_cast<size_t>(ws->vocab_size) * static_cast<size_t>(ws->dim) * sizeof(float);
    std::memcpy([ws->embeddings contents], host_embeddings, bytes);
}

bool metal_fast_sampler_enqueue_prepare_from_code(
    void * workspace,
    int32_t code,
    void * next_input_buffer,
    size_t next_input_offset,
    void * next_position_buffer,
    size_t next_position_offset,
    int32_t next_position,
    void * next_mask_buffer,
    size_t next_mask_offset,
    int32_t mask_length) {
    MetalFastSampler * ws = as_sampler(workspace);
    if (ws == nullptr || code < 0 || code >= ws->vocab_size ||
        next_input_buffer == nullptr || next_position_buffer == nullptr ||
        next_mask_buffer == nullptr || mask_length <= 0) {
        return false;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ws->queue commandBuffer];
        if (cmd == nil) {
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (encoder == nil) {
            return false;
        }

        encode_prepare(
            encoder,
            ws,
            ws->codes,
            0,
            code,
            next_input_buffer,
            next_input_offset,
            next_position_buffer,
            next_position_offset,
            next_position,
            next_mask_buffer,
            next_mask_offset,
            mask_length);

        [encoder endEncoding];
        [cmd commit];
        ws->pending = cmd;
    }

    return true;
}

bool metal_fast_sampler_enqueue_step(
    void * workspace,
    void * logits_buffer,
    size_t logits_offset,
    int32_t top_k,
    float temperature,
    float top_p,
    double uniform,
    int32_t step,
    bool prepare_next,
    void * next_input_buffer,
    size_t next_input_offset,
    void * next_position_buffer,
    size_t next_position_offset,
    int32_t next_position,
    void * next_mask_buffer,
    size_t next_mask_offset,
    int32_t mask_length) {
    MetalFastSampler * ws = as_sampler(workspace);
    if (ws == nullptr || logits_buffer == nullptr || step < 0 || step >= ws->max_steps ||
        top_k > kMetalFastSamplerMaxTopK) {
        return false;
    }
    if (prepare_next &&
        (next_input_buffer == nullptr || next_position_buffer == nullptr ||
         next_mask_buffer == nullptr || mask_length <= 0)) {
        return false;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ws->queue commandBuffer];
        if (cmd == nil) {
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (encoder == nil) {
            return false;
        }

        const float u_hi = static_cast<float>(uniform);
        const float u_lo = static_cast<float>(uniform - static_cast<double>(u_hi));

        FastSampleArgs sample_args = {
            /*.n_vocab     =*/ ws->vocab_size,
            /*.top_k       =*/ top_k,
            /*.temperature =*/ temperature,
            /*.top_p       =*/ top_p,
            /*.u_hi        =*/ u_hi,
            /*.u_lo        =*/ u_lo,
        };
        const NSUInteger code_offset = (NSUInteger) step * sizeof(int32_t);

        [encoder setComputePipelineState:ws->sample_pipeline];
        [encoder setBytes:&sample_args length:sizeof(sample_args) atIndex:0];
        [encoder setBuffer:(__bridge id<MTLBuffer>) logits_buffer offset:logits_offset atIndex:1];
        [encoder setBuffer:ws->codes offset:code_offset atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (prepare_next) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_prepare(
                encoder,
                ws,
                ws->codes,
                code_offset,
                -1,
                next_input_buffer,
                next_input_offset,
                next_position_buffer,
                next_position_offset,
                next_position,
                next_mask_buffer,
                next_mask_offset,
                mask_length);
        }

        [encoder endEncoding];
        [cmd commit];
        ws->pending = cmd;
    }

    return true;
}

void metal_fast_sampler_wait(void * workspace) {
    MetalFastSampler * ws = as_sampler(workspace);
    if (ws == nullptr) {
        return;
    }
    @autoreleasepool {
        if (ws->pending != nil) {
            [ws->pending waitUntilCompleted];
            ws->pending = nil;
        }
    }
}

bool metal_fast_sampler_finish(void * workspace, int32_t count, int32_t * codes) {
    MetalFastSampler * ws = as_sampler(workspace);
    if (ws == nullptr || codes == nullptr || count <= 0 || count > ws->max_steps) {
        return false;
    }
    @autoreleasepool {
        if (ws->pending != nil) {
            [ws->pending waitUntilCompleted];
            const MTLCommandBufferStatus status = [ws->pending status];
            ws->pending = nil;
            if (status != MTLCommandBufferStatusCompleted) {
                return false;
            }
        }
        std::memcpy(codes, [ws->codes contents], static_cast<size_t>(count) * sizeof(int32_t));
    }
    for (int32_t i = 0; i < count; ++i) {
        if (codes[i] < 0 || codes[i] >= ws->vocab_size) {
            return false;
        }
    }
    return true;
}

struct FastFrameSampler::State {
    struct View {
        void * buffer = nullptr;
        size_t offset = 0;
    };
    Bindings b;
    View input, position, mask, logits, pair;
    std::unique_ptr<MetalFastSampler, decltype(&metal_fast_sampler_destroy)> ws{nullptr, metal_fast_sampler_destroy};
    std::vector<ggml_fp16_t> initial_mask;

    explicit State(Bindings bindings) : b(bindings) {}

    bool bind(int vocab, int dim, int steps) {
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b.backend));
        auto queue = reinterpret_cast<void *(*)(ggml_backend_t)>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_get_queue"));
        auto view = reinterpret_cast<bool (*)(const ggml_tensor *, void **, size_t *)>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_get_tensor_buffer"));
        if (!queue || !view) return false;
        auto bind_view = [&](ggml_tensor * t, View & v) { return view(t, &v.buffer, &v.offset); };
        if (!bind_view(b.input, input) || !bind_view(b.position, position) ||
            !bind_view(b.mask, mask) || !bind_view(b.logits, logits) ||
            (b.pair_logits && (!b.pair_input || !bind_view(b.pair_logits, pair)))) return false;
        ws.reset(as_sampler(metal_fast_sampler_create(queue(b.backend), vocab, dim, steps)));
        if (!ws) return false;
        initial_mask.assign(steps + 1, ggml_fp32_to_fp16(-INFINITY));
        initial_mask[0] = ggml_fp32_to_fp16(0);
        return true;
    }

    void submit(ggml_cgraph * graph) {
        if (core::compute_backend_graph_async(b.backend, graph, "fish_audio.ar.fast") != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Fish fast AR graph submission failed");
    }

    void start(const std::vector<float> & hidden, int semantic) {
        if (hidden.size() != size_t(ws->dim) || semantic < 0 || semantic >= ws->vocab_size)
            throw std::runtime_error("Invalid Fish fast AR input");
        const size_t bytes = hidden.size() * sizeof(float);
        if (b.pair_logits) {
            const auto * table = static_cast<const float *>([ws->embeddings contents]);
            ggml_backend_tensor_set(b.pair_input, hidden.data(), 0, bytes);
            ggml_backend_tensor_set(b.pair_input, table + size_t(semantic) * ws->dim, bytes, bytes);
        } else {
            const int32_t zero = 0;
            ggml_backend_tensor_set(b.position, &zero, 0, sizeof(zero));
            ggml_backend_tensor_set(b.mask, initial_mask.data(), 0, initial_mask.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(b.input, hidden.data(), 0, bytes);
        }
        submit(b.initial);
        if (!b.pair_logits && !metal_fast_sampler_enqueue_prepare_from_code(ws.get(), semantic,
                input.buffer, input.offset, position.buffer, position.offset, 1,
                mask.buffer, mask.offset, ws->max_steps + 1))
            throw std::runtime_error("Fish fast AR preparation failed");
    }
};

FastFrameSampler::FastFrameSampler() = default;
FastFrameSampler::~FastFrameSampler() = default;
void FastFrameSampler::reset() noexcept {
    state_.reset();
    attempted_ = false;
}

bool FastFrameSampler::supports(int top_k, float temperature, float top_p) {
    return top_k > 0 && top_k <= kMetalFastSamplerMaxTopK &&
           std::isfinite(temperature) && temperature > 0 && top_p > 0 && top_p < 1;
}

bool FastFrameSampler::prepare(Bindings b, int vocab, int dim, int steps,
                               const std::function<void(int, float *)> & copy_row) {
    // Bind once, after graph allocation. Unavailable backend hooks or kernels
    // select the host path for the rest of this FastGraph's lifetime.
    if (attempted_) return bool(state_);
    attempted_ = true;
    if (!b.initial || !b.step || steps < 1 || vocab > kMetalFastSamplerMaxVocab) return false;
    auto s = std::make_unique<State>(b);
    if (!s->bind(vocab, dim, steps)) return false;
    auto * table = static_cast<float *>([s->ws->embeddings contents]);
    for (int row = 0; row < vocab; ++row) copy_row(row, table + size_t(row) * dim);
    state_ = std::move(s);
    return true;
}

void FastFrameSampler::sample(int step, const std::vector<float> & hidden, int semantic,
                              int top_k, float temperature, float top_p, double uniform, int32_t * output) {
    auto & s = *state_;
    auto * ws = s.ws.get();
    try {
        if (step == 0) s.start(hidden, semantic);
        // The two-row initial graph already produced the first logits.
        // Queue ordering carries each code into the next decoder input.
        const bool paired = step == 0 && s.b.pair_logits;
        if (!paired) s.submit(s.b.step);
        const auto & logits = paired ? s.pair : s.logits;
        const bool more = step + 1 < ws->max_steps;
        if (!metal_fast_sampler_enqueue_step(ws, logits.buffer, logits.offset, top_k, temperature, top_p,
                uniform, step, more, s.input.buffer, s.input.offset, s.position.buffer, s.position.offset,
                step + 2, s.mask.buffer, s.mask.offset, ws->max_steps + 1))
            throw std::runtime_error("Fish fast AR sampling failed");
        if (!more) {
            if (!metal_fast_sampler_finish(ws, ws->max_steps, output))
                throw std::runtime_error("Fish fast AR completion failed");
            ggml_backend_synchronize(s.b.backend);
        }
    } catch (...) {
        metal_fast_sampler_wait(ws);
        ggml_backend_synchronize(s.b.backend);
        throw;
    }
}
} // namespace engine::models::fish_audio::detail
