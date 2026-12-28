#pragma once

#include <cstddef>
#include <cstdint>

namespace engine::models::fish_audio::detail {

constexpr int kMetalFastSamplerMaxTopK = 256;
constexpr int kMetalFastSamplerMaxVocab = 4096;

// Model-local Metal workspace for the Fish Audio fast-AR frame sampler.
//
// Compiles the embedded MSL kernels once on `device` (id<MTLDevice>) and
// enqueues sampling plus the next decoder step preparation on `queue`
// (id<MTLCommandQueue>). Returns null when Metal is unavailable or the shader
// fails to compile so callers can fall back to the per-step path.
void * metal_fast_sampler_create(
    void * device,
    void * queue,
    int32_t vocab_size,
    int32_t dim,
    int32_t max_steps);
void metal_fast_sampler_destroy(void * workspace);

// Uploads the [vocab_size, dim] F32 fast codebook embedding table once at model load.
void metal_fast_sampler_upload_embeddings(void * workspace, const float * host_embeddings);

// Enqueues the step 0 to 1 prepare on `queue` without sampling: writes `code`'s
// embedding row into `next_input`, `next_position` into `next_position_buffer`,
// and the causal mask row of `mask_length` F16 values
// (`j <= next_position ? 0.0h : -inf`) into `next_mask_buffer`. Used right after
// the cache-only init graph so the host never writes decoder state while that
// graph is still in flight on the GPU.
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
    int32_t mask_length);

// Enqueues one asynchronous sampling step on `queue`:
//   - samples the `vocab_size` F32 logits at `logits_buffer` + `logits_offset`
//     with the given top-k, temperature, top-p and host-precomputed uniform,
//     writing the sampled code into workspace code slot `step`;
//   - when `prepare_next` is set, the same command buffer then gathers that
//     code's embedding row into `next_input`, writes `next_position` value into
//     `next_position_buffer`, and writes the causal mask row of `mask_length`
//     F16 values (`j <= next_position ? 0.0h : -inf`) into `next_mask_buffer`.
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
    int32_t mask_length);

// Waits for the last enqueued command buffer without copying sampled codes
// (used on mid-frame error paths so GPU work finishes before unwinding).
void metal_fast_sampler_wait(void * workspace);

// Waits for the last enqueued command buffer and copies `count` sampled codes out.
bool metal_fast_sampler_finish(void * workspace, int32_t count, int32_t * codes);

}  // namespace engine::models::fish_audio::detail
