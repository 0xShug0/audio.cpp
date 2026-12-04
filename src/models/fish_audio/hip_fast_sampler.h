#pragma once

#include <cstdint>

namespace engine::models::fish_audio::detail {

constexpr int kHipFastSamplerMaxTopK = 256;
// The most rows (batched fast-AR lanes) one workspace serves.
constexpr int kHipFastSamplerMaxRows = 4;

struct HipFastTopKResult {
    int32_t count = 0;
    float max_logit = 0.0F;
    double denom = 0.0;
    float logits[kHipFastSamplerMaxTopK]{};
    int32_t indices[kHipFastSamplerMaxTopK]{};
};

// max_rows: how many rows the batched calls below may handle (1 for the single-sequence path).
void * hip_fast_sampler_create(int32_t vocab_size, int32_t max_rows = 1);
void hip_fast_sampler_destroy(void * workspace);
void hip_fast_sampler_topk(
    void * workspace,
    const float * device_logits,
    int32_t top_k,
    HipFastTopKResult * host_result);

// Launches the top-k on `stream` and queues the copy of its result into a pinned
// host buffer owned by the workspace; hip_fast_sampler_wait synchronises the
// stream and returns that buffer. Together they cost one host round trip.
void hip_fast_sampler_topk_on_stream(
    void * workspace,
    const float * device_logits,
    int32_t top_k,
    void * stream);
const HipFastTopKResult * hip_fast_sampler_wait(void * workspace, void * stream);

// Batched form: `rows` rows of vocab_size logits, contiguous, one exact top-k per row (one block each). After
// hip_fast_sampler_wait the returned pointer holds `rows` results, in row order.
void hip_fast_sampler_topk_rows_on_stream(
    void * workspace,
    const float * device_logits,
    int32_t rows,
    int32_t top_k,
    void * stream);

void hip_fast_sampler_upload_embeddings(
    void * workspace,
    const float * host_embeddings,
    int32_t rows,
    int32_t dim);

void hip_fast_sampler_gather_embedding(
    void * workspace,
    int32_t row,
    float * device_output,
    void * stream);

void hip_fast_sampler_prepare_step(
    void * workspace,
    int32_t position,
    int32_t mask_length,
    int32_t * device_position,
    void * device_mask,
    void * stream);

// Batched forms. Gathers rows host_rows[0..count) of the embedding table into device_output, one after another.
void hip_fast_sampler_gather_embeddings(
    void * workspace,
    const int32_t * host_rows,
    int32_t count,
    float * device_output,
    void * stream);

// `rows` lanes at the same position: writes the shared position, each lane's mask row (rows x mask_length) and,
// when device_slots is not null, each lane's cache slot (lane * mask_length + position).
void hip_fast_sampler_prepare_step_rows(
    void * workspace,
    int32_t position,
    int32_t mask_length,
    int32_t rows,
    int32_t * device_position,
    void * device_mask,
    int32_t * device_slots,
    void * stream);

}  // namespace engine::models::fish_audio::detail
