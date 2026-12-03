#include "hip_fast_sampler.h"

#ifdef ENGINE_FISH_FAST_SAMPLER_CUDA
#include "cuda_hip_compat.h"
#else
#include <hip/hip_runtime.h>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace engine::models::fish_audio::detail {
namespace {

void check_hip(hipError_t status, const char * label) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(label) + ": " + hipGetErrorString(status));
    }
}

struct Workspace {
    int32_t vocab_size = 0;
    int32_t max_rows = 1;
    HipFastTopKResult * packed = nullptr;
    HipFastTopKResult * pinned = nullptr;
    float * embeddings = nullptr;
    int32_t embedding_rows = 0;
    int32_t embedding_dim = 0;
};

__device__ __forceinline__ bool better(float av, int32_t ai, float bv, int32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

// Exact top-k for Fish Fast-AR (4096 entries for S2 Pro). Keeping only the
// compact result on the host avoids copying and sorting the full logits tensor
// for every acoustic codebook step. One block per row: block b reads row b of
// the logits and writes result[b].
__global__ void exact_topk_kernel(
    const float * logits,
    int32_t count,
    int32_t top_k,
    HipFastTopKResult * result) {
    logits += static_cast<size_t>(blockIdx.x) * static_cast<size_t>(count);
    result += blockIdx.x;
    extern __shared__ unsigned char smem_raw[];
    float * shared_logits = reinterpret_cast<float *>(smem_raw);
    float * best_values = shared_logits + count;
    int32_t * best_indices = reinterpret_cast<int32_t *>(best_values + blockDim.x);
    double * denom_parts = reinterpret_cast<double *>(best_indices + blockDim.x);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = tid; i < count; i += static_cast<int32_t>(blockDim.x)) {
        const float v = logits[i];
        shared_logits[i] = isfinite(v) ? v : -INFINITY;
    }
    __syncthreads();

    float max_logit = -INFINITY;
    for (int32_t rank = 0; rank < top_k; ++rank) {
        float local_value = -INFINITY;
        int32_t local_index = INT32_MAX;
        for (int32_t i = tid; i < count; i += static_cast<int32_t>(blockDim.x)) {
            const float v = shared_logits[i];
            if (better(v, i, local_value, local_index)) {
                local_value = v;
                local_index = i;
            }
        }
        best_values[tid] = local_value;
        best_indices[tid] = local_index;
        __syncthreads();

        for (int32_t stride = static_cast<int32_t>(blockDim.x) / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float other_value = best_values[tid + stride];
                const int32_t other_index = best_indices[tid + stride];
                if (better(other_value, other_index, best_values[tid], best_indices[tid])) {
                    best_values[tid] = other_value;
                    best_indices[tid] = other_index;
                }
            }
            __syncthreads();
        }

        const float selected_value = best_values[0];
        const int32_t selected_index = best_indices[0];
        if (tid == 0) {
            if (rank == 0) {
                max_logit = selected_value;
                result->max_logit = selected_value;
                result->count = top_k;
            }
            result->logits[rank] = selected_value;
            result->indices[rank] = selected_index;
            shared_logits[selected_index] = -INFINITY;
        }
        __syncthreads();
        if (rank == 0) {
            max_logit = result->max_logit;
        }
    }

    double local_denom = 0.0;
    for (int32_t i = tid; i < count; i += static_cast<int32_t>(blockDim.x)) {
        const float v = logits[i];
        if (isfinite(v)) {
            local_denom += static_cast<double>(expf(v - max_logit));
        }
    }
    denom_parts[tid] = local_denom;
    __syncthreads();
    for (int32_t stride = static_cast<int32_t>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            denom_parts[tid] += denom_parts[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        result->denom = denom_parts[0];
    }
}

// `rows` lanes at one shared position; each lane has its own mask row and, with
// device_slots, its own cache slot.
__global__ void prepare_fast_step_kernel(
    int32_t position,
    int32_t mask_length,
    int32_t rows,
    int32_t * device_position,
    uint16_t * device_mask,
    int32_t * device_slots) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid == 0) {
        device_position[0] = position;
    }
    if (device_slots != nullptr && tid < rows) {
        device_slots[tid] = tid * mask_length + position;
    }
    if (position == 0) {
        for (int32_t i = tid; i < mask_length * rows; i += static_cast<int32_t>(blockDim.x)) {
            device_mask[i] = (i % mask_length == 0) ? static_cast<uint16_t>(0x0000) : static_cast<uint16_t>(0xfc00);
        }
    } else if (tid < rows && position < mask_length) {
        device_mask[tid * mask_length + position] = static_cast<uint16_t>(0x0000);
    }
}

struct GatherRows {
    int32_t values[kHipFastSamplerMaxRows];
};

// Block (x, y) copies part of table row rows.values[y] to output row y.
__global__ void gather_embedding_kernel(
    const float * table,
    int32_t dim,
    GatherRows rows,
    float * output) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t lane = static_cast<int32_t>(blockIdx.y);
    if (i < dim) {
        output[static_cast<size_t>(lane) * static_cast<size_t>(dim) + static_cast<size_t>(i)] =
            table[static_cast<size_t>(rows.values[lane]) * static_cast<size_t>(dim) + static_cast<size_t>(i)];
    }
}

void free_workspace(Workspace * ws) {
    if (ws == nullptr) {
        return;
    }
    if (ws->packed != nullptr) {
        (void) hipFree(ws->packed);
    }
    if (ws->embeddings != nullptr) {
        (void) hipFree(ws->embeddings);
    }
    if (ws->pinned != nullptr) {
        (void) hipHostFree(ws->pinned);
    }
    delete ws;
}

}  // namespace

void * hip_fast_sampler_create(int32_t vocab_size, int32_t max_rows) {
    if (vocab_size <= 0) {
        throw std::invalid_argument("HIP Fish fast sampler requires positive vocab_size");
    }
    if (max_rows <= 0 || max_rows > kHipFastSamplerMaxRows) {
        throw std::invalid_argument("HIP Fish fast sampler max_rows is out of range");
    }
    auto * ws = new Workspace{};
    ws->vocab_size = vocab_size;
    ws->max_rows = max_rows;
    try {
        check_hip(hipMalloc(&ws->packed, static_cast<size_t>(max_rows) * sizeof(HipFastTopKResult)),
            "hipMalloc Fish sampler result");
    } catch (...) {
        free_workspace(ws);
        throw;
    }
    return ws;
}

void hip_fast_sampler_destroy(void * workspace) {
    free_workspace(static_cast<Workspace *>(workspace));
}

void hip_fast_sampler_topk(
    void * workspace,
    const float * device_logits,
    int32_t top_k,
    HipFastTopKResult * host_result) {
    auto * ws = static_cast<Workspace *>(workspace);
    if (ws == nullptr || device_logits == nullptr || host_result == nullptr) {
        throw std::invalid_argument("HIP Fish fast sampler received a null argument");
    }
    if (top_k <= 0 || top_k > ws->vocab_size || top_k > kHipFastSamplerMaxTopK) {
        throw std::invalid_argument("HIP Fish fast sampler top_k is out of range");
    }

    constexpr int threads = 256;
    const size_t shared_bytes =
        static_cast<size_t>(ws->vocab_size) * sizeof(float) +
        static_cast<size_t>(threads) * (sizeof(float) + sizeof(int32_t) + sizeof(double));
    hipLaunchKernelGGL(
        exact_topk_kernel,
        dim3(1),
        dim3(threads),
        shared_bytes,
        0,
        device_logits,
        ws->vocab_size,
        top_k,
        ws->packed);
    check_hip(hipGetLastError(), "exact_topk_kernel Fish sampler");
    check_hip(
        hipMemcpy(host_result, ws->packed, sizeof(HipFastTopKResult), hipMemcpyDeviceToHost),
        "hipMemcpy Fish sampler result");
}

void hip_fast_sampler_topk_on_stream(
    void * workspace,
    const float * device_logits,
    int32_t top_k,
    void * stream_ptr) {
    hip_fast_sampler_topk_rows_on_stream(workspace, device_logits, 1, top_k, stream_ptr);
}

void hip_fast_sampler_topk_rows_on_stream(
    void * workspace,
    const float * device_logits,
    int32_t rows,
    int32_t top_k,
    void * stream_ptr) {
    auto * ws = static_cast<Workspace *>(workspace);
    auto stream = static_cast<hipStream_t>(stream_ptr);
    if (ws == nullptr || device_logits == nullptr) {
        throw std::invalid_argument("Fish fast sampler received a null argument");
    }
    if (top_k <= 0 || top_k > ws->vocab_size || top_k > kHipFastSamplerMaxTopK) {
        throw std::invalid_argument("Fish fast sampler top_k is out of range");
    }
    if (rows <= 0 || rows > ws->max_rows) {
        throw std::invalid_argument("Fish fast sampler row count is out of range");
    }
    if (ws->pinned == nullptr) {
        check_hip(hipHostMalloc(reinterpret_cast<void **>(&ws->pinned),
                                static_cast<size_t>(ws->max_rows) * sizeof(HipFastTopKResult), hipHostMallocDefault),
            "pinned Fish sampler result");
    }
    constexpr int threads = 256;
    const size_t shared_bytes =
        static_cast<size_t>(ws->vocab_size) * sizeof(float) +
        static_cast<size_t>(threads) * (sizeof(float) + sizeof(int32_t) + sizeof(double));
    hipLaunchKernelGGL(
        exact_topk_kernel,
        dim3(rows),
        dim3(threads),
        shared_bytes,
        stream,
        device_logits,
        ws->vocab_size,
        top_k,
        ws->packed);
    check_hip(hipGetLastError(), "exact_topk_kernel Fish sampler");
    // Only the header and the top_k entries are needed; copy the whole structs
    // (about 2 KiB each) to keep the layout simple.
    check_hip(hipMemcpyAsync(ws->pinned, ws->packed, static_cast<size_t>(rows) * sizeof(HipFastTopKResult),
                             hipMemcpyDeviceToHost, stream),
        "Fish sampler result copy");
}

const HipFastTopKResult * hip_fast_sampler_wait(void * workspace, void * stream_ptr) {
    auto * ws = static_cast<Workspace *>(workspace);
    check_hip(hipStreamSynchronize(static_cast<hipStream_t>(stream_ptr)), "Fish sampler stream sync");
    return ws->pinned;
}

void hip_fast_sampler_upload_embeddings(
    void * workspace,
    const float * host_embeddings,
    int32_t rows,
    int32_t dim) {
    auto * ws = static_cast<Workspace *>(workspace);
    if (ws == nullptr || host_embeddings == nullptr || rows <= 0 || dim <= 0) {
        throw std::invalid_argument("HIP Fish embedding upload received invalid arguments");
    }
    if (ws->embeddings != nullptr) {
        check_hip(hipFree(ws->embeddings), "hipFree old Fish embedding table");
        ws->embeddings = nullptr;
    }
    const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float);
    check_hip(hipMalloc(&ws->embeddings, bytes), "hipMalloc Fish embedding table");
    check_hip(hipMemcpy(ws->embeddings, host_embeddings, bytes, hipMemcpyHostToDevice), "hipMemcpy Fish embedding table");
    ws->embedding_rows = rows;
    ws->embedding_dim = dim;
}

void hip_fast_sampler_gather_embedding(
    void * workspace,
    int32_t row,
    float * device_output,
    void * stream_ptr) {
    hip_fast_sampler_gather_embeddings(workspace, &row, 1, device_output, stream_ptr);
}

void hip_fast_sampler_gather_embeddings(
    void * workspace,
    const int32_t * host_rows,
    int32_t count,
    float * device_output,
    void * stream_ptr) {
    auto * ws = static_cast<Workspace *>(workspace);
    auto stream = static_cast<hipStream_t>(stream_ptr);
    if (ws == nullptr || ws->embeddings == nullptr || device_output == nullptr || host_rows == nullptr ||
        count <= 0 || count > ws->max_rows || ws->embedding_dim <= 0) {
        throw std::invalid_argument("HIP Fish embedding gather received invalid arguments");
    }
    GatherRows rows{};
    for (int32_t i = 0; i < count; ++i) {
        if (host_rows[i] < 0 || host_rows[i] >= ws->embedding_rows) {
            throw std::invalid_argument("HIP Fish embedding gather received invalid arguments");
        }
        rows.values[i] = host_rows[i];
    }
    constexpr int threads = 256;
    const int blocks = (ws->embedding_dim + threads - 1) / threads;
    hipLaunchKernelGGL(
        gather_embedding_kernel,
        dim3(blocks, count), dim3(threads), 0, stream,
        ws->embeddings, ws->embedding_dim, rows, device_output);
    check_hip(hipGetLastError(), "gather_embedding_kernel Fish sampler");
}

void hip_fast_sampler_prepare_step(
    void * workspace,
    int32_t position,
    int32_t mask_length,
    int32_t * device_position,
    void * device_mask,
    void * stream_ptr) {
    hip_fast_sampler_prepare_step_rows(
        workspace, position, mask_length, 1, device_position, device_mask, nullptr, stream_ptr);
}

void hip_fast_sampler_prepare_step_rows(
    void * workspace,
    int32_t position,
    int32_t mask_length,
    int32_t rows,
    int32_t * device_position,
    void * device_mask,
    int32_t * device_slots,
    void * stream_ptr) {
    auto * ws = static_cast<Workspace *>(workspace);
    auto stream = static_cast<hipStream_t>(stream_ptr);
    if (ws == nullptr || device_position == nullptr || device_mask == nullptr ||
        position < 0 || mask_length <= 0 || position >= mask_length || rows <= 0 || rows > ws->max_rows) {
        throw std::invalid_argument("HIP Fish fast step preparation received invalid arguments");
    }
    constexpr int threads = 32;
    static_assert(threads >= kHipFastSamplerMaxRows, "one thread per lane for the slot and mask updates");
    hipLaunchKernelGGL(
        prepare_fast_step_kernel,
        dim3(1), dim3(threads), 0, stream,
        position, mask_length, rows, device_position, static_cast<uint16_t *>(device_mask), device_slots);
    check_hip(hipGetLastError(), "prepare_fast_step_kernel Fish sampler");
}

}  // namespace engine::models::fish_audio::detail
