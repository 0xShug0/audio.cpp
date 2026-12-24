#include "encoder_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::tinyasr::kernels {
namespace {

// Where auto uses the kernels: the platform on which they were measured and give the bits of the graph.
#if defined(__x86_64__) && !defined(__APPLE__) && !defined(_MSC_VER)
constexpr bool kAutomatic = true;
#else
constexpr bool kAutomatic = false;
#endif

struct SwooshShape {
    float shift;
    float constant;
};

constexpr SwooshShape kLeft{-4.0F, -0.035F};
constexpr SwooshShape kRight{-1.0F, -0.313261687F};

// This file is compiled without floating-point contraction: the separate roundings of the ggml nodes are kept.
inline float swoosh_value(float x, const SwooshShape & shape) {
    const float shifted = x + shape.shift;
    const float softplus = shifted > 20.0F ? shifted : std::log(1.0F + std::exp(shifted));
    return (softplus + x * -0.08F) + shape.constant;
}

// The items of one thread, in blocks that keep two threads off the same cache line.
std::pair<int64_t, int64_t> thread_range(int64_t count, int64_t block, int ith, int nth) {
    const int64_t blocks = (count + block - 1) / block;
    return {std::min(blocks * ith / nth * block, count), std::min(blocks * (ith + 1) / nth * block, count)};
}

const float * floats(const ggml_tensor * tensor) {
    return static_cast<const float *>(tensor->data);
}

void swoosh_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto & shape = *static_cast<const SwooshShape *>(userdata);
    const float * bias = dst->src[1] != nullptr ? floats(dst->src[1]) : nullptr;
    auto * values = static_cast<float *>(dst->data);
    const int64_t width = dst->ne[0];
    const auto [begin, end] = thread_range(ggml_nelements(dst), 16, ith, nth);
    for (int64_t i = begin; i < end;) {
        const int64_t column = i % width;
        const int64_t count = std::min(width - column, end - i);
        for (int64_t k = 0; k < count; ++k) {
            values[i + k] = swoosh_value(bias != nullptr ? values[i + k] + bias[column + k] : values[i + k], shape);
        }
        i += count;
    }
}

}  // namespace

Isa select(std::string_view policy, const core::ExecutionContext & execution) {
    const bool cpu = execution.backend_type() == core::BackendType::Cpu;
    if (policy == "off") {
        return Isa::Off;
    }
    if (policy == "auto") {
        return cpu && kAutomatic ? Isa::Exact : Isa::Off;
    }
    const auto option = "tinyasr.encoder_kernels=" + std::string(policy);
    if (policy != "exact") {
        throw std::invalid_argument(option + " is not auto, off or exact");
    }
    if (!cpu) {
        throw std::invalid_argument(option + " needs the CPU backend");
    }
    return Isa::Exact;
}

ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, Swoosh kind) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(bias == nullptr || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                                    ggml_nelements(bias) == x->ne[0]));
    const auto & shape = kind == Swoosh::Left ? kLeft : kRight;
    return ggml_custom_inplace(ctx, x, &bias, bias != nullptr ? 1 : 0, swoosh_op, GGML_N_TASKS_MAX,
                               const_cast<SwooshShape *>(&shape));
}

}  // namespace engine::community_models::tinyasr::kernels
