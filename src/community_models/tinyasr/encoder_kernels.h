#pragma once

#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/module.h"

#include <ggml.h>

#include <string_view>

// CPU kernels that replace chains of ggml nodes in the Zipformer2 encoder. Every kernel repeats the arithmetic of the
// chain it replaces, value by value and in the same order, so on x86-64 its output has the same bits.
namespace engine::community_models::tinyasr::kernels {

enum class Isa {
    Off,    // the ggml graph
    Exact,  // portable C++
};

// Resolves the session option auto|off|exact. auto: exact on an x86-64 CPU, off elsewhere. std::invalid_argument for
// another value and for exact on a backend other than the CPU.
Isa select(std::string_view policy, const core::ExecutionContext & execution);

enum class Swoosh { Left, Right };

// swoosh(x + bias) in place: x must be contiguous and have no other consumer. bias: [x->ne[0]] or null.
ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, Swoosh kind);

}  // namespace engine::community_models::tinyasr::kernels
