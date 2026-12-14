#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::sampling {

// torch.randn(count, generator=torch.Generator("cpu").manual_seed(seed)) in
// float32, bit for bit as x86-64 torch draws it with its AVX2 kernel
// (normal_fill_AVX2, also used on AVX-512 hosts): MT19937, 24-bit uniforms and
// Box-Muller over blocks of 16 with the Cephes log and sincos of ATen's
// avx_mathfun.h. A count that is not a multiple of 16 redraws the final block
// from the continuing stream, as torch does. torch takes a scalar path below
// 16 values, which this does not reproduce: count must be at least 16.
std::vector<float> generate_torch_cpu_randn(size_t count, uint32_t seed);

}  // namespace engine::sampling
