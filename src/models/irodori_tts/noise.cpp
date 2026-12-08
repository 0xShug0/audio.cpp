#include "engine/models/irodori_tts/noise.h"

#include "engine/framework/sampling/torch_random.h"

#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

// torch_cpu_randn is the scalar form of torch.randn on the CPU for float32
// (ATen normal_fill_AVX2, used on AVX2 and AVX-512 hosts): MT19937, 24-bit
// uniforms, and Box-Muller over blocks of 16 with the Cephes log and sincos of
// ATen's avx_mathfun.h. libm log/sin/cos differ from these in the low bits, and
// so does any fused multiply-add, so this file is built without floating-point
// contraction.

namespace engine::models::irodori_tts {
namespace {

constexpr size_t kBlock = 16;
constexpr size_t kHalfBlock = kBlock / 2;

uint32_t float_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Natural logarithm of a positive normal float.
float cephes_log(float value) {
    const uint32_t bits = float_bits(value);
    float exponent = static_cast<float>(static_cast<int32_t>(bits >> 23U) - 0x7F) + 1.0F;
    float x = bits_float((bits & ~0x7F800000U) | float_bits(0.5F));

    const bool below_sqrt_half = x < 0.707106781186547524F;
    const float addend = below_sqrt_half ? x : 0.0F;
    x = x - 1.0F;
    exponent = exponent - (below_sqrt_half ? 1.0F : 0.0F);
    x = x + addend;

    const float z = x * x;
    float y = 7.0376836292E-2F;
    for (const float coefficient : {-1.1514610310E-1F, 1.1676998740E-1F, -1.2420140846E-1F, 1.4249322787E-1F,
                                    -1.6668057665E-1F, 2.0000714765E-1F, -2.4999993993E-1F, 3.3333331174E-1F}) {
        y = y * x;
        y = y + coefficient;
    }
    y = y * x;
    y = y * z;
    y = y + exponent * -2.12194440e-4F;
    y = y - z * 0.5F;
    x = x + y;
    return x + exponent * 0.693359375F;
}

// Sine and cosine of a non-negative angle.
void cephes_sincos(float angle, float & sine, float & cosine) {
    int32_t octant = static_cast<int32_t>(angle * 1.27323954473516F);
    octant = (octant + 1) & ~1;
    const float multiple = static_cast<float>(octant);

    float x = angle;
    x = x + multiple * -0.78515625F;
    x = x + multiple * -2.4187564849853515625e-4F;
    x = x + multiple * -3.77489497744594108e-8F;
    const float z = x * x;

    float cos_poly = 2.443315711809948E-005F;
    cos_poly = cos_poly * z + -1.388731625493765E-003F;
    cos_poly = cos_poly * z + 4.166664568298827E-002F;
    cos_poly = cos_poly * z;
    cos_poly = cos_poly * z;
    cos_poly = cos_poly - z * 0.5F;
    cos_poly = cos_poly + 1.0F;

    float sin_poly = -1.9515295891E-4F;
    sin_poly = sin_poly * z + 8.3321608736E-3F;
    sin_poly = sin_poly * z + -1.6666654611E-1F;
    sin_poly = sin_poly * z;
    sin_poly = sin_poly * x;
    sin_poly = sin_poly + x;

    const bool swap = (octant & 2) != 0;
    const uint32_t sine_sign = static_cast<uint32_t>(octant & 4) << 29U;
    const uint32_t cosine_sign = static_cast<uint32_t>(~(octant - 2) & 4) << 29U;
    sine = bits_float(float_bits(swap ? cos_poly : sin_poly) ^ sine_sign);
    cosine = bits_float(float_bits(swap ? sin_poly : cos_poly) ^ cosine_sign);
}

void fill_uniform(float * values, size_t count, std::mt19937 & rng) {
    for (size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(rng() & 0xFFFFFFU) * (1.0F / 16777216.0F);
    }
}

void box_muller_block(float * values) {
    constexpr float kTwoPi = static_cast<float>(2.0 * 3.14159265358979323846);
    for (size_t i = 0; i < kHalfBlock; ++i) {
        const float radius = std::sqrt(-2.0F * cephes_log(1.0F - values[i]));
        float sine = 0.0F;
        float cosine = 0.0F;
        cephes_sincos(kTwoPi * values[i + kHalfBlock], sine, cosine);
        // Adding the zero mean turns -0 into +0, as torch does.
        values[i] = radius * cosine + 0.0F;
        values[i + kHalfBlock] = radius * sine + 0.0F;
    }
}

std::vector<float> torch_cpu_randn(size_t count, uint32_t seed) {
    if (count < kBlock) {
        // torch takes a different, scalar path below one block.
        throw std::invalid_argument("Irodori-TTS initial noise needs at least 16 values");
    }
    std::mt19937 rng(seed);
    std::vector<float> noise(count);
    fill_uniform(noise.data(), count, rng);
    for (size_t start = 0; start + kBlock <= count; start += kBlock) {
        box_muller_block(noise.data() + start);
    }
    if (count % kBlock != 0) {
        // The final block is redrawn from the continuing stream.
        float * tail = noise.data() + count - kBlock;
        fill_uniform(tail, kBlock, rng);
        box_muller_block(tail);
    }
    return noise;
}

}  // namespace

std::vector<float> generate_irodori_initial_noise(size_t count, uint32_t seed, core::BackendType backend_type) {
    if (backend_type == core::BackendType::Cpu) {
        return torch_cpu_randn(count, seed);
    }
    return sampling::generate_torch_cuda_randn(count, seed, sampling::TorchRandnPrecision::Float32);
}

}  // namespace engine::models::irodori_tts
