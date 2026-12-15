#pragma once

// x86-64 SSE4.1 stand-ins for the 4-lane float NEON intrinsics used by the sanoTTS iSTFT and
// decoder sources, so those files share one algorithm on AArch64 and x86-64. Include only when
// __SSE4_1__ is defined. SSE has no fused multiply-add: vfmaq/vfmsq round twice, which changes
// results only at float rounding level.

#if defined(__SSE4_1__)

#include <smmintrin.h>

namespace engine::models::sanotts {

using float32x4_t = __m128;
using float64x2_t = __m128;  // only ever reinterpreted back, for the 2x2 block transposes
using int32x4_t = __m128i;
using uint32x4_t = __m128i;

inline float32x4_t vdupq_n_f32(float x) { return _mm_set1_ps(x); }
inline int32x4_t vdupq_n_s32(int x) { return _mm_set1_epi32(x); }
inline uint32x4_t vdupq_n_u32(unsigned x) { return _mm_set1_epi32(static_cast<int>(x)); }
inline float32x4_t vld1q_f32(const float * p) { return _mm_loadu_ps(p); }
inline void vst1q_f32(float * p, float32x4_t v) { _mm_storeu_ps(p, v); }
inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return _mm_add_ps(a, b); }
inline float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { return _mm_sub_ps(a, b); }
inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return _mm_mul_ps(a, b); }
inline float32x4_t vdivq_f32(float32x4_t a, float32x4_t b) { return _mm_div_ps(a, b); }
inline float32x4_t vsqrtq_f32(float32x4_t a) { return _mm_sqrt_ps(a); }
inline float32x4_t vminq_f32(float32x4_t a, float32x4_t b) { return _mm_min_ps(a, b); }
inline float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) { return _mm_max_ps(a, b); }
inline float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { return _mm_add_ps(a, _mm_mul_ps(b, c)); }
inline float32x4_t vfmsq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { return _mm_sub_ps(a, _mm_mul_ps(b, c)); }
inline float32x4_t vfmaq_n_f32(float32x4_t a, float32x4_t b, float c) { return _mm_add_ps(a, _mm_mul_ps(b, _mm_set1_ps(c))); }
inline float32x4_t vnegq_f32(float32x4_t a) { return _mm_xor_ps(a, _mm_set1_ps(-0.0f)); }
inline float32x4_t vabsq_f32(float32x4_t a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
inline float32x4_t vrndnq_f32(float32x4_t a) { return _mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline float32x4_t vrecpeq_f32(float32x4_t a) { return _mm_rcp_ps(a); }
inline float32x4_t vrecpsq_f32(float32x4_t a, float32x4_t b) { return _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps(a, b)); }
inline int32x4_t vcvtq_s32_f32(float32x4_t a) { return _mm_cvttps_epi32(a); }
inline int32x4_t vaddq_s32(int32x4_t a, int32x4_t b) { return _mm_add_epi32(a, b); }
inline uint32x4_t vaddq_u32(uint32x4_t a, uint32x4_t b) { return _mm_add_epi32(a, b); }
#define vshlq_n_s32(a, n) _mm_slli_epi32((a), (n))
#define vextq_f32(a, b, n) \
    _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(b), _mm_castps_si128(a), 4 * (n)))
inline float32x4_t vreinterpretq_f32_s32(int32x4_t a) { return _mm_castsi128_ps(a); }
inline uint32x4_t vreinterpretq_u32_s32(int32x4_t a) { return a; }
inline uint32x4_t vtstq_u32(uint32x4_t a, uint32x4_t b) {
    return _mm_xor_si128(_mm_cmpeq_epi32(_mm_and_si128(a, b), _mm_setzero_si128()), _mm_set1_epi32(-1));
}
inline uint32x4_t vcltq_f32(float32x4_t a, float32x4_t b) { return _mm_castps_si128(_mm_cmplt_ps(a, b)); }
inline float32x4_t vbslq_f32(uint32x4_t mask, float32x4_t a, float32x4_t b) {
    return _mm_blendv_ps(b, a, _mm_castsi128_ps(mask));
}
inline float32x4_t vtrn1q_f32(float32x4_t a, float32x4_t b) {
    return _mm_movelh_ps(_mm_unpacklo_ps(a, b), _mm_unpackhi_ps(a, b));
}
inline float32x4_t vtrn2q_f32(float32x4_t a, float32x4_t b) {
    return _mm_movehl_ps(_mm_unpackhi_ps(a, b), _mm_unpacklo_ps(a, b));
}
inline float64x2_t vreinterpretq_f64_f32(float32x4_t a) { return a; }
inline float32x4_t vreinterpretq_f32_f64(float64x2_t a) { return a; }
inline float64x2_t vtrn1q_f64(float64x2_t a, float64x2_t b) { return _mm_movelh_ps(a, b); }
inline float64x2_t vtrn2q_f64(float64x2_t a, float64x2_t b) { return _mm_movehl_ps(b, a); }

}  // namespace engine::models::sanotts

#endif  // __SSE4_1__
