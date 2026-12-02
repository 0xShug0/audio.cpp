// Earshot VAD kernels. runtime.cpp includes this file once per instruction set,
// each time in its own namespace, so every copy is compiled for that set.
//
// This file defines the 128-bit vectors F4 (4 floats) and I4 (4 int32 or 8 int16
// lanes) for SSE2, NEON or plain C++. An including namespace that has wider
// vectors names them with EARSHOT_VF (float), EARSHOT_VFB (float, at most 8
// lanes) and EARSHOT_VI (integer); the defaults are F4 and I4.
//
// Integer vectors are used as rows of independent 128-bit blocks: packs and
// unpacks work inside each block, as they do in AVX2 and AVX-512. Code written
// that way gives the same values at every width.
//
// The float code applies the operations of upstream's scalar FloatPreprocessor
// to each value, in the same order and without fused multiply-add, so every
// instruction set gives the same bits as upstream's scalar path. The integer
// network is exact.

#if defined(EARSHOT_SSE2)
struct F4 {
    static constexpr int64_t kWidth = 4;
    __m128 v;
    static EARSHOT_INLINE F4 load(const float * p) { return {_mm_loadu_ps(p)}; }
    EARSHOT_INLINE void store(float * p) const { _mm_storeu_ps(p, v); }
    static EARSHOT_INLINE F4 set1(float x) { return {_mm_set1_ps(x)}; }
    static EARSHOT_INLINE F4 zero() { return {_mm_setzero_ps()}; }
    static EARSHOT_INLINE F4 neg(const F4 & a) { return {_mm_xor_ps(a.v, _mm_set1_ps(-0.0f))}; }
    static EARSHOT_INLINE F4 reverse(const F4 & a) { return {_mm_shuffle_ps(a.v, a.v, _MM_SHUFFLE(0, 1, 2, 3))}; }
    static EARSHOT_INLINE F4 zero_nan(const F4 & a) { return {_mm_and_ps(a.v, _mm_cmpeq_ps(a.v, a.v))}; }
    static EARSHOT_INLINE F4 clamp(const F4 & a, const F4 & lo, const F4 & hi) {
        return {_mm_min_ps(_mm_max_ps(a.v, lo.v), hi.v)};
    }
    // (prev[3], cur[0], cur[1], cur[2])
    static EARSHOT_INLINE F4 shift_in(const F4 & prev, const F4 & cur) {
        const __m128 t = _mm_shuffle_ps(prev.v, cur.v, _MM_SHUFFLE(0, 0, 3, 3));
        return {_mm_shuffle_ps(t, cur.v, _MM_SHUFFLE(2, 1, 2, 0))};
    }
    // even = p[0], p[2], p[4], p[6]; odd = p[1], p[3], p[5], p[7].
    static EARSHOT_INLINE void deinterleave(const float * p, F4 & even, F4 & odd) {
        const __m128 lo = _mm_loadu_ps(p);
        const __m128 hi = _mm_loadu_ps(p + 4);
        even.v = _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
        odd.v = _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
    }
    static EARSHOT_INLINE void transpose(F4 & a, F4 & b, F4 & c, F4 & d) { _MM_TRANSPOSE4_PS(a.v, b.v, c.v, d.v); }
    friend EARSHOT_INLINE F4 operator+(const F4 & a, const F4 & b) { return {_mm_add_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F4 operator-(const F4 & a, const F4 & b) { return {_mm_sub_ps(a.v, b.v)}; }
    friend EARSHOT_INLINE F4 operator*(const F4 & a, const F4 & b) { return {_mm_mul_ps(a.v, b.v)}; }
    static EARSHOT_INLINE void store_transposed8(F4 * v, float * out);
};

struct I4 {
    static constexpr int kLanes = 4;  // int32 lanes; twice as many int16 lanes
    using Half = I4;                  // what narrow() returns
    static constexpr int kNarrowIn = 2;
    static constexpr int kSums = 12;         // running sums that stay in registers next to dpw()
    static constexpr bool kFusedDpw = false;  // dpw() is a multiply and an add
    __m128i v;
    static EARSHOT_INLINE I4 load(const void * p) { return {_mm_loadu_si128(static_cast<const __m128i *>(p))}; }
    EARSHOT_INLINE void store(void * p) const { _mm_storeu_si128(static_cast<__m128i *>(p), v); }
    static EARSHOT_INLINE I4 zero() { return {_mm_setzero_si128()}; }
    static EARSHOT_INLINE I4 set1_32(int32_t x) { return {_mm_set1_epi32(x)}; }
    // Every int32 lane set to lane I of a.
    template <int I>
    static EARSHOT_INLINE I4 bcast_lane(const I4 & a) { return {_mm_shuffle_epi32(a.v, I * 0x55)}; }
    // int32 lanes (a[1], a[2], a[3], next[0]).
    static EARSHOT_INLINE I4 next_lane(const I4 & a, const I4 & next) {
        return {_mm_or_si128(_mm_srli_si128(a.v, 4), _mm_slli_si128(next.v, 12))};
    }
    // Per int32 lane: a.lo16 * b.lo16 + a.hi16 * b.hi16.
    static EARSHOT_INLINE I4 madd(const I4 & a, const I4 & b) { return {_mm_madd_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I4 dpw(const I4 & acc, const I4 & a, const I4 & b) {
        return {_mm_add_epi32(acc.v, _mm_madd_epi16(a.v, b.v))};
    }
    static EARSHOT_INLINE I4 add32(const I4 & a, const I4 & b) { return {_mm_add_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 sub32(const I4 & a, const I4 & b) { return {_mm_sub_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 srai32(const I4 & a, int n) { return {_mm_srai_epi32(a.v, n)}; }
    static EARSHOT_INLINE I4 slli32(const I4 & a, int n) { return {_mm_slli_epi32(a.v, n)}; }
    static EARSHOT_INLINE I4 and_(const I4 & a, const I4 & b) { return {_mm_and_si128(a.v, b.v)}; }
    static EARSHOT_INLINE I4 or_(const I4 & a, const I4 & b) { return {_mm_or_si128(a.v, b.v)}; }
    static EARSHOT_INLINE I4 packs32(const I4 & lo, const I4 & hi) { return {_mm_packs_epi32(lo.v, hi.v)}; }
    static EARSHOT_INLINE I4 unpacklo16(const I4 & a, const I4 & b) { return {_mm_unpacklo_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I4 unpackhi16(const I4 & a, const I4 & b) { return {_mm_unpackhi_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I4 unpacklo32(const I4 & a, const I4 & b) { return {_mm_unpacklo_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 unpackhi32(const I4 & a, const I4 & b) { return {_mm_unpackhi_epi32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 max16(const I4 & a, const I4 & b) { return {_mm_max_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I4 min16(const I4 & a, const I4 & b) { return {_mm_min_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I4 adds16(const I4 & a, const I4 & b) { return {_mm_adds_epi16(a.v, b.v)}; }
    static EARSHOT_INLINE I4 max32(const I4 & a, const I4 & b) {
        const __m128i gt = _mm_cmpgt_epi32(a.v, b.v);
        return {_mm_or_si128(_mm_and_si128(gt, a.v), _mm_andnot_si128(gt, b.v))};
    }
    // int32 lanes clamped to [0, 32767].
    static EARSHOT_INLINE I4 clamp_q15(const I4 & a) {
        const __m128i p = _mm_max_epi16(_mm_packs_epi32(a.v, a.v), _mm_setzero_si128());
        return {_mm_unpacklo_epi16(p, _mm_setzero_si128())};
    }
    // int32 lanes clamped to the int16 range.
    static EARSHOT_INLINE I4 sat16(const I4 & a) {
        const __m128i p = _mm_packs_epi32(a.v, a.v);
        return {_mm_srai_epi32(_mm_unpacklo_epi16(p, p), 16)};
    }
    // kNarrowIn vectors of int32 as one vector of saturated int16, in order.
    static EARSHOT_INLINE Half narrow(const I4 * a) { return {_mm_packs_epi32(a[0].v, a[1].v)}; }
    static EARSHOT_INLINE int32_t hsum32(const I4 & a) {
        __m128i s = _mm_add_epi32(a.v, _mm_shuffle_epi32(a.v, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }
};
#elif defined(EARSHOT_NEON)
struct F4 {
    static constexpr int64_t kWidth = 4;
    float32x4_t v;
    static EARSHOT_INLINE F4 load(const float * p) { return {vld1q_f32(p)}; }
    EARSHOT_INLINE void store(float * p) const { vst1q_f32(p, v); }
    static EARSHOT_INLINE F4 set1(float x) { return {vdupq_n_f32(x)}; }
    static EARSHOT_INLINE F4 zero() { return {vdupq_n_f32(0.0f)}; }
    static EARSHOT_INLINE F4 neg(const F4 & a) { return {vnegq_f32(a.v)}; }
    static EARSHOT_INLINE F4 reverse(const F4 & a) {
        const float32x4_t r = vrev64q_f32(a.v);
        return {vcombine_f32(vget_high_f32(r), vget_low_f32(r))};
    }
    static EARSHOT_INLINE F4 zero_nan(const F4 & a) {
        return {vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a.v), vceqq_f32(a.v, a.v)))};
    }
    // No NaN reaches this, so the operand order of min and max does not matter.
    static EARSHOT_INLINE F4 clamp(const F4 & a, const F4 & lo, const F4 & hi) {
        return {vminq_f32(vmaxq_f32(a.v, lo.v), hi.v)};
    }
    static EARSHOT_INLINE F4 shift_in(const F4 & prev, const F4 & cur) { return {vextq_f32(prev.v, cur.v, 3)}; }
    static EARSHOT_INLINE void deinterleave(const float * p, F4 & even, F4 & odd) {
        const float32x4x2_t pair = vld2q_f32(p);
        even.v = pair.val[0];
        odd.v = pair.val[1];
    }
    static EARSHOT_INLINE void transpose(F4 & a, F4 & b, F4 & c, F4 & d) {
        const float32x4x2_t ab = vtrnq_f32(a.v, b.v);
        const float32x4x2_t cd = vtrnq_f32(c.v, d.v);
        a.v = vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0]));
        b.v = vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1]));
        c.v = vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0]));
        d.v = vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1]));
    }
    friend EARSHOT_INLINE F4 operator+(const F4 & a, const F4 & b) { return {vaddq_f32(a.v, b.v)}; }
    friend EARSHOT_INLINE F4 operator-(const F4 & a, const F4 & b) { return {vsubq_f32(a.v, b.v)}; }
    friend EARSHOT_INLINE F4 operator*(const F4 & a, const F4 & b) { return {vmulq_f32(a.v, b.v)}; }
    static EARSHOT_INLINE void store_transposed8(F4 * v, float * out);
};

// The int16 lanes of an int32x4_t are numbered like x86: lane 2i is the low
// half of int32 lane i (little-endian).
struct I4 {
    static constexpr int kLanes = 4;
    using Half = I4;
    static constexpr int kNarrowIn = 2;
    static constexpr int kSums = 12;         // running sums that stay in registers next to dpw()
    static constexpr bool kFusedDpw = false;  // dpw() is a multiply and an add
    int32x4_t v;
    static EARSHOT_INLINE int16x8_t s16(const I4 & a) { return vreinterpretq_s16_s32(a.v); }
    static EARSHOT_INLINE I4 from16(int16x8_t a) { return {vreinterpretq_s32_s16(a)}; }
    static EARSHOT_INLINE I4 load(const void * p) {
        return {vreinterpretq_s32_u8(vld1q_u8(static_cast<const uint8_t *>(p)))};
    }
    EARSHOT_INLINE void store(void * p) const { vst1q_u8(static_cast<uint8_t *>(p), vreinterpretq_u8_s32(v)); }
    static EARSHOT_INLINE I4 zero() { return {vdupq_n_s32(0)}; }
    static EARSHOT_INLINE I4 set1_32(int32_t x) { return {vdupq_n_s32(x)}; }
    template <int I>
    static EARSHOT_INLINE I4 bcast_lane(const I4 & a) { return {vdupq_n_s32(vgetq_lane_s32(a.v, I))}; }
    static EARSHOT_INLINE I4 next_lane(const I4 & a, const I4 & next) { return {vextq_s32(a.v, next.v, 1)}; }
    static EARSHOT_INLINE I4 madd(const I4 & a, const I4 & b) {
        const int32x4_t lo = vmull_s16(vget_low_s16(s16(a)), vget_low_s16(s16(b)));
        const int32x4_t hi = vmull_s16(vget_high_s16(s16(a)), vget_high_s16(s16(b)));
        return {vcombine_s32(vpadd_s32(vget_low_s32(lo), vget_high_s32(lo)),
                             vpadd_s32(vget_low_s32(hi), vget_high_s32(hi)))};
    }
    static EARSHOT_INLINE I4 dpw(const I4 & acc, const I4 & a, const I4 & b) { return {vaddq_s32(acc.v, madd(a, b).v)}; }
    static EARSHOT_INLINE I4 add32(const I4 & a, const I4 & b) { return {vaddq_s32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 sub32(const I4 & a, const I4 & b) { return {vsubq_s32(a.v, b.v)}; }
    // Shift counts are run-time values here, so use the variable shifts.
    static EARSHOT_INLINE I4 srai32(const I4 & a, int n) { return {vshlq_s32(a.v, vdupq_n_s32(-n))}; }
    static EARSHOT_INLINE I4 slli32(const I4 & a, int n) { return {vshlq_s32(a.v, vdupq_n_s32(n))}; }
    static EARSHOT_INLINE I4 and_(const I4 & a, const I4 & b) { return {vandq_s32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 or_(const I4 & a, const I4 & b) { return {vorrq_s32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 packs32(const I4 & lo, const I4 & hi) {
        return from16(vcombine_s16(vqmovn_s32(lo.v), vqmovn_s32(hi.v)));
    }
    static EARSHOT_INLINE I4 unpacklo16(const I4 & a, const I4 & b) {
        const int16x4x2_t z = vzip_s16(vget_low_s16(s16(a)), vget_low_s16(s16(b)));
        return from16(vcombine_s16(z.val[0], z.val[1]));
    }
    static EARSHOT_INLINE I4 unpackhi16(const I4 & a, const I4 & b) {
        const int16x4x2_t z = vzip_s16(vget_high_s16(s16(a)), vget_high_s16(s16(b)));
        return from16(vcombine_s16(z.val[0], z.val[1]));
    }
    static EARSHOT_INLINE I4 unpacklo32(const I4 & a, const I4 & b) {
        const int32x2x2_t z = vzip_s32(vget_low_s32(a.v), vget_low_s32(b.v));
        return {vcombine_s32(z.val[0], z.val[1])};
    }
    static EARSHOT_INLINE I4 unpackhi32(const I4 & a, const I4 & b) {
        const int32x2x2_t z = vzip_s32(vget_high_s32(a.v), vget_high_s32(b.v));
        return {vcombine_s32(z.val[0], z.val[1])};
    }
    static EARSHOT_INLINE I4 max16(const I4 & a, const I4 & b) { return from16(vmaxq_s16(s16(a), s16(b))); }
    static EARSHOT_INLINE I4 min16(const I4 & a, const I4 & b) { return from16(vminq_s16(s16(a), s16(b))); }
    static EARSHOT_INLINE I4 adds16(const I4 & a, const I4 & b) { return from16(vqaddq_s16(s16(a), s16(b))); }
    static EARSHOT_INLINE I4 max32(const I4 & a, const I4 & b) { return {vmaxq_s32(a.v, b.v)}; }
    static EARSHOT_INLINE I4 clamp_q15(const I4 & a) {
        return {vminq_s32(vmaxq_s32(a.v, vdupq_n_s32(0)), vdupq_n_s32(32767))};
    }
    static EARSHOT_INLINE I4 sat16(const I4 & a) { return {vmovl_s16(vqmovn_s32(a.v))}; }
    static EARSHOT_INLINE Half narrow(const I4 * a) { return packs32(a[0], a[1]); }
    static EARSHOT_INLINE int32_t hsum32(const I4 & a) {
        const int32x2_t s = vadd_s32(vget_low_s32(a.v), vget_high_s32(a.v));
        return vget_lane_s32(s, 0) + vget_lane_s32(s, 1);
    }
};
#else
struct F4 {
    static constexpr int64_t kWidth = 4;
    float v[4];
    static F4 load(const float * p) { return {{p[0], p[1], p[2], p[3]}}; }
    void store(float * p) const { std::memcpy(p, v, sizeof(v)); }
    static F4 set1(float x) { return {{x, x, x, x}}; }
    static F4 zero() { return set1(0.0f); }
    static F4 neg(const F4 & a) { return {{-a.v[0], -a.v[1], -a.v[2], -a.v[3]}}; }
    static F4 reverse(const F4 & a) { return {{a.v[3], a.v[2], a.v[1], a.v[0]}}; }
    static F4 zero_nan(const F4 & a) {
        F4 r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = a.v[i] == a.v[i] ? a.v[i] : 0.0f;
        }
        return r;
    }
    static F4 clamp(const F4 & a, const F4 & lo, const F4 & hi) {
        F4 r;
        for (int i = 0; i < 4; ++i) {
            const float t = a.v[i] > lo.v[i] ? a.v[i] : lo.v[i];
            r.v[i] = t < hi.v[i] ? t : hi.v[i];
        }
        return r;
    }
    static F4 shift_in(const F4 & prev, const F4 & cur) { return {{prev.v[3], cur.v[0], cur.v[1], cur.v[2]}}; }
    static void deinterleave(const float * p, F4 & even, F4 & odd) {
        even = {{p[0], p[2], p[4], p[6]}};
        odd = {{p[1], p[3], p[5], p[7]}};
    }
    static void transpose(F4 & a, F4 & b, F4 & c, F4 & d) {
        const F4 r[4] = {a, b, c, d};
        a = {{r[0].v[0], r[1].v[0], r[2].v[0], r[3].v[0]}};
        b = {{r[0].v[1], r[1].v[1], r[2].v[1], r[3].v[1]}};
        c = {{r[0].v[2], r[1].v[2], r[2].v[2], r[3].v[2]}};
        d = {{r[0].v[3], r[1].v[3], r[2].v[3], r[3].v[3]}};
    }
    friend F4 operator+(const F4 & a, const F4 & b) {
        return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
    }
    friend F4 operator-(const F4 & a, const F4 & b) {
        return {{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]}};
    }
    friend F4 operator*(const F4 & a, const F4 & b) {
        return {{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}};
    }
    static void store_transposed8(F4 * v, float * out);
};

// Eight int16 lanes; int32 lane i is lanes 2i (low half) and 2i + 1.
struct I4 {
    static constexpr int kLanes = 4;
    using Half = I4;
    static constexpr int kNarrowIn = 2;
    static constexpr int kSums = 12;         // running sums that stay in registers next to dpw()
    static constexpr bool kFusedDpw = false;  // dpw() is a multiply and an add
    int16_t s[8];
    static int16_t sat(int32_t x) { return static_cast<int16_t>(x < -32768 ? -32768 : x > 32767 ? 32767 : x); }
    int32_t w(int i) const {
        return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint16_t>(s[2 * i])) |
                                    (static_cast<uint32_t>(static_cast<uint16_t>(s[2 * i + 1])) << 16));
    }
    void set_w(int i, int32_t x) {
        s[2 * i] = static_cast<int16_t>(static_cast<uint32_t>(x) & 0xffffu);
        s[2 * i + 1] = static_cast<int16_t>(static_cast<uint32_t>(x) >> 16);
    }
    static I4 load(const void * p) {
        I4 r;
        std::memcpy(r.s, p, sizeof(r.s));
        return r;
    }
    void store(void * p) const { std::memcpy(p, s, sizeof(s)); }
    static I4 zero() { return I4{}; }
    static I4 set1_32(int32_t x) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            r.set_w(i, x);
        }
        return r;
    }
    template <int I>
    static I4 bcast_lane(const I4 & a) { return set1_32(a.w(I)); }
    static I4 next_lane(const I4 & a, const I4 & next) {
        return {{a.s[2], a.s[3], a.s[4], a.s[5], a.s[6], a.s[7], next.s[0], next.s[1]}};
    }
    static I4 madd(const I4 & a, const I4 & b) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            r.set_w(i, static_cast<int32_t>(a.s[2 * i]) * b.s[2 * i] + static_cast<int32_t>(a.s[2 * i + 1]) * b.s[2 * i + 1]);
        }
        return r;
    }
    static I4 dpw(const I4 & acc, const I4 & a, const I4 & b) { return add32(acc, madd(a, b)); }
    template <class Op>
    static I4 map32(const I4 & a, const I4 & b, Op op) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            r.set_w(i, static_cast<int32_t>(op(static_cast<uint32_t>(a.w(i)), static_cast<uint32_t>(b.w(i)))));
        }
        return r;
    }
    static I4 add32(const I4 & a, const I4 & b) { return map32(a, b, [](uint32_t x, uint32_t y) { return x + y; }); }
    static I4 sub32(const I4 & a, const I4 & b) { return map32(a, b, [](uint32_t x, uint32_t y) { return x - y; }); }
    static I4 and_(const I4 & a, const I4 & b) { return map32(a, b, [](uint32_t x, uint32_t y) { return x & y; }); }
    static I4 or_(const I4 & a, const I4 & b) { return map32(a, b, [](uint32_t x, uint32_t y) { return x | y; }); }
    static I4 srai32(const I4 & a, int n) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            const int32_t x = a.w(i);
            // Arithmetic shift without relying on >> of a negative value.
            r.set_w(i, x >= 0 ? x >> n : ~(~x >> n));
        }
        return r;
    }
    static I4 slli32(const I4 & a, int n) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            r.set_w(i, static_cast<int32_t>(static_cast<uint32_t>(a.w(i)) << n));
        }
        return r;
    }
    static I4 packs32(const I4 & lo, const I4 & hi) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            r.s[i] = sat(lo.w(i));
            r.s[4 + i] = sat(hi.w(i));
        }
        return r;
    }
    static I4 unpacklo16(const I4 & a, const I4 & b) {
        return {{a.s[0], b.s[0], a.s[1], b.s[1], a.s[2], b.s[2], a.s[3], b.s[3]}};
    }
    static I4 unpackhi16(const I4 & a, const I4 & b) {
        return {{a.s[4], b.s[4], a.s[5], b.s[5], a.s[6], b.s[6], a.s[7], b.s[7]}};
    }
    static I4 unpacklo32(const I4 & a, const I4 & b) {
        return {{a.s[0], a.s[1], b.s[0], b.s[1], a.s[2], a.s[3], b.s[2], b.s[3]}};
    }
    static I4 unpackhi32(const I4 & a, const I4 & b) {
        return {{a.s[4], a.s[5], b.s[4], b.s[5], a.s[6], a.s[7], b.s[6], b.s[7]}};
    }
    static I4 max16(const I4 & a, const I4 & b) {
        I4 r;
        for (int i = 0; i < 8; ++i) {
            r.s[i] = a.s[i] > b.s[i] ? a.s[i] : b.s[i];
        }
        return r;
    }
    static I4 min16(const I4 & a, const I4 & b) {
        I4 r;
        for (int i = 0; i < 8; ++i) {
            r.s[i] = a.s[i] < b.s[i] ? a.s[i] : b.s[i];
        }
        return r;
    }
    static I4 adds16(const I4 & a, const I4 & b) {
        I4 r;
        for (int i = 0; i < 8; ++i) {
            r.s[i] = sat(static_cast<int32_t>(a.s[i]) + b.s[i]);
        }
        return r;
    }
    static I4 max32(const I4 & a, const I4 & b) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            r.set_w(i, a.w(i) > b.w(i) ? a.w(i) : b.w(i));
        }
        return r;
    }
    static I4 clamp_q15(const I4 & a) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            const int32_t x = a.w(i);
            r.set_w(i, x < 0 ? 0 : x > 32767 ? 32767 : x);
        }
        return r;
    }
    static I4 sat16(const I4 & a) {
        I4 r;
        for (int i = 0; i < 4; ++i) {
            r.set_w(i, sat(a.w(i)));
        }
        return r;
    }
    static Half narrow(const I4 * a) { return packs32(a[0], a[1]); }
    static int32_t hsum32(const I4 & a) {
        return static_cast<int32_t>(static_cast<uint32_t>(a.w(0)) + static_cast<uint32_t>(a.w(1)) +
                                    static_cast<uint32_t>(a.w(2)) + static_cast<uint32_t>(a.w(3)));
    }
};
#endif

// out[8 * l + r] = v[r] lane l, for 8 vectors.
EARSHOT_INLINE void F4::store_transposed8(F4 * v, float * out) {
    transpose(v[0], v[1], v[2], v[3]);
    transpose(v[4], v[5], v[6], v[7]);
    for (int l = 0; l < 4; ++l) {
        v[l].store(out + 8 * l);
        v[4 + l].store(out + 8 * l + 4);
    }
}

// Two F4: the four lanes of a mel segment's plain sum and of its slope-weighted sum.
struct P4 {
    F4 all, rising;
    static EARSHOT_INLINE P4 zero() { return {F4::zero(), F4::zero()}; }
    static EARSHOT_INLINE P4 dup(const float * p) { return {F4::load(p), F4::load(p)}; }
    static EARSHOT_INLINE P4 load(const float * p) { return {F4::load(p), F4::load(p + 4)}; }
    friend EARSHOT_INLINE P4 operator+(const P4 & a, const P4 & b) { return {a.all + b.all, a.rising + b.rising}; }
    friend EARSHOT_INLINE P4 operator*(const P4 & a, const P4 & b) { return {a.all * b.all, a.rising * b.rising}; }
    // For four segments s: (lane 0 + lane 1) + (lane 2 + lane 3) of each half.
    static EARSHOT_INLINE void lane_sums(P4 * s, float * all, float * rising) {
        F4::transpose(s[0].all, s[1].all, s[2].all, s[3].all);
        ((s[0].all + s[1].all) + (s[2].all + s[3].all)).store(all);
        F4::transpose(s[0].rising, s[1].rising, s[2].rising, s[3].rising);
        ((s[0].rising + s[1].rising) + (s[2].rising + s[3].rising)).store(rising);
    }
};

#if defined(EARSHOT_VF)
using VF = EARSHOT_VF;
using VFB = EARSHOT_VFB;
using VP = EARSHOT_VP;
using VI = EARSHOT_VI;
#else
using VF = F4;
using VFB = F4;
using VP = P4;
using VI = I4;
#endif
using VH = VI::Half;

// Every int32 lane set to the four bytes at p.
EARSHOT_INLINE VI bcast32(const void * p) {
    int32_t x;
    std::memcpy(&x, p, sizeof(x));
    return VI::set1_32(x);
}

constexpr int kL = VI::kLanes;                  // int32 lanes of a wide vector
constexpr int kChanVecs = kConvChannels / kL;   // wide vectors for 16 channels of int32
constexpr int kH16 = 2 * VH::kLanes;            // int16 lanes of a narrowed vector
constexpr int kChanHalves = kConvChannels / kH16;  // narrowed vectors for 16 channels of int16

// ---------------------------------------------------------------- front end

// Upstream frame.rs f32_to_i16, scaled back to [-1, 1): clamp, round half to
// even, NaN to 0. Adding and subtracting 1.5 * 2^23 rounds to an integer.
template <class V>
EARSHOT_INLINE V quantize(const V & x) {
    const V magic = V::set1(12582912.0f);
    const V scaled = V::clamp(V::zero_nan(x) * V::set1(32768.0f), V::set1(-32768.0f), V::set1(32767.0f));
    return ((scaled + magic) - magic) * V::set1(1.0f / 32768.0f);
}

// One frame of pre-emphasis on the int16-quantised samples s:
// even[i] = s[2i] - 0.97 * s[2i - 1] and odd[i] = s[2i + 1] - 0.97 * s[2i].
// prev is s[-1]; returns s[255].
inline float emphasis(const float * x, float prev, float * even, float * odd) {
    const VF coeff = VF::set1(kPreEmphasis);
    VF carry = VF::set1(prev);
    for (int64_t i = 0; i < kFrameSize / 2; i += VF::kWidth) {
        VF e, o;
        VF::deinterleave(x + 2 * i, e, o);
        e = quantize(e);
        o = quantize(o);
        (e - coeff * VF::shift_in(carry, o)).store(even + i);
        (o - coeff * e).store(odd + i);
        carry = o;
    }
    alignas(64) float last[16];
    carry.store(last);
    return last[VF::kWidth - 1];
}

// quantize() of one sample, for the sample before a block of frames.
inline float quantize_sample(float x) {
    alignas(16) float out[4];
    quantize(F4::set1(x)).store(out);
    return out[0];
}

template <class V>
struct Cx {
    V re, im;
    EARSHOT_INLINE Cx add(const Cx & o) const { return {re + o.re, im + o.im}; }
    EARSHOT_INLINE Cx sub(const Cx & o) const { return {re - o.re, im - o.im}; }
    EARSHOT_INLINE Cx mul_neg_i() const { return {im, V::neg(re)}; }
    EARSHOT_INLINE Cx conj() const { return {re, V::neg(im)}; }
    EARSHOT_INLINE Cx scale(const V & c) const { return {re * c, im * c}; }
    EARSHOT_INLINE Cx mul(const V & wr, const V & wi) const { return {re * wr - im * wi, re * wi + im * wr}; }
    EARSHOT_INLINE V norm_sqr() const { return re * re + im * im; }
    EARSHOT_INLINE Cx reverse() const { return {V::reverse(re), V::reverse(im)}; }
    static EARSHOT_INLINE Cx load(const float * re, const float * im, int64_t i) { return {V::load(re + i), V::load(im + i)}; }
    EARSHOT_INLINE void store(float * out_re, float * out_im, int64_t i) const {
        re.store(out_re + i);
        im.store(out_im + i);
    }
};

template <class V>
EARSHOT_INLINE void dft4(const Cx<V> & a, const Cx<V> & b, const Cx<V> & c, const Cx<V> & d, Cx<V> * out) {
    const Cx<V> apc = a.add(c);
    const Cx<V> amc = a.sub(c);
    const Cx<V> bpd = b.add(d);
    const Cx<V> mjbmd = b.sub(d).mul_neg_i();
    out[0] = apc.add(bpd);
    out[1] = amc.add(mjbmd);
    out[2] = apc.sub(bpd);
    out[3] = amc.sub(mjbmd);
}

template <class V>
EARSHOT_INLINE void dft3(const Cx<V> & a, const Cx<V> & b, const Cx<V> & c, Cx<V> * out) {
    const Cx<V> bpc = b.add(c);
    const Cx<V> t = a.sub(bpc.scale(V::set1(0.5f)));
    const Cx<V> u = b.sub(c).mul_neg_i().scale(V::set1(kHalfSqrt3));
    out[0] = a.add(bpc);
    out[1] = t.add(u);
    out[2] = t.sub(u);
}

// Scalar copies, for the few bins the vector loops do not cover.
struct Cs {
    float re, im;
    Cs add(const Cs & o) const { return {re + o.re, im + o.im}; }
    Cs sub(const Cs & o) const { return {re - o.re, im - o.im}; }
    Cs mul_neg_i() const { return {im, -re}; }
    Cs conj() const { return {re, -im}; }
    Cs scale(float c) const { return {re * c, im * c}; }
    Cs mul(float wr, float wi) const { return {re * wr - im * wi, re * wi + im * wr}; }
    float norm_sqr() const { return re * re + im * im; }
};

inline void dft3_scalar(const float * xr, const float * xi, int64_t q, Cs * out) {
    const Cs a{xr[q], xi[q]};
    const Cs b{xr[q + kPacked / 3], xi[q + kPacked / 3]};
    const Cs c{xr[q + 2 * (kPacked / 3)], xi[q + 2 * (kPacked / 3)]};
    const Cs bpc = b.add(c);
    const Cs t = a.sub(bpc.scale(0.5f));
    const Cs u = b.sub(c).mul_neg_i().scale(kHalfSqrt3);
    out[0] = a.add(bpc);
    out[1] = t.add(u);
    out[2] = t.sub(u);
}

inline void unpack_power_scalar(const EarshotWeights & w, const Cs & z, const Cs & z_mirror, int64_t k, float * power) {
    const Cs b = z_mirror.conj();
    const Cs s = z.add(b);
    const Cs t = z.sub(b).mul_neg_i().mul(w.unpack_re[static_cast<size_t>(k)], w.unpack_im[static_cast<size_t>(k)]);
    power[k] = s.add(t).norm_sqr();
    power[kPacked - k] = s.sub(t).norm_sqr();
}

constexpr int64_t kFftStride = kPacked + 16;  // one planar array, padded for whole-vector access

// Window the input and run the first radix-8 pass. Lanes run over p; the
// results are stored transposed, at 8 * p + r.
inline void radix8_input(const EarshotWeights & w, const float * even, const float * odd, float * yr, float * yi) {
    constexpr int64_t kEighth = kPacked / 8;
    const float * window_re = w.hann.data();
    const float * window_im = w.hann.data() + kPacked;
    const VF h = VF::set1(kFrac1Sqrt2);
    for (int64_t p = 0; p < kEighth; p += VF::kWidth) {
        Cx<VF> a[8];
        for (int k = 0; k < 8; ++k) {
            const int64_t i = p + k * kEighth;
            a[k] = {VF::load(even + i) * VF::load(window_re + i), VF::load(odd + i) * VF::load(window_im + i)};
        }
        const Cx<VF> c1 = a[1].sub(a[5]);
        const Cx<VF> c3 = a[3].sub(a[7]);
        const Cx<VF> c1r = Cx<VF>{c1.re + c1.im, c1.im - c1.re}.scale(h);
        const Cx<VF> c3r = Cx<VF>{c3.im - c3.re, VF::neg(c3.re + c3.im)}.scale(h);
        Cx<VF> evens[4];
        Cx<VF> odds[4];
        dft4(a[0].add(a[4]), a[1].add(a[5]), a[2].add(a[6]), a[3].add(a[7]), evens);
        dft4(a[0].sub(a[4]), c1r, a[2].sub(a[6]).mul_neg_i(), c3r, odds);
        VF out_re[8];
        VF out_im[8];
        out_re[0] = evens[0].re;
        out_im[0] = evens[0].im;
        for (int r = 1; r < 8; ++r) {
            const Cx<VF> & value = r % 2 == 0 ? evens[r / 2] : odds[r / 2];
            const Cx<VF> rotated = value.mul(VF::load(w.radix8_re.data() + (r - 1) * kEighth + p),
                                             VF::load(w.radix8_im.data() + (r - 1) * kEighth + p));
            out_re[r] = rotated.re;
            out_im[r] = rotated.im;
        }
        VF::store_transposed8(out_re, yr + 8 * p);
        VF::store_transposed8(out_im, yi + 8 * p);
    }
}

// A radix-4 pass over S interleaved sub-transforms of 4 * M values.
template <class V, int64_t S, int64_t M>
inline void radix4(const float * xr, const float * xi, float * yr, float * yi, const float * tw_re, const float * tw_im) {
    constexpr int64_t kQuarter = kPacked / 4;
    static_assert(S * M == kQuarter && S % V::kWidth == 0, "radix-4 pass shape");
    for (int64_t p = 0; p < M; ++p) {
        const V w1r = V::set1(tw_re[p]);
        const V w1i = V::set1(tw_im[p]);
        const V w2r = V::set1(tw_re[M + p]);
        const V w2i = V::set1(tw_im[M + p]);
        const V w3r = V::set1(tw_re[2 * M + p]);
        const V w3i = V::set1(tw_im[2 * M + p]);
        for (int64_t q = 0; q < S; q += V::kWidth) {
            const int64_t i = q + S * p;
            Cx<V> out[4];
            dft4(Cx<V>::load(xr, xi, i), Cx<V>::load(xr, xi, i + kQuarter), Cx<V>::load(xr, xi, i + 2 * kQuarter),
                 Cx<V>::load(xr, xi, i + 3 * kQuarter), out);
            const int64_t o = q + 4 * S * p;
            out[0].store(yr, yi, o);
            out[1].mul(w1r, w1i).store(yr, yi, o + S);
            out[2].mul(w2r, w2i).store(yr, yi, o + 2 * S);
            out[3].mul(w3r, w3i).store(yr, yi, o + 3 * S);
        }
    }
}

// The last radix-3 pass, fused with the split of the 384-point complex
// spectrum into the 385 power bins of the real 768-point one.
inline void radix3_power(const EarshotWeights & w, float * xr, float * xi, float * power) {
    constexpr int64_t kThird = kPacked / 3;
    // The mirrored loads for q = 0 read one value past the end.
    xr[kPacked] = 0.0f;
    xi[kPacked] = 0.0f;
    // Lane q = 0 is wrong here; the scalar code below overwrites its four bins.
    for (int64_t q = 0; q < kThird / 2; q += VF::kWidth) {
        Cx<VF> z[3];
        Cx<VF> m[3];
        dft3(Cx<VF>::load(xr, xi, q), Cx<VF>::load(xr, xi, q + kThird), Cx<VF>::load(xr, xi, q + 2 * kThird), z);
        const int64_t mq = kThird - q - (VF::kWidth - 1);
        dft3(Cx<VF>::load(xr, xi, mq), Cx<VF>::load(xr, xi, mq + kThird), Cx<VF>::load(xr, xi, mq + 2 * kThird), m);
        for (int r = 0; r < 3; ++r) {
            const int64_t k = q + kThird * r;
            const Cx<VF> b = m[2 - r].reverse().conj();
            const Cx<VF> s = z[r].add(b);
            const Cx<VF> t = z[r].sub(b).mul_neg_i().mul(VF::load(w.unpack_re.data() + k), VF::load(w.unpack_im.data() + k));
            s.add(t).norm_sqr().store(power + k);
            VF::reverse(s.sub(t).norm_sqr()).store(power + kPacked - k - (VF::kWidth - 1));
        }
    }
    Cs z[3];
    dft3_scalar(xr, xi, kThird / 2, z);
    unpack_power_scalar(w, z[0], z[2], kThird / 2, power);
    power[kPacked / 2] = z[1].add(z[1]).norm_sqr();
    dft3_scalar(xr, xi, 0, z);
    const float dc = z[0].re + z[0].im;
    const float nyquist = z[0].re - z[0].im;
    power[0] = (dc + dc) * (dc + dc) + 0.0f * 0.0f;
    power[kPacked] = (nyquist + nyquist) * (nyquist + nyquist) + 0.0f * 0.0f;
    unpack_power_scalar(w, z[1], z[2], kThird, power);
}

// Log-mel features of one window, normalised: 40 Q15 values. Writes 48.
inline void features(const EarshotWeights & w, const float * even, const float * odd, int16_t * out) {
    alignas(64) float a[2 * kFftStride];
    alignas(64) float b[2 * kFftStride];
    float * ar = a;
    float * ai = a + kFftStride;
    float * br = b;
    float * bi = b + kFftStride;
    radix8_input(w, even, odd, ar, ai);
    radix4<VFB, 8, 12>(ar, ai, br, bi, w.radix4_48_re.data(), w.radix4_48_im.data());
    radix4<VF, 32, 3>(br, bi, ar, ai, w.radix4_12_re.data(), w.radix4_12_im.data());
    float * power = b;  // 385 bins, with room for whole-vector stores
    radix3_power(w, ar, ai, power);

    // Mel segment sums, as upstream's scalar code makes them: each segment's
    // bins go round-robin into four lanes, added in order, then the lanes are
    // summed as (0 + 1) + (2 + 3). Four segments run side by side, one group of
    // four bins each per step. The coefficient table holds 1 and the rising
    // slope for the bins of a segment and 0 for anything past its end, so a
    // padded lane adds zero.
    for (int64_t i = kBins; i < kBins + 4; ++i) {
        power[i] = 0.0f;  // a group at the very end reads past the last bin
    }
    alignas(64) float all[kMelSums];
    alignas(64) float rising[kMelSums];
    const float * coeffs = w.mel_coeffs.data();
    const int32_t * offsets = w.mel_offsets.data();
    for (int batch = 0; batch < kMelBatches; ++batch) {
        VP acc[4] = {VP::zero(), VP::zero(), VP::zero(), VP::zero()};
        for (int32_t group = w.mel_batch_groups[static_cast<size_t>(batch)]; group > 0; --group) {
            for (int s = 0; s < 4; ++s) {
                acc[s] = acc[s] + VP::dup(power + offsets[s]) * VP::load(coeffs + 8 * s);
            }
            coeffs += 32;
            offsets += 4;
        }
        VP::lane_sums(acc, all + 4 * batch, rising + 4 * batch);
    }
    for (int i = 4 * kMelBatches; i < kMelSums; ++i) {
        all[i] = 0.0f;  // read by the last vectors below, never used
        rising[i] = 0.0f;
    }

    // log2(energy) - 2 in Q16 straight from the float bits, then upstream's
    // normalize(): y = (x * weight) >> 16 (rounded) - bias, with the 32-bit
    // multiply split into two 16-bit ones.
    const VI low = VI::set1_32(0xffff);
    const VI half = VI::set1_32(32768);
    VI normed[kMelPadded / kL];
    for (int i = 0; i < kMelPadded; i += kL) {
        alignas(64) float energy[VF::kWidth];
        (VF::load(rising + i) + (VF::load(all + i + 1) - VF::load(rising + i + 1))).store(energy);
        const VI x = VI::max32(VI::sub32(VI::srai32(VI::load(energy), 7), VI::set1_32(kLog2Sub2Offset)),
                               VI::set1_32(kFeatureMinQ16));
        const VI weight = VI::load(w.norm_weight.data() + i);
        // (x & 0xffff) * weight + 2^15, with the unsigned low half biased into int16.
        const VI frac = VI::add32(VI::madd(VI::sub32(VI::and_(x, low), half), weight), VI::load(w.norm_round.data() + i));
        normed[i / kL] = VI::sub32(VI::add32(VI::madd(VI::srai32(x, 16), weight), VI::srai32(frac, 16)),
                                   VI::load(w.norm_bias.data() + i));
    }
    for (int j = 0; j < kMelPadded / kH16; ++j) {
        VI::narrow(normed + j * VI::kNarrowIn).store(out + j * kH16);
    }
}

// ---------------------------------------------------------------- convolutions

constexpr int kLayer1Cols = 18;  // pooled windows of the first layer

// First layer: one 3x3 kernel over the [3, 40] context (38 values), a max and a
// min pool (kernel 3, stride 2), then 16 channels that each scale the max or
// the min. Writes [20, 16]; columns 0 and 19 are the zero padding of layer 2.
// The context must be readable for 32 values past its end.
//
// The loops over columns here and in separable_layer() are kept as loops: the
// kernels of a frame run once each when streaming, and unrolled they would be
// too much code for the processor's decoded-instruction cache.
inline void conv_layer1(const EarshotWeights & w, const int16_t * context, int16_t * out) {
    constexpr int kVecs = kLayer1Cols / kL + 1;
    VI k01[3];
    VI k2[3];
    for (int kh = 0; kh < 3; ++kh) {
        k01[kh] = VI::set1_32(w.layer1_k01[static_cast<size_t>(kh)]);
        k2[kh] = VI::set1_32(w.layer1_k2[static_cast<size_t>(kh)]);
    }
    // The 38 values split by parity: lane q of even is value 2q, of odd value 2q + 1.
    VI even[kVecs + 1];
    VI odd[kVecs];
    EARSHOT_KEEP_LOOP
    for (int i = 0; i < kVecs; ++i) {
        VI e = VI::zero();
        VI o = VI::zero();
        for (int kh = 0; kh < 3; ++kh) {
            const int16_t * row = context + kh * kMels + 2 * i * kL;
            e = VI::dpw(VI::dpw(e, VI::load(row), k01[kh]), VI::load(row + 2), k2[kh]);
            o = VI::dpw(VI::dpw(o, VI::load(row + 1), k01[kh]), VI::load(row + 3), k2[kh]);
        }
        even[i] = VI::sat16(VI::srai32(e, 7));
        odd[i] = VI::sat16(VI::srai32(o, 7));
    }
    even[kVecs] = VI::zero();
    // Window q covers values 2q, 2q + 1 and 2q + 2. The values are int16 in
    // int32 lanes, so int16 max and min order them correctly.
    alignas(64) int32_t pooled[kVecs * kL];  // (max, min) int16 pairs
    const VI low = VI::set1_32(0xffff);
    for (int i = 0; i < kVecs; ++i) {
        const VI x2 = VI::next_lane(even[i], even[i + 1]);
        const VI hi = VI::max16(VI::max16(even[i], odd[i]), x2);
        const VI lo = VI::min16(VI::min16(even[i], odd[i]), x2);
        VI::or_(VI::and_(hi, low), VI::slli32(lo, 16)).store(pooled + i * kL);
    }
    std::memset(out, 0, kConvChannels * sizeof(int16_t));
    std::memset(out + (kLayer1Cols + 1) * kConvChannels, 0, kConvChannels * sizeof(int16_t));
    VI weight[kChanVecs];
    VI bias[kChanVecs];
    for (int v = 0; v < kChanVecs; ++v) {
        weight[v] = VI::load(w.layer1_weight.data() + v * kL);
        bias[v] = VI::load(w.layer1_bias.data() + v * kL);
    }
    EARSHOT_KEEP_LOOP
    for (int q = 0; q < kLayer1Cols; ++q) {
        const VI pair = bcast32(pooled + q);
        VI acc[kChanVecs];
        for (int v = 0; v < kChanVecs; ++v) {
            acc[v] = VI::srai32(VI::dpw(bias[v], pair, weight[v]), 7);
        }
        for (int j = 0; j < kChanHalves; ++j) {
            VH::max16(VI::narrow(acc + j * VI::kNarrowIn), VH::zero()).store(out + (q + 1) * kConvChannels + j * kH16);
        }
    }
}

// The taps of a depthwise kernel as multiply-add operands.
struct DepthwiseTaps {
    VH k01_lo[kChanHalves];
    VH k01_hi[kChanHalves];
    VH k2_lo[kChanHalves];
    VH k2_hi[kChanHalves];
};

// Pointwise 16x16 conv of N columns at once, input pairs P and up, so each
// weight vector is loaded once for all of them. Adds the Q22 sums to acc.
template <int N, int P>
EARSHOT_INLINE void pointwise_pairs(const VH (*dw)[kChanHalves], const int16_t * pairs, VI (*acc)[kChanVecs]) {
    if constexpr (P < kConvChannels / 2) {
        constexpr int kHalfPairs = kH16 / 2;
        VI x[N];
        for (int i = 0; i < N; ++i) {
            x[i] = VI::bcast_lane<P % kHalfPairs>(dw[i][P / kHalfPairs]);
        }
        for (int v = 0; v < kChanVecs; ++v) {
            const VI weight = VI::load(pairs + (P * kConvChannels + v * kL) * 2);
            for (int i = 0; i < N; ++i) {
                acc[i][v] = VI::dpw(acc[i][v], x[i], weight);
            }
        }
        pointwise_pairs<N, P + 1>(dw, pairs, acc);
    }
}

// Columns taken together: few enough that their sums stay in registers.
constexpr int kPointwiseGroup = 4 / kChanVecs;

// N output columns of a separable layer: the depthwise 3-tap conv with stride
// 2, then the pointwise conv. The depthwise values go from one to the other
// in registers. A bias also means ReLU.
template <int N>
EARSHOT_INLINE void separable_columns(const int16_t * input, const DepthwiseTaps & k, const int16_t * pairs,
                                      const int16_t * bias, int16_t * out) {
    const VH zero = VH::zero();
    VH dw[N][kChanHalves];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < kChanHalves; ++j) {
            const int16_t * column = input + (2 * i) * kConvChannels + j * kH16;
            const VH x0 = VH::load(column);
            const VH x1 = VH::load(column + kConvChannels);
            const VH x2 = VH::load(column + 2 * kConvChannels);
            const VH lo = VH::dpw(VH::madd(VH::unpacklo16(x0, x1), k.k01_lo[j]), VH::unpacklo16(x2, zero), k.k2_lo[j]);
            const VH hi = VH::dpw(VH::madd(VH::unpackhi16(x0, x1), k.k01_hi[j]), VH::unpackhi16(x2, zero), k.k2_hi[j]);
            dw[i][j] = VH::packs32(VH::srai32(lo, 7), VH::srai32(hi, 7));
        }
    }
    VI acc[N][kChanVecs] = {};
    pointwise_pairs<N, 0>(dw, pairs, acc);
    for (int i = 0; i < N; ++i) {
        for (int v = 0; v < kChanVecs; ++v) {
            acc[i][v] = VI::srai32(acc[i][v], 7);
        }
        for (int j = 0; j < kChanHalves; ++j) {
            VH value = VI::narrow(acc[i] + j * VI::kNarrowIn);
            if (bias != nullptr) {
                value = VH::max16(VH::adds16(value, VH::load(bias + j * kH16)), zero);
            }
            value.store(out + i * kConvChannels + j * kH16);
        }
    }
}

// A separable layer over a zero-padded [2 * OutCols + 1 or more, 16] map; out
// is [OutCols, 16].
template <int OutCols>
EARSHOT_INLINE void separable_layer(const int16_t * input, const int16_t * kernel, const int16_t * pairs, const int16_t * bias,
                                    int16_t * out) {
    const VH zero = VH::zero();
    DepthwiseTaps k;
    for (int j = 0; j < kChanHalves; ++j) {
        const VH k0 = VH::load(kernel + j * kH16);
        const VH k1 = VH::load(kernel + kConvChannels + j * kH16);
        const VH k2 = VH::load(kernel + 2 * kConvChannels + j * kH16);
        k.k01_lo[j] = VH::unpacklo16(k0, k1);
        k.k01_hi[j] = VH::unpackhi16(k0, k1);
        k.k2_lo[j] = VH::unpacklo16(k2, zero);
        k.k2_hi[j] = VH::unpackhi16(k2, zero);
    }
    constexpr int kWhole = OutCols - OutCols % kPointwiseGroup;
    EARSHOT_KEEP_LOOP
    for (int ox = 0; ox < kWhole; ox += kPointwiseGroup) {
        separable_columns<kPointwiseGroup>(input + 2 * ox * kConvChannels, k, pairs, bias, out + ox * kConvChannels);
    }
    if constexpr (kWhole < OutCols) {
        separable_columns<OutCols - kWhole>(input + 2 * kWhole * kConvChannels, k, pairs, bias, out + kWhole * kConvChannels);
    }
}

// Conv stack over a [3, 40] feature context; writes the [5, 16] RNN input.
inline void conv_stack(const EarshotWeights & w, const int16_t * context, int16_t * out) {
    alignas(64) int16_t layer1[20 * kConvChannels];
    alignas(64) int16_t layer2[11 * kConvChannels];
    conv_layer1(w, context, layer1);
    std::memset(layer2, 0, kConvChannels * sizeof(int16_t));
    std::memset(layer2 + 10 * kConvChannels, 0, kConvChannels * sizeof(int16_t));
    separable_layer<9>(layer1, w.layer2_kernel.data(), w.layer2_pairs.data(), w.layer2_bias.data(), layer2 + kConvChannels);
    separable_layer<5>(layer2, w.layer3_kernel.data(), w.layer3_pairs.data(), nullptr, out);
}

// ---------------------------------------------------------------- recurrent layers

constexpr int kRnnVecs = kRnnRows / kL;                  // 24, 12 or 6
constexpr int kGateVecs = kGates / kL;                   // the first of them are the gates
// Output vectors computed per pass over the input: 12, 6 or 6.
constexpr int kRnnPass = kRnnVecs > VI::kSums ? VI::kSums : kRnnVecs;
constexpr int kRnnFrames = kRnnVecs <= 6 ? 2 : 1;        // frames sharing each weight load
// VI::kSums accumulators stay in registers at once. A fused multiply-add
// (VNNI) has a few cycles of latency, so with only a few accumulators the sums
// would wait on each other; then the input pairs are dealt out over several
// "chains" per output vector, which are added up at the end. Integer sums are
// exact in any order.
template <int Used>
constexpr int kDpwChains = VI::kFusedDpw && VI::kSums / Used > 0 ? VI::kSums / Used : 1;

// acc[i][c][v] += pair p of frame i times weight vector v of row p, for every
// pair p. Frame i's pairs start at x + i * frame_stride, row p at
// rows + p * row_stride. The chain c is a constant in each copy of the loop
// body, so the accumulators stay in registers.
template <int NF, int Vecs>
EARSHOT_INLINE void pair_products(const int16_t * x, int64_t frame_stride, int64_t pair_count, const int16_t * rows,
                                  int64_t row_stride, VI (&acc)[NF][kDpwChains<NF * Vecs>][Vecs]) {
    constexpr int kChains = kDpwChains<NF * Vecs>;
    for (int64_t first = 0; first < pair_count; first += kChains) {
        for (int c = 0; c < kChains; ++c) {
            const int64_t p = first + c;
            if (p >= pair_count) {
                break;
            }
            VI input[NF];
            for (int i = 0; i < NF; ++i) {
                input[i] = bcast32(x + i * frame_stride + 2 * p);
            }
            for (int v = 0; v < Vecs; ++v) {
                const VI weight = VI::load(rows + p * row_stride + v * kL * 2);
                for (int i = 0; i < NF; ++i) {
                    acc[i][c][v] = VI::dpw(acc[i][c][v], input[i], weight);
                }
            }
        }
    }
}

// The matrix products of an HRU layer for NF frames: the gate rows as Q22 sums
// and the candidate rows as Q15 values.
template <int NF>
EARSHOT_INLINE void rnn_products(const int16_t * x, int64_t in_dim, const int16_t * pairs, RnnDrive * out) {
    constexpr int kChains = kDpwChains<NF * kRnnPass>;
    for (int base = 0; base < kRnnVecs; base += kRnnPass) {
        VI acc[NF][kChains][kRnnPass] = {};
        pair_products<NF, kRnnPass>(x, in_dim, in_dim / 2, pairs + base * kL * 2, kRnnRows * 2, acc);
        for (int i = 0; i < NF; ++i) {
            VI sum[kRnnPass];
            for (int v = 0; v < kRnnPass; ++v) {
                sum[v] = acc[i][0][v];
                for (int c = 1; c < kChains; ++c) {
                    sum[v] = VI::add32(sum[v], acc[i][c][v]);
                }
            }
            int v = 0;
            for (; base + v < kGateVecs && v < kRnnPass; ++v) {
                sum[v].store(out[i].gate + (base + v) * kL);
            }
            for (; v < kRnnPass; v += VI::kNarrowIn) {
                VI q15[VI::kNarrowIn];
                for (int n = 0; n < VI::kNarrowIn; ++n) {
                    q15[n] = VI::srai32(sum[v + n], 7);
                }
                VI::narrow(q15).store(out[i].cand + ((base + v) * kL - kGates));
            }
        }
    }
}

// rows are [frames, in_dim].
inline void rnn_gemm(const int16_t * x, int64_t frames, int64_t in_dim, const int16_t * pairs, RnnDrive * out) {
    int64_t f = 0;
    for (; f + kRnnFrames <= frames; f += kRnnFrames) {
        rnn_products<kRnnFrames>(x + f * in_dim, in_dim, pairs, out + f);
    }
    for (; f < frames; ++f) {
        rnn_products<1>(x + f * in_dim, in_dim, pairs, out + f);
    }
}

// The recurrence of an HRU layer. Gate i owns hidden units 2i and 2i + 1:
//   z = clamp((G x + u . h) >> 5, 0, 1)   (a hard sigmoid in Q15)
//   g = (z * rate) >> 15
//   h = clamp(h + ((g * (H x - h)) >> 15))
// Upstream skips the units of closed gates (g = 0); here they just stay as
// they are. state holds the 64 hidden values; when out is not null, the values
// after frame f go to out[f * 64].
inline void rnn_scan(const RnnDrive * drive, int64_t frames, const int16_t * u, const int32_t * rate, int16_t * state,
                     int16_t * out) {
    VI h[kGateVecs];
    VI uv[kGateVecs];
    VI rv[kGateVecs];
    for (int v = 0; v < kGateVecs; ++v) {
        h[v] = VI::load(state + v * 2 * kL);
        uv[v] = VI::load(u + v * 2 * kL);
        rv[v] = VI::load(rate + v * kL);
    }
    const VI zero = VI::zero();
    const VI low = VI::set1_32(0xffff);
    for (int64_t f = 0; f < frames; ++f) {
        for (int v = 0; v < kGateVecs; ++v) {
            const VI cand = VI::load(drive[f].cand + v * 2 * kL);
            const VI pre = VI::dpw(VI::load(drive[f].gate + v * kL), h[v], uv[v]);
            const VI z = VI::clamp_q15(VI::srai32(pre, 5));
            const VI g = VI::srai32(VI::madd(z, rv[v]), 15);
            // g * (cand - h) as one multiply-add of (cand, h) with (g, -g); |g| < 32768.
            const VI gg = VI::or_(VI::and_(g, low), VI::slli32(VI::sub32(zero, g), 16));
            const VI step_lo = VI::srai32(VI::madd(VI::unpacklo16(cand, h[v]), VI::unpacklo32(gg, gg)), 15);
            const VI step_hi = VI::srai32(VI::madd(VI::unpackhi16(cand, h[v]), VI::unpackhi32(gg, gg)), 15);
            const VI h_lo = VI::srai32(VI::unpacklo16(h[v], h[v]), 16);
            const VI h_hi = VI::srai32(VI::unpackhi16(h[v], h[v]), 16);
            h[v] = VI::packs32(VI::add32(h_lo, step_lo), VI::add32(h_hi, step_hi));
            if (out != nullptr) {
                h[v].store(out + f * kHidden + v * 2 * kL);
            }
        }
    }
    for (int v = 0; v < kGateVecs; ++v) {
        h[v].store(state + v * 2 * kL);
    }
}

// ---------------------------------------------------------------- output head

constexpr int kHeadVecs = kHeadHidden / kL;                 // 8, 4 or 2
constexpr int kHeadFrames = VI::kSums / kHeadVecs > 0 ? VI::kSums / kHeadVecs : 1;  // 1 or 6

template <int NF>
EARSHOT_INLINE void head_raw(const EarshotWeights & w, const int16_t * h1, const int16_t * h2, int32_t * raw) {
    constexpr int kChains = kDpwChains<NF * kHeadVecs>;
    VI acc[NF][kChains][kHeadVecs] = {};
    // The 128 states are layer 1 then layer 2: 32 input pairs each.
    const int16_t * rows = w.head1_pairs.data();
    pair_products<NF, kHeadVecs>(h1, kHidden, kHidden / 2, rows, kHeadHidden * 2, acc);
    pair_products<NF, kHeadVecs>(h2, kHidden, kHidden / 2, rows + kHidden / 2 * kHeadHidden * 2, kHeadHidden * 2, acc);
    for (int i = 0; i < NF; ++i) {
        VI sum = VI::zero();
        for (int v = 0; v < kHeadVecs; ++v) {
            VI hidden = VI::load(w.head1_bias.data() + v * kL);
            for (int c = 0; c < kChains; ++c) {
                hidden = VI::add32(hidden, acc[i][c][v]);
            }
            hidden = VI::clamp_q15(VI::srai32(hidden, 7));
            sum = VI::dpw(sum, hidden, VI::load(w.head2_weight.data() + v * kL));
        }
        raw[i] = static_cast<int32_t>(static_cast<uint32_t>(VI::hsum32(sum)) + static_cast<uint32_t>(w.head2_bias));
    }
}

// Raw scores (logits, Q22) from the two layers' hidden states, [frames, 64] each.
inline void head(const EarshotWeights & w, const int16_t * h1, const int16_t * h2, int64_t frames, int32_t * raw) {
    int64_t f = 0;
    for (; f + kHeadFrames <= frames; f += kHeadFrames) {
        head_raw<kHeadFrames>(w, h1 + f * kHidden, h2 + f * kHidden, raw + f);
    }
    for (; f < frames; ++f) {
        head_raw<1>(w, h1 + f * kHidden, h2 + f * kHidden, raw + f);
    }
}
