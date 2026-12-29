/* Grouped int8 x int8 gemm (Q8_0-style) for int8 weights.
 *
 * out[i][j] = sum over groups g, in order, of fma((float)isum_g(i, j), w_scale * a_scale, .)
 * where isum_g is the exact int32 dot product of group g. Every variant below computes
 * exactly that, so they all give identical results.
 */
#include "ga_kernels.h"

#include <math.h>
#include <stdint.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__ARM_FEATURE_DOTPROD)
#define GA_DOT_TARGET
#else
#define GA_DOT_TARGET __attribute__((target("arch=armv8.2-a+dotprod")))
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define GA_MM_TARGET
#else
#define GA_MM_TARGET __attribute__((target("arch=armv8.6-a+i8mm")))
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#define QMAX 127.0f

/* Rows of A and columns (rows of B) per block; short blocks repeat their last row. */
#define BLOCK 4

/* One BLOCK x BLOCK block. b_scale: [groups][BLOCK] for these columns. */
typedef void (*block_fn)(const int8_t *const *a, const float *const *a_scale,
                         const int8_t *const *b, const float *b_scale, int k, int group,
                         float *out);

static void block_scalar(const int8_t *const *a, const float *const *a_scale,
                         const int8_t *const *b, const float *b_scale, int k, int group,
                         float *out)
{
    int groups = k / group;
    for (int i = 0; i < BLOCK; i++)
        for (int j = 0; j < BLOCK; j++) {
            float sum = 0.0f;
            for (int g = 0; g < groups; g++) {
                int32_t dot = 0;
                for (int p = g * group; p < (g + 1) * group; p++)
                    dot += (int32_t)a[i][p] * (int32_t)b[j][p];
                sum = fmaf((float)dot, b_scale[g * BLOCK + j] * a_scale[i][g], sum);
            }
            out[i * BLOCK + j] = sum;
        }
}

#if defined(__aarch64__)

#define COLS4(X) X(0) X(1) X(2) X(3)
#define ROWS4(X, j) X(0, j) X(1, j) X(2, j) X(3, j)
#define ZERO(i, j) int32x4_t p##i##j = vdupq_n_s32(0);
#define ZERO_COL(j) ROWS4(ZERO, j)

/* Per row: fold the 4 column partials into one int32 vector over columns, then
 * f_i += (float)sums * (w_scale[cols] * a_scale[i]). */
#define FOLD(i)                                                                         \
    f##i = vfmaq_f32(f##i,                                                              \
                     vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p##i##0, p##i##1),             \
                                              vpaddq_s32(p##i##2, p##i##3))),           \
                     vmulq_n_f32(w4, a_scale[i][g]));
#define GROUP_END                                                                       \
    {                                                                                   \
        float32x4_t w4 = vld1q_f32(b_scale + g * BLOCK);                                \
        FOLD(0) FOLD(1) FOLD(2) FOLD(3)                                                 \
    }
#define STORE                                                                           \
    vst1q_f32(out, f0);                                                                 \
    vst1q_f32(out + 4, f1);                                                             \
    vst1q_f32(out + 8, f2);                                                             \
    vst1q_f32(out + 12, f3);

#define SDOT(i, j) p##i##j = vdotq_s32(p##i##j, x##i, y);
#define SDOT_COL(j)                                                                     \
    {                                                                                   \
        int8x16_t y = vld1q_s8(b[j] + p);                                               \
        ROWS4(SDOT, j)                                                                  \
    }

/* ARMv8.2 dotprod: 16 int8 products into 4 int32 lanes per instruction. */
GA_DOT_TARGET static void block_sdot(const int8_t *const *a, const float *const *a_scale,
                                     const int8_t *const *b, const float *b_scale, int k,
                                     int group, float *out)
{
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    for (int g = 0; g < k / group; g++) {
        COLS4(ZERO_COL)
        for (int p = g * group; p < (g + 1) * group; p += 16) {
            int8x16_t x0 = vld1q_s8(a[0] + p), x1 = vld1q_s8(a[1] + p);
            int8x16_t x2 = vld1q_s8(a[2] + p), x3 = vld1q_s8(a[3] + p);
            COLS4(SDOT_COL)
        }
        GROUP_END
    }
    STORE
}

#define MULL(i, j)                                                                      \
    p##i##j = vpadalq_s16(p##i##j, vmull_s8(vget_low_s8(x##i), vget_low_s8(y)));       \
    p##i##j = vpadalq_s16(p##i##j, vmull_high_s8(x##i, y));
#define MULL_COL(j)                                                                     \
    {                                                                                   \
        int8x16_t y = vld1q_s8(b[j] + p);                                               \
        ROWS4(MULL, j)                                                                  \
    }

/* Baseline NEON: widening multiplies, pairwise-accumulated (same exact sums). */
static void block_neon(const int8_t *const *a, const float *const *a_scale,
                       const int8_t *const *b, const float *b_scale, int k, int group,
                       float *out)
{
    float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
    for (int g = 0; g < k / group; g++) {
        COLS4(ZERO_COL)
        for (int p = g * group; p < (g + 1) * group; p += 16) {
            int8x16_t x0 = vld1q_s8(a[0] + p), x1 = vld1q_s8(a[1] + p);
            int8x16_t x2 = vld1q_s8(a[2] + p), x3 = vld1q_s8(a[3] + p);
            COLS4(MULL_COL)
        }
        GROUP_END
    }
    STORE
}

/* i8mm operands: row pairs interleaved in 8-byte chunks, [r0 p..p+7 | r1 p..p+7]. One
 * smmla multiplies a 2x8 A tile by a 2x8 B tile into a 2x2 int32 tile
 * [r0c0, r0c1, r1c0, r1c1]: 32 int8 products per instruction. */
/* From this group size on, two accumulator sets per tile hide smmla latency (integer
 * sums, so splitting them is exact). Shorter groups are faster with one set. */
#ifndef GA_MM_TWIN_GROUP
#define GA_MM_TWIN_GROUP 64
#endif
#define MM_FOLD(f, t, xs, ws) f = vfmaq_f32(f, vcvtq_f32_s32(t), vmulq_f32(xs, ws));

/* a[0], a[1]: row pairs (rows 0-1, 2-3); b[0], b[1]: column pairs (0-1, 2-3). */
GA_MM_TARGET static void block_mm(const int8_t *const *a, const float *const *a_scale,
                                  const int8_t *const *b, const float *b_scale, int k,
                                  int group, float *out)
{
    float32x4_t f00 = vdupq_n_f32(0.0f), f01 = f00, f10 = f00, f11 = f00;
    for (int g = 0; g < k / group; g++) {
        int32x4_t t00 = vdupq_n_s32(0), t01 = t00, t10 = t00, t11 = t00;
        int32x4_t u00 = t00, u01 = t00, u10 = t00, u11 = t00;
        int twin = group >= GA_MM_TWIN_GROUP;
        for (int p = 2 * g * group; !twin && p < 2 * (g + 1) * group; p += 16) {
            int8x16_t a0 = vld1q_s8(a[0] + p), a1 = vld1q_s8(a[1] + p);
            int8x16_t b0 = vld1q_s8(b[0] + p), b1 = vld1q_s8(b[1] + p);
            t00 = vmmlaq_s32(t00, a0, b0);
            t01 = vmmlaq_s32(t01, a0, b1);
            t10 = vmmlaq_s32(t10, a1, b0);
            t11 = vmmlaq_s32(t11, a1, b1);
        }
        for (int p = 2 * g * group; twin && p < 2 * (g + 1) * group; p += 32) {
            int8x16_t a0 = vld1q_s8(a[0] + p), a1 = vld1q_s8(a[1] + p);
            int8x16_t b0 = vld1q_s8(b[0] + p), b1 = vld1q_s8(b[1] + p);
            int8x16_t c0 = vld1q_s8(a[0] + p + 16), c1 = vld1q_s8(a[1] + p + 16);
            int8x16_t d0 = vld1q_s8(b[0] + p + 16), d1 = vld1q_s8(b[1] + p + 16);
            t00 = vmmlaq_s32(t00, a0, b0);
            t01 = vmmlaq_s32(t01, a0, b1);
            t10 = vmmlaq_s32(t10, a1, b0);
            t11 = vmmlaq_s32(t11, a1, b1);
            u00 = vmmlaq_s32(u00, c0, d0);
            u01 = vmmlaq_s32(u01, c0, d1);
            u10 = vmmlaq_s32(u10, c1, d0);
            u11 = vmmlaq_s32(u11, c1, d1);
        }
        t00 = vaddq_s32(t00, u00);
        t01 = vaddq_s32(t01, u01);
        t10 = vaddq_s32(t10, u10);
        t11 = vaddq_s32(t11, u11);
        {
            float32x4_t w4 = vld1q_f32(b_scale + g * BLOCK);
            float32x4_t w01 = vcombine_f32(vget_low_f32(w4), vget_low_f32(w4));
            float32x4_t w23 = vcombine_f32(vget_high_f32(w4), vget_high_f32(w4));
            float32x4_t x01 = vcombine_f32(vdup_n_f32(a_scale[0][g]), vdup_n_f32(a_scale[1][g]));
            float32x4_t x23 = vcombine_f32(vdup_n_f32(a_scale[2][g]), vdup_n_f32(a_scale[3][g]));
            MM_FOLD(f00, t00, x01, w01)
            MM_FOLD(f01, t01, x01, w23)
            MM_FOLD(f10, t10, x23, w01)
            MM_FOLD(f11, t11, x23, w23)
        }
    }
    vst1q_f32(out, vcombine_f32(vget_low_f32(f00), vget_low_f32(f01)));
    vst1q_f32(out + 4, vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)));
    vst1q_f32(out + 8, vcombine_f32(vget_low_f32(f10), vget_low_f32(f11)));
    vst1q_f32(out + 12, vcombine_f32(vget_high_f32(f10), vget_high_f32(f11)));
}

#define MM_PAIR_STORE(f0, f1, dst)                                                      \
    vst1q_f32(dst, vcombine_f32(vget_low_f32(f0), vget_low_f32(f1)));                   \
    vst1q_f32(dst + 4, vcombine_f32(vget_high_f32(f0), vget_high_f32(f1)));
#define MM_X(r) vcombine_f32(vdup_n_f32(a_scale[2 * (r)][g]), vdup_n_f32(a_scale[2 * (r) + 1][g]))

/* 8 rows (4 pairs) x 4 columns (2 pairs): 6 loads per 8 smmla instead of 4 per 4. */
GA_MM_TARGET static void block_mm8(const int8_t *const *a, const float *const *a_scale,
                                   const int8_t *const *b, const float *b_scale, int k,
                                   int group, float *out)
{
    float32x4_t f00 = vdupq_n_f32(0.0f), f01 = f00, f10 = f00, f11 = f00;
    float32x4_t f20 = f00, f21 = f00, f30 = f00, f31 = f00;
    for (int g = 0; g < k / group; g++) {
        int32x4_t t00 = vdupq_n_s32(0), t01 = t00, t10 = t00, t11 = t00;
        int32x4_t t20 = t00, t21 = t00, t30 = t00, t31 = t00;
        int32x4_t u00 = t00, u01 = t00, u10 = t00, u11 = t00;
        int32x4_t u20 = t00, u21 = t00, u30 = t00, u31 = t00;
        int twin = group >= GA_MM_TWIN_GROUP;
        for (int p = 2 * g * group; !twin && p < 2 * (g + 1) * group; p += 16) {
            int8x16_t b0 = vld1q_s8(b[0] + p), b1 = vld1q_s8(b[1] + p);
            int8x16_t a0 = vld1q_s8(a[0] + p), a1 = vld1q_s8(a[1] + p);
            int8x16_t a2 = vld1q_s8(a[2] + p), a3 = vld1q_s8(a[3] + p);
            t00 = vmmlaq_s32(t00, a0, b0);
            t01 = vmmlaq_s32(t01, a0, b1);
            t10 = vmmlaq_s32(t10, a1, b0);
            t11 = vmmlaq_s32(t11, a1, b1);
            t20 = vmmlaq_s32(t20, a2, b0);
            t21 = vmmlaq_s32(t21, a2, b1);
            t30 = vmmlaq_s32(t30, a3, b0);
            t31 = vmmlaq_s32(t31, a3, b1);
        }
        for (int p = 2 * g * group; twin && p < 2 * (g + 1) * group; p += 32) {
            int8x16_t b0 = vld1q_s8(b[0] + p), b1 = vld1q_s8(b[1] + p);
            int8x16_t a0 = vld1q_s8(a[0] + p), a1 = vld1q_s8(a[1] + p);
            int8x16_t a2 = vld1q_s8(a[2] + p), a3 = vld1q_s8(a[3] + p);
            t00 = vmmlaq_s32(t00, a0, b0);
            t01 = vmmlaq_s32(t01, a0, b1);
            t10 = vmmlaq_s32(t10, a1, b0);
            t11 = vmmlaq_s32(t11, a1, b1);
            t20 = vmmlaq_s32(t20, a2, b0);
            t21 = vmmlaq_s32(t21, a2, b1);
            t30 = vmmlaq_s32(t30, a3, b0);
            t31 = vmmlaq_s32(t31, a3, b1);
            b0 = vld1q_s8(b[0] + p + 16);
            b1 = vld1q_s8(b[1] + p + 16);
            a0 = vld1q_s8(a[0] + p + 16);
            a1 = vld1q_s8(a[1] + p + 16);
            a2 = vld1q_s8(a[2] + p + 16);
            a3 = vld1q_s8(a[3] + p + 16);
            u00 = vmmlaq_s32(u00, a0, b0);
            u01 = vmmlaq_s32(u01, a0, b1);
            u10 = vmmlaq_s32(u10, a1, b0);
            u11 = vmmlaq_s32(u11, a1, b1);
            u20 = vmmlaq_s32(u20, a2, b0);
            u21 = vmmlaq_s32(u21, a2, b1);
            u30 = vmmlaq_s32(u30, a3, b0);
            u31 = vmmlaq_s32(u31, a3, b1);
        }
        t00 = vaddq_s32(t00, u00);
        t01 = vaddq_s32(t01, u01);
        t10 = vaddq_s32(t10, u10);
        t11 = vaddq_s32(t11, u11);
        t20 = vaddq_s32(t20, u20);
        t21 = vaddq_s32(t21, u21);
        t30 = vaddq_s32(t30, u30);
        t31 = vaddq_s32(t31, u31);
        {
            float32x4_t w4 = vld1q_f32(b_scale + g * BLOCK);
            float32x4_t w01 = vcombine_f32(vget_low_f32(w4), vget_low_f32(w4));
            float32x4_t w23 = vcombine_f32(vget_high_f32(w4), vget_high_f32(w4));
            float32x4_t x0 = MM_X(0), x1 = MM_X(1), x2 = MM_X(2), x3 = MM_X(3);
            MM_FOLD(f00, t00, x0, w01)
            MM_FOLD(f01, t01, x0, w23)
            MM_FOLD(f10, t10, x1, w01)
            MM_FOLD(f11, t11, x1, w23)
            MM_FOLD(f20, t20, x2, w01)
            MM_FOLD(f21, t21, x2, w23)
            MM_FOLD(f30, t30, x3, w01)
            MM_FOLD(f31, t31, x3, w23)
        }
    }
    MM_PAIR_STORE(f00, f01, out)
    MM_PAIR_STORE(f10, f11, out + 8)
    MM_PAIR_STORE(f20, f21, out + 16)
    MM_PAIR_STORE(f30, f31, out + 24)
}

static int has_i8mm(void)
{
#if defined(GA_NO_I8MM)
    return 0;
#elif defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#elif defined(__APPLE__)
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &size, NULL, 0) == 0 && value;
#elif defined(__linux__) && defined(HWCAP2_I8MM)
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#else
    return 0;
#endif
}

static int has_dotprod(void)
{
#if defined(GA_NO_DOTPROD)
    return 0;
#elif defined(__ARM_FEATURE_DOTPROD)
    return 1;
#elif defined(__linux__) && defined(HWCAP_ASIMDDP)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    return 0;
#endif
}

/* Operands in the i8mm pair layout (weights packed at load, activations at quantize). */
static int use_pairs(int group)
{
    static int cached = -1;
    if (cached < 0)
        cached = has_i8mm();
    return cached && group % 16 == 0;
}

static block_fn pick_block(int group)
{
    if (group % 16)
        return block_scalar;
    if (use_pairs(group))
        return block_mm;
    return has_dotprod() ? block_sdot : block_neon;
}

static const char *block_name(void)
{
    return use_pairs(16) ? "i8mm" : has_dotprod() ? "sdot" : "neon";
}

static void quantize_span(const float *x, int k, float inv, int8_t *q)
{
    float32x4_t scale = vdupq_n_f32(inv);
    int p = 0;
    for (; p + 8 <= k; p += 8) {
        int32x4_t lo = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + p), scale));
        int32x4_t hi = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + p + 4), scale));
        vst1_s8(q + p, vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi))));
    }
    for (; p < k; p++)
        q[p] = (int8_t)lrintf(x[p] * inv);
}

static float span_peak(const float *x, int k)
{
    float32x4_t peak = vdupq_n_f32(0.0f);
    float result;
    int p = 0;
    for (; p + 4 <= k; p += 4)
        peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(x + p)));
    result = vmaxvq_f32(peak);
    for (; p < k; p++)
        result = fabsf(x[p]) > result ? fabsf(x[p]) : result;
    return result;
}

#else

#if defined(__AVX2__)
static int32_t hsum(__m256i v)
{
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}

/* AVX2: sign-extend to int16, madd pairs into int32 (same exact sums). */
static void block_avx2(const int8_t *const *a, const float *const *a_scale,
                       const int8_t *const *b, const float *b_scale, int k, int group,
                       float *out)
{
    for (int i = 0; i < BLOCK * BLOCK; i++)
        out[i] = 0.0f;
    for (int g = 0; g < k / group; g++) {
        __m256i acc[BLOCK * BLOCK];
        for (int i = 0; i < BLOCK * BLOCK; i++)
            acc[i] = _mm256_setzero_si256();
        for (int p = g * group; p < (g + 1) * group; p += 16) {
            __m256i x[BLOCK];
            for (int i = 0; i < BLOCK; i++)
                x[i] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a[i] + p)));
            for (int j = 0; j < BLOCK; j++) {
                __m256i y = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b[j] + p)));
                for (int i = 0; i < BLOCK; i++)
                    acc[i * BLOCK + j] =
                        _mm256_add_epi32(acc[i * BLOCK + j], _mm256_madd_epi16(x[i], y));
            }
        }
        for (int i = 0; i < BLOCK; i++)
            for (int j = 0; j < BLOCK; j++)
                out[i * BLOCK + j] = fmaf((float)hsum(acc[i * BLOCK + j]),
                                          b_scale[g * BLOCK + j] * a_scale[i][g],
                                          out[i * BLOCK + j]);
    }
}
#endif

#if defined(__wasm_simd128__)
/* [sum a, sum b, sum c, sum d] (exact int32 adds). */
static v128_t hsum4(v128_t a, v128_t b, v128_t c, v128_t d)
{
    v128_t ab = wasm_i32x4_add(wasm_i32x4_shuffle(a, b, 0, 2, 4, 6),
                               wasm_i32x4_shuffle(a, b, 1, 3, 5, 7));
    v128_t cd = wasm_i32x4_add(wasm_i32x4_shuffle(c, d, 0, 2, 4, 6),
                               wasm_i32x4_shuffle(c, d, 1, 3, 5, 7));
    return wasm_i32x4_add(wasm_i32x4_shuffle(ab, cd, 0, 2, 4, 6),
                          wasm_i32x4_shuffle(ab, cd, 1, 3, 5, 7));
}

/* WebAssembly SIMD: sign-extend to int16, dot pairs into int32 (same exact sums). The
 * per-group scale is applied unfused (no fma in simd128). */
static void block_wasm(const int8_t *const *a, const float *const *a_scale,
                       const int8_t *const *b, const float *b_scale, int k, int group,
                       float *out)
{
    v128_t f[BLOCK];
    for (int i = 0; i < BLOCK; i++)
        f[i] = wasm_f32x4_splat(0.0f);
    for (int g = 0; g < k / group; g++) {
        v128_t acc[BLOCK * BLOCK];
        v128_t w4 = wasm_v128_load(b_scale + g * BLOCK);
        for (int i = 0; i < BLOCK * BLOCK; i++)
            acc[i] = wasm_i32x4_splat(0);
        for (int p = g * group; p < (g + 1) * group; p += 16) {
            v128_t lo[BLOCK], hi[BLOCK];
            for (int i = 0; i < BLOCK; i++) {
                v128_t x = wasm_v128_load(a[i] + p);
                lo[i] = wasm_i16x8_extend_low_i8x16(x);
                hi[i] = wasm_i16x8_extend_high_i8x16(x);
            }
            for (int j = 0; j < BLOCK; j++) {
                v128_t y = wasm_v128_load(b[j] + p);
                v128_t ylo = wasm_i16x8_extend_low_i8x16(y);
                v128_t yhi = wasm_i16x8_extend_high_i8x16(y);
                for (int i = 0; i < BLOCK; i++)
                    acc[i * BLOCK + j] = wasm_i32x4_add(
                        acc[i * BLOCK + j],
                        wasm_i32x4_add(wasm_i32x4_dot_i16x8(lo[i], ylo),
                                       wasm_i32x4_dot_i16x8(hi[i], yhi)));
            }
        }
        for (int i = 0; i < BLOCK; i++) {
            v128_t sums = hsum4(acc[i * BLOCK], acc[i * BLOCK + 1], acc[i * BLOCK + 2],
                                acc[i * BLOCK + 3]);
            v128_t scale = wasm_f32x4_mul(w4, wasm_f32x4_splat(a_scale[i][g]));
            f[i] = wasm_f32x4_add(f[i], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(sums), scale));
        }
    }
    for (int i = 0; i < BLOCK; i++)
        wasm_v128_store(out + i * BLOCK, f[i]);
}
#endif

static int use_pairs(int group)
{
    (void)group;
    return 0;
}

static block_fn pick_block(int group)
{
#if defined(__AVX2__)
    if (group % 16 == 0)
        return block_avx2;
#elif defined(__wasm_simd128__)
    if (group % 16 == 0)
        return block_wasm;
#endif
    (void)group;
    return block_scalar;
}

static const char *block_name(void)
{
#if defined(__AVX2__)
    return "avx2";
#elif defined(__wasm_simd128__)
    return "wasm";
#else
    return "scalar";
#endif
}

static void quantize_span(const float *x, int k, float inv, int8_t *q)
{
    for (int p = 0; p < k; p++)
        q[p] = (int8_t)lrintf(x[p] * inv);
}

static float span_peak(const float *x, int k)
{
    float result = 0.0f;
    for (int p = 0; p < k; p++)
        result = fabsf(x[p]) > result ? fabsf(x[p]) : result;
    return result;
}

#endif

/* Row r's half of its pair: 8-byte chunks at stride 16 (pair layout). */
static void scatter_pair(const int8_t *row, int k, int8_t *pair_half)
{
    for (int c = 0; c < k; c += 8)
        for (int t = 0; t < 8; t++)
            pair_half[2 * c + t] = row[c + t];
}

/* Row-major q, or the pair layout (odd last row paired with itself) when use_pairs(). */
static void quantize_rows(const float *x, int rows, int k, int ldx, int group, int8_t *q,
                          float *scale, int total_rows)
{
    int groups = k / group, pairs = use_pairs(group);
    int8_t staging[GA_I8_MAX_K];
    for (int r = 0; r < rows; r++) {
        int8_t *dst = pairs ? staging : q + (long)r * k;
        for (int g = 0; g < groups; g++) {
            const float *span = x + (long)r * ldx + (long)g * group;
            float peak = span_peak(span, group);
            scale[(long)r * groups + g] = peak > 0.0f ? peak / QMAX : 1.0f;
            quantize_span(span, group, peak > 0.0f ? QMAX / peak : 0.0f, dst + (long)g * group);
        }
        if (pairs) {
            int8_t *pair = q + (long)(r & ~1) * k;
            scatter_pair(staging, k, pair + (r & 1) * 8);
            if (r == total_rows - 1 && !(r & 1))
                scatter_pair(staging, k, pair + 8);
        }
    }
}

/* Weights [n, k] -> pair layout [ceil(n / 2)][k / 8][2][8] (odd last row repeated). */
static void pack_pairs(const int8_t *w, int n, int k, int8_t *out)
{
    for (int r = 0; r < n + (n & 1); r++)
        scatter_pair(w + (long)(r < n ? r : n - 1) * k, k, out + (long)(r & ~1) * k + (r & 1) * 8);
}

static void interleave_scales(const float *scale, int n, int groups, float *out)
{
    for (int jb = 0; jb * BLOCK < n; jb++)
        for (int g = 0; g < groups; g++)
            for (int s = 0; s < BLOCK; s++) {
                int col = jb * BLOCK + s < n ? jb * BLOCK + s : n - 1;
                out[((long)jb * groups + g) * BLOCK + s] = scale[(long)col * groups + g];
            }
}

static void gemm_i8(int m, int n, int k, int group, const int8_t *a, int lda,
                    const float *a_scale, const int8_t *b, int ldb, const float *b_scale,
                    float *c, int ldc)
{
    block_fn block = pick_block(group);
    int groups = k / group, pairs = use_pairs(group);
    float out[2 * BLOCK * BLOCK];
    for (int j = 0; j < n; j += BLOCK) {
        int cols = n - j < BLOCK ? n - j : BLOCK;
        const float *scales = b_scale + (long)(j / BLOCK) * groups * BLOCK;
        const int8_t *b_rows[BLOCK];
        for (int s = 0; s < BLOCK; s++)
            b_rows[s] = pairs ? b + (long)(j + (s == 1 && cols > 2 ? 2 : 0)) * ldb
                              : b + (long)(j + (s < cols ? s : cols - 1)) * ldb;
        int i = 0;
#if defined(__aarch64__)
        for (; pairs && i + 2 * BLOCK <= m; i += 2 * BLOCK) {
            const int8_t *a_pairs[BLOCK];
            const float *a_scales[2 * BLOCK];
            for (int r = 0; r < BLOCK; r++)
                a_pairs[r] = a + (long)(i + 2 * r) * lda;
            for (int r = 0; r < 2 * BLOCK; r++)
                a_scales[r] = a_scale + (long)(i + r) * groups;
            block_mm8(a_pairs, a_scales, b_rows, scales, k, group, out);
            for (int r = 0; r < 2 * BLOCK; r++)
                for (int s = 0; s < cols; s++)
                    c[(long)(i + r) * ldc + j + s] = out[r * BLOCK + s];
        }
#endif
        for (; i < m; i += BLOCK) {
            int rows = m - i < BLOCK ? m - i : BLOCK;
            const int8_t *a_rows[BLOCK];
            const float *a_scales[BLOCK];
            for (int r = 0; r < BLOCK; r++) {
                int row = i + (r < rows ? r : rows - 1);
                a_rows[r] = pairs ? a + (long)(i + (r == 1 && rows > 2 ? 2 : 0)) * lda
                                  : a + (long)row * lda;
                a_scales[r] = a_scale + (long)row * groups;
            }
            block(a_rows, a_scales, b_rows, scales, k, group, out);
            for (int r = 0; r < rows; r++)
                for (int s = 0; s < cols; s++)
                    c[(long)(i + r) * ldc + j + s] = out[r * BLOCK + s];
        }
    }
}

void ga_kernel_quantize_rows(const float *x, int rows, int k, int ldx, int group, int8_t *q,
                             float *scale, int total_rows)
{
    quantize_rows(x, rows, k, ldx, group, q, scale, total_rows);
}

int ga_kernel_i8_pairs(int group)
{
    return use_pairs(group);
}

void ga_kernel_i8_pack_weights(const int8_t *w, int n, int k, int8_t *out)
{
    pack_pairs(w, n, k, out);
}

void ga_kernel_i8_interleave_scales(const float *scale, int n, int groups, float *out)
{
    interleave_scales(scale, n, groups, out);
}

void ga_kernel_gemm_i8(int m, int n, int k, int group, const int8_t *a, int lda,
                       const float *a_scale, const int8_t *b, int ldb, const float *b_scale,
                       float *c, int ldc)
{
    gemm_i8(m, n, k, group, a, lda, a_scale, b, ldb, b_scale, c, ldc);
}

const char *ga_kernel_i8_name(void)
{
    return block_name();
}
