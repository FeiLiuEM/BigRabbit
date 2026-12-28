// The ggml-base symbols and lookup tables that the vendored ggml-cpu quant kernels reference, and the row kernel of each weight type.

#include "cpu_kernels.h"

#include "ggml-impl.h"
#include "ggml-cpu/ggml-cpu-impl.h"
#include "ggml-cpu/quants.h"
#include "ggml-cpu/simd-mappings.h"
#include "ggml-cpu/vec.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float ggml_table_f32_f16[1 << 16];
float ggml_table_f32_e8m0_half[1 << 8];
float ggml_table_f32_ue4m3[1 << 8];

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "ggml: %s:%d: ", file, line);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
    fflush(stderr);
    abort();
}

struct type_info {
    const char * name;
    int64_t blck_size;
    size_t type_size;
};

static const struct type_info k_types[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {"f32", 1, sizeof(float)},
    [GGML_TYPE_F16] = {"f16", 1, sizeof(ggml_fp16_t)},
    [GGML_TYPE_BF16] = {"bf16", 1, sizeof(ggml_bf16_t)},
    [GGML_TYPE_Q1_0] = {"q1_0", QK1_0, sizeof(block_q1_0)},
    [GGML_TYPE_Q2_0] = {"q2_0", QK2_0, sizeof(block_q2_0)},
    [GGML_TYPE_Q4_0] = {"q4_0", QK4_0, sizeof(block_q4_0)},
    [GGML_TYPE_Q4_1] = {"q4_1", QK4_1, sizeof(block_q4_1)},
    [GGML_TYPE_Q5_0] = {"q5_0", QK5_0, sizeof(block_q5_0)},
    [GGML_TYPE_Q5_1] = {"q5_1", QK5_1, sizeof(block_q5_1)},
    [GGML_TYPE_Q8_0] = {"q8_0", QK8_0, sizeof(block_q8_0)},
    [GGML_TYPE_Q8_1] = {"q8_1", QK8_1, sizeof(block_q8_1)},
    [GGML_TYPE_MXFP4] = {"mxfp4", QK_MXFP4, sizeof(block_mxfp4)},
    [GGML_TYPE_NVFP4] = {"nvfp4", QK_NVFP4, sizeof(block_nvfp4)},
    [GGML_TYPE_Q2_K] = {"q2_K", QK_K, sizeof(block_q2_K)},
    [GGML_TYPE_Q3_K] = {"q3_K", QK_K, sizeof(block_q3_K)},
    [GGML_TYPE_Q4_K] = {"q4_K", QK_K, sizeof(block_q4_K)},
    [GGML_TYPE_Q5_K] = {"q5_K", QK_K, sizeof(block_q5_K)},
    [GGML_TYPE_Q6_K] = {"q6_K", QK_K, sizeof(block_q6_K)},
    [GGML_TYPE_Q8_K] = {"q8_K", QK_K, sizeof(block_q8_K)},
    [GGML_TYPE_TQ1_0] = {"tq1_0", QK_K, sizeof(block_tq1_0)},
    [GGML_TYPE_TQ2_0] = {"tq2_0", QK_K, sizeof(block_tq2_0)},
    [GGML_TYPE_IQ2_XXS] = {"iq2_xxs", QK_K, sizeof(block_iq2_xxs)},
    [GGML_TYPE_IQ2_XS] = {"iq2_xs", QK_K, sizeof(block_iq2_xs)},
    [GGML_TYPE_IQ2_S] = {"iq2_s", QK_K, sizeof(block_iq2_s)},
    [GGML_TYPE_IQ3_XXS] = {"iq3_xxs", QK_K, sizeof(block_iq3_xxs)},
    [GGML_TYPE_IQ3_S] = {"iq3_s", QK_K, sizeof(block_iq3_s)},
    [GGML_TYPE_IQ1_S] = {"iq1_s", QK_K, sizeof(block_iq1_s)},
    [GGML_TYPE_IQ1_M] = {"iq1_m", QK_K, sizeof(block_iq1_m)},
    [GGML_TYPE_IQ4_NL] = {"iq4_nl", QK4_NL, sizeof(block_iq4_nl)},
    [GGML_TYPE_IQ4_XS] = {"iq4_xs", QK_K, sizeof(block_iq4_xs)},
};

static int known_type(int type) { return type >= 0 && type < GGML_TYPE_COUNT && k_types[type].name != NULL; }

int64_t ggml_blck_size(enum ggml_type type) { return k_types[type].blck_size; }

size_t ggml_type_size(enum ggml_type type) { return k_types[type].type_size; }

size_t ggml_row_size(enum ggml_type type, int64_t ne) { return k_types[type].type_size * ne / k_types[type].blck_size; }

const char * ggml_type_name(enum ggml_type type) { return known_type(type) ? k_types[type].name : "unknown"; }

const char * br_ggml_type_name(int type) { return ggml_type_name((enum ggml_type) type); }

struct dot_info {
    br_ggml_vec_dot_t vec_dot;
    int act_type;
};

// The weight types of type_traits_cpu in ggml-cpu.c, with their vec_dot and vec_dot_type.
static const struct dot_info k_dots[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {(br_ggml_vec_dot_t) ggml_vec_dot_f32, GGML_TYPE_F32},
    [GGML_TYPE_F16] = {(br_ggml_vec_dot_t) ggml_vec_dot_f16, GGML_TYPE_F16},
    [GGML_TYPE_BF16] = {(br_ggml_vec_dot_t) ggml_vec_dot_bf16, GGML_TYPE_BF16},
    [GGML_TYPE_Q1_0] = {ggml_vec_dot_q1_0_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_Q2_0] = {ggml_vec_dot_q2_0_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_Q4_0] = {ggml_vec_dot_q4_0_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_Q4_1] = {ggml_vec_dot_q4_1_q8_1, GGML_TYPE_Q8_1},
    [GGML_TYPE_Q5_0] = {ggml_vec_dot_q5_0_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_Q5_1] = {ggml_vec_dot_q5_1_q8_1, GGML_TYPE_Q8_1},
    [GGML_TYPE_Q8_0] = {ggml_vec_dot_q8_0_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_MXFP4] = {ggml_vec_dot_mxfp4_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_NVFP4] = {ggml_vec_dot_nvfp4_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_Q2_K] = {ggml_vec_dot_q2_K_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_Q3_K] = {ggml_vec_dot_q3_K_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_Q4_K] = {ggml_vec_dot_q4_K_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_Q5_K] = {ggml_vec_dot_q5_K_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_Q6_K] = {ggml_vec_dot_q6_K_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_TQ1_0] = {ggml_vec_dot_tq1_0_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_TQ2_0] = {ggml_vec_dot_tq2_0_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ2_XXS] = {ggml_vec_dot_iq2_xxs_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ2_XS] = {ggml_vec_dot_iq2_xs_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ2_S] = {ggml_vec_dot_iq2_s_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ3_XXS] = {ggml_vec_dot_iq3_xxs_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ3_S] = {ggml_vec_dot_iq3_s_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ1_S] = {ggml_vec_dot_iq1_s_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ1_M] = {ggml_vec_dot_iq1_m_q8_K, GGML_TYPE_Q8_K},
    [GGML_TYPE_IQ4_NL] = {ggml_vec_dot_iq4_nl_q8_0, GGML_TYPE_Q8_0},
    [GGML_TYPE_IQ4_XS] = {ggml_vec_dot_iq4_xs_q8_K, GGML_TYPE_Q8_K},
};

static void fp32_to_fp32_row(const float * x, void * y, int64_t k) { memcpy(y, x, (size_t) k * sizeof(float)); }

static void fp32_to_fp16_row(const float * x, void * y, int64_t k) {
    ggml_fp16_t * out = y;
    for (int64_t i = 0; i < k; ++i) {
        out[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

static void fp32_to_bf16_row(const float * x, void * y, int64_t k) {
    ggml_bf16_t * out = y;
    for (int64_t i = 0; i < k; ++i) {
        out[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

// quantize_row_q8_K with the same bits: ggml's is scalar code, and the only one, while the compiler vectorizes these loops.
static void fp32_to_q8_K_row(const float * restrict x, void * restrict y, int64_t k) {
    block_q8_K * restrict out = y;
    for (; k > 0; k -= QK_K, x += QK_K, ++out) {
        int32_t size[QK_K], peak = 0;  // without their sign bit, floats order like integers
        memcpy(size, x, sizeof(size));
        for (int j = 0; j < QK_K; ++j) {
            size[j] &= INT32_MAX;
            peak = MAX(peak, size[j]);
        }
        if (peak == 0) {
            memset(out, 0, sizeof(*out));
            continue;
        }
        int first = 0;
        while (size[first] != peak) {
            ++first;
        }
        const float iscale = -127.f / x[first];
        out->d = 1 / iscale;
        for (int j = 0; j < QK_K; ++j) {
            const float scaled = iscale * x[j];  // a statement of its own: ggml rounds the product, and Clang fuses it with the sum in one expression
            const float rounded = scaled + 12582912.f;  // 1.5 * 2^23 leaves the integer in the low bits
            int32_t bits;
            memcpy(&bits, &rounded, sizeof(bits));
            out->qs[j] = (int8_t) bits;
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) {
                sum += out->qs[16 * j + i];
            }
            out->bsums[j] = sum;
        }
    }
}

#ifdef __AVX2__
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

// ggml_vec_dot_q4_K_q8_K for several activation rows: unpacks the weights once and adds in its order, for the same bits.
static inline __attribute__((always_inline)) void q4_K_dot_rows(int n, int rows, float * s, const void * vx, const void * const * vy) {
    const block_q4_K * x = vx;
    const block_q8_K * const * y = (const block_q8_K * const *) vy;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[BR_GGML_DOT_ROWS];
    __m128 acc_mins[BR_GGML_DOT_ROWS];
#pragma GCC unroll 8
    for (int m = 0; m < rows; ++m) {
        acc[m] = _mm256_setzero_ps();
        acc_mins[m] = _mm_setzero_ps();
    }
    for (int i = 0; i < n / QK_K; ++i) {
        uint32_t u[3];  // 8 scales and 8 mins of 6 bits
        memcpy(u, x[i].scales, sizeof(u));
        const __m128i bytes = _mm_set_epi32(((u[2] >> 4) & 0x0f0f0f0f) | ((u[1] >> 2) & 0x30303030), u[1] & 0x3f3f3f3f,
                                            (u[2] & 0x0f0f0f0f) | ((u[0] >> 2) & 0x30303030), u[0] & 0x3f3f3f3f);
        const __m256i scales = _mm256_broadcastsi128_si256(_mm_cvtepu8_epi16(bytes));
        const __m128i mins = _mm_unpackhi_epi8(bytes, _mm_setzero_si128());
        __m256i sum[BR_GGML_DOT_ROWS];
#pragma GCC unroll 8
        for (int m = 0; m < rows; ++m) {
            sum[m] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 4; ++j) {
            const __m256i q4 = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32 * j));
            const __m256i lo = _mm256_and_si256(q4, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q4, 4), m4);
            const __m256i scale_lo = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + 0x0404 * j));  // the word 2j everywhere
            const __m256i scale_hi = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0302 + 0x0404 * j));
#pragma GCC unroll 8
            for (int m = 0; m < rows; ++m) {
                const __m256i * q8 = (const __m256i *) (y[m][i].qs + 64 * j);
                const __m256i sum_lo = _mm256_madd_epi16(scale_lo, _mm256_maddubs_epi16(lo, _mm256_loadu_si256(q8)));
                const __m256i sum_hi = _mm256_madd_epi16(scale_hi, _mm256_maddubs_epi16(hi, _mm256_loadu_si256(q8 + 1)));
                sum[m] = _mm256_add_epi32(sum[m], _mm256_add_epi32(sum_lo, sum_hi));
            }
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d), dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin);
#pragma GCC unroll 8
        for (int m = 0; m < rows; ++m) {
            const __m256i bsums = _mm256_loadu_si256((const __m256i *) y[m][i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(bsums), _mm256_extracti128_si256(bsums, 1));
            acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(y[m][i].d * d), _mm256_cvtepi32_ps(sum[m]), acc[m]);
            acc_mins[m] = _mm_fmadd_ps(_mm_set1_ps(-y[m][i].d * dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), acc_mins[m]);
        }
    }
#pragma GCC unroll 8
    for (int m = 0; m < rows; ++m) {
        __m128 a = _mm_add_ps(_mm256_extractf128_ps(acc[m], 1), _mm256_castps256_ps128(acc[m]));
        a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        const __m128 b = _mm_add_ps(acc_mins[m], _mm_movehl_ps(acc_mins[m], acc_mins[m]));
        s[m] = _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a))) + _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
    }
}

// A full tile gets a copy with the row count known, whose sums the compiler keeps in registers.
static void vec_dot_rows_q4_K(int n, int rows, float * s, const void * x, const void * const * y) {
    if (rows == BR_GGML_DOT_ROWS) {
        q4_K_dot_rows(n, BR_GGML_DOT_ROWS, s, x, y);
    } else {
        q4_K_dot_rows(n, rows, s, x, y);
    }
}

// Long rows amortize specializing the small tails. Keep the full tile and wider tails unchanged.
static void q4_K_long_rows(int n, int rows, float * s, const void * x, const void * const * y) {
    switch (rows) {
        case 2: q4_K_dot_rows(n, 2, s, x, y); break;
        case 3: q4_K_dot_rows(n, 3, s, x, y); break;
        case 4: q4_K_dot_rows(n, 4, s, x, y); break;
        default: vec_dot_rows_q4_K(n, rows, s, x, y); break;
    }
}

// Expand each group of 32 signs once for all activation rows.
static inline __m256i iq_signs(uint32_t bits) {
    const __m256i lanes = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
    const __m256i mask = _mm256_set1_epi64x(0x8040201008040201ULL);
    const __m256i packed = _mm256_shuffle_epi8(_mm256_set1_epi32(bits), lanes);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(packed, mask), mask), _mm256_set1_epi8(1));
}

struct iq_group {
    __m256i values, signs, scales;
};

static inline struct iq_group iq2_group(int type, const void * w, int g) {
    uint64_t values[4];
    uint32_t signs = 0;
    int sc;
    if (type == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs * x = w;
        sc = x->scales[g];
        for (int j = 0; j < 4; ++j) {
            const uint16_t q = x->qs[4*g + j];
            values[j] = iq2xs_grid[q & 511];
            signs |= (uint32_t)ksigns_iq2xs[q >> 9] << (8*j);
        }
    } else {
        const block_iq2_s * x = w;
        sc = x->scales[g];
        memcpy(&signs, x->qs + QK_K/8 + 4*g, sizeof(signs));
        for (int j = 0; j < 4; ++j) {
            values[j] = iq2s_grid[x->qs[4*g + j] | (((x->qh[g] >> (2*j)) & 3) << 8)];
        }
    }
    const __m256i scales = _mm256_set_m128i(_mm_set1_epi16(2*(sc >> 4) + 1), _mm_set1_epi16(2*(sc & 15) + 1));
    return (struct iq_group){_mm256_loadu_si256((const __m256i *)values), iq_signs(signs), scales};
}

static inline struct iq_group iq3_group(int type, const void * w, int g) {
    uint32_t values[8], signs = 0;
    int sc;
    if (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * x = w;
        sc = (x->scales[g/2] >> (4*(g%2))) & 15;
        memcpy(&signs, x->signs + 4*g, sizeof(signs));
        for (int j = 0; j < 8; ++j) {
            values[j] = iq3s_grid[x->qs[8*g + j] | (((x->qh[g] >> j) & 1) << 8)];
        }
    } else {
        const block_iq3_xxs * x = w;
        uint32_t packed;
        memcpy(&packed, x->qs + QK_K/4 + 4*g, sizeof(packed));
        sc = packed >> 28;
        for (int j = 0; j < 4; ++j) {
            signs |= (uint32_t)ksigns_iq2xs[(packed >> (7*j)) & 127] << (8*j);
        }
        for (int j = 0; j < 8; ++j) values[j] = iq3xxs_grid[x->qs[8*g + j]];
    }
    return (struct iq_group){_mm256_loadu_si256((const __m256i *)values), iq_signs(signs), _mm256_set1_epi16(2*sc + 1)};
}

static inline __attribute__((always_inline)) void iq_dot_rows(int type, int n, int rows, float * s,
                                                           const void * vx, const void * const * vy) {
    const block_q8_K * const * y = (const block_q8_K * const *)vy;
    const int iq2 = type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S;
    __m256 acc[BR_GGML_DOT_ROWS] = {0};
    for (int i = 0; i < n / QK_K; ++i) {
        const void * w = (const uint8_t *)vx + i * k_types[type].type_size;
        const float d = GGML_CPU_FP16_TO_FP32(*(const ggml_half *)w);
        __m256i sums[BR_GGML_DOT_ROWS] = {0};
        for (int g = 0; g < QK_K/32; ++g) {
            const struct iq_group q = iq2 ? iq2_group(type, w, g) : iq3_group(type, w, g);
            for (int m = 0; m < rows; ++m) {
                const __m256i q8 = _mm256_loadu_si256((const __m256i *)(y[m][i].qs + 32*g));
                const __m256i dot = _mm256_maddubs_epi16(q.values, _mm256_sign_epi8(q8, q.signs));
                sums[m] = _mm256_add_epi32(sums[m], _mm256_madd_epi16(dot, q.scales));
            }
        }
        for (int m = 0; m < rows; ++m) {
            acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[m][i].d), _mm256_cvtepi32_ps(sums[m]), acc[m]);
        }
    }
    const float factor = iq2 ? 0.125f : type == GGML_TYPE_IQ3_XXS ? 0.25f : 1.0f;
    for (int m = 0; m < rows; ++m) {
        __m128 a = _mm_add_ps(_mm256_extractf128_ps(acc[m], 1), _mm256_castps256_ps128(acc[m]));
        a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        s[m] = factor * _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
    }
}

// The row count is constant in each call so the compiler can keep independent sums in registers.
#define DOT(N) case N: iq_dot_rows(type, n, N, s, x, y); break
#define DOT_ROWS(T) \
    static void vec_dot_rows_##T(int n, int rows, float * s, const void * x, const void * const * y) { \
        const int type = GGML_TYPE_##T; \
        switch (rows) { \
            case 1: k_dots[type].vec_dot(n, s, 0, x, 0, y[0], 0, 1); break; \
            DOT(2); DOT(3); DOT(4); DOT(5); DOT(6); DOT(7); DOT(8); \
        } \
    }
DOT_ROWS(IQ2_XS)
DOT_ROWS(IQ2_S)
DOT_ROWS(IQ3_XXS)
DOT_ROWS(IQ3_S)
#undef DOT_ROWS
#undef DOT
#endif

static br_ggml_from_float_t act_quantizer(int act_type) {
    switch (act_type) {
        case GGML_TYPE_F32: return fp32_to_fp32_row;
        case GGML_TYPE_F16: return fp32_to_fp16_row;
        case GGML_TYPE_BF16: return fp32_to_bf16_row;
        case GGML_TYPE_Q8_0: return quantize_row_q8_0;
        case GGML_TYPE_Q8_1: return quantize_row_q8_1;
        case GGML_TYPE_Q8_K: return fp32_to_q8_K_row;
        default: return NULL;
    }
}

// The tables ggml_cpu_init fills for the quant kernels.
void br_ggml_cpu_init(void) {
    for (int i = 0; i < (1 << 16); ++i) {
        ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32((ggml_fp16_t) i);
    }
    for (int i = 0; i < (1 << 8); ++i) {
        ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
        ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32((uint8_t) i);
    }
}

int br_ggml_cpu_row_kernel(int type, int64_t k, struct br_ggml_row_kernel * out) {
    if (!known_type(type) || k_dots[type].vec_dot == NULL) {
        return BR_GGML_NO_KERNEL;
    }
    const int act = k_dots[type].act_type;
    if (k % k_types[type].blck_size != 0 || k % k_types[act].blck_size != 0) {
        return BR_GGML_PARTIAL_BLOCK;
    }
    out->vec_dot = k_dots[type].vec_dot;
    out->vec_dot_rows = NULL;
#ifdef __AVX2__
    switch (type) {
        case GGML_TYPE_Q4_K: out->vec_dot_rows = k >= 2048 ? q4_K_long_rows : vec_dot_rows_q4_K; break;
        case GGML_TYPE_IQ2_XS: out->vec_dot_rows = vec_dot_rows_IQ2_XS; break;
        case GGML_TYPE_IQ2_S: out->vec_dot_rows = vec_dot_rows_IQ2_S; break;
        case GGML_TYPE_IQ3_XXS: out->vec_dot_rows = vec_dot_rows_IQ3_XXS; break;
        case GGML_TYPE_IQ3_S: out->vec_dot_rows = vec_dot_rows_IQ3_S; break;
    }
#endif
    out->from_float = act_quantizer(act);
    out->act_type = act;
    out->row_bytes = ggml_row_size((enum ggml_type) type, k);
    out->act_row_bytes = ggml_row_size((enum ggml_type) act, k);
    return BR_GGML_OK;
}
