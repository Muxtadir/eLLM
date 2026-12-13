/*
 * src/kernels/avx2/matmul_q1_58.c — x86 AVX2 + FMA fused decode + dot
 * for BitNet-style q1_58 (ternary) weight blocks. Structural mirror of
 * src/kernels/scalar/matmul_q1_58.c (the correctness oracle) and of
 * src/kernels/avx2/matmul_q4_k.c (the AVX2 pattern this follows).
 *
 * q1_58 block layout (160 elements, 36 bytes) — see the scalar file
 * for the canonical reference:
 *   eosi_f16_t scale;    // offset 0, shared per-block scale
 *   uint16_t   n_zeros;  // offset 2, sparsity hint (unused here)
 *   uint8_t    qs[32];   // offset 4, 5 base-3 trits per byte
 * Each weight dequantizes to {-1,0,+1} * scale.
 *
 * Strategy: trits decode only via scalar base-3 division (5 digits per
 * byte), so expand one block's 160 trits into a contiguous int8 buffer
 * (values in {-1,0,+1}), then multiply-accumulate against the f32
 * activation vector 8 lanes at a time with AVX2 FMA. The per-block
 * scale is applied once to the block's partial sum: a*(t*s) == (a*t)*s
 * for the {-1,0,+1} trits, so no new rounding is introduced vs the
 * oracle (accumulation order still differs, so the parity test uses the
 * same 1e-4 tolerance as the q4_k SIMD tests).
 *
 * Build only when EOSLLM_HAVE_KERNEL_AVX2=1 and the host compiler
 * supports `-mavx2 -mfma`. Tested via the parity harness in
 * tests/unit/test_runner.c (gated on the same flag).
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "../scalar/scalar.h"
#include "../../util/f16.h"
#include "avx2_internal.h"

#if EOSLLM_HAVE_KERNEL_AVX2

#include <immintrin.h>

#define BLOCK_ELEMS 160
#define BLOCK_BYTES 36

/* Decode the 160 trits of one block into trits[160] as {-1,0,+1}. */
static inline void decode_block_trits(const uint8_t *qs, int8_t *trits) {
    int byte;
    for (byte = 0; byte < 32; ++byte) {
        uint8_t packed = qs[byte];
        int t;
        for (t = 0; t < 5; ++t) {
            trits[byte * 5 + t] = (int8_t)((int)(packed % 3u) - 1);
            packed = (uint8_t)(packed / 3u);
        }
    }
}

eos_status_t eosi_avx2_matmul_q1_58(const float *a, const void *b_q,
                                    float *c,
                                    uint32_t m, uint32_t n, uint32_t k) {
    const uint8_t *b_bytes = (const uint8_t *)b_q;
    uint32_t blocks_per_row;
    uint32_t i, j;

    if (a == NULL || b_q == NULL || c == NULL) return EOS_E_INVALID_ARG;
    if ((k % BLOCK_ELEMS) != 0) return EOS_E_INVALID_ARG;
    blocks_per_row = k / BLOCK_ELEMS;

    for (i = 0; i < m; ++i) {
        const float *ar = a + (size_t)i * k;
        for (j = 0; j < n; ++j) {
            const uint8_t *br = b_bytes
                              + (size_t)j * blocks_per_row * BLOCK_BYTES;
            float acc = 0.0f;
            uint32_t b;

            for (b = 0; b < blocks_per_row; ++b) {
                eosi_f16_t  scale_h;
                float       scale;
                const float *aa = ar + (size_t)b * BLOCK_ELEMS;
                int8_t      trits[BLOCK_ELEMS];
                __m256      vacc = _mm256_setzero_ps();
                int l;

                memcpy(&scale_h, br, 2);
                scale = eosi_f16_to_f32(scale_h);
                decode_block_trits(br + 4, trits);
                br += BLOCK_BYTES;

                /* 160 is a multiple of 8: no scalar tail needed. */
                for (l = 0; l < BLOCK_ELEMS; l += 8) {
                    /* widen 8 int8 trits -> int32 -> f32 */
                    __m128i t8  = _mm_loadl_epi64((const __m128i *)(trits + l));
                    __m256i t32 = _mm256_cvtepi8_epi32(t8);
                    __m256  tf  = _mm256_cvtepi32_ps(t32);
                    __m256  av  = _mm256_loadu_ps(aa + l);
                    vacc = _mm256_fmadd_ps(av, tf, vacc);
                }

                /* Horizontal reduce vacc -> scalar (SSE2-only). */
                {
                    __m128 lo = _mm256_castps256_ps128(vacc);
                    __m128 hi = _mm256_extractf128_ps(vacc, 1);
                    __m128 s  = _mm_add_ps(lo, hi);
                    __m128 sh = _mm_movehl_ps(s, s);
                    s  = _mm_add_ps(s, sh);
                    sh = _mm_shuffle_ps(s, s, _MM_SHUFFLE(0, 0, 0, 1));
                    s  = _mm_add_ss(s, sh);
                    acc += _mm_cvtss_f32(s) * scale;
                }
            }
            c[(size_t)i * n + j] = acc;
        }
    }
    return EOS_OK;
}

#endif /* EOSLLM_HAVE_KERNEL_AVX2 */
