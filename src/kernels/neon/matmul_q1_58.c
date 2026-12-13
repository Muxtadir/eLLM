/*
 * src/kernels/neon/matmul_q1_58.c — ARM NEON fused decode + dot for
 * BitNet-style q1_58 (ternary) weight blocks. Structural mirror of
 * src/kernels/scalar/matmul_q1_58.c (the correctness oracle) and of
 * src/kernels/neon/matmul_q4_k.c (the NEON pattern this follows).
 *
 * q1_58 block layout (160 elements, 36 bytes) — see the scalar file
 * for the canonical reference:
 *   eosi_f16_t scale;    // offset 0, shared per-block scale
 *   uint16_t   n_zeros;  // offset 2, sparsity hint (unused here)
 *   uint8_t    qs[32];   // offset 4, 5 base-3 trits per byte
 * Each weight dequantizes to {-1,0,+1} * scale.
 *
 * Strategy: the trits can only be decoded with scalar base-3 division
 * (5 digits per byte), so we first expand one block's 160 trits into a
 * contiguous int8 buffer (values in {-1,0,+1}). The multiply-accumulate
 * against the f32 activation vector is then vectorized 4 lanes at a
 * time with NEON: convert 4 trits to f32, FMA into the accumulator.
 * The per-block scale is applied once to the block's partial sum, which
 * is exact (scalar applies it per element; a*(t*s) == (a*t)*s for the
 * {-1,0,+1} trits so no new rounding is introduced vs the oracle).
 *
 * Build only when EOSLLM_HAVE_KERNEL_NEON=1. Tested via the parity
 * harness in tests/unit/test_runner.c (gated on the same flag).
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "../scalar/scalar.h"
#include "../../util/f16.h"
#include "neon_internal.h"

#if EOSLLM_HAVE_KERNEL_NEON

#include <arm_neon.h>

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

eos_status_t eosi_neon_matmul_q1_58(const float *a, const void *b_q,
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
                float32x4_t vacc = vdupq_n_f32(0.0f);
                int l;

                memcpy(&scale_h, br, 2);
                scale = eosi_f16_to_f32(scale_h);
                decode_block_trits(br + 4, trits);
                br += BLOCK_BYTES;

                /* 160 is a multiple of 4: no scalar tail needed. */
                for (l = 0; l < BLOCK_ELEMS; l += 4) {
                    /* widen 4 int8 trits -> int32 -> f32 */
                    int8x8_t  t8  = vld1_s8(trits + l);     /* loads 8, use low 4 */
                    int16x8_t t16 = vmovl_s8(t8);
                    int32x4_t t32 = vmovl_s16(vget_low_s16(t16));
                    float32x4_t tf = vcvtq_f32_s32(t32);
                    float32x4_t av = vld1q_f32(aa + l);
                    vacc = vmlaq_f32(vacc, av, tf);
                }
#ifdef __aarch64__
                acc += vaddvq_f32(vacc) * scale;
#else
                {
                    float32x2_t s = vadd_f32(vget_low_f32(vacc),
                                             vget_high_f32(vacc));
                    s = vpadd_f32(s, s);
                    acc += vget_lane_f32(s, 0) * scale;
                }
#endif
            }
            c[(size_t)i * n + j] = acc;
        }
    }
    return EOS_OK;
}

#endif /* EOSLLM_HAVE_KERNEL_NEON */
