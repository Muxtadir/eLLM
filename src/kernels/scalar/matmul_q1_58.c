/*
 * src/kernels/scalar/matmul_q1_58.c
 *
 * Reference matmul against a BitNet-style q1_58 (ternary) weight matrix.
 *
 * q1_58 block layout (must match src/quant/q1_58.c):
 *   one block = 160 elements packed as
 *     eosi_f16_t scale;    // offset 0, shared per-block scale
 *     uint16_t   n_zeros;  // offset 2, sparsity hint (unused here)
 *     uint8_t    qs[32];   // offset 4, 5 ternary digits per byte
 *   36 bytes per 160 elements. K must be a multiple of 160.
 *
 * Each weight dequantizes to {-1, 0, +1} * scale. The kernel decodes
 * trits on the fly so it reads the packed block directly, with no
 * intermediate dequantized buffer. It is the always-available oracle
 * the accelerated backends (if any) are tested against.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "scalar.h"
#include "../../util/f16.h"

eos_status_t eosi_scalar_matmul_q1_58(const float *a, const void *b_q,
                                      float *c,
                                      uint32_t m, uint32_t n, uint32_t k) {
    uint32_t i, j;
    uint32_t blocks_per_row;
    const uint8_t *b_bytes = (const uint8_t *)b_q;

    if (a == NULL || b_q == NULL || c == NULL) return EOS_E_INVALID_ARG;
    if ((k % EOSI_Q1_58_BLOCK_ELEMS) != 0) return EOS_E_INVALID_ARG;

    blocks_per_row = k / EOSI_Q1_58_BLOCK_ELEMS;

    for (i = 0; i < m; ++i) {
        const float *ar = a + (size_t)i * k;
        for (j = 0; j < n; ++j) {
            const uint8_t *br = b_bytes
                                + (size_t)j * blocks_per_row
                                  * EOSI_Q1_58_BLOCK_BYTES;
            float acc = 0.0f;
            uint32_t b;
            for (b = 0; b < blocks_per_row; ++b) {
                eosi_f16_t scale_h;
                float      scale;
                const float *aa = ar + (size_t)b * EOSI_Q1_58_BLOCK_ELEMS;
                int byte;
                memcpy(&scale_h, br, 2);
                scale = eosi_f16_to_f32(scale_h);
                /* 32 bytes of 5 packed trits each = 160 weights. */
                for (byte = 0; byte < 32; ++byte) {
                    uint8_t packed = br[4 + byte];
                    int t;
                    for (t = 0; t < 5; ++t) {
                        /* base-3, little-digit-first; 0->-1, 1->0, 2->+1 */
                        int trit = (int)(packed % 3u) - 1;
                        packed = (uint8_t)(packed / 3u);
                        acc += aa[(size_t)byte * 5 + t]
                               * ((float)trit * scale);
                    }
                }
                br += EOSI_Q1_58_BLOCK_BYTES;
            }
            c[(size_t)i * n + j] = acc;
        }
    }
    return EOS_OK;
}
