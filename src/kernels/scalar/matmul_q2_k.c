/*
 * src/kernels/scalar/matmul_q2_k.c
 *
 * Reference matmul against a GGUF-compatible q2_k weight matrix.
 *
 * Layout per super-block (256 elements, 84 bytes). Field order matches
 * ggml block_q2_K exactly:
 *   uint8_t     scales[16];   // 16 sub-blocks of 16 elems: low nibble =
 *                             //   4-bit scale, high nibble = 4-bit min
 *   uint8_t     qs[64];       // 256 2-bit quants, 4 per byte
 *   eosi_f16_t  d;            // super-block scale for the sub-block scales
 *   eosi_f16_t  dmin;         // super-block scale for the sub-block mins
 *
 * Dequant (mirrors ggml dequantize_row_q2_K): four passes p = 0..3 over
 * each run of 128 elements, with shift = 2*p. Each pass emits two groups
 * of 16 elements — group 0 from qs[0..15], group 1 from qs[16..31] — and
 * qs advances by 32 after every four passes. The 16 scale bytes are
 * consumed in output order. For a group whose scale byte is sc:
 *
 *   dl = d    * (sc & 0xF)
 *   ml = dmin * (sc >> 4)
 *   y  = dl * ((q[l] >> shift) & 3) - ml      for l = 0..15
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "scalar.h"
#include "../../util/f16.h"

eos_status_t eosi_scalar_matmul_q2_k(const float *a, const void *b_q2,
                                     float *c,
                                     uint32_t m, uint32_t n, uint32_t k) {
    uint32_t i, j;
    uint32_t blocks_per_row;
    const uint8_t *b_bytes = (const uint8_t *)b_q2;

    if (a == NULL || b_q2 == NULL || c == NULL) return EOS_E_INVALID_ARG;
    if ((k % EOSI_Q2_K_BLOCK_ELEMS) != 0) return EOS_E_INVALID_ARG;

    blocks_per_row = k / EOSI_Q2_K_BLOCK_ELEMS;

    for (i = 0; i < m; ++i) {
        const float *ar = a + (size_t)i * k;
        for (j = 0; j < n; ++j) {
            const uint8_t *br = b_bytes
                                + (size_t)j * blocks_per_row * EOSI_Q2_K_BLOCK_BYTES;
            float acc = 0.0f;
            uint32_t b;
            for (b = 0; b < blocks_per_row; ++b) {
                const uint8_t *scales = br;
                const uint8_t *qs     = br + 16;
                eosi_f16_t     d_h, dmin_h;
                float          d, dmin;
                const float   *aa = ar + (size_t)b * EOSI_Q2_K_BLOCK_ELEMS;
                int            is, elem;
                memcpy(&d_h,    br + 80, 2);
                memcpy(&dmin_h, br + 82, 2);
                d    = eosi_f16_to_f32(d_h);
                dmin = eosi_f16_to_f32(dmin_h);
                br  += EOSI_Q2_K_BLOCK_BYTES;

                /* Two runs of 128 elements; qs advances 32 bytes per run.
                 * is indexes both the scale byte and the 16-elem group. */
                is   = 0;
                elem = 0;
                {
                    int run;
                    for (run = 0; run < 2; ++run) {
                        const uint8_t *q = qs + (size_t)run * 32;
                        int p;
                        for (p = 0; p < 4; ++p) {
                            int shift = 2 * p;
                            int g;
                            for (g = 0; g < 2; ++g) {
                                uint8_t sc = scales[is];
                                float   dl = d    * (float)(sc & 0x0Fu);
                                float   ml = dmin * (float)(sc >> 4);
                                const uint8_t *qg = q + (size_t)g * 16;
                                int l;
                                for (l = 0; l < 16; ++l) {
                                    float w = dl * (float)((qg[l] >> shift) & 3) - ml;
                                    acc += aa[elem + l] * w;
                                }
                                elem += 16;
                                ++is;
                            }
                        }
                    }
                }
            }
            c[(size_t)i * n + j] = acc;
        }
    }
    return EOS_OK;
}
