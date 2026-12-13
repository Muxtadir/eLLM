/*
 * src/quant/q2_k.c — GGUF-compatible q2_k quant scheme.
 *
 * "type-1" 2-bit k-quant. A super-block holds 256 elements split into
 * 16 sub-blocks of 16. Each sub-block has a 4-bit scale and a 4-bit min,
 * and the whole super-block shares two f16 scales (d for the scales,
 * dmin for the mins). Effective ~2.5625 bits/weight.
 *
 * Block layout (84 bytes per 256 elements). Field order matches ggml
 * block_q2_K exactly (see src/kernels/scalar/matmul_q2_k.c):
 *   uint8_t     scales[16];   // low nibble = scale, high nibble = min
 *   uint8_t     qs[64];       // 256 2-bit quants, 4 per byte
 *   eosi_f16_t  d;
 *   eosi_f16_t  dmin;
 *
 * Dequant per group of 16 (scale byte sc):
 *   dl = d * (sc & 0xF);  ml = dmin * (sc >> 4);
 *   y  = dl * q - ml,  q in 0..3.
 *
 * Compiled in only when EOSLLM_HAVE_QUANT_Q2_K=1.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/quant.h"

#include "../util/f16.h"
#include "quant_internal.h"

#if EOSLLM_HAVE_QUANT_Q2_K

#define BLOCK_ELEMS 256
#define BLOCK_BYTES 84
#define SUB_ELEMS   16
#define N_SUB       16     /* BLOCK_ELEMS / SUB_ELEMS */

/* Map output element index e (0..255) to its 2-bit slot: byte and shift.
 *
 * Output order is run (0..1) of 128, then pass p (0..3, shift 2p), then
 * group g (0..1, qs[0..15] / qs[16..31]), then l (0..15). The byte read
 * is qs[run*32 + g*16 + l]; the shift is 2*p. */
static inline void q2k_slot(int e, int *byte, int *shift) {
    int run = e / 128;        /* 0..1 */
    int r   = e % 128;
    int p   = r / 32;         /* 0..3  */
    int g   = (r % 32) / 16;  /* 0..1  */
    int l   = r % 16;         /* 0..15 */
    *byte  = run * 32 + g * 16 + l;
    *shift = 2 * p;
}

static void q2_k_layout(eos_quant_layout_t *out) {
    out->elements_per_block = BLOCK_ELEMS;
    out->bytes_per_block    = BLOCK_BYTES;
    out->alignment          = 2;
    memset(out->_reserved, 0, sizeof(out->_reserved));
}

static eos_status_t q2_k_dequantize(const void *src, float *dst,
                                    size_t n_elements) {
    size_t b, blocks;
    const uint8_t *p = (const uint8_t *)src;

    if (src == NULL || dst == NULL) return EOS_E_INVALID_ARG;
    if ((n_elements % BLOCK_ELEMS) != 0) return EOS_E_INVALID_ARG;
    blocks = n_elements / BLOCK_ELEMS;

    for (b = 0; b < blocks; ++b) {
        const uint8_t *scales = p;
        const uint8_t *qs     = p + 16;
        eosi_f16_t     d_h, dmin_h;
        float          d, dmin;
        int            run, is;
        memcpy(&d_h,    p + 80, 2);
        memcpy(&dmin_h, p + 82, 2);
        d    = eosi_f16_to_f32(d_h);
        dmin = eosi_f16_to_f32(dmin_h);

        is = 0;
        for (run = 0; run < 2; ++run) {
            const uint8_t *q = qs + (size_t)run * 32;
            int out_base = run * 128;
            int p_i;
            for (p_i = 0; p_i < 4; ++p_i) {
                int shift = 2 * p_i;
                int g;
                for (g = 0; g < 2; ++g) {
                    uint8_t sc = scales[is];
                    float   dl = d    * (float)(sc & 0x0Fu);
                    float   ml = dmin * (float)(sc >> 4);
                    const uint8_t *qg = q + (size_t)g * 16;
                    int out_off = out_base + p_i * 32 + g * 16;
                    int l;
                    for (l = 0; l < 16; ++l) {
                        dst[b * BLOCK_ELEMS + out_off + l]
                            = dl * (float)((qg[l] >> shift) & 3) - ml;
                    }
                    ++is;
                }
            }
        }
        p += BLOCK_BYTES;
    }
    return EOS_OK;
}

/*
 * Reference q2_k encoder. This is a deterministic affine quantizer,
 * self-contained and matched to the dequant above. It is NOT the
 * higher-quality search ggml's imatrix path uses; it exists so the
 * scheme round-trips and so the scalar oracle has a known source of
 * q2_k blocks. tools/eosllm-convert owns production-quality encoding.
 *
 * Per sub-block of 16 we fit y = sub_scale * q - sub_min_off over
 * q in {0,1,2,3}, with sub_scale = (max-min)/3 and sub_min_off = -min.
 * The two super-block scales quantize the 16 per-sub values into 4-bit
 * fields: d = max(sub_scale)/15, dmin = max(sub_min_off)/15.
 */
static eos_status_t q2_k_quantize(const float *src, void *dst,
                                  size_t n_elements) {
    size_t b, blocks;
    uint8_t *out = (uint8_t *)dst;

    if (src == NULL || dst == NULL) return EOS_E_INVALID_ARG;
    if ((n_elements % BLOCK_ELEMS) != 0) return EOS_E_INVALID_ARG;
    blocks = n_elements / BLOCK_ELEMS;

    for (b = 0; b < blocks; ++b) {
        const float *bs = src + b * BLOCK_ELEMS;
        float sub_scale[N_SUB];
        float sub_min[N_SUB];    /* min offset, >= 0 */
        float max_scale = 0.0f, max_min = 0.0f;
        float d, dmin, inv_d, inv_dmin;
        uint8_t *scales = out;
        uint8_t *qs     = out + 16;
        eosi_f16_t d_h, dmin_h;
        int s, e;

        /* Pass 1: per-sub-block affine fit. */
        for (s = 0; s < N_SUB; ++s) {
            float mn = bs[s * SUB_ELEMS];
            float mx = mn;
            int l;
            for (l = 1; l < SUB_ELEMS; ++l) {
                float v = bs[s * SUB_ELEMS + l];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            sub_scale[s] = (mx - mn) / 3.0f;
            sub_min[s]   = (mn < 0.0f) ? -mn : 0.0f;  /* offset so q=0 -> mn */
            if (sub_scale[s] > max_scale) max_scale = sub_scale[s];
            if (sub_min[s]   > max_min)   max_min   = sub_min[s];
        }

        d        = max_scale / 15.0f;
        dmin     = max_min   / 15.0f;
        inv_d    = (d    > 0.0f) ? 1.0f / d    : 0.0f;
        inv_dmin = (dmin > 0.0f) ? 1.0f / dmin : 0.0f;

        /* Store the two super-block f16 scales. */
        d_h    = eosi_f32_to_f16(d);
        dmin_h = eosi_f32_to_f16(dmin);
        memcpy(out + 80, &d_h,    2);
        memcpy(out + 82, &dmin_h, 2);

        /* Pass 2: pack 4-bit scale/min fields. The 16 scale bytes are in
         * output-group order; group index == sub-block index here because
         * both iterate 0..15 in output order. */
        memset(qs, 0, 64);
        for (s = 0; s < N_SUB; ++s) {
            int sc_q = (int)(sub_scale[s] * inv_d    + 0.5f);
            int m_q  = (int)(sub_min[s]   * inv_dmin + 0.5f);
            if (sc_q < 0) sc_q = 0; if (sc_q > 15) sc_q = 15;
            if (m_q  < 0) m_q  = 0; if (m_q  > 15) m_q  = 15;
            scales[s] = (uint8_t)((sc_q & 0x0F) | ((m_q & 0x0F) << 4));
        }

        /* Pass 3: quantize each element to 2 bits against the decoded
         * (quantized) sub-block scale/min, so encode/decode agree. */
        for (e = 0; e < BLOCK_ELEMS; ++e) {
            int s_idx = e / SUB_ELEMS;
            uint8_t sc = scales[s_idx];
            float   dl = d    * (float)(sc & 0x0Fu);
            float   ml = dmin * (float)(sc >> 4);
            float   v  = bs[e];
            int     q;
            int     byte, shift;
            if (dl > 0.0f) {
                float qf = (v + ml) / dl;
                q = (int)(qf + 0.5f);
            } else {
                q = 0;
            }
            if (q < 0) q = 0; if (q > 3) q = 3;
            q2k_slot(e, &byte, &shift);
            qs[byte] = (uint8_t)(qs[byte] | ((uint8_t)q << shift));
        }

        out += BLOCK_BYTES;
    }
    return EOS_OK;
}

static const eos_quant_vt_t k_q2_k = {
    "q2_k", EOS_DT_Q2_K,
    q2_k_layout, q2_k_dequantize, q2_k_quantize
};

eos_status_t eosi_quant_q2_k_register(void) {
    return eos_quant_register(&k_q2_k);
}

#else
eos_status_t eosi_quant_q2_k_register(void) { return EOS_E_UNSUPPORTED; }
#endif
