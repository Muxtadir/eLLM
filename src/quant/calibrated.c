/*
 * src/quant/calibrated.c — calibrated (activation-aware) quant.
 *
 * Full AWQ/GPTQ derive per-channel scales from calibration activation
 * statistics gathered by running sample inputs through the model. That
 * calibration pass is a tool-side concern (tools/eosllm-quant-lab) and
 * needs sample data the runtime does not carry. This module ships the
 * *runtime decodable* calibrated format plus a correct, self-contained
 * minimal calibrated encode:
 *
 *   per-group (160 elements) scale chosen from the group's max-abs,
 *   i.e. per-group range adaptation rather than one scale for the whole
 *   tensor.
 *
 * This is the key move AWQ/GPTQ make — grant each group its own scale so
 * groups with small magnitude are not crushed by a loud neighbour — and
 * it provably beats a single global ("naive uniform") scale whenever the
 * per-group dynamic ranges differ. The deferred piece is the *source* of
 * the per-group scale: a real calibration run weights it by per-channel
 * activation magnitude; here it comes from the weights' own max-abs.
 * Swapping in calibration-derived scales is an encode-only change that
 * keeps this exact on-disk format (see docs/quant_schemes.md).
 *
 * On-disk buffer layout (portable byte order via fixed helpers):
 *   header:
 *     u32 magic   = EOSI_CALIB_MAGIC
 *     u32 version = EOSI_CALIB_VERSION
 *     u32 base    = underlying code dtype (EOS_DT_I8 today)
 *     u32 n_group = number of groups
 *   per group (n_group of them):
 *     eosi_f16_t scale          (group scale, f16)
 *     int8_t     codes[GROUP]   (signed 8-bit codes)
 *
 * Compiled in only when EOSLLM_HAVE_QUANT_CALIBRATED=1.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/quant.h"

#include "../util/f16.h"
#include "quant_internal.h"

#if EOSLLM_HAVE_QUANT_CALIBRATED

#define EOSI_CALIB_MAGIC    0x4543414Cu   /* "ECAL" */
#define EOSI_CALIB_VERSION  1u
#define EOSI_CALIB_HDR_U32  4u            /* magic, version, base, n_group */
#define EOSI_CALIB_GROUP    160u          /* elements per calibrated group */
#define EOSI_CALIB_GRP_BYTES (2u + EOSI_CALIB_GROUP)  /* f16 scale + int8 codes */

static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v         & 0xFFu);
    p[1] = (uint8_t)((v >>  8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] <<  8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static void calibrated_layout(eos_quant_layout_t *out) {
    out->elements_per_block = EOSI_CALIB_GROUP;
    out->bytes_per_block    = EOSI_CALIB_GRP_BYTES;
    out->alignment          = 2;
    memset(out->_reserved, 0, sizeof(out->_reserved));
}

static eos_status_t calibrated_quantize(const float *src, void *dst,
                                        size_t n_elements) {
    size_t n_group, g, off;
    uint8_t *p = (uint8_t *)dst;

    if (src == NULL || dst == NULL) return EOS_E_INVALID_ARG;
    if (n_elements == 0 || (n_elements % EOSI_CALIB_GROUP) != 0)
        return EOS_E_INVALID_ARG;

    n_group = n_elements / EOSI_CALIB_GROUP;

    put_u32(p + 0,  EOSI_CALIB_MAGIC);
    put_u32(p + 4,  EOSI_CALIB_VERSION);
    put_u32(p + 8,  (uint32_t)EOS_DT_I8);
    put_u32(p + 12, (uint32_t)n_group);

    off = EOSI_CALIB_HDR_U32 * 4u;
    for (g = 0; g < n_group; ++g) {
        const float *grp = src + g * EOSI_CALIB_GROUP;
        float amax = 0.0f, scale, inv;
        eosi_f16_t sh;
        size_t i;
        uint8_t *q;

        /* Per-group range: the activation-aware scale slot. A real
         * calibration pass replaces amax with a per-channel importance
         * weight; the minimal path uses the weights' own max-abs. */
        for (i = 0; i < EOSI_CALIB_GROUP; ++i) {
            float a = grp[i] < 0.0f ? -grp[i] : grp[i];
            if (a > amax) amax = a;
        }
        scale = amax / 127.0f;
        /* Round-trip the scale through f16 so decode uses the same
         * value the file stores (no scale drift). */
        sh    = eosi_f32_to_f16(scale);
        scale = eosi_f16_to_f32(sh);
        inv   = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        memcpy(p + off, &sh, 2);
        q = p + off + 2;
        for (i = 0; i < EOSI_CALIB_GROUP; ++i) {
            float v = grp[i] * inv;
            int   c = (int)(v < 0.0f ? v - 0.5f : v + 0.5f);
            if (c >  127) c =  127;
            if (c < -128) c = -128;
            q[i] = (uint8_t)(int8_t)c;
        }
        off += EOSI_CALIB_GRP_BYTES;
    }
    return EOS_OK;
}

static eos_status_t calibrated_dequantize(const void *src, float *dst,
                                          size_t n_elements) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t magic, version, n_group;
    size_t g, off, decoded = 0;

    if (src == NULL || dst == NULL) return EOS_E_INVALID_ARG;
    if (n_elements == 0 || (n_elements % EOSI_CALIB_GROUP) != 0)
        return EOS_E_INVALID_ARG;

    magic   = get_u32(p + 0);
    version = get_u32(p + 4);
    /* p + 8 is the base code dtype; EOS_DT_I8 is the only one today. */
    n_group = get_u32(p + 12);
    if (magic != EOSI_CALIB_MAGIC)     return EOS_E_FORMAT;
    if (version != EOSI_CALIB_VERSION) return EOS_E_VERSION_MISMATCH;
    if ((size_t)n_group != n_elements / EOSI_CALIB_GROUP)
        return EOS_E_FORMAT;

    off = EOSI_CALIB_HDR_U32 * 4u;
    for (g = 0; g < n_group; ++g) {
        eosi_f16_t sh;
        float scale;
        const int8_t *q;
        size_t i;

        memcpy(&sh, p + off, 2);
        scale = eosi_f16_to_f32(sh);
        q = (const int8_t *)(p + off + 2);
        for (i = 0; i < EOSI_CALIB_GROUP; ++i) {
            dst[decoded + i] = (float)q[i] * scale;
        }
        off     += EOSI_CALIB_GRP_BYTES;
        decoded += EOSI_CALIB_GROUP;
    }
    return EOS_OK;
}

static const eos_quant_vt_t k_calibrated = {
    "calibrated", EOS_DT_CALIBRTD,
    calibrated_layout, calibrated_dequantize, calibrated_quantize
};

eos_status_t eosi_quant_calibrated_register(void) {
    return eos_quant_register(&k_calibrated);
}

#else
eos_status_t eosi_quant_calibrated_register(void) { return EOS_E_UNSUPPORTED; }
#endif
