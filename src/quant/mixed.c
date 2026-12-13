/*
 * src/quant/mixed.c — per-segment mixed-precision quant (meta-scheme).
 *
 * Mixed is a *meta-scheme*: a tensor is split into contiguous segments
 * and each segment is stored at one of the existing concrete quant
 * types (today: q8_0 and q1_58), chosen by a simple built-in policy.
 * The packed buffer is self-describing: a small manifest header names
 * the per-segment dtype and element count, so dequantize can route
 * each segment to the right per-type kernel with no external manifest.
 *
 * Encode/decode REUSE the registered q8_0 / q1_58 vtables verbatim —
 * this module invents no new block math. It delegates through
 * eos_quant_find(), exactly as a host would.
 *
 * On-disk buffer layout (little-endian is NOT assumed: all multi-byte
 * header fields are copied byte-wise via a fixed helper so the format
 * is stable across hosts):
 *
 *   header:
 *     u32 magic   = EOSI_MIXED_MAGIC
 *     u32 version = EOSI_MIXED_VERSION
 *     u32 policy  = policy id used to pick per-segment dtypes
 *     u32 n_seg   = number of segments
 *   per segment (n_seg of them):
 *     u32 dtype       = eos_dtype_t of this segment
 *     u32 n_elements  = logical element count in this segment
 *   then, back-to-back, each segment's packed payload (sized by that
 *   scheme's layout: (n_elements / elements_per_block) * bytes_per_block).
 *
 * Compiled in only when EOSLLM_HAVE_QUANT_MIXED=1.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/quant.h"

#include "quant_internal.h"

#if EOSLLM_HAVE_QUANT_MIXED

#define EOSI_MIXED_MAGIC    0x454D4958u   /* "EMIX" */
#define EOSI_MIXED_VERSION  1u
#define EOSI_MIXED_HDR_U32  4u            /* magic, version, policy, n_seg */
#define EOSI_MIXED_SEG_U32  2u            /* dtype, n_elements */

/*
 * Mixed uses a fixed segment granularity of 160 elements: the least
 * common multiple-friendly size that both candidate schemes tile
 * cleanly (q8_0 blocks are 32 elems, q1_58 blocks are 160 elems, and
 * 160 is a multiple of 32). A tensor must therefore be a multiple of
 * 160 elements, which every real weight row in this engine already is.
 */
#define EOSI_MIXED_SEG_ELEMS 160u

/* Policy ids. Only POLICY_DYNRANGE is produced by this encoder today;
 * the field is stored so a future policy can be added without a format
 * break (decode ignores it and trusts the per-segment dtype). */
#define EOSI_MIXED_POLICY_DYNRANGE 1u

/* Byte-wise little-endian u32 pack/unpack so the manifest is portable. */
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

static const eos_quant_vt_t *vt_for_dtype(eos_dtype_t dt) {
    switch (dt) {
        case EOS_DT_Q8_0:  return eos_quant_find("q8_0");
        case EOS_DT_Q1_58: return eos_quant_find("q1_58");
        default:           return NULL;
    }
}

/* Bytes one segment of n_elements occupies under scheme vt. */
static eos_status_t seg_bytes(const eos_quant_vt_t *vt, size_t n_elements,
                              size_t *out_bytes) {
    eos_quant_layout_t lay;
    if (vt == NULL || vt->layout == NULL) return EOS_E_UNSUPPORTED;
    vt->layout(&lay);
    if (lay.elements_per_block == 0) return EOS_E_UNSUPPORTED;
    if ((n_elements % lay.elements_per_block) != 0) return EOS_E_INVALID_ARG;
    *out_bytes = (n_elements / lay.elements_per_block) * lay.bytes_per_block;
    return EOS_OK;
}

static void mixed_layout(eos_quant_layout_t *out) {
    /* Mixed is self-describing per buffer, not a fixed block. Report a
     * segment granularity so callers that tile by block still align. */
    out->elements_per_block = EOSI_MIXED_SEG_ELEMS;
    out->bytes_per_block    = 0;   /* variable; read the manifest */
    out->alignment          = 2;
    memset(out->_reserved, 0, sizeof(out->_reserved));
}

/*
 * Policy: pick a per-segment dtype from the segment's dynamic range.
 * A segment whose values are effectively ternary-friendly (small spread
 * relative to abs-mean) goes to q1_58; everything else to q8_0. This is
 * a deterministic, data-driven choice — the point of "mixed".
 */
static eos_dtype_t pick_dtype(const float *seg, size_t n) {
    float amax = 0.0f, amean = 0.0f;
    size_t i;
    for (i = 0; i < n; ++i) {
        float a = seg[i] < 0.0f ? -seg[i] : seg[i];
        if (a > amax) amax = a;
        amean += a;
    }
    amean /= (float)n;
    /* Near-ternary: peak is close to the mean magnitude (values cluster
     * at 0 and ±peak). Use q1_58; otherwise keep 8-bit fidelity. */
    if (amax > 0.0f && amean >= 0.5f * amax) return EOS_DT_Q1_58;
    return EOS_DT_Q8_0;
}

static eos_status_t mixed_quantize(const float *src, void *dst,
                                   size_t n_elements) {
    size_t n_seg, s, hdr_bytes, off;
    uint8_t *p = (uint8_t *)dst;

    if (src == NULL || dst == NULL) return EOS_E_INVALID_ARG;
    if (n_elements == 0 || (n_elements % EOSI_MIXED_SEG_ELEMS) != 0)
        return EOS_E_INVALID_ARG;

    n_seg = n_elements / EOSI_MIXED_SEG_ELEMS;
    hdr_bytes = (EOSI_MIXED_HDR_U32 + n_seg * EOSI_MIXED_SEG_U32) * 4u;

    /* Header. */
    put_u32(p + 0,  EOSI_MIXED_MAGIC);
    put_u32(p + 4,  EOSI_MIXED_VERSION);
    put_u32(p + 8,  EOSI_MIXED_POLICY_DYNRANGE);
    put_u32(p + 12, (uint32_t)n_seg);

    off = hdr_bytes;
    for (s = 0; s < n_seg; ++s) {
        const float *seg = src + s * EOSI_MIXED_SEG_ELEMS;
        eos_dtype_t  dt  = pick_dtype(seg, EOSI_MIXED_SEG_ELEMS);
        const eos_quant_vt_t *vt = vt_for_dtype(dt);
        size_t nbytes;
        eos_status_t st;

        if (vt == NULL || vt->quantize == NULL) return EOS_E_UNSUPPORTED;
        st = seg_bytes(vt, EOSI_MIXED_SEG_ELEMS, &nbytes);
        if (st != EOS_OK) return st;

        /* Manifest entry for this segment. */
        put_u32(p + 16 + s * 8,     (uint32_t)dt);
        put_u32(p + 16 + s * 8 + 4, (uint32_t)EOSI_MIXED_SEG_ELEMS);

        /* Delegate the real block math to the per-type encoder. */
        st = vt->quantize(seg, p + off, EOSI_MIXED_SEG_ELEMS);
        if (st != EOS_OK) return st;
        off += nbytes;
    }
    return EOS_OK;
}

static eos_status_t mixed_dequantize(const void *src, float *dst,
                                     size_t n_elements) {
    const uint8_t *p = (const uint8_t *)src;
    uint32_t magic, version, n_seg;
    size_t s, hdr_bytes, off, decoded = 0;

    if (src == NULL || dst == NULL) return EOS_E_INVALID_ARG;
    if (n_elements == 0 || (n_elements % EOSI_MIXED_SEG_ELEMS) != 0)
        return EOS_E_INVALID_ARG;

    magic   = get_u32(p + 0);
    version = get_u32(p + 4);
    /* p + 8 is policy; decode trusts the per-segment dtype, not policy. */
    n_seg   = get_u32(p + 12);
    if (magic != EOSI_MIXED_MAGIC)     return EOS_E_FORMAT;
    if (version != EOSI_MIXED_VERSION) return EOS_E_VERSION_MISMATCH;
    if ((size_t)n_seg != n_elements / EOSI_MIXED_SEG_ELEMS)
        return EOS_E_FORMAT;

    hdr_bytes = (EOSI_MIXED_HDR_U32 + (size_t)n_seg * EOSI_MIXED_SEG_U32) * 4u;
    off = hdr_bytes;
    for (s = 0; s < n_seg; ++s) {
        eos_dtype_t dt = (eos_dtype_t)get_u32(p + 16 + s * 8);
        uint32_t    ne = get_u32(p + 16 + s * 8 + 4);
        const eos_quant_vt_t *vt = vt_for_dtype(dt);
        size_t nbytes;
        eos_status_t st;

        if (ne != EOSI_MIXED_SEG_ELEMS) return EOS_E_FORMAT;
        if (vt == NULL || vt->dequantize == NULL) return EOS_E_UNSUPPORTED;
        st = seg_bytes(vt, EOSI_MIXED_SEG_ELEMS, &nbytes);
        if (st != EOS_OK) return st;

        st = vt->dequantize(p + off, dst + decoded, EOSI_MIXED_SEG_ELEMS);
        if (st != EOS_OK) return st;
        off     += nbytes;
        decoded += EOSI_MIXED_SEG_ELEMS;
    }
    return EOS_OK;
}

static const eos_quant_vt_t k_mixed = {
    "mixed", EOS_DT_MIXED,
    mixed_layout, mixed_dequantize, mixed_quantize
};

eos_status_t eosi_quant_mixed_register(void) {
    return eos_quant_register(&k_mixed);
}

#else
eos_status_t eosi_quant_mixed_register(void) { return EOS_E_UNSUPPORTED; }
#endif
