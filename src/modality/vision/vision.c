/*
 * src/modality/vision/vision.c — Phase 3 ViT / SigLIP / LLaVA-family
 * image encoder + cross-modal projector.
 *
 * Pure C99. Reuses the backend op vtable (matmul_f32, gelu) that the
 * text decoder uses; LayerNorm and non-causal self-attention are
 * implemented inline here (the decoder path uses RMSNorm + causal
 * attention, so those are not shared).
 *
 * Forward chain (pre-norm ViT):
 *   patch-embed (linear over flattened patches) -> + CLS (optional)
 *   -> + position embeddings
 *   -> N x [ LN -> MHSA -> residual ; LN -> MLP(gelu) -> residual ]
 *   -> encoder norm -> mm_proj (to decoder embd dim)
 *
 * Tensor names (LLaVA family, all F32 in this reference path):
 *   v.patch_embd.{weight,bias}
 *   v.cls_embd.weight            (optional)
 *   v.position_embd.weight
 *   v.blk.{i}.{attn_q,attn_k,attn_v,attn_o}.weight
 *   v.blk.{i}.{ffn_up,ffn_down}.weight
 *   v.blk.{i}.{ln1,ln2}.{weight,bias}
 *   v.encoder_norm.{weight,bias}
 *   v.mm_proj.{weight,bias}
 *
 * Metadata keys (namespace "vision"):
 *   vision.embedding_length, vision.block_count,
 *   vision.attention.head_count, vision.feed_forward_length,
 *   vision.patch_size, vision.image_size
 *   vision.channel_count          (optional, default 3)
 *   vision.has_class_embedding    (optional, default: present iff
 *                                  v.cls_embd.weight exists)
 *   vision.attention.layer_norm_epsilon (optional, default 1e-5)
 *   vision.projection_dim         (optional, default: decoder
 *                                  <arch>.embedding_length)
 *
 * Input pixel layout (per encode call):
 *   const float *pixels — RGB, [n_channels, H, W], normalized to
 *   [-1,+1], row-major, H == W == image_size.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/modality.h"

#include "vision.h"
#include "../modality_internal.h"
#include "../../core/internal.h"
#include "../../core/model_internal.h"

#if EOSLLM_HAVE_MODALITY_VISION

/* Internal accessor (defined in src/core/tensor.c). */
extern const void *eosi_tensor_data(const eos_tensor_t *t);

/* ------------------------------------------------------------------ */
/* Metadata helpers                                                    */
/* ------------------------------------------------------------------ */

static eos_status_t meta_u32(eos_model_t *m, const char *key, uint32_t *out) {
    uint64_t v;
    eos_status_t s = eos_model_meta_u64(m, key, &v);
    if (s != EOS_OK) return s;
    *out = (uint32_t)v;
    return EOS_OK;
}

static const eos_tensor_t *blk(eos_model_t *m, uint32_t i, const char *name) {
    char key[128];
    int n = snprintf(key, sizeof(key), "v.blk.%u.%s", (unsigned)i, name);
    if (n <= 0 || (size_t)n >= sizeof(key)) return NULL;
    return eos_model_tensor_by_name(m, key);
}

/* ------------------------------------------------------------------ */
/* Primitive: linear y[out] = W[out,in] . x[in] + b[out] (F32 only)    */
/* ------------------------------------------------------------------ */

static eos_status_t linear(const eosi_vision_t *st,
                           const float *x, const eos_tensor_t *w,
                           const eos_tensor_t *b, float *y,
                           uint32_t out_dim, uint32_t in_dim) {
    const float *wd = (const float *)eosi_tensor_data(w);
    eos_status_t s;
    uint32_t i;
    if (wd == NULL || eos_tensor_dtype(w) != EOS_DT_F32) return EOS_E_UNSUPPORTED;
    s = st->ops->matmul_f32(x, wd, y, 1, out_dim, in_dim);
    if (s != EOS_OK) return s;
    if (b != NULL) {
        const float *bd = (const float *)eosi_tensor_data(b);
        if (bd == NULL || eos_tensor_dtype(b) != EOS_DT_F32) return EOS_E_UNSUPPORTED;
        for (i = 0; i < out_dim; ++i) y[i] += bd[i];
    }
    return EOS_OK;
}

/* LayerNorm (with gain w and optional bias b) over a length-n row. */
static void layernorm(const float *x, const float *w, const float *b,
                      float eps, float *y, uint32_t n) {
    float mean = 0.0f, var = 0.0f, inv;
    uint32_t i;
    for (i = 0; i < n; ++i) mean += x[i];
    mean /= (float)n;
    for (i = 0; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    var /= (float)n;
    inv = 1.0f / sqrtf(var + eps);
    for (i = 0; i < n; ++i) {
        float v = (x[i] - mean) * inv * w[i];
        if (b != NULL) v += b[i];
        y[i] = v;
    }
}

/* ------------------------------------------------------------------ */
/* eosi_vision_open                                                    */
/* ------------------------------------------------------------------ */

eos_status_t eosi_vision_open(eos_model_t *model,
                              const eos_backend_ops_t *ops,
                              eosi_vision_t **out) {
    eosi_vision_t *st;
    const char   *arch;
    uint32_t      grid, i;
    eos_status_t  s;

    if (model == NULL || ops == NULL || out == NULL) return EOS_E_INVALID_ARG;
    *out = NULL;
    if (ops->matmul_f32 == NULL || ops->gelu == NULL) return EOS_E_UNSUPPORTED;

    st = (eosi_vision_t *)eosi_alloc(sizeof(*st), 16);
    if (st == NULL) return EOS_E_OUT_OF_MEMORY;
    memset(st, 0, sizeof(*st));
    st->model = model;
    st->ops   = ops;

    if ((s = meta_u32(model, "vision.embedding_length",     &st->n_embd))  != EOS_OK) goto fail;
    if ((s = meta_u32(model, "vision.block_count",          &st->n_layer)) != EOS_OK) goto fail;
    if ((s = meta_u32(model, "vision.attention.head_count", &st->n_head))  != EOS_OK) goto fail;
    if ((s = meta_u32(model, "vision.feed_forward_length",  &st->n_ff))    != EOS_OK) goto fail;
    if ((s = meta_u32(model, "vision.patch_size",           &st->patch_size)) != EOS_OK) goto fail;
    if ((s = meta_u32(model, "vision.image_size",           &st->image_size)) != EOS_OK) goto fail;

    if (meta_u32(model, "vision.channel_count", &st->n_channels) != EOS_OK)
        st->n_channels = 3;
    if (eos_model_meta_f32(model, "vision.attention.layer_norm_epsilon",
                           &st->ln_eps) != EOS_OK)
        st->ln_eps = 1e-5f;

    if (st->n_embd == 0 || st->n_layer == 0 || st->n_head == 0
        || st->n_ff == 0 || st->patch_size == 0 || st->image_size == 0
        || st->n_channels == 0) { s = EOS_E_FORMAT; goto fail; }
    if (st->n_embd % st->n_head != 0) { s = EOS_E_FORMAT; goto fail; }
    if (st->image_size % st->patch_size != 0) { s = EOS_E_FORMAT; goto fail; }

    st->head_dim  = st->n_embd / st->n_head;
    grid          = st->image_size / st->patch_size;
    st->n_patches = grid * grid;
    st->patch_dim = st->n_channels * st->patch_size * st->patch_size;

    /* Required tensors. */
    st->patch_w    = eos_model_tensor_by_name(model, "v.patch_embd.weight");
    st->patch_b    = eos_model_tensor_by_name(model, "v.patch_embd.bias");
    st->pos_embd   = eos_model_tensor_by_name(model, "v.position_embd.weight");
    st->cls_embd   = eos_model_tensor_by_name(model, "v.cls_embd.weight");
    st->enc_norm_w = eos_model_tensor_by_name(model, "v.encoder_norm.weight");
    st->enc_norm_b = eos_model_tensor_by_name(model, "v.encoder_norm.bias");
    st->mm_proj_w  = eos_model_tensor_by_name(model, "v.mm_proj.weight");
    st->mm_proj_b  = eos_model_tensor_by_name(model, "v.mm_proj.bias");
    if (st->patch_w == NULL || st->pos_embd == NULL
        || st->enc_norm_w == NULL || st->mm_proj_w == NULL) {
        s = EOS_E_FORMAT; goto fail;
    }

    /* CLS token: present iff metadata says so, else iff the tensor exists. */
    {
        uint32_t has;
        if (meta_u32(model, "vision.has_class_embedding", &has) == EOS_OK)
            st->has_cls = (has != 0);
        else
            st->has_cls = (st->cls_embd != NULL);
        if (st->has_cls && st->cls_embd == NULL) { s = EOS_E_FORMAT; goto fail; }
    }
    st->n_tokens = st->n_patches + st->has_cls;

    /* mm_proj output dim = projection_dim, else decoder embd dim, else
     * fall back to the tensor's own row count. */
    if (meta_u32(model, "vision.projection_dim", &st->out_embd) != EOS_OK) {
        arch = eos_model_meta_str(model, "general.architecture");
        st->out_embd = 0;
        if (arch != NULL) {
            char key[128];
            int n = snprintf(key, sizeof(key), "%s.embedding_length", arch);
            if (n > 0 && (size_t)n < sizeof(key)) {
                uint32_t v;
                if (meta_u32(model, key, &v) == EOS_OK) st->out_embd = v;
            }
        }
        if (st->out_embd == 0) st->out_embd = st->mm_proj_w->dims[1];
    }
    if (st->out_embd == 0) { s = EOS_E_FORMAT; goto fail; }

    /* Per-block tensors. */
#define ALLOC_BLK(field) \
    st->field = (const eos_tensor_t **)eosi_alloc( \
        st->n_layer * sizeof(const eos_tensor_t *), 8); \
    if (st->field == NULL) { s = EOS_E_OUT_OF_MEMORY; goto fail; } \
    memset(st->field, 0, st->n_layer * sizeof(const eos_tensor_t *))

    ALLOC_BLK(blk_ln1_w);  ALLOC_BLK(blk_ln1_b);
    ALLOC_BLK(blk_attn_q); ALLOC_BLK(blk_attn_k);
    ALLOC_BLK(blk_attn_v); ALLOC_BLK(blk_attn_o);
    ALLOC_BLK(blk_ln2_w);  ALLOC_BLK(blk_ln2_b);
    ALLOC_BLK(blk_ffn_up); ALLOC_BLK(blk_ffn_down);
#undef ALLOC_BLK

    for (i = 0; i < st->n_layer; ++i) {
        st->blk_ln1_w[i]   = blk(model, i, "ln1.weight");
        st->blk_ln1_b[i]   = blk(model, i, "ln1.bias");
        st->blk_attn_q[i]  = blk(model, i, "attn_q.weight");
        st->blk_attn_k[i]  = blk(model, i, "attn_k.weight");
        st->blk_attn_v[i]  = blk(model, i, "attn_v.weight");
        st->blk_attn_o[i]  = blk(model, i, "attn_o.weight");
        st->blk_ln2_w[i]   = blk(model, i, "ln2.weight");
        st->blk_ln2_b[i]   = blk(model, i, "ln2.bias");
        st->blk_ffn_up[i]  = blk(model, i, "ffn_up.weight");
        st->blk_ffn_down[i] = blk(model, i, "ffn_down.weight");
        if (!st->blk_ln1_w[i] || !st->blk_attn_q[i] || !st->blk_attn_k[i]
            || !st->blk_attn_v[i] || !st->blk_attn_o[i] || !st->blk_ln2_w[i]
            || !st->blk_ffn_up[i] || !st->blk_ffn_down[i]) {
            s = EOS_E_FORMAT; goto fail;
        }
    }

    /* Owned buffers. */
    st->hidden = (float *)eosi_alloc(
        (size_t)st->n_tokens * st->n_embd * sizeof(float), 16);
    st->out = (float *)eosi_alloc(
        (size_t)st->n_tokens * st->out_embd * sizeof(float), 16);
    if (st->hidden == NULL || st->out == NULL) { s = EOS_E_OUT_OF_MEMORY; goto fail; }

    /*
     * Scratch layout (floats), used per encode:
     *   xn        [n_embd]
     *   q,k,v     [n_tokens * n_embd] each (all tokens attend)
     *   att       [n_tokens]
     *   attn_tok  [n_embd]        per-token attention output
     *   proj      [n_embd]        W_o output
     *   ff_up     [n_ff]
     *   ff_down   [n_embd]
     *   patch_buf [patch_dim]     one flattened patch
     */
    st->scratch_f = (size_t)st->n_embd                       /* xn        */
                  + 3u * (size_t)st->n_tokens * st->n_embd   /* q,k,v     */
                  + (size_t)st->n_tokens                     /* att       */
                  + (size_t)st->n_embd                       /* attn_tok  */
                  + (size_t)st->n_embd                       /* proj      */
                  + (size_t)st->n_ff                         /* ff_up     */
                  + (size_t)st->n_embd                       /* ff_down   */
                  + (size_t)st->patch_dim;                   /* patch_buf */
    /* Ensure room for the largest single linear output (out_embd). */
    if (st->out_embd > st->n_ff && st->out_embd > st->n_embd)
        st->scratch_f += (size_t)st->out_embd;
    st->scratch = (float *)eosi_alloc(st->scratch_f * sizeof(float), 16);
    if (st->scratch == NULL) { s = EOS_E_OUT_OF_MEMORY; goto fail; }

    *out = st;
    return EOS_OK;

fail:
    eosi_vision_close(st);
    return s;
}

void eosi_vision_close(eosi_vision_t *st) {
    if (st == NULL) return;
    eosi_free(st->blk_ln1_w);  eosi_free(st->blk_ln1_b);
    eosi_free(st->blk_attn_q); eosi_free(st->blk_attn_k);
    eosi_free(st->blk_attn_v); eosi_free(st->blk_attn_o);
    eosi_free(st->blk_ln2_w);  eosi_free(st->blk_ln2_b);
    eosi_free(st->blk_ffn_up); eosi_free(st->blk_ffn_down);
    eosi_free(st->hidden);
    eosi_free(st->out);
    eosi_free(st->scratch);
    eosi_free(st);
}

/* ------------------------------------------------------------------ */
/* eosi_vision_encode                                                  */
/* ------------------------------------------------------------------ */

eos_status_t eosi_vision_encode(eosi_vision_t *st,
                                const float *pixels, size_t n_pixels,
                                const float **out_emb,
                                uint32_t *out_n_tokens) {
    uint32_t n_embd, n_tokens, n_head, head_dim, grid, i, t, L, h;
    float *xn, *Q, *K, *V, *att, *attn_tok, *proj, *ff_up, *ff_down, *patch_buf;
    uint8_t *cursor;
    const float *pos;
    eos_status_t r;

    if (st == NULL || pixels == NULL || out_emb == NULL || out_n_tokens == NULL)
        return EOS_E_INVALID_ARG;
    if (n_pixels != (size_t)st->n_channels * st->image_size * st->image_size)
        return EOS_E_INVALID_ARG;

    n_embd   = st->n_embd;
    n_tokens = st->n_tokens;
    n_head   = st->n_head;
    head_dim = st->head_dim;
    grid     = st->image_size / st->patch_size;

    /* Carve scratch. */
    cursor = (uint8_t *)st->scratch;
    xn        = (float *)cursor; cursor += n_embd * sizeof(float);
    Q         = (float *)cursor; cursor += (size_t)n_tokens * n_embd * sizeof(float);
    K         = (float *)cursor; cursor += (size_t)n_tokens * n_embd * sizeof(float);
    V         = (float *)cursor; cursor += (size_t)n_tokens * n_embd * sizeof(float);
    att       = (float *)cursor; cursor += n_tokens * sizeof(float);
    attn_tok  = (float *)cursor; cursor += n_embd * sizeof(float);
    proj      = (float *)cursor; cursor += n_embd * sizeof(float);
    ff_up     = (float *)cursor; cursor += st->n_ff * sizeof(float);
    ff_down   = (float *)cursor; cursor += n_embd * sizeof(float);
    patch_buf = (float *)cursor; cursor += st->patch_dim * sizeof(float);

    /* 1. Patch embedding. Each patch becomes one token (after optional
     *    CLS). pixels is [C, H, W]; patch p at (py, px) flattens as
     *    [c][dy][dx] to match v.patch_embd.weight columns. */
    for (i = 0; i < st->n_patches; ++i) {
        uint32_t py = (i / grid) * st->patch_size;
        uint32_t px = (i % grid) * st->patch_size;
        uint32_t c, dy, dx, o = 0;
        float *dst = st->hidden + (size_t)(i + st->has_cls) * n_embd;
        for (c = 0; c < st->n_channels; ++c)
            for (dy = 0; dy < st->patch_size; ++dy)
                for (dx = 0; dx < st->patch_size; ++dx) {
                    size_t idx = ((size_t)c * st->image_size + (py + dy))
                                 * st->image_size + (px + dx);
                    patch_buf[o++] = pixels[idx];
                }
        r = linear(st, patch_buf, st->patch_w, st->patch_b, dst,
                   n_embd, st->patch_dim);
        if (r != EOS_OK) return r;
    }

    /* 1b. CLS token. */
    if (st->has_cls) {
        const float *cls = (const float *)eosi_tensor_data(st->cls_embd);
        if (cls == NULL) return EOS_E_FORMAT;
        memcpy(st->hidden, cls, n_embd * sizeof(float));
    }

    /* 2. Add position embeddings. */
    pos = (const float *)eosi_tensor_data(st->pos_embd);
    if (pos == NULL) return EOS_E_FORMAT;
    for (t = 0; t < n_tokens; ++t) {
        float *ht = st->hidden + (size_t)t * n_embd;
        const float *pt = pos + (size_t)t * n_embd;
        for (i = 0; i < n_embd; ++i) ht[i] += pt[i];
    }

    /* 3. Encoder blocks (pre-norm). */
    for (L = 0; L < st->n_layer; ++L) {
        const float scale = 1.0f / sqrtf((float)head_dim);
        const float *ln1w = (const float *)eosi_tensor_data(st->blk_ln1_w[L]);
        const float *ln1b = st->blk_ln1_b[L]
                            ? (const float *)eosi_tensor_data(st->blk_ln1_b[L]) : NULL;
        const float *ln2w = (const float *)eosi_tensor_data(st->blk_ln2_w[L]);
        const float *ln2b = st->blk_ln2_b[L]
                            ? (const float *)eosi_tensor_data(st->blk_ln2_b[L]) : NULL;

        /* 3a. q,k,v for every token from LN1(hidden). */
        for (t = 0; t < n_tokens; ++t) {
            const float *ht = st->hidden + (size_t)t * n_embd;
            layernorm(ht, ln1w, ln1b, st->ln_eps, xn, n_embd);
            r = linear(st, xn, st->blk_attn_q[L], NULL, Q + (size_t)t * n_embd, n_embd, n_embd);
            if (r != EOS_OK) return r;
            r = linear(st, xn, st->blk_attn_k[L], NULL, K + (size_t)t * n_embd, n_embd, n_embd);
            if (r != EOS_OK) return r;
            r = linear(st, xn, st->blk_attn_v[L], NULL, V + (size_t)t * n_embd, n_embd, n_embd);
            if (r != EOS_OK) return r;
        }

        /* 3b. Non-causal multi-head self-attention; result -> W_o ->
         *     residual add into hidden. */
        for (t = 0; t < n_tokens; ++t) {
            for (h = 0; h < n_head; ++h) {
                const float *qh = Q + (size_t)t * n_embd + (size_t)h * head_dim;
                float maxv = -1e30f, sum = 0.0f;
                uint32_t u;
                for (u = 0; u < n_tokens; ++u) {
                    const float *kh = K + (size_t)u * n_embd + (size_t)h * head_dim;
                    float dot = 0.0f;
                    for (i = 0; i < head_dim; ++i) dot += qh[i] * kh[i];
                    att[u] = dot * scale;
                    if (att[u] > maxv) maxv = att[u];
                }
                for (u = 0; u < n_tokens; ++u) { att[u] = expf(att[u] - maxv); sum += att[u]; }
                if (sum > 0.0f) { float inv = 1.0f / sum; for (u = 0; u < n_tokens; ++u) att[u] *= inv; }
                {
                    float *dst = attn_tok + (size_t)h * head_dim;
                    for (i = 0; i < head_dim; ++i) dst[i] = 0.0f;
                    for (u = 0; u < n_tokens; ++u) {
                        const float *vh = V + (size_t)u * n_embd + (size_t)h * head_dim;
                        float a = att[u];
                        for (i = 0; i < head_dim; ++i) dst[i] += a * vh[i];
                    }
                }
            }
            r = linear(st, attn_tok, st->blk_attn_o[L], NULL, proj, n_embd, n_embd);
            if (r != EOS_OK) return r;
            {
                float *ht = st->hidden + (size_t)t * n_embd;
                for (i = 0; i < n_embd; ++i) ht[i] += proj[i];
            }
        }

        /* 3c. MLP: LN2 -> up -> gelu -> down -> residual. */
        for (t = 0; t < n_tokens; ++t) {
            float *ht = st->hidden + (size_t)t * n_embd;
            layernorm(ht, ln2w, ln2b, st->ln_eps, xn, n_embd);
            r = linear(st, xn, st->blk_ffn_up[L], NULL, ff_up, st->n_ff, n_embd);
            if (r != EOS_OK) return r;
            r = st->ops->gelu(ff_up, ff_up, st->n_ff);
            if (r != EOS_OK) return r;
            r = linear(st, ff_up, st->blk_ffn_down[L], NULL, ff_down, n_embd, st->n_ff);
            if (r != EOS_OK) return r;
            for (i = 0; i < n_embd; ++i) ht[i] += ff_down[i];
        }
    }

    /* 4. Encoder norm + mm_proj to decoder embedding dim, per token. */
    {
        const float *enw = (const float *)eosi_tensor_data(st->enc_norm_w);
        const float *enb = st->enc_norm_b
                           ? (const float *)eosi_tensor_data(st->enc_norm_b) : NULL;
        if (enw == NULL) return EOS_E_FORMAT;
        for (t = 0; t < n_tokens; ++t) {
            const float *ht = st->hidden + (size_t)t * n_embd;
            float *ot = st->out + (size_t)t * st->out_embd;
            layernorm(ht, enw, enb, st->ln_eps, xn, n_embd);
            r = linear(st, xn, st->mm_proj_w, st->mm_proj_b, ot, st->out_embd, n_embd);
            if (r != EOS_OK) return r;
        }
    }

    *out_emb = st->out;
    *out_n_tokens = n_tokens;
    return EOS_OK;
}

/* ------------------------------------------------------------------ */
/* Public modality vtable                                              */
/* ------------------------------------------------------------------ */

/*
 * The public eos_modality_vt_t exposes open(session, model, &state)
 * and encode(state, data, len). The session owns the dispatch table
 * (eos_backend_ops_t) that the encoder needs, so — exactly like the
 * text modality — the session constructs the encoder directly via
 * eosi_vision_open / eosi_vision_encode once it drives the feed loop
 * (Phase 3+). These vtable stubs exist only to satisfy the registry
 * and flip the modalities.vision capability bit; they report
 * EOS_E_UNSUPPORTED until the session-feed wiring lands.
 */
static eos_status_t modality_open(eos_session_t *s, eos_model_t *m, void **out) {
    (void)s; (void)m; (void)out;
    return EOS_E_UNSUPPORTED;
}

static eos_status_t modality_encode(void *state, const void *data, size_t len) {
    (void)state; (void)data; (void)len;
    return EOS_E_UNSUPPORTED;
}

static void modality_close(void *state) { (void)state; }

static const eos_modality_vt_t k_vision = {
    "vision-vit", EOS_MODALITY_VISION,
    modality_open, modality_encode, modality_close
};

eos_status_t eosi_modality_vision_register(void) {
    return eos_modality_register(&k_vision);
}

#else /* !EOSLLM_HAVE_MODALITY_VISION */

eos_status_t eosi_modality_vision_register(void) { return EOS_E_UNSUPPORTED; }

#endif
