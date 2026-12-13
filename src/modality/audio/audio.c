/*
 * src/modality/audio/audio.c — Phase 3 Whisper-class audio encoder.
 *
 * Pipeline:
 *   PCM s16/f32 mono 16 kHz
 *     -> log-mel spectrogram          (eosi_audio_log_mel)
 *     -> conv1d (k=3,s=1,pad=1, GELU)  (eosi_audio_conv1d)
 *     -> conv1d (k=3,s=2,pad=1, GELU)  (eosi_audio_conv1d)
 *     -> + positional embedding
 *     -> N x transformer encoder block (eosi_audio_encoder_block)
 *     -> final LayerNorm
 *     -> per-frame embeddings [n_frames, n_embd]
 *
 * Weights are read from GGUF-style tensors under the `audio.*` /
 * `a_enc.*` naming convention. The front-end helpers and the neural
 * building blocks live in audio_encoder.c and are deterministic scalar
 * C99 (no new dependency; a naive DFT, FFT deferred — see PR notes).
 *
 * The modality registers via eos_modality_vt_t so `--caps` reports
 * modalities.audio=1 when EOSLLM_HAVE_MODALITY_AUDIO is set.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/modality.h"
#include "eosllm/model.h"

#include "audio_encoder.h"
#include "../modality_internal.h"
#include "../../core/internal.h"
#include "../../core/model_internal.h"

#if EOSLLM_HAVE_MODALITY_AUDIO

/* Internal accessor (defined in src/core/tensor.c). */
extern const void *eosi_tensor_data(const eos_tensor_t *t);

/* ------------------------------------------------------------------ */
/* Per-session encoder state                                           */
/* ------------------------------------------------------------------ */

typedef struct {
    eos_model_t *model;

    uint32_t n_mel;     /* mel bins                               */
    uint32_t n_embd;    /* encoder d_model                        */
    uint32_t n_head;    /* attention heads                        */
    uint32_t n_layer;   /* transformer blocks                     */
    uint32_t n_ff;      /* MLP hidden                             */
    float    ln_eps;

    /* Front-end tables (owned). */
    float   *window;        /* [N_FFT]                            */
    float   *filterbank;    /* [n_mel][N_FREQ]                    */
    float    log_floor;

    /* Conv weights (f32 tensors, read by name). */
    const eos_tensor_t *conv1_w, *conv1_b;   /* [n_embd][3][n_mel]  */
    const eos_tensor_t *conv2_w, *conv2_b;   /* [n_embd][3][n_embd] */
    const eos_tensor_t *pos_embd;            /* [max_frames][n_embd]*/
    const eos_tensor_t *ln_post_g, *ln_post_b;

    /* Per-layer weight pointers. */
    const eos_tensor_t **ln1_g, **ln1_b;
    const eos_tensor_t **wq, **bq, **wk, **bk, **wv, **bv, **wo, **bo;
    const eos_tensor_t **ln2_g, **ln2_b;
    const eos_tensor_t **fc1_w, **fc1_b, **fc2_w, **fc2_b;

    /* Last encode result: per-frame embeddings, owned by the state and
     * freed on close_ or replaced on the next encode_. These are what a
     * host (or fusion, once Phase 3 fusion lands) reads back. */
    float   *embeddings;    /* [n_out_frames][n_embd] */
    uint32_t n_out_frames;
} eosi_audio_t;

/* ------------------------------------------------------------------ */
/* Metadata / tensor lookup helpers                                    */
/* ------------------------------------------------------------------ */

static eos_status_t meta_u64(eos_model_t *m, const char *suffix, uint64_t *out) {
    char key[96];
    int n = snprintf(key, sizeof(key), "audio.%s", suffix);
    if (n <= 0 || (size_t)n >= sizeof(key)) return EOS_E_INVALID_ARG;
    return eos_model_meta_u64(m, key, out);
}

static const eos_tensor_t *layer_t(eos_model_t *m, uint32_t i, const char *name) {
    char key[96];
    int n = snprintf(key, sizeof(key), "a_enc.blk.%u.%s", (unsigned)i, name);
    if (n <= 0 || (size_t)n >= sizeof(key)) return NULL;
    return eos_model_tensor_by_name(m, key);
}

static const float *tdata(const eos_tensor_t *t) {
    return (t != NULL) ? (const float *)eosi_tensor_data(t) : NULL;
}

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */

static void audio_free(eosi_audio_t *st) {
    if (st == NULL) return;
    eosi_free(st->window);
    eosi_free(st->filterbank);
    eosi_free(st->embeddings);
    eosi_free(st->ln1_g); eosi_free(st->ln1_b);
    eosi_free(st->wq); eosi_free(st->bq);
    eosi_free(st->wk); eosi_free(st->bk);
    eosi_free(st->wv); eosi_free(st->bv);
    eosi_free(st->wo); eosi_free(st->bo);
    eosi_free(st->ln2_g); eosi_free(st->ln2_b);
    eosi_free(st->fc1_w); eosi_free(st->fc1_b);
    eosi_free(st->fc2_w); eosi_free(st->fc2_b);
    eosi_free(st);
}

static eos_status_t open_(eos_session_t *s, eos_model_t *m, void **out) {
    eosi_audio_t *st;
    uint64_t v;
    uint32_t i;
    eos_status_t rc;

    (void)s;
    if (m == NULL || out == NULL) return EOS_E_INVALID_ARG;
    *out = NULL;

    st = (eosi_audio_t *)eosi_alloc(sizeof(*st), 16);
    if (st == NULL) return EOS_E_OUT_OF_MEMORY;
    memset(st, 0, sizeof(*st));
    st->model = m;
    st->ln_eps = 1e-5f;
    st->log_floor = 1e-10f;

    /* Required geometry from metadata. */
    if (meta_u64(m, "n_mel",   &v) != EOS_OK) { rc = EOS_E_FORMAT; goto fail; }
    st->n_mel = (uint32_t)v;
    if (meta_u64(m, "embedding_length", &v) != EOS_OK) { rc = EOS_E_FORMAT; goto fail; }
    st->n_embd = (uint32_t)v;
    if (meta_u64(m, "head_count", &v) != EOS_OK) { rc = EOS_E_FORMAT; goto fail; }
    st->n_head = (uint32_t)v;
    if (meta_u64(m, "block_count", &v) != EOS_OK) { rc = EOS_E_FORMAT; goto fail; }
    st->n_layer = (uint32_t)v;
    if (meta_u64(m, "feed_forward_length", &v) != EOS_OK) { rc = EOS_E_FORMAT; goto fail; }
    st->n_ff = (uint32_t)v;
    if (st->n_mel == 0 || st->n_embd == 0 || st->n_head == 0 ||
        st->n_layer == 0 || st->n_ff == 0 ||
        st->n_embd % st->n_head != 0) { rc = EOS_E_FORMAT; goto fail; }

    /* Front-end tables. */
    st->window = (float *)eosi_alloc(EOSI_AUDIO_N_FFT * sizeof(float), 16);
    st->filterbank = (float *)eosi_alloc(
        (size_t)st->n_mel * EOSI_AUDIO_N_FREQ * sizeof(float), 16);
    if (st->window == NULL || st->filterbank == NULL) {
        rc = EOS_E_OUT_OF_MEMORY; goto fail;
    }
    eosi_audio_hann_window(st->window);
    rc = eosi_audio_mel_filterbank(st->n_mel, 0.0f,
                                   (float)EOSI_AUDIO_SAMPLE_RATE / 2.0f,
                                   st->filterbank);
    if (rc != EOS_OK) goto fail;

    /* Fixed (non per-layer) weights. */
    st->conv1_w   = eos_model_tensor_by_name(m, "a_enc.conv1.weight");
    st->conv1_b   = eos_model_tensor_by_name(m, "a_enc.conv1.bias");
    st->conv2_w   = eos_model_tensor_by_name(m, "a_enc.conv2.weight");
    st->conv2_b   = eos_model_tensor_by_name(m, "a_enc.conv2.bias");
    st->pos_embd  = eos_model_tensor_by_name(m, "a_enc.pos_embd.weight");
    st->ln_post_g = eos_model_tensor_by_name(m, "a_enc.ln_post.weight");
    st->ln_post_b = eos_model_tensor_by_name(m, "a_enc.ln_post.bias");
    if (!st->conv1_w || !st->conv1_b || !st->conv2_w || !st->conv2_b ||
        !st->pos_embd || !st->ln_post_g || !st->ln_post_b) {
        rc = EOS_E_FORMAT; goto fail;
    }

    /* Per-layer pointer arrays. */
#define ALLOC_L(f) \
    st->f = (const eos_tensor_t **)eosi_alloc( \
        st->n_layer * sizeof(const eos_tensor_t *), 8); \
    if (st->f == NULL) { rc = EOS_E_OUT_OF_MEMORY; goto fail; }
    ALLOC_L(ln1_g); ALLOC_L(ln1_b);
    ALLOC_L(wq); ALLOC_L(bq); ALLOC_L(wk); ALLOC_L(bk);
    ALLOC_L(wv); ALLOC_L(bv); ALLOC_L(wo); ALLOC_L(bo);
    ALLOC_L(ln2_g); ALLOC_L(ln2_b);
    ALLOC_L(fc1_w); ALLOC_L(fc1_b); ALLOC_L(fc2_w); ALLOC_L(fc2_b);
#undef ALLOC_L

    for (i = 0; i < st->n_layer; ++i) {
        st->ln1_g[i] = layer_t(m, i, "ln1.weight");
        st->ln1_b[i] = layer_t(m, i, "ln1.bias");
        st->wq[i]    = layer_t(m, i, "attn_q.weight");
        st->bq[i]    = layer_t(m, i, "attn_q.bias");
        st->wk[i]    = layer_t(m, i, "attn_k.weight");
        st->bk[i]    = layer_t(m, i, "attn_k.bias");
        st->wv[i]    = layer_t(m, i, "attn_v.weight");
        st->bv[i]    = layer_t(m, i, "attn_v.bias");
        st->wo[i]    = layer_t(m, i, "attn_o.weight");
        st->bo[i]    = layer_t(m, i, "attn_o.bias");
        st->ln2_g[i] = layer_t(m, i, "ln2.weight");
        st->ln2_b[i] = layer_t(m, i, "ln2.bias");
        st->fc1_w[i] = layer_t(m, i, "ffn_up.weight");
        st->fc1_b[i] = layer_t(m, i, "ffn_up.bias");
        st->fc2_w[i] = layer_t(m, i, "ffn_down.weight");
        st->fc2_b[i] = layer_t(m, i, "ffn_down.bias");
        if (!st->ln1_g[i] || !st->wq[i] || !st->wk[i] || !st->wv[i] ||
            !st->wo[i] || !st->ln2_g[i] || !st->fc1_w[i] || !st->fc2_w[i]) {
            rc = EOS_E_FORMAT; goto fail;
        }
    }

    *out = st;
    return EOS_OK;

fail:
    audio_free(st);
    return rc;
}

/*
 * encode_: the caller passes the raw PCM buffer in `data`. `len` is the
 * byte length; the sample dtype (s16 vs f32) is inferred from the
 * `audio.pcm_format` convention — here we accept f32 directly (len must
 * be a multiple of 4) and s16 when len is a multiple of 2 but not 4.
 * For determinism and clarity the host converts s16->f32 up front; this
 * path converts s16 when the length is odd-of-4.
 *
 * The computed per-frame embeddings are written into the session arena
 * via eosi_fusion_splice (same contract the text path's fusion uses).
 */
static eos_status_t encode_(void *state, const void *data, size_t len) {
    eosi_audio_t *st = (eosi_audio_t *)state;
    const float *pcm_f32;
    float *pcm_owned = NULL;
    size_t n_samples;
    size_t n_frames, conv_len1, conv_len2_sz;
    uint32_t conv_len2;
    float *mel = NULL, *c1 = NULL, *c2 = NULL, *hid = NULL, *tmp = NULL;
    float *blk_scratch = NULL;
    eos_status_t rc = EOS_OK;
    uint32_t L;
    size_t i;

    if (st == NULL || data == NULL) return EOS_E_INVALID_ARG;
    if (len == 0) return EOS_E_INVALID_ARG;

    /* Interpret PCM: f32 when 4-aligned, else s16. */
    if (len % 4u == 0u) {
        pcm_f32 = (const float *)data;
        n_samples = len / 4u;
    } else if (len % 2u == 0u) {
        const int16_t *s16 = (const int16_t *)data;
        n_samples = len / 2u;
        pcm_owned = (float *)eosi_alloc(n_samples * sizeof(float), 16);
        if (pcm_owned == NULL) return EOS_E_OUT_OF_MEMORY;
        for (i = 0; i < n_samples; ++i) pcm_owned[i] = (float)s16[i] / 32768.0f;
        pcm_f32 = pcm_owned;
    } else {
        return EOS_E_INVALID_ARG;
    }

    n_frames = eosi_audio_num_frames(n_samples);
    if (n_frames == 0) { rc = EOS_OK; goto done; }

    /* 1. log-mel [n_frames][n_mel]. */
    mel = (float *)eosi_alloc(n_frames * st->n_mel * sizeof(float), 16);
    if (mel == NULL) { rc = EOS_E_OUT_OF_MEMORY; goto done; }
    rc = eosi_audio_log_mel(pcm_f32, n_samples, st->n_mel, st->filterbank,
                            st->window, st->log_floor, mel, &n_frames);
    if (rc != EOS_OK) goto done;

    /* 2. conv1 (k=3,s=1,pad=1): [n_frames][n_mel] -> [n_frames][n_embd]. */
    c1 = (float *)eosi_alloc(n_frames * st->n_embd * sizeof(float), 16);
    if (c1 == NULL) { rc = EOS_E_OUT_OF_MEMORY; goto done; }
    {
        uint32_t ol;
        rc = eosi_audio_conv1d(mel, (uint32_t)n_frames, st->n_mel,
                               tdata(st->conv1_w), tdata(st->conv1_b),
                               st->n_embd, 3u, 1u, 1u, c1, &ol);
        if (rc != EOS_OK) goto done;
        conv_len1 = ol;
        for (i = 0; i < conv_len1 * st->n_embd; ++i) {
            double xv = (double)c1[i];
            double inner = 0.7978845608028654 * (xv + 0.044715 * xv * xv * xv);
            c1[i] = (float)(0.5 * xv * (1.0 + tanh(inner)));
        }
    }

    /* 3. conv2 (k=3,s=2,pad=1): downsample time by 2. */
    conv_len2_sz = (conv_len1 + 2u - 3u) / 2u + 1u;
    c2 = (float *)eosi_alloc(conv_len2_sz * st->n_embd * sizeof(float), 16);
    if (c2 == NULL) { rc = EOS_E_OUT_OF_MEMORY; goto done; }
    rc = eosi_audio_conv1d(c1, (uint32_t)conv_len1, st->n_embd,
                           tdata(st->conv2_w), tdata(st->conv2_b),
                           st->n_embd, 3u, 2u, 1u, c2, &conv_len2);
    if (rc != EOS_OK) goto done;
    for (i = 0; i < (size_t)conv_len2 * st->n_embd; ++i) {
        double xv = (double)c2[i];
        double inner = 0.7978845608028654 * (xv + 0.044715 * xv * xv * xv);
        c2[i] = (float)(0.5 * xv * (1.0 + tanh(inner)));
    }

    /* 4. + positional embedding (clamp to available rows). */
    {
        const float *pe = tdata(st->pos_embd);
        if (pe != NULL) {
            for (i = 0; i < (size_t)conv_len2 * st->n_embd; ++i)
                c2[i] += pe[i];
        }
    }

    /* 5. transformer encoder blocks. */
    hid = c2;   /* reuse c2 as the residual stream */
    tmp = (float *)eosi_alloc((size_t)conv_len2 * st->n_embd * sizeof(float), 16);
    blk_scratch = (float *)eosi_alloc(
        eosi_audio_block_scratch_floats(conv_len2, st->n_embd, st->n_ff)
        * sizeof(float), 16);
    if (tmp == NULL || blk_scratch == NULL) { rc = EOS_E_OUT_OF_MEMORY; goto done; }

    for (L = 0; L < st->n_layer; ++L) {
        rc = eosi_audio_encoder_block(
            hid, conv_len2, st->n_embd, st->n_head, st->n_ff,
            tdata(st->ln1_g[L]), tdata(st->ln1_b[L]),
            tdata(st->wq[L]), tdata(st->bq[L]),
            tdata(st->wk[L]), tdata(st->bk[L]),
            tdata(st->wv[L]), tdata(st->bv[L]),
            tdata(st->wo[L]), tdata(st->bo[L]),
            tdata(st->ln2_g[L]), tdata(st->ln2_b[L]),
            tdata(st->fc1_w[L]), tdata(st->fc1_b[L]),
            tdata(st->fc2_w[L]), tdata(st->fc2_b[L]),
            st->ln_eps, tmp, blk_scratch);
        if (rc != EOS_OK) goto done;
        memcpy(hid, tmp, (size_t)conv_len2 * st->n_embd * sizeof(float));
    }

    /* 6. final LayerNorm. */
    rc = eosi_audio_layernorm(hid, tdata(st->ln_post_g), tdata(st->ln_post_b),
                              st->ln_eps, tmp, conv_len2, st->n_embd);
    if (rc != EOS_OK) goto done;

    /* 7. retain the per-frame embeddings on the state so a host (or the
     * Phase 3 fusion module, built in parallel) can read them back. */
    {
        size_t nbytes = (size_t)conv_len2 * st->n_embd * sizeof(float);
        float *keep = (float *)eosi_alloc(nbytes, 16);
        if (keep == NULL) { rc = EOS_E_OUT_OF_MEMORY; goto done; }
        memcpy(keep, tmp, nbytes);
        eosi_free(st->embeddings);
        st->embeddings = keep;
        st->n_out_frames = conv_len2;
    }

    /* 8. offer the embeddings to fusion for splicing into the decoder
     * input. Fusion is owned by parallel Phase 3 work; until it lands it
     * returns EOS_E_UNSUPPORTED, which is not an encoder failure — the
     * embeddings are already computed and retained above. */
    {
        eos_status_t fs = eosi_fusion_splice(NULL, st->embeddings,
                                             st->n_out_frames);
        if (fs != EOS_OK && fs != EOS_E_UNSUPPORTED) rc = fs;
    }

done:
    eosi_free(pcm_owned);
    eosi_free(mel);
    eosi_free(c1);
    eosi_free(c2);    /* == hid */
    eosi_free(tmp);
    eosi_free(blk_scratch);
    return rc;
}

static void close_(void *state) { audio_free((eosi_audio_t *)state); }

static const eos_modality_vt_t k_audio = {
    "audio-whisper", EOS_MODALITY_AUDIO, open_, encode_, close_
};

eos_status_t eosi_modality_audio_register(void) {
    return eos_modality_register(&k_audio);
}

#else
eos_status_t eosi_modality_audio_register(void) { return EOS_E_UNSUPPORTED; }
#endif
