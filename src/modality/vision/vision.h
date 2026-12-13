/*
 * src/modality/vision/vision.h — internal interface for the vision
 * modality (ViT / SigLIP / LLaVA-family image encoder).
 *
 * The encoder turns a normalized RGB pixel buffer into a sequence of
 * per-token embedding vectors in the *decoder's* embedding dimension,
 * ready for fusion.c to splice over the placeholder image tokens.
 *
 * Forward chain (pre-norm ViT, LLaVA tensor names):
 *   patch-embed (linear over flattened patches)  v.patch_embd.{weight,bias}
 *   + optional CLS token                          v.cls_embd.weight
 *   + position embeddings                         v.position_embd.weight
 *   N x encoder block:
 *       LayerNorm -> MHSA (non-causal) -> residual
 *       LayerNorm -> MLP (up, gelu, down) -> residual
 *     v.blk.{i}.{attn_q,attn_k,attn_v,attn_o,ffn_up,ffn_down}.weight
 *   encoder norm                                   v.encoder_norm.weight
 *   mm_proj (linear to decoder embd dim)           v.mm_proj.{weight,bias}
 */
#ifndef EOSI_MODALITY_VISION_H
#define EOSI_MODALITY_VISION_H

#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/model.h"
#include "eosllm/tensor.h"
#include "eosllm/backend.h"

#if EOSLLM_HAVE_MODALITY_VISION

/*
 * Per-session vision encoder state. All weight tensors are borrowed
 * from the model (not copied); the scratch/output buffers are owned.
 */
typedef struct {
    eos_model_t             *model;
    const eos_backend_ops_t *ops;

    /* Architecture parameters (from model metadata). */
    uint32_t n_embd;       /* encoder hidden size                        */
    uint32_t n_layer;      /* encoder block count                        */
    uint32_t n_head;       /* attention head count                       */
    uint32_t head_dim;     /* n_embd / n_head                            */
    uint32_t n_ff;         /* MLP intermediate size                      */
    uint32_t patch_size;   /* square patch edge, pixels                  */
    uint32_t image_size;   /* square input edge, pixels                  */
    uint32_t n_channels;   /* input channels (3 for RGB)                 */
    uint32_t has_cls;      /* 1 if a CLS token is prepended              */
    uint32_t out_embd;     /* decoder embedding dim (mm_proj output)     */
    uint32_t patch_dim;    /* n_channels * patch_size * patch_size       */
    uint32_t n_patches;    /* (image_size/patch_size)^2                  */
    uint32_t n_tokens;     /* n_patches + has_cls                        */
    float    ln_eps;       /* LayerNorm epsilon                          */

    /* Borrowed weight tensors. */
    const eos_tensor_t  *patch_w;        /* [n_embd, patch_dim]          */
    const eos_tensor_t  *patch_b;        /* [n_embd] (optional)          */
    const eos_tensor_t  *pos_embd;       /* [n_tokens, n_embd]           */
    const eos_tensor_t  *cls_embd;       /* [n_embd] (optional)          */
    const eos_tensor_t  *enc_norm_w;     /* [n_embd]                     */
    const eos_tensor_t  *enc_norm_b;     /* [n_embd] (optional)          */
    const eos_tensor_t  *mm_proj_w;      /* [out_embd, n_embd]           */
    const eos_tensor_t  *mm_proj_b;      /* [out_embd] (optional)        */

    const eos_tensor_t **blk_ln1_w;      /* [n_layer] each [n_embd]      */
    const eos_tensor_t **blk_ln1_b;
    const eos_tensor_t **blk_attn_q;     /* [n_embd, n_embd]             */
    const eos_tensor_t **blk_attn_k;
    const eos_tensor_t **blk_attn_v;
    const eos_tensor_t **blk_attn_o;
    const eos_tensor_t **blk_ln2_w;
    const eos_tensor_t **blk_ln2_b;
    const eos_tensor_t **blk_ffn_up;     /* [n_ff, n_embd]               */
    const eos_tensor_t **blk_ffn_down;   /* [n_embd, n_ff]               */

    /* Owned buffers. */
    float *hidden;      /* [n_tokens, n_embd]   token hidden states      */
    float *out;         /* [n_tokens, out_embd] final per-token embeds   */
    float *scratch;     /* work area (see vision.c for layout)           */
    size_t scratch_f;   /* scratch length in floats                      */
} eosi_vision_t;

/* Build encoder state: look up tensors, read metadata, size buffers. */
eos_status_t eosi_vision_open(eos_model_t *model,
                              const eos_backend_ops_t *ops,
                              eosi_vision_t **out);

/*
 * Run the encoder over one image. `pixels` is RGB [n_channels, H, W]
 * (row-major, normalized to [-1,+1], H==W==image_size). On success,
 * *out_emb points at st->out ([n_tokens, out_embd], owned by st) and
 * *out_n_tokens is set to n_tokens.
 */
eos_status_t eosi_vision_encode(eosi_vision_t *st,
                                const float *pixels, size_t n_pixels,
                                const float **out_emb,
                                uint32_t *out_n_tokens);

void eosi_vision_close(eosi_vision_t *st);

eos_status_t eosi_modality_vision_register(void);

#endif /* EOSLLM_HAVE_MODALITY_VISION */

#endif /* EOSI_MODALITY_VISION_H */
