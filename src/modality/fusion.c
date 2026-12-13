/*
 * src/modality/fusion.c — Phase 3 cross-modal embedding splice.
 *
 * Vision/audio encoders produce a sequence of per-token embedding
 * vectors in the decoder's embedding dimension. Fusion overwrites the
 * placeholder tokens (e.g. <image>, <audio>) in the decoder's input
 * embedding stream with those vectors, leaving the surrounding text
 * embeddings untouched. The number of placeholder positions must match
 * the number of modality tokens supplied.
 *
 * The decoder embedding stream and the placeholder mask are described
 * by an eosi_fusion_target_t (see modality_internal.h); `session_state`
 * points at one.
 */
#include <stddef.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "modality_internal.h"

eos_status_t eosi_fusion_splice(void *session_state,
                                const float *modality_emb, size_t n_tokens) {
    eosi_fusion_target_t *tgt = (eosi_fusion_target_t *)session_state;
    uint32_t t, used;
    size_t   placeholders;

    if (tgt == NULL || tgt->embd == NULL || tgt->is_placeholder == NULL)
        return EOS_E_INVALID_ARG;
    if (tgt->n_embd == 0) return EOS_E_INVALID_ARG;
    if (n_tokens > 0 && modality_emb == NULL) return EOS_E_INVALID_ARG;

    /* The placeholder count must exactly equal the modality token
     * count; otherwise the sequence and the encoder output disagree. */
    placeholders = 0;
    for (t = 0; t < tgt->seq_len; ++t)
        if (tgt->is_placeholder[t]) ++placeholders;
    if (placeholders != n_tokens) return EOS_E_FORMAT;

    /* Overwrite each placeholder embedding, in sequence order, with the
     * next modality embedding vector. */
    used = 0;
    for (t = 0; t < tgt->seq_len; ++t) {
        if (!tgt->is_placeholder[t]) continue;
        memcpy(tgt->embd + (size_t)t * tgt->n_embd,
               modality_emb + (size_t)used * tgt->n_embd,
               (size_t)tgt->n_embd * sizeof(float));
        ++used;
    }

    return EOS_OK;
}
