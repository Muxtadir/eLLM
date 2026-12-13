/*
 * src/modality/modality_internal.h
 */
#ifndef EOSI_MODALITY_INTERNAL_H
#define EOSI_MODALITY_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"

eos_status_t eosi_modality_text_register  (void);
eos_status_t eosi_modality_vision_register(void);
eos_status_t eosi_modality_audio_register (void);

/*
 * Cross-modal fusion splice target.
 *
 * Describes the decoder's *input embedding stream* for one sequence:
 *   embd[seq_len][n_embd]   row-major, one embedding vector per
 *                           sequence position (already filled with the
 *                           text token embeddings).
 *   is_placeholder[seq_len] 1 where the position currently holds a
 *                           modality placeholder token (e.g. <image>)
 *                           that must be overwritten by a modality
 *                           embedding, 0 for a real text token.
 *
 * eosi_fusion_splice overwrites the embeddings at the placeholder
 * positions, in order, with the encoder's per-token embeddings. The
 * number of placeholder positions must equal the number of modality
 * tokens supplied; surrounding (text) embeddings are left untouched.
 */
typedef struct eosi_fusion_target {
    float         *embd;            /* [seq_len * n_embd], owned by caller */
    const uint8_t *is_placeholder;  /* [seq_len]                           */
    uint32_t       seq_len;
    uint32_t       n_embd;
} eosi_fusion_target_t;

/*
 * Splice `n_tokens` modality embedding vectors (modality_emb is
 * [n_tokens * target->n_embd], row-major) into the placeholder
 * positions of the decoder embedding stream described by
 * `session_state` (an eosi_fusion_target_t *).
 *
 * Returns EOS_E_INVALID_ARG on NULL args or a zero n_embd, and
 * EOS_E_FORMAT when the placeholder count does not equal n_tokens.
 */
eos_status_t eosi_fusion_splice(void *session_state,
                                const float *modality_emb, size_t n_tokens);

eos_status_t eosi_modality_register_all(void);

#endif
