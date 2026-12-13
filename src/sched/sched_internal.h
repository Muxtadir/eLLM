/*
 * src/sched/sched_internal.h
 */
#ifndef EOSI_SCHED_INTERNAL_H
#define EOSI_SCHED_INTERNAL_H

#include "eosllm/eosllm.h"

eos_status_t eosi_sched_greedy_register  (void);
eos_status_t eosi_sched_deadline_register(void);
eos_status_t eosi_sched_batched_register (void);

eos_status_t eosi_sched_register_all(void);

/* Phase 5 helpers. paged_kv is still a stub; speculative is real. */
eos_status_t eosi_paged_kv_init   (void);
eos_status_t eosi_speculative_init(void);

eos_status_t eosi_sched_speculative_register(void);

/*
 * Speculative decoding, decoupled from how logits are produced.
 *
 * A "logits provider" is a single autoregressive decoder: given the
 * token to feed next, it advances its own internal position by one and
 * writes `n_vocab` logits. The real engine wires this to
 * eosi_text_step() over an eosi_text_t; the unit tests wire it to a
 * tiny synthetic decoder so the accept/reject logic is exercised
 * deterministically on any host with no model file.
 *
 * eosi_spec_run() performs ONE speculative round:
 *   - the draft provider proposes up to K tokens by greedy argmax,
 *     each fed back into itself;
 *   - the main provider verifies them in order, also by greedy argmax,
 *     accepting the longest matching prefix and emitting its own
 *     correction at the first mismatch (or a bonus token when the whole
 *     draft is accepted).
 *
 * The emitted tokens in out_tokens[0..*out_n-1] are, by construction,
 * EXACTLY the tokens plain greedy decoding of the main provider would
 * produce from the same seed: every emitted token is the main
 * provider's own argmax after being fed the previously-emitted token.
 * Speculation only changes how many main-provider steps a true batched
 * backend could fuse; it never changes the token stream.
 *
 * Contract:
 *   seed_token  — the token already chosen; fed to main first.
 *   K           — lookahead (1..EOS_SPEC_MAX_LOOKAHEAD).
 *   out_tokens  — caller buffer of at least K+1 entries.
 *   *out_n      — number of tokens emitted (>= 1).
 *   *out_accepted — number of draft tokens accepted this round (0..K),
 *                   reported for metrics/tests; may be NULL.
 * Returns the first non-OK status from either provider, else EOS_OK.
 */
typedef struct eosi_spec_lp {
    void        *ctx;
    uint32_t     n_vocab;
    eos_status_t (*step)(void *ctx, uint32_t in_token, float *out_logits);
} eosi_spec_lp_t;

eos_status_t eosi_spec_run(const eosi_spec_lp_t *draft,
                           const eosi_spec_lp_t *main_lp,
                           uint32_t seed_token,
                           uint32_t K,
                           float   *draft_logits,  /* scratch, n_vocab */
                           float   *main_logits,   /* scratch, n_vocab */
                           uint32_t *out_tokens,   /* >= K+1 entries */
                           uint32_t *out_n,
                           uint32_t *out_accepted);

/* Greedy scheduler attach helpers (used by session.c). The "text"
 * pointer is an opaque eosi_text_t* (the scheduler treats it as a
 * void* and forwards it back to the modality on each step). */
void eosi_greedy_attach(void *state, void *text, float *logits);
void eosi_greedy_seed  (void *state, uint32_t token);

/* Speculative scheduler attach helpers (used by session.c). main_text
 * and draft_text are opaque eosi_text_t*; draft_text may be NULL (main
 * drafts for itself, K=1 fallback). The two logits buffers are n_vocab
 * scratch; K is the lookahead. */
void eosi_speculative_attach(void *state, void *main_text, void *draft_text,
                             float *main_logits, float *draft_logits,
                             uint32_t K);
void eosi_speculative_seed  (void *state, uint32_t token);

#endif
