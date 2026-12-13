/*
 * src/sched/speculative.c — Phase 5 speculative decoding.
 *
 * Pairs a small "draft" model with the main model: the draft proposes
 * K tokens ahead, the main model verifies them, and we accept the
 * longest greedy-matching prefix and correct the first mismatch.
 *
 * Correctness guarantee (the whole point): under greedy main-model
 * decoding the emitted token stream is IDENTICAL, token-for-token, to
 * plain greedy decoding of the main model. Every token this scheduler
 * returns is the main model's own argmax after being fed the
 * previously-returned token, so the draft can only change how many
 * main-model steps a batched backend could fuse — never the result.
 *
 * Design: the accept/reject algorithm (eosi_spec_run) is written
 * against a "logits provider" abstraction rather than against the text
 * decoder directly. The live engine wires both providers to
 * eosi_text_step(); the unit tests wire them to tiny synthetic
 * decoders so the logic runs deterministically on any host with no
 * model file. This file also implements the eos_sched_vt_t so the
 * scheduler registry and eos_caps() reflect "speculative".
 */
#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/scheduler.h"

#include "sched_internal.h"

/* ------------------------------------------------------------------ */
/* Core algorithm: provider-based, no engine dependency.               */
/* ------------------------------------------------------------------ */

static uint32_t argmax(const float *logits, uint32_t n) {
    uint32_t i, best = 0;
    float    bestv;
    bestv = logits[0];
    for (i = 1; i < n; ++i) {
        if (logits[i] > bestv) { bestv = logits[i]; best = i; }
    }
    return best;
}

eos_status_t eosi_spec_run(const eosi_spec_lp_t *draft,
                           const eosi_spec_lp_t *main_lp,
                           uint32_t seed_token,
                           uint32_t K,
                           float   *draft_logits,
                           float   *main_logits,
                           uint32_t *out_tokens,
                           uint32_t *out_n,
                           uint32_t *out_accepted) {
    uint32_t proposals[EOS_SPEC_MAX_LOOKAHEAD];
    uint32_t n_prop = 0;
    uint32_t n_out  = 0;
    uint32_t accepted = 0;
    uint32_t feed, j;
    eos_status_t s;

    if (draft == NULL || main_lp == NULL ||
        draft_logits == NULL || main_logits == NULL ||
        out_tokens == NULL || out_n == NULL) {
        return EOS_E_INVALID_ARG;
    }
    if (K == 0 || K > EOS_SPEC_MAX_LOOKAHEAD) return EOS_E_INVALID_ARG;
    if (draft->step == NULL || main_lp->step == NULL) return EOS_E_INVALID_ARG;
    if (draft->n_vocab == 0 || main_lp->n_vocab == 0) return EOS_E_INVALID_ARG;

    /*
     * 1. Draft proposes K tokens by greedy argmax, feeding its own
     *    output back in. Starts from the shared seed token.
     */
    feed = seed_token;
    for (j = 0; j < K; ++j) {
        s = draft->step(draft->ctx, feed, draft_logits);
        if (s != EOS_OK) return s;
        proposals[j] = argmax(draft_logits, draft->n_vocab);
        feed = proposals[j];
        ++n_prop;
    }

    /*
     * 2. Main verifies. Feed the seed first; its argmax is what greedy
     *    would emit at this position (m_1). Compare against proposal j.
     *    - match  → accept the proposal, feed it, continue;
     *    - mismatch → emit the main argmax as the correction and stop
     *      the round. The accepted prefix plus this correction are
     *      exactly greedy's tokens for these positions.
     */
    feed = seed_token;
    for (j = 0; j < n_prop; ++j) {
        uint32_t m;
        s = main_lp->step(main_lp->ctx, feed, main_logits);
        if (s != EOS_OK) return s;
        m = argmax(main_logits, main_lp->n_vocab);
        out_tokens[n_out++] = m;          /* always greedy's own token */
        if (m != proposals[j]) {
            /* First mismatch: correction already emitted; stop. */
            goto done;
        }
        ++accepted;
        feed = m;                          /* == proposals[j] */
    }

    /*
     * 3. Whole draft accepted: run main once more to emit the bonus
     *    token greedy would produce next (this is the "+1 free token"
     *    of speculative decoding). Still the main model's own argmax.
     */
    s = main_lp->step(main_lp->ctx, feed, main_logits);
    if (s != EOS_OK) return s;
    out_tokens[n_out++] = argmax(main_logits, main_lp->n_vocab);

done:
    *out_n = n_out;
    if (out_accepted != NULL) *out_accepted = accepted;
    return EOS_OK;
}

/* ------------------------------------------------------------------ */
/* Scheduler vtable (live engine).                                     */
/* ------------------------------------------------------------------ */

#if EOSLLM_HAVE_SCHED_SPECULATIVE

#include "../core/internal.h"
#include "../modality/text/text.h"

/*
 * The scheduler emits one token per step() to honour the vtable
 * contract, but speculative decoding naturally produces a burst of
 * 1..K+1 tokens per verification round. We run a round when the buffer
 * is empty and drain it across subsequent step() calls.
 */
typedef struct {
    eosi_text_t *main_text;   /* set by session.c after open */
    eosi_text_t *draft_text;  /* NULL ⇒ main used as its own draft */
    float       *main_logits; /* n_vocab scratch */
    float       *draft_logits;/* n_vocab scratch */
    uint32_t     K;
    uint32_t     seed;        /* token to feed the next round */

    uint32_t     buf[EOS_SPEC_MAX_LOOKAHEAD + 1];
    uint32_t     buf_n;
    uint32_t     buf_i;
} spec_state_t;

/* Logits-provider adaptor over eosi_text_step. */
static eos_status_t text_lp_step(void *ctx, uint32_t in_token,
                                 float *out_logits) {
    return eosi_text_step((eosi_text_t *)ctx, in_token, out_logits);
}

static eos_status_t spec_open(eos_session_t *s, void **out_state) {
    spec_state_t *ss;
    (void)s;
    ss = (spec_state_t *)eosi_alloc(sizeof(*ss), 16);
    if (ss == NULL) {
        EOSI_LOG_ERROR("sched/speculative: alloc failed for state");
        return EOS_E_OUT_OF_MEMORY;
    }
    ss->main_text    = NULL;
    ss->draft_text   = NULL;
    ss->main_logits  = NULL;
    ss->draft_logits = NULL;
    ss->K            = 4;
    ss->seed         = 0;
    ss->buf_n        = 0;
    ss->buf_i        = 0;
    *out_state = ss;
    return EOS_OK;
}

static eos_status_t spec_step(void *state, uint32_t *out_token) {
    spec_state_t *ss = (spec_state_t *)state;
    eos_status_t s;
    if (ss == NULL || out_token == NULL) {
        EOSI_LOG_ERROR("sched/speculative: NULL state or out_token");
        return EOS_E_INVALID_ARG;
    }
    if (ss->main_text == NULL || ss->main_logits == NULL ||
        ss->draft_logits == NULL) {
        EOSI_LOG_ERROR("sched/speculative: state not attached "
                       "(eosi_speculative_attach was not called)");
        return EOS_E_INTERNAL;
    }

    /* Refill the burst buffer if drained. */
    if (ss->buf_i >= ss->buf_n) {
        eosi_spec_lp_t main_lp, draft_lp;
        uint32_t n = 0, accepted = 0;

        main_lp.ctx     = ss->main_text;
        main_lp.n_vocab = ss->main_text->n_vocab;
        main_lp.step    = text_lp_step;

        /*
         * No distinct draft model ⇒ the main model drafts for itself.
         * That cannot run on one eosi_text_t (the draft and main passes
         * would interleave positions in a single KV cache), so without
         * a separate draft decoder we fall back to a K=1 round: one
         * main step, which is exactly plain greedy. The equivalence
         * guarantee is preserved; only the batching opportunity is
         * skipped. A separate draft_text (its own KV cache) runs the
         * full K-token round.
         */
        if (ss->draft_text != NULL) {
            draft_lp.ctx     = ss->draft_text;
            draft_lp.n_vocab = ss->draft_text->n_vocab;
            draft_lp.step    = text_lp_step;
            /*
             * The main output is greedy-exact every round regardless of
             * the draft's KV state (main is always fed the accepted
             * prefix and emits its own argmax). Deferred scope: across
             * rounds the draft's KV cache keeps the positions it
             * proposed, including rejected ones, because eosi_text_step
             * has no rewind. That only lowers the acceptance rate (a
             * speed cost), never the correctness of the emitted tokens.
             * A rewindable / paged KV cache closes this gap.
             */
            s = eosi_spec_run(&draft_lp, &main_lp, ss->seed, ss->K,
                              ss->draft_logits, ss->main_logits,
                              ss->buf, &n, &accepted);
        } else {
            s = main_lp.step(main_lp.ctx, ss->seed, ss->main_logits);
            if (s == EOS_OK) {
                ss->buf[0] = argmax(ss->main_logits, main_lp.n_vocab);
                n = 1;
            }
        }
        if (s != EOS_OK) return s;
        ss->buf_n = n;
        ss->buf_i = 0;
        /* Next round seeds from the last token this round emitted. */
        ss->seed  = ss->buf[n - 1];
    }

    *out_token = ss->buf[ss->buf_i++];
    return EOS_OK;
}

static void spec_close(void *state) {
    spec_state_t *ss = (spec_state_t *)state;
    if (ss == NULL) return;
    eosi_free(ss->main_logits);
    eosi_free(ss->draft_logits);
    /* draft_text is owned by session.c, not freed here. */
    eosi_free(ss);
}

/*
 * Attach helpers used by session.c. `main_text`/`draft_text` are opaque
 * eosi_text_t*; `K` is the lookahead (clamped by the caller). The two
 * logits scratch buffers are sized n_vocab by session.c.
 */
void eosi_speculative_attach(void *state, void *main_text, void *draft_text,
                             float *main_logits, float *draft_logits,
                             uint32_t K) {
    spec_state_t *ss = (spec_state_t *)state;
    if (ss == NULL) return;
    ss->main_text    = (eosi_text_t *)main_text;
    ss->draft_text   = (eosi_text_t *)draft_text;
    ss->main_logits  = main_logits;
    ss->draft_logits = draft_logits;
    if (K >= 1u && K <= EOS_SPEC_MAX_LOOKAHEAD) ss->K = K;
}

void eosi_speculative_seed(void *state, uint32_t token) {
    spec_state_t *ss = (spec_state_t *)state;
    if (ss == NULL) return;
    ss->seed  = token;
    ss->buf_n = 0;   /* invalidate any buffered round */
    ss->buf_i = 0;
}

static const eos_sched_vt_t k_speculative = {
    "speculative", spec_open, spec_step, spec_close
};

eos_status_t eosi_sched_speculative_register(void) {
    return eos_sched_register(&k_speculative);
}

eos_status_t eosi_speculative_init(void) {
    return eosi_sched_speculative_register();
}

#else /* !EOSLLM_HAVE_SCHED_SPECULATIVE */

eos_status_t eosi_sched_speculative_register(void) { return EOS_E_UNSUPPORTED; }
eos_status_t eosi_speculative_init(void) { return EOS_E_UNSUPPORTED; }
void eosi_speculative_attach(void *st, void *m, void *d,
                             float *ml, float *dl, uint32_t k)
    { (void)st; (void)m; (void)d; (void)ml; (void)dl; (void)k; }
void eosi_speculative_seed(void *st, uint32_t t) { (void)st; (void)t; }

#endif
