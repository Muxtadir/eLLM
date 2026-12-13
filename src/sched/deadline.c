/*
 * src/sched/deadline.c — Phase 4 deadline-driven scheduler.
 *
 * Runs the same single-stream greedy decode as the "greedy" scheduler,
 * but honours the session's real-time deadline (set via
 * eos_session_set_deadline) so a hard-real-time caller keeps control
 * of the CPU.
 *
 * Semantics (documented, deterministic):
 *   - No deadline set (deadline_abs_ns == 0): behaves exactly like the
 *     greedy scheduler — identical token stream.
 *   - A deadline is set and the monotonic clock has already reached or
 *     passed it at the step boundary: step() returns EOS_E_DEADLINE
 *     WITHOUT running the decode and WITHOUT mutating scheduler state
 *     or *out_token. The caller yields, does its real-time work, then
 *     extends/clears the deadline (eos_session_set_deadline) and calls
 *     step() again to resume from exactly where it stopped. No token is
 *     lost or duplicated.
 *   - A deadline is set but not yet reached: behaves like greedy for
 *     this step.
 *
 * The clock is read through the OS time hook (eosi_now_ns, which calls
 * the installed eos_os_shim_t.now_ns) — no new dependency. A session
 * whose shim has no clock reports now == 0; a non-zero deadline there
 * is treated as "always in the future" until the clock advances, so a
 * clockless MCU build never spuriously trips the deadline.
 *
 * Preemption granularity: this implementation yields at the per-step
 * (per-token) boundary, which is a layer-group boundary for a
 * single-token decode. Finer-grained mid-layer preemption (yielding
 * between individual transformer layers) is deferred until the matmul
 * kernels expose interior preemption points; see the PR notes.
 */
#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/scheduler.h"

#include "../core/internal.h"
#include "../modality/text/text.h"
#include "sched_internal.h"

#if EOSLLM_HAVE_SCHED_DEADLINE

typedef struct {
    eosi_text_t   *text;        /* set by session.c after open */
    float         *logits;      /* size n_vocab */
    uint32_t       last_token;  /* token to feed next (the seed token) */
    eos_session_t *session;     /* owning session; read for its deadline */
} deadline_state_t;

/*
 * Pure predicate, exposed for deterministic unit testing: has the
 * deadline been reached? A zero deadline means "no deadline". A zero
 * clock reading (no OS clock installed) never trips a deadline.
 */
int eosi_deadline_expired(uint64_t deadline_abs_ns, uint64_t now_ns) {
    if (deadline_abs_ns == 0) return 0;
    if (now_ns == 0)          return 0;
    return now_ns >= deadline_abs_ns;
}

static eos_status_t deadline_open(eos_session_t *s, void **out_state) {
    deadline_state_t *ds;
    ds = (deadline_state_t *)eosi_alloc(sizeof(*ds), 16);
    if (ds == NULL) {
        EOSI_LOG_ERROR("sched/deadline: alloc failed for deadline state");
        return EOS_E_OUT_OF_MEMORY;
    }
    ds->text       = NULL;
    ds->logits     = NULL;
    ds->last_token = 0;
    ds->session    = s;
    *out_state = ds;
    return EOS_OK;
}

static eos_status_t deadline_step(void *state, uint32_t *out_token) {
    deadline_state_t *ds = (deadline_state_t *)state;
    eos_status_t s;
    uint32_t i, best = 0;
    float    bestv;

    if (ds == NULL || out_token == NULL) {
        EOSI_LOG_ERROR("sched/deadline: NULL state or out_token argument");
        return EOS_E_INVALID_ARG;
    }
    if (ds->text == NULL || ds->logits == NULL) {
        EOSI_LOG_ERROR("sched/deadline: state not attached to a text decoder "
                       "(eosi_deadline_attach was not called)");
        return EOS_E_INTERNAL;
    }

    /* Deadline check at the step boundary: if we are already out of
     * time, yield to the caller before touching the decoder. State is
     * left untouched so a later step() resumes exactly here. */
    if (ds->session != NULL &&
        eosi_deadline_expired(eosi_session_deadline_abs_ns(ds->session),
                              eosi_now_ns())) {
        return EOS_E_DEADLINE;
    }

    s = eosi_text_step(ds->text, ds->last_token, ds->logits);
    if (s != EOS_OK) return s;

    bestv = ds->logits[0];
    for (i = 1; i < ds->text->n_vocab; ++i) {
        if (ds->logits[i] > bestv) { bestv = ds->logits[i]; best = i; }
    }
    ds->last_token = best;
    *out_token     = best;
    return EOS_OK;
}

static void deadline_close(void *state) {
    deadline_state_t *ds = (deadline_state_t *)state;
    if (ds == NULL) return;
    eosi_free(ds->logits);
    eosi_free(ds);
}

/*
 * Internal helpers used by session.c to attach the text decoder state
 * and the logits scratch to a freshly-opened deadline scheduler, and
 * to seed the next token (mirrors the greedy helpers).
 */
void eosi_deadline_attach(void *state, void *text, float *logits) {
    deadline_state_t *ds = (deadline_state_t *)state;
    if (ds == NULL) return;
    ds->text   = (eosi_text_t *)text;
    ds->logits = logits;
}

void eosi_deadline_seed(void *state, uint32_t token) {
    deadline_state_t *ds = (deadline_state_t *)state;
    if (ds == NULL) return;
    ds->last_token = token;
}

static const eos_sched_vt_t k_deadline = {
    "deadline", deadline_open, deadline_step, deadline_close
};

eos_status_t eosi_sched_deadline_register(void) {
    return eos_sched_register(&k_deadline);
}

#else /* !EOSLLM_HAVE_SCHED_DEADLINE */
eos_status_t eosi_sched_deadline_register(void) { return EOS_E_UNSUPPORTED; }
void eosi_deadline_attach(void *s, void *t, float *l)
    { (void)s; (void)t; (void)l; }
void eosi_deadline_seed(void *s, uint32_t t) { (void)s; (void)t; }
int  eosi_deadline_expired(uint64_t d, uint64_t n) { (void)d; (void)n; return 0; }
#endif
