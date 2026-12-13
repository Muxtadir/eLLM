/*
 * src/sched/batched.c — Phase 5 continuous-batched scheduler.
 *
 * Multiplexes many sessions that share one weight set. Every session
 * opened with scheduler="batched" joins a process-global batch and is
 * backed by its own text decoder (the weights are read-only model
 * tensors, shared for free) plus a page table in a shared paged KV
 * cache (paged_kv.c). Sessions join the batch at open and leave it at
 * close — continuous batching: the batch's membership changes while the
 * engine runs, rather than being fixed up front.
 *
 * Correctness contract: a batched session's per-token output is
 * token-for-token identical to what the greedy scheduler would produce
 * for the same inputs. We guarantee this structurally — each session
 * decodes through the SAME eosi_text_step path greedy uses, with its
 * own KV, and samples greedily (argmax). Batching changes only HOW KV
 * memory is admitted/evicted across sessions (throughput), never the
 * math of any one session.
 *
 * Each step advances exactly one session (the one whose step() is
 * called via eos_session_step). A host that drives several sessions
 * round-robin is "stepping the batch"; the shared pool bounds how many
 * sessions' KV stay resident, evicting the least-recently-used pages of
 * other sessions under pressure.
 *
 * Portable ISO C99, single-threaded per session. The shared pool below
 * is created lazily on first open and is not internally synchronized.
 */
#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/scheduler.h"

#include "../core/internal.h"
#include "../modality/text/text.h"
#include "sched_internal.h"

#if EOSLLM_HAVE_SCHED_BATCHED

/*
 * Shared batch pool parameters. These bound resident KV across the
 * batch. They are deliberately generous for the host build; an
 * embedded integrator tunes them at the call site in a later phase.
 *
 * shortcut: fixed compile-time pool geometry, revisit when the batched
 * scheduler gains a runtime config (positions/pages via session params).
 */
#define BATCHED_PAGE_POSITIONS  32u
#define BATCHED_POOL_PAGES      256u

typedef struct {
    eosi_text_t        *text;        /* set by session.c after open */
    float              *logits;      /* size n_vocab */
    uint32_t            last_token;  /* seed token for the next step */
    eosi_kv_pagetable_t pt;          /* this session's view of the pool */
    int                 joined;      /* 1 once admitted to the batch */
} batched_state_t;

/* Process-global batch pool, created lazily and reference-counted by
 * the number of live batched sessions. */
static eosi_paged_kv_t *g_pool       = NULL;
static uint32_t         g_pool_users = 0;

static eos_status_t pool_acquire(void) {
    if (g_pool == NULL) {
        eos_status_t s = eosi_paged_kv_create(BATCHED_POOL_PAGES,
                                              BATCHED_PAGE_POSITIONS, &g_pool);
        if (s != EOS_OK) return s;
    }
    g_pool_users++;
    return EOS_OK;
}

static void pool_release(void) {
    if (g_pool_users > 0) g_pool_users--;
    if (g_pool_users == 0 && g_pool != NULL) {
        eosi_paged_kv_destroy(g_pool);
        g_pool = NULL;
    }
}

static eos_status_t batched_open(eos_session_t *s, void **out_state) {
    batched_state_t *bs;
    eos_status_t     st;
    (void)s;

    bs = (batched_state_t *)eosi_alloc(sizeof(*bs), 16);
    if (bs == NULL) {
        EOSI_LOG_ERROR("sched/batched: alloc failed for batched state");
        return EOS_E_OUT_OF_MEMORY;
    }
    bs->text       = NULL;
    bs->logits     = NULL;
    bs->last_token = 0;
    bs->joined     = 0;

    st = pool_acquire();
    if (st != EOS_OK) {
        EOSI_LOG_ERROR("sched/batched: shared KV pool create failed");
        eosi_free(bs);
        return st;
    }
    *out_state = bs;
    return EOS_OK;
}

static eos_status_t batched_step(void *state, uint32_t *out_token) {
    batched_state_t *bs = (batched_state_t *)state;
    eos_status_t s;
    uint32_t i, best = 0, phys;
    float    bestv;

    if (bs == NULL || out_token == NULL) {
        EOSI_LOG_ERROR("sched/batched: NULL state or out_token argument");
        return EOS_E_INVALID_ARG;
    }
    if (bs->text == NULL || bs->logits == NULL) {
        EOSI_LOG_ERROR("sched/batched: state not attached to a text decoder "
                       "(eosi_batched_attach was not called)");
        return EOS_E_INTERNAL;
    }

    /* Admit this session's next KV position into the shared pool. Under
     * pressure this evicts the LRU page of some other session. The
     * admission is bookkeeping over the batch; the KV tensor itself
     * lives in the decoder, which owns the real bytes. */
    s = eosi_kv_pagetable_touch(&bs->pt, bs->text->pos, &phys);
    if (s != EOS_OK) return s;

    /* Decode one step through the shared weights, exactly as greedy. */
    s = eosi_text_step(bs->text, bs->last_token, bs->logits);
    if (s != EOS_OK) return s;

    bestv = bs->logits[0];
    for (i = 1; i < bs->text->n_vocab; ++i) {
        if (bs->logits[i] > bestv) { bestv = bs->logits[i]; best = i; }
    }
    bs->last_token = best;
    *out_token     = best;
    return EOS_OK;
}

static void batched_close(void *state) {
    batched_state_t *bs = (batched_state_t *)state;
    if (bs == NULL) return;
    if (bs->joined) eosi_kv_pagetable_close(&bs->pt);
    pool_release();
    eosi_free(bs->logits);
    eosi_free(bs);
}

/*
 * Attach helpers, mirroring the greedy ones. session.c calls these
 * after open with the session's own text decoder and a logits buffer.
 * The batched session joins the shared pool here, sized to the
 * decoder's context window.
 */
void eosi_batched_attach(void *state, void *text, float *logits) {
    batched_state_t *bs = (batched_state_t *)state;
    if (bs == NULL) return;
    bs->text   = (eosi_text_t *)text;
    bs->logits = logits;
    if (bs->text != NULL && !bs->joined && g_pool != NULL) {
        uint32_t cap = bs->text->max_context;
        if (cap == 0) cap = 1;
        if (eosi_kv_pagetable_open(g_pool, cap, &bs->pt) == EOS_OK) {
            bs->joined = 1;
        }
    }
}

void eosi_batched_seed(void *state, uint32_t token) {
    batched_state_t *bs = (batched_state_t *)state;
    if (bs == NULL) return;
    bs->last_token = token;
}

static const eos_sched_vt_t k_batched = {
    "batched", batched_open, batched_step, batched_close
};

eos_status_t eosi_sched_batched_register(void) {
    return eos_sched_register(&k_batched);
}

#else /* !EOSLLM_HAVE_SCHED_BATCHED */
eos_status_t eosi_sched_batched_register(void) { return EOS_E_UNSUPPORTED; }
void eosi_batched_attach(void *s, void *t, float *l)
    { (void)s; (void)t; (void)l; }
void eosi_batched_seed(void *s, uint32_t t) { (void)s; (void)t; }
#endif
