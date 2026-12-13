/*
 * src/sched/paged_kv.c — Phase 5 paged KV cache.
 *
 * A fixed-size pool of KV pages shared by several sessions. Each page
 * holds a fixed number of logical KV positions. A session requests
 * pages as its context grows; the allocator hands out free pages, and
 * when the pool is exhausted it evicts the least-recently-used page
 * that belongs to some OTHER session (LRU eviction under pressure). A
 * per-session page table maps logical KV positions to physical pages.
 *
 * The module tracks only page ownership and LRU order — not the KV
 * tensor bytes themselves — so any scheduler can use it to bound how
 * many sessions' worth of KV are resident at once. The continuous-
 * batched scheduler (batched.c) uses it to admit and evict sessions
 * over a bounded page pool.
 *
 * Portable ISO C99: no threads, no platform calls. The pool is not
 * internally synchronized; a caller that shares one pool across OS
 * threads must serialize access itself (the engine is single-threaded
 * per session today).
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "../core/internal.h"
#include "sched_internal.h"

/* ------------------------------------------------------------------ */
/* Pool layout                                                         */
/* ------------------------------------------------------------------ */

/*
 * Per physical page bookkeeping. `owner` is the session id that holds
 * the page, or EOSI_KV_PAGE_INVALID when the page is free. `logical`
 * is the logical page index within that owner's page table (so eviction
 * can clear the owner's reverse mapping). `lru` is a monotonically
 * increasing stamp bumped on every touch; the smallest stamp among
 * resident pages is the LRU victim.
 */
typedef struct {
    uint32_t owner;      /* session id, or EOSI_KV_PAGE_INVALID if free */
    uint32_t logical;    /* logical page index within the owner table   */
    uint64_t lru;        /* last-touch stamp (0 == never touched)        */
} eosi_kv_page_t;

struct eosi_paged_kv {
    eosi_kv_page_t *pages;              /* [n_pages] */
    uint32_t        n_pages;
    uint32_t        positions_per_page;
    uint32_t        n_free;
    uint64_t        lru_clock;          /* next stamp to hand out */
    uint32_t        next_session_id;    /* ids handed to page tables */

    /*
     * Reverse index so eviction can patch the victim owner's page
     * table. owner_tables[session_id % n_pages-ish] would collide, so
     * we instead keep a flat registry of open page tables keyed by
     * session id. A small open-addressed table keeps this allocation-
     * free on the hot path.
     */
    eosi_kv_pagetable_t **tables;       /* [n_pages] slots, by session id */
    uint32_t              n_tables;
};

/* ------------------------------------------------------------------ */
/* Pool lifecycle                                                      */
/* ------------------------------------------------------------------ */

eos_status_t eosi_paged_kv_create(uint32_t n_pages,
                                  uint32_t positions_per_page,
                                  eosi_paged_kv_t **out) {
    eosi_paged_kv_t *p;
    uint32_t i;

    if (out == NULL) return EOS_E_INVALID_ARG;
    *out = NULL;
    if (n_pages == 0 || positions_per_page == 0) {
        EOSI_LOG_ERROR("paged_kv: create requires n_pages>0 and "
                       "positions_per_page>0");
        return EOS_E_INVALID_ARG;
    }

    p = (eosi_paged_kv_t *)eosi_alloc(sizeof(*p), 16);
    if (p == NULL) return EOS_E_OUT_OF_MEMORY;
    memset(p, 0, sizeof(*p));
    p->n_pages            = n_pages;
    p->positions_per_page = positions_per_page;
    p->n_free             = n_pages;
    p->lru_clock          = 1;
    p->next_session_id    = 0;

    p->pages = (eosi_kv_page_t *)eosi_alloc(
        (size_t)n_pages * sizeof(eosi_kv_page_t), 16);
    /* One registry slot per possible concurrently-open table; a pool
     * cannot usefully host more live sessions than it has pages. */
    p->n_tables = n_pages;
    p->tables = (eosi_kv_pagetable_t **)eosi_alloc(
        (size_t)p->n_tables * sizeof(eosi_kv_pagetable_t *), 16);
    if (p->pages == NULL || p->tables == NULL) {
        eosi_free(p->pages);
        eosi_free(p->tables);
        eosi_free(p);
        return EOS_E_OUT_OF_MEMORY;
    }
    for (i = 0; i < n_pages; ++i) {
        p->pages[i].owner   = EOSI_KV_PAGE_INVALID;
        p->pages[i].logical = 0;
        p->pages[i].lru     = 0;
    }
    for (i = 0; i < p->n_tables; ++i) p->tables[i] = NULL;

    *out = p;
    return EOS_OK;
}

void eosi_paged_kv_destroy(eosi_paged_kv_t *pool) {
    if (pool == NULL) return;
    eosi_free(pool->pages);
    eosi_free(pool->tables);
    eosi_free(pool);
}

uint32_t eosi_paged_kv_page_size(const eosi_paged_kv_t *pool) {
    return pool ? pool->positions_per_page : 0;
}

uint32_t eosi_paged_kv_n_pages(const eosi_paged_kv_t *pool) {
    return pool ? pool->n_pages : 0;
}

uint32_t eosi_paged_kv_n_free(const eosi_paged_kv_t *pool) {
    return pool ? pool->n_free : 0;
}

uint32_t eosi_paged_kv_page_owner(const eosi_paged_kv_t *pool, uint32_t phys) {
    if (pool == NULL || phys >= pool->n_pages) return EOSI_KV_PAGE_INVALID;
    return pool->pages[phys].owner;
}

/* ------------------------------------------------------------------ */
/* Session registry (by session id)                                   */
/* ------------------------------------------------------------------ */

static eosi_kv_pagetable_t *find_table(eosi_paged_kv_t *pool, uint32_t sid) {
    uint32_t i;
    for (i = 0; i < pool->n_tables; ++i) {
        if (pool->tables[i] != NULL && pool->tables[i]->session_id == sid)
            return pool->tables[i];
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Per-session page table                                              */
/* ------------------------------------------------------------------ */

eos_status_t eosi_kv_pagetable_open(eosi_paged_kv_t *pool,
                                    uint32_t max_positions,
                                    eosi_kv_pagetable_t *out) {
    uint32_t n_logical, i, slot;

    if (pool == NULL || out == NULL || max_positions == 0)
        return EOS_E_INVALID_ARG;

    /* ceil(max_positions / positions_per_page) */
    n_logical = (max_positions + pool->positions_per_page - 1)
                / pool->positions_per_page;

    memset(out, 0, sizeof(*out));
    out->pool       = pool;
    out->n_logical  = n_logical;
    out->session_id = pool->next_session_id++;

    out->phys = (uint32_t *)eosi_alloc(
        (size_t)n_logical * sizeof(uint32_t), 8);
    if (out->phys == NULL) return EOS_E_OUT_OF_MEMORY;
    for (i = 0; i < n_logical; ++i) out->phys[i] = EOSI_KV_PAGE_INVALID;

    /* Register in the first free registry slot. */
    slot = pool->n_tables;
    for (i = 0; i < pool->n_tables; ++i) {
        if (pool->tables[i] == NULL) { slot = i; break; }
    }
    if (slot == pool->n_tables) {
        /* Registry full: more live sessions than pages. Still usable,
         * but eviction cannot patch this owner's table, so refuse. */
        eosi_free(out->phys);
        out->phys = NULL;
        EOSI_LOG_ERROR("paged_kv: too many live sessions for the pool "
                       "(open more pages)");
        return EOS_E_OUT_OF_MEMORY;
    }
    pool->tables[slot] = out;
    return EOS_OK;
}

void eosi_kv_pagetable_close(eosi_kv_pagetable_t *pt) {
    eosi_paged_kv_t *pool;
    uint32_t i;

    if (pt == NULL || pt->pool == NULL) return;
    pool = pt->pool;

    /* Free every physical page this table still holds. */
    for (i = 0; i < pt->n_logical; ++i) {
        uint32_t phys = pt->phys ? pt->phys[i] : EOSI_KV_PAGE_INVALID;
        if (phys != EOSI_KV_PAGE_INVALID && phys < pool->n_pages &&
            pool->pages[phys].owner == pt->session_id) {
            pool->pages[phys].owner = EOSI_KV_PAGE_INVALID;
            pool->pages[phys].lru   = 0;
            pool->n_free++;
        }
    }
    /* Unregister. */
    for (i = 0; i < pool->n_tables; ++i) {
        if (pool->tables[i] == pt) { pool->tables[i] = NULL; break; }
    }
    eosi_free(pt->phys);
    pt->phys      = NULL;
    pt->pool      = NULL;
    pt->n_logical = 0;
}

/* ------------------------------------------------------------------ */
/* Allocation + LRU eviction                                           */
/* ------------------------------------------------------------------ */

/* Pick a free page, else LRU-evict a resident page that belongs to a
 * DIFFERENT session than `self`. Returns the physical page id, or
 * EOSI_KV_PAGE_INVALID when nothing can be freed. */
static uint32_t acquire_page(eosi_paged_kv_t *pool, uint32_t self_sid) {
    uint32_t i, free_idx = EOSI_KV_PAGE_INVALID;
    uint32_t victim = EOSI_KV_PAGE_INVALID;
    uint64_t victim_lru = 0;

    for (i = 0; i < pool->n_pages; ++i) {
        if (pool->pages[i].owner == EOSI_KV_PAGE_INVALID) {
            free_idx = i;
            break;
        }
    }
    if (free_idx != EOSI_KV_PAGE_INVALID) {
        pool->n_free--;
        return free_idx;
    }

    /* No free page: evict the globally least-recently-used page owned
     * by another session. (Evicting our own live positions would be
     * self-defeating, so those are skipped.) */
    for (i = 0; i < pool->n_pages; ++i) {
        if (pool->pages[i].owner == self_sid) continue;
        if (victim == EOSI_KV_PAGE_INVALID ||
            pool->pages[i].lru < victim_lru) {
            victim     = i;
            victim_lru = pool->pages[i].lru;
        }
    }
    if (victim == EOSI_KV_PAGE_INVALID) return EOSI_KV_PAGE_INVALID;

    /* Patch the victim owner's page table so its logical slot is no
     * longer backed. */
    {
        eosi_kv_pagetable_t *vt = find_table(pool, pool->pages[victim].owner);
        if (vt != NULL && vt->phys != NULL &&
            pool->pages[victim].logical < vt->n_logical) {
            vt->phys[pool->pages[victim].logical] = EOSI_KV_PAGE_INVALID;
        }
    }
    pool->pages[victim].owner = EOSI_KV_PAGE_INVALID;
    /* page becomes free momentarily; caller takes it below */
    return victim;
}

eos_status_t eosi_kv_pagetable_touch(eosi_kv_pagetable_t *pt,
                                     uint32_t pos, uint32_t *out_phys) {
    eosi_paged_kv_t *pool;
    uint32_t logical, phys;

    if (pt == NULL || pt->pool == NULL || pt->phys == NULL || out_phys == NULL)
        return EOS_E_INVALID_ARG;
    pool    = pt->pool;
    logical = pos / pool->positions_per_page;
    if (logical >= pt->n_logical) return EOS_E_INVALID_ARG;

    phys = pt->phys[logical];
    if (phys == EOSI_KV_PAGE_INVALID) {
        phys = acquire_page(pool, pt->session_id);
        if (phys == EOSI_KV_PAGE_INVALID) {
            EOSI_LOG_ERROR("paged_kv: pool exhausted, no evictable page");
            return EOS_E_OUT_OF_MEMORY;
        }
        pool->pages[phys].owner   = pt->session_id;
        pool->pages[phys].logical = logical;
        pt->phys[logical]         = phys;
    }
    /* Mark most-recently-used. */
    pool->pages[phys].lru = pool->lru_clock++;
    *out_phys = phys;
    return EOS_OK;
}

uint32_t eosi_kv_pagetable_lookup(const eosi_kv_pagetable_t *pt, uint32_t pos) {
    uint32_t logical;
    if (pt == NULL || pt->pool == NULL || pt->phys == NULL)
        return EOSI_KV_PAGE_INVALID;
    logical = pos / pt->pool->positions_per_page;
    if (logical >= pt->n_logical) return EOSI_KV_PAGE_INVALID;
    return pt->phys[logical];
}

/* ------------------------------------------------------------------ */
/* Module init                                                         */
/* ------------------------------------------------------------------ */

/*
 * No global state to set up — the paged cache is created per pool by
 * eosi_paged_kv_create. This entry point stays for the register_all
 * wiring and simply reports the module is available.
 */
eos_status_t eosi_paged_kv_init(void) { return EOS_OK; }
