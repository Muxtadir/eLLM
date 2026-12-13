/*
 * src/sched/sched_internal.h
 */
#ifndef EOSI_SCHED_INTERNAL_H
#define EOSI_SCHED_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"

eos_status_t eosi_sched_greedy_register  (void);
eos_status_t eosi_sched_deadline_register(void);
eos_status_t eosi_sched_batched_register (void);

eos_status_t eosi_sched_register_all(void);

/* Phase 5 helpers. */
eos_status_t eosi_paged_kv_init   (void);
eos_status_t eosi_speculative_init(void);

/* Greedy scheduler attach helpers (used by session.c). The "text"
 * pointer is an opaque eosi_text_t* (the scheduler treats it as a
 * void* and forwards it back to the modality on each step). */
void eosi_greedy_attach(void *state, void *text, float *logits);
void eosi_greedy_seed  (void *state, uint32_t token);

/* Batched scheduler attach helpers (used by session.c), mirroring the
 * greedy ones. The batched scheduler runs each session's own text
 * decoder, so per-session output is token-for-token identical to the
 * greedy scheduler; batching only shares the weight set and multiplexes
 * admission through the paged KV cache. */
void eosi_batched_attach(void *state, void *text, float *logits);
void eosi_batched_seed  (void *state, uint32_t token);

/* ------------------------------------------------------------------ */
/* Paged KV cache (src/sched/paged_kv.c)                               */
/*                                                                     */
/* A fixed-size pool of KV "pages". Each page holds a fixed number of  */
/* logical KV positions. Sessions request pages as their context grows;*/
/* the allocator hands out free pages, and when the pool is exhausted  */
/* it evicts the least-recently-used resident page belonging to some   */
/* other session (LRU eviction under pressure). A per-session page     */
/* table maps logical KV positions to physical page indices.           */
/*                                                                     */
/* The module is standalone: it owns only page bookkeeping (not the    */
/* KV tensor bytes), so any scheduler can use it to bound how many      */
/* sessions' worth of KV live at once.                                 */
/* ------------------------------------------------------------------ */

#define EOSI_KV_PAGE_INVALID  ((uint32_t)0xFFFFFFFFu)

typedef struct eosi_paged_kv eosi_paged_kv_t;

/* A per-session view onto the pool: logical position -> physical page. */
typedef struct eosi_kv_pagetable {
    eosi_paged_kv_t *pool;
    uint32_t        *phys;        /* phys[logical_page] = physical page id */
    uint32_t         n_logical;   /* number of logical page slots */
    uint32_t         session_id;  /* owner id within the pool */
} eosi_kv_pagetable_t;

/* Create a pool of `n_pages` pages, each holding `positions_per_page`
 * logical KV positions. Returns NULL on invalid args or OOM. */
eos_status_t eosi_paged_kv_create(uint32_t n_pages,
                                  uint32_t positions_per_page,
                                  eosi_paged_kv_t **out);
void         eosi_paged_kv_destroy(eosi_paged_kv_t *pool);

uint32_t     eosi_paged_kv_page_size (const eosi_paged_kv_t *pool);
uint32_t     eosi_paged_kv_n_pages   (const eosi_paged_kv_t *pool);
uint32_t     eosi_paged_kv_n_free    (const eosi_paged_kv_t *pool);
/* Owner session id currently holding physical page `phys`, or
 * EOSI_KV_PAGE_INVALID when the page is free. */
uint32_t     eosi_paged_kv_page_owner(const eosi_paged_kv_t *pool, uint32_t phys);

/* Open a per-session page table able to address up to `max_positions`
 * logical KV positions. No physical pages are reserved until the first
 * touch. */
eos_status_t eosi_kv_pagetable_open(eosi_paged_kv_t *pool,
                                    uint32_t max_positions,
                                    eosi_kv_pagetable_t *out);
void         eosi_kv_pagetable_close(eosi_kv_pagetable_t *pt);

/* Ensure the logical KV position `pos` is backed by a physical page,
 * allocating (and, under pressure, LRU-evicting another session's
 * resident page) as needed. On success *out_phys receives the physical
 * page id and the page is marked most-recently-used. Returns
 * EOS_E_OUT_OF_MEMORY only if no page can be freed (all pages belong to
 * this same session's live range). */
eos_status_t eosi_kv_pagetable_touch(eosi_kv_pagetable_t *pt,
                                     uint32_t pos, uint32_t *out_phys);

/* Look up the physical page backing logical position `pos` without
 * allocating or touching LRU order. Returns EOSI_KV_PAGE_INVALID when
 * the position is not resident. */
uint32_t     eosi_kv_pagetable_lookup(const eosi_kv_pagetable_t *pt,
                                      uint32_t pos);

#endif
