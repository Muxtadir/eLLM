/*
 * src/sched/sampler.h — token sampling from a logit vector.
 *
 * The sampler turns a vector of raw logits into one chosen token id.
 * The pipeline, applied in order, is the standard one:
 *
 *   1. temperature  — divide logits by T (T > 0); T == 0 means greedy.
 *   2. top-k         — keep only the k highest-probability tokens.
 *   3. top-p         — keep the smallest set whose cumulative
 *                      probability reaches p (nucleus sampling).
 *   4. sample        — draw from the renormalized distribution with a
 *                      seedable RNG.
 *
 * Determinism contract (see docs/abi.md, tests/unit/test_runner.c):
 *   - temperature == 0.0  ⇒ argmax (bit-identical to the old greedy).
 *   - top_k == 1          ⇒ argmax, regardless of temperature.
 *   Ties resolve to the lowest index, exactly as the old greedy loop.
 *
 * The functions here allocate no memory and use no engine state; the
 * caller supplies two scratch buffers sized n_vocab (one float, one
 * uint32). This keeps the sampler pure and unit-testable with a
 * scalar oracle.
 */
#ifndef EOSI_SCHED_SAMPLER_H
#define EOSI_SCHED_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

#include "../util/rng.h"

typedef struct eosi_sampler {
    float    temperature;  /* 0.0 ⇒ greedy (argmax)        */
    uint32_t top_k;        /* 0 ⇒ disabled (no k limit)    */
    float    top_p;        /* <= 0 or >= 1 ⇒ disabled      */
    eosi_rng_t rng;        /* seeded at open               */
} eosi_sampler_t;

/* Argmax over logits[0..n). Ties resolve to the lowest index. This is
 * the exact loop the Phase 1 greedy scheduler used. */
uint32_t eosi_sampler_argmax(const float *logits, uint32_t n);

/*
 * Pick one token id in [0, n) from the logits, following the pipeline
 * above. `probs` must point to at least n floats and `idx` to at least
 * n uint32s; both are scratch and their contents are clobbered.
 * Returns the chosen index. `n` must be >= 1.
 *
 * Falls back to argmax (ignoring the RNG and scratch) when
 * temperature == 0 or top_k == 1, so the determinism contract holds
 * without the caller special-casing it.
 */
uint32_t eosi_sampler_sample(eosi_sampler_t *sp, const float *logits,
                             uint32_t n, float *probs, uint32_t *idx);

#endif /* EOSI_SCHED_SAMPLER_H */
