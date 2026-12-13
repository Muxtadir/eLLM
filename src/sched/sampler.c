/*
 * src/sched/sampler.c — temperature / top-k / top-p token sampling.
 *
 * See sampler.h for the pipeline and the determinism contract. The
 * implementation keeps everything in one scratch buffer the caller
 * owns and uses no floating-point that differs across platforms
 * beyond IEEE-754 basic ops, so `make determinism` stays byte-stable.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "sampler.h"

uint32_t eosi_sampler_argmax(const float *logits, uint32_t n) {
    uint32_t i, best = 0;
    float    bestv;
    if (logits == NULL || n == 0) return 0;
    bestv = logits[0];
    for (i = 1; i < n; ++i) {
        /* Strict '>' keeps ties on the lowest index — identical to the
         * Phase 1 greedy loop. */
        if (logits[i] > bestv) { bestv = logits[i]; best = i; }
    }
    return best;
}

/*
 * Index sort helpers. We sort a small index array, not the floats, so
 * probabilities stay aligned to their token id. The sort key is
 * (prob desc, index asc), which is a total order (ties broken by the
 * unique index), so the ordering — and therefore sampling — is fully
 * deterministic across runs and platforms.
 *
 * C99 qsort() has no context parameter, so the probability array is
 * reached through a file-scope pointer set immediately before the
 * sort. The engine's default build is single-threaded and an
 * eos_session_t is never shared across threads (docs/abi.md), so a
 * concurrent sampler call cannot race this pointer.
 */
static const float *g_sort_probs;

static int idx_cmp(const void *pa, const void *pb) {
    uint32_t a = *(const uint32_t *)pa;
    uint32_t b = *(const uint32_t *)pb;
    float    fa = g_sort_probs[a];
    float    fb = g_sort_probs[b];
    if (fa > fb) return -1;   /* higher probability sorts first */
    if (fa < fb) return 1;
    if (a < b)  return -1;    /* exact tie: lower index first */
    if (a > b)  return 1;
    return 0;
}

static void idx_sort(uint32_t *idx, uint32_t n, const float *probs) {
    g_sort_probs = probs;
    qsort(idx, (size_t)n, sizeof(idx[0]), idx_cmp);
    g_sort_probs = NULL;
}

uint32_t eosi_sampler_sample(eosi_sampler_t *sp, const float *logits,
                             uint32_t n, float *probs, uint32_t *idx) {
    uint32_t  i;
    float     maxv, sum;
    uint32_t  keep;
    float     r, acc;
    uint32_t  chosen;

    if (sp == NULL || logits == NULL || probs == NULL || idx == NULL || n == 0) {
        return eosi_sampler_argmax(logits, n);
    }

    /* Determinism fast paths: identical output to the old greedy. */
    if (sp->temperature == 0.0f || sp->top_k == 1) {
        return eosi_sampler_argmax(logits, n);
    }

    /*
     * Softmax with temperature. Subtract the max first for numerical
     * stability (exp of a large logit would overflow otherwise). The
     * division by temperature happens on the shifted logit, which is
     * algebraically the same as scaling before the shift because the
     * shift is a constant per call.
     */
    maxv = logits[0];
    for (i = 1; i < n; ++i) if (logits[i] > maxv) maxv = logits[i];

    sum = 0.0f;
    for (i = 0; i < n; ++i) {
        float e = expf((logits[i] - maxv) / sp->temperature);
        probs[i] = e;
        sum += e;
    }
    if (sum <= 0.0f) {
        /* Degenerate (all -inf or NaN); fall back to argmax. */
        return eosi_sampler_argmax(logits, n);
    }
    for (i = 0; i < n; ++i) probs[i] /= sum;

    /* Order every id best-first; top-k is then a prefix truncation and
     * top-p walks the cumulative over that prefix. */
    for (i = 0; i < n; ++i) idx[i] = i;
    idx_sort(idx, n, probs);

    keep = n;
    if (sp->top_k != 0 && sp->top_k < n) keep = sp->top_k;

    /*
     * top-p (nucleus): keep the shortest prefix whose cumulative
     * probability reaches p. The token that crosses the threshold is
     * included, so a very peaked distribution keeps at least one token.
     */
    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        float cum = 0.0f;
        uint32_t cut = keep;
        for (i = 0; i < keep; ++i) {
            cum += probs[idx[i]];
            if (cum >= sp->top_p) { cut = i + 1; break; }
        }
        keep = cut;
    }

    /* Renormalize the kept set and draw from it. */
    sum = 0.0f;
    for (i = 0; i < keep; ++i) sum += probs[idx[i]];
    if (sum <= 0.0f) return eosi_sampler_argmax(logits, n);

    r   = eosi_rng_next_f32(&sp->rng) * sum; /* uniform in [0, sum) */
    acc = 0.0f;
    chosen = idx[keep - 1];                  /* guard against fp drift */
    for (i = 0; i < keep; ++i) {
        acc += probs[idx[i]];
        if (r < acc) { chosen = idx[i]; break; }
    }
    return chosen;
}
