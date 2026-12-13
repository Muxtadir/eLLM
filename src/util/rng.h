/*
 * src/util/rng.h — small seedable PRNG for sampling.
 *
 * Pure C99, no compiler intrinsics, no dependency. The generator is
 * xoshiro256** (public-domain, by Blackman & Vigna) seeded through
 * SplitMix64 so any 64-bit seed — including 0 — yields a well-mixed
 * state. Deterministic: the same seed always produces the same stream
 * on every platform, which the determinism suite relies on.
 *
 * This is NOT a cryptographic RNG; it is only used to pick a token
 * from a probability distribution.
 */
#ifndef EOSI_UTIL_RNG_H
#define EOSI_UTIL_RNG_H

#include <stdint.h>

typedef struct eosi_rng {
    uint64_t s[4];
} eosi_rng_t;

/* SplitMix64 step — used to expand a single seed into the 256-bit state. */
static inline uint64_t eosi_splitmix64(uint64_t *x) {
    uint64_t z;
    *x += 0x9E3779B97F4A7C15ULL;
    z = *x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Seed the generator. Any seed value is valid (0 included). */
static inline void eosi_rng_seed(eosi_rng_t *r, uint64_t seed) {
    uint64_t sm = seed;
    r->s[0] = eosi_splitmix64(&sm);
    r->s[1] = eosi_splitmix64(&sm);
    r->s[2] = eosi_splitmix64(&sm);
    r->s[3] = eosi_splitmix64(&sm);
}

static inline uint64_t eosi_rng_rotl(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

/* Next 64 random bits (xoshiro256**). */
static inline uint64_t eosi_rng_next_u64(eosi_rng_t *r) {
    const uint64_t result = eosi_rng_rotl(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t      = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3]  = eosi_rng_rotl(r->s[3], 45);
    return result;
}

/* Uniform float in [0, 1). Uses the top 24 bits so the result is an
 * exactly-representable multiple of 2^-24, matching the single-float
 * mantissa width. */
static inline float eosi_rng_next_f32(eosi_rng_t *r) {
    uint32_t bits = (uint32_t)(eosi_rng_next_u64(r) >> 40); /* top 24 bits */
    return (float)bits * (1.0f / 16777216.0f);             /* / 2^24 */
}

#endif /* EOSI_UTIL_RNG_H */
