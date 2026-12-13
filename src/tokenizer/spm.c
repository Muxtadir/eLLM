/*
 * src/tokenizer/spm.c — SentencePiece-compatible unigram tokenizer.
 *
 * Phase 2. Implements the SentencePiece *unigram* language-model
 * tokenizer: a vocab of token pieces, each carrying a log-probability
 * ("score"), and a best-path (Viterbi) segmentation of the input into
 * the highest-total-score sequence of pieces.
 *
 * Model metadata (read through the model handle, same keys a GGUF or
 * .eosm reader exposes):
 *
 *   tokenizer.ggml.model      (string) must equal "spm" / "unigram"
 *                             / "llama" for this tokenizer to claim
 *                             the model. Consulted by the session
 *                             router, not here.
 *   tokenizer.ggml.tokens     (string[]) the vocab pieces. A piece may
 *                             contain the SentencePiece space marker
 *                             U+2581 ("▁", bytes 0xE2 0x96 0x81) in
 *                             place of a leading space.
 *   tokenizer.ggml.scores     per-token log-probabilities.
 *   tokenizer.ggml.token_type (u32[], optional) SentencePiece piece
 *                             types: 1 NORMAL, 2 UNKNOWN, 3 CONTROL,
 *                             4 USER_DEFINED, 6 BYTE. Used to find the
 *                             <unk> piece and the <0xNN> byte pieces.
 *   tokenizer.ggml.unknown_token_id (u64, optional) explicit <unk> id.
 *   tokenizer.ggml.bos_token_id / eos_token_id (u64, optional).
 *
 * Scores schema (minimal, protobuf-free, additive to the ABI):
 *   The engine's model-ops layer exposes string arrays (meta_arr_str)
 *   and u32 arrays (meta_arr_u32) but has no float-array accessor, and
 *   the file-format readers are out of scope for this change. So the
 *   per-token scores are carried as `tokenizer.ggml.scores`, a u32
 *   array in which each element is the little-/host-endian IEEE-754
 *   bit pattern of the float score (read with meta_arr_u32, then
 *   reinterpreted with memcpy). This is documented in
 *   docs/tokenizer_spm.md. When the key is absent every score defaults
 *   to 0.0, which degrades best-path to shortest-piece-count.
 *
 * Encode (unigram Viterbi):
 *   For input of B bytes, dp[i] = best total score of a segmentation of
 *   bytes[0..i). dp[0] = 0. For each end i, try every start j < i whose
 *   substring bytes[j..i) is a vocab piece; relax dp[i]. Ties break on
 *   fewer pieces, then on the larger piece-id-independent earlier start
 *   (deterministic). If no vocab piece covers a position we fall back
 *   to the byte piece <0xNN> (SentencePiece byte-fallback) or, absent
 *   those, the <unk> piece. Special/control/user-defined pieces are
 *   matched greedily (longest-match) before the LM pass, exactly like
 *   bpe.c.
 *
 * Decode (ids -> text):
 *   Concatenate piece strings, translating each U+2581 back to an
 *   ASCII space and each <0xNN> byte piece back to its raw byte. The
 *   SentencePiece convention prefixes the first word with U+2581, so a
 *   round-trip of normalized text is exact.
 *
 * Pure C99, no new dependency.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/model.h"

#include "../core/internal.h"
#include "tokenizer_internal.h"

#if EOSLLM_HAVE_TOKENIZER_SPM

/* SentencePiece / GGUF token_type values. */
#define SPM_TT_NORMAL        1
#define SPM_TT_UNKNOWN       2
#define SPM_TT_CONTROL       3
#define SPM_TT_USER_DEFINED  4
#define SPM_TT_UNUSED        5
#define SPM_TT_BYTE          6

/* SentencePiece space marker U+2581 ("▁") in UTF-8. */
static const char SPM_SPACE[3] = { (char)0xE2, (char)0x96, (char)0x81 };

typedef struct {
    eos_model_t *model;

    /* Vocab: token strings (pointers into the model's owned pool). */
    const char **vocab;
    uint32_t    *vocab_len;
    float       *score;           /* per-token log-prob */
    uint8_t     *type;            /* per-token SPM piece type */
    uint32_t     vocab_size;

    /* Open-addressing hash: hash_ids[h] = vocab id or UINT32_MAX. */
    uint32_t    *hash_ids;
    uint32_t     hash_cap;        /* power of two, > vocab_size */
    uint32_t     hash_mask;       /* hash_cap - 1 */

    /* Per-byte token IDs (256). UINT32_MAX = "no <0xNN> byte piece". */
    uint32_t     byte_id[256];

    /* Special-token (CONTROL / USER_DEFINED) ids, longest-first. */
    uint32_t    *spec_idx;
    uint32_t     n_specials;
    uint8_t      spec_first_byte[256];

    /* Viterbi scratch, grown on demand. Indexed by byte position. */
    float       *dp_score;        /* dp_score[i] best score to reach i */
    uint32_t    *dp_bt_start;     /* back-pointer: start of last piece */
    uint32_t    *dp_bt_id;        /* back-pointer: id of last piece   */
    uint32_t    *dp_npieces;      /* piece count to reach i (tie-break) */
    uint32_t    *scratch;         /* reversed-then-forward id buffer   */
    size_t       dp_cap;          /* capacity in bytes-positions (+1)  */

    float        min_score;       /* fallback score floor for unk/byte */

    uint32_t     unk_id;          /* <unk> id or UINT32_MAX */
    uint32_t     bos_id;
    uint32_t     eos_id;
} spm_state_t;

/* ------------------------------------------------------------------ */
/* Hash table (FNV-1a, linear probing) — same scheme as bpe.c          */
/* ------------------------------------------------------------------ */

static uint32_t hash_str(const char *s, uint32_t len) {
    uint32_t h = 0x811C9DC5u;
    uint32_t i;
    for (i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 0x01000193u;
    }
    h ^= len;
    return h;
}

static uint32_t round_up_pow2(uint32_t v) {
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

static uint32_t find_token(const spm_state_t *st,
                           const char *s, uint32_t len) {
    uint32_t h, probes;
    if (st->hash_ids == NULL) {
        uint32_t i;
        for (i = 0; i < st->vocab_size; ++i) {
            if (st->vocab_len[i] == len
                && st->vocab[i] != NULL
                && memcmp(st->vocab[i], s, len) == 0) return i;
        }
        return UINT32_MAX;
    }
    h = hash_str(s, len) & st->hash_mask;
    for (probes = 0; probes < st->hash_cap; ++probes) {
        uint32_t id = st->hash_ids[h];
        if (id == UINT32_MAX) return UINT32_MAX;
        if (st->vocab_len[id] == len
            && st->vocab[id] != NULL
            && memcmp(st->vocab[id], s, len) == 0) return id;
        h = (h + 1) & st->hash_mask;
    }
    return UINT32_MAX;
}

static eos_status_t hash_build(spm_state_t *st) {
    uint32_t i, h;
    if (st->vocab_size == 0) return EOS_OK;
    st->hash_cap  = round_up_pow2(st->vocab_size * 2u + 1u);
    if (st->hash_cap < 8) st->hash_cap = 8;
    st->hash_mask = st->hash_cap - 1u;
    st->hash_ids  = (uint32_t *)eosi_alloc(st->hash_cap * sizeof(uint32_t), 8);
    if (st->hash_ids == NULL) return EOS_E_OUT_OF_MEMORY;
    for (i = 0; i < st->hash_cap; ++i) st->hash_ids[i] = UINT32_MAX;
    for (i = 0; i < st->vocab_size; ++i) {
        if (st->vocab[i] == NULL || st->vocab_len[i] == 0) continue;
        h = hash_str(st->vocab[i], st->vocab_len[i]) & st->hash_mask;
        while (st->hash_ids[h] != UINT32_MAX) {
            uint32_t exist = st->hash_ids[h];
            if (st->vocab_len[exist] == st->vocab_len[i]
                && memcmp(st->vocab[exist], st->vocab[i], st->vocab_len[i]) == 0) {
                goto next;      /* duplicate; keep first (lowest id) */
            }
            h = (h + 1) & st->hash_mask;
        }
        st->hash_ids[h] = i;
    next: ;
    }
    return EOS_OK;
}

/* Decode "<0xNN>" -> byte (0..255) or -1. Same form bpe.c uses. */
static int parse_byte_token(const char *s, uint32_t len) {
    int hi, lo;
    if (s == NULL || len != 6) return -1;
    if (s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return -1;
    hi = s[3]; lo = s[4];
    if      (hi >= '0' && hi <= '9') hi -= '0';
    else if (hi >= 'A' && hi <= 'F') hi -= 'A' - 10;
    else if (hi >= 'a' && hi <= 'f') hi -= 'a' - 10;
    else return -1;
    if      (lo >= '0' && lo <= '9') lo -= '0';
    else if (lo >= 'A' && lo <= 'F') lo -= 'A' - 10;
    else if (lo >= 'a' && lo <= 'f') lo -= 'a' - 10;
    else return -1;
    return (hi << 4) | lo;
}

/* ------------------------------------------------------------------ */
/* Special-token table (CONTROL / USER_DEFINED), longest-match first   */
/* ------------------------------------------------------------------ */

static void sort_specials_desc(spm_state_t *st) {
    uint32_t i, j, tmp;
    for (i = 1; i < st->n_specials; ++i) {
        tmp = st->spec_idx[i];
        j = i;
        while (j > 0 &&
               st->vocab_len[st->spec_idx[j - 1]] < st->vocab_len[tmp]) {
            st->spec_idx[j] = st->spec_idx[j - 1];
            --j;
        }
        st->spec_idx[j] = tmp;
    }
}

static void build_first_byte_set(spm_state_t *st) {
    uint32_t i;
    memset(st->spec_first_byte, 0, sizeof(st->spec_first_byte));
    for (i = 0; i < st->n_specials; ++i) {
        uint32_t id = st->spec_idx[i];
        if (st->vocab_len[id] == 0 || st->vocab[id] == NULL) continue;
        st->spec_first_byte[(uint8_t)st->vocab[id][0]] = 1;
    }
}

static eos_status_t resolve_specials(spm_state_t *st) {
    uint32_t i, cap = 0;
    for (i = 0; i < st->vocab_size; ++i) {
        if (st->type[i] == SPM_TT_CONTROL || st->type[i] == SPM_TT_USER_DEFINED)
            cap++;
    }
    if (st->bos_id != UINT32_MAX) cap++;
    if (st->eos_id != UINT32_MAX) cap++;
    if (cap == 0) return EOS_OK;

    st->spec_idx = (uint32_t *)eosi_alloc(cap * sizeof(uint32_t), 4);
    if (st->spec_idx == NULL) return EOS_E_OUT_OF_MEMORY;
    st->n_specials = 0;
    for (i = 0; i < st->vocab_size; ++i) {
        if (st->type[i] == SPM_TT_CONTROL || st->type[i] == SPM_TT_USER_DEFINED)
            st->spec_idx[st->n_specials++] = i;
    }
    {
        uint32_t k; int seen_bos = 0, seen_eos = 0;
        for (k = 0; k < st->n_specials; ++k) {
            if (st->spec_idx[k] == st->bos_id) seen_bos = 1;
            if (st->spec_idx[k] == st->eos_id) seen_eos = 1;
        }
        if (!seen_bos && st->bos_id != UINT32_MAX && st->bos_id < st->vocab_size)
            st->spec_idx[st->n_specials++] = st->bos_id;
        if (!seen_eos && st->eos_id != UINT32_MAX && st->eos_id < st->vocab_size)
            st->spec_idx[st->n_specials++] = st->eos_id;
    }
    sort_specials_desc(st);
    build_first_byte_set(st);
    return EOS_OK;
}

static int try_special_at(const spm_state_t *st,
                          const char *text, size_t pos, size_t end,
                          uint32_t *out_id, size_t *out_len) {
    uint32_t i;
    if (st->n_specials == 0) return 0;
    if (!st->spec_first_byte[(uint8_t)text[pos]]) return 0;
    for (i = 0; i < st->n_specials; ++i) {
        uint32_t id  = st->spec_idx[i];
        uint32_t len = st->vocab_len[id];
        if (len == 0 || st->vocab[id] == NULL) continue;
        if (pos + (size_t)len > end) continue;
        if (memcmp(text + pos, st->vocab[id], len) == 0) {
            *out_id = id; *out_len = (size_t)len; return 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Open from model handle                                              */
/* ------------------------------------------------------------------ */

/* Load scores from tokenizer.ggml.scores (u32 array of IEEE-754 bit
 * patterns — see the schema note at the top of this file). Absent key
 * => all scores 0.0. */
static eos_status_t load_scores(spm_state_t *st) {
    size_t n = 0;
    eos_status_t s;
    uint32_t *bits;
    uint32_t i;

    for (i = 0; i < st->vocab_size; ++i) st->score[i] = 0.0f;

    s = eos_model_meta_arr_u32_count(st->model, "tokenizer.ggml.scores", &n);
    if (s != EOS_OK || n == 0) return EOS_OK;             /* optional */
    if (n != st->vocab_size) {
        EOSI_LOG_WARN("spm: tokenizer.ggml.scores length != vocab size; "
                      "ignoring scores (best-path falls back to piece count)");
        return EOS_OK;
    }
    bits = (uint32_t *)eosi_alloc(n * sizeof(uint32_t), 4);
    if (bits == NULL) return EOS_E_OUT_OF_MEMORY;
    {
        size_t got = n;
        s = eos_model_meta_arr_u32_load(st->model, "tokenizer.ggml.scores",
                                        bits, &got);
        if (s != EOS_OK) { eosi_free(bits); return s; }
    }
    for (i = 0; i < n; ++i) {
        float f;
        memcpy(&f, &bits[i], sizeof(f));   /* reinterpret bit pattern */
        st->score[i] = f;
    }
    eosi_free(bits);
    return EOS_OK;
}

static eos_status_t spm_open_from_model(eos_model_t *model, void **out_state) {
    spm_state_t *st;
    size_t   n_vocab = 0, n_types = 0;
    uint64_t v64;
    uint32_t i;
    eos_status_t s;

    s = eos_model_meta_arr_str_count(model, "tokenizer.ggml.tokens", &n_vocab);
    if (s != EOS_OK) {
        EOSI_LOG_ERROR("spm: model is missing tokenizer.ggml.tokens metadata");
        return s;
    }

    st = (spm_state_t *)eosi_alloc(sizeof(*st), 16);
    if (st == NULL) return EOS_E_OUT_OF_MEMORY;
    memset(st, 0, sizeof(*st));
    st->model      = model;
    st->vocab_size = (uint32_t)n_vocab;
    st->unk_id     = UINT32_MAX;
    st->bos_id     = UINT32_MAX;
    st->eos_id     = UINT32_MAX;
    st->min_score  = 0.0f;
    for (i = 0; i < 256; ++i) st->byte_id[i] = UINT32_MAX;

    if (n_vocab == 0) {
        EOSI_LOG_ERROR("spm: empty vocab");
        eosi_free(st);
        return EOS_E_FORMAT;
    }

    st->vocab     = (const char **)eosi_alloc(n_vocab * sizeof(char *), 8);
    st->vocab_len = (uint32_t    *)eosi_alloc(n_vocab * sizeof(uint32_t), 4);
    st->score     = (float       *)eosi_alloc(n_vocab * sizeof(float), 4);
    st->type      = (uint8_t     *)eosi_alloc(n_vocab * sizeof(uint8_t), 1);
    if (!st->vocab || !st->vocab_len || !st->score || !st->type) goto oom;

    {
        size_t got = n_vocab;
        s = eos_model_meta_arr_str_load(model, "tokenizer.ggml.tokens",
                                        st->vocab, &got);
        if (s != EOS_OK) goto fail;
        for (i = 0; i < n_vocab; ++i) {
            st->vocab_len[i] = st->vocab[i] != NULL
                             ? (uint32_t)strlen(st->vocab[i]) : 0;
            st->type[i] = SPM_TT_NORMAL;
        }
    }

    /* token_type array (optional). */
    s = eos_model_meta_arr_u32_count(model, "tokenizer.ggml.token_type", &n_types);
    if (s == EOS_OK && n_types == n_vocab && n_types > 0) {
        uint32_t *tt = (uint32_t *)eosi_alloc(n_types * sizeof(uint32_t), 4);
        if (tt == NULL) goto oom;
        {
            size_t got = n_types;
            s = eos_model_meta_arr_u32_load(model, "tokenizer.ggml.token_type",
                                            tt, &got);
            if (s != EOS_OK) { eosi_free(tt); goto fail; }
        }
        for (i = 0; i < n_vocab; ++i) st->type[i] = (uint8_t)tt[i];
        eosi_free(tt);
    }

    s = hash_build(st);
    if (s != EOS_OK) goto fail;

    s = load_scores(st);
    if (s != EOS_OK) goto fail;

    /* min_score: floor used as the per-piece score of unk / byte
     * fallbacks so a real piece is always preferred when one exists. */
    st->min_score = 0.0f;
    for (i = 0; i < n_vocab; ++i) {
        if (st->type[i] == SPM_TT_NORMAL && st->score[i] < st->min_score)
            st->min_score = st->score[i];
    }
    st->min_score -= 10.0f;

    /* Byte pieces: "<0xNN>" form, else any BYTE-typed single-byte piece. */
    for (i = 0; i < n_vocab; ++i) {
        int byte = parse_byte_token(st->vocab[i], st->vocab_len[i]);
        if (byte >= 0) st->byte_id[byte] = i;
    }
    for (i = 0; i < n_vocab; ++i) {
        if (st->type[i] == SPM_TT_BYTE && st->vocab_len[i] == 1
            && st->vocab[i] != NULL) {
            uint8_t b = (uint8_t)st->vocab[i][0];
            if (st->byte_id[b] == UINT32_MAX) st->byte_id[b] = i;
        }
    }

    /* Special ids. */
    if (eos_model_meta_u64(model, "tokenizer.ggml.unknown_token_id", &v64) == EOS_OK)
        st->unk_id = (uint32_t)v64;
    if (eos_model_meta_u64(model, "tokenizer.ggml.bos_token_id", &v64) == EOS_OK)
        st->bos_id = (uint32_t)v64;
    if (eos_model_meta_u64(model, "tokenizer.ggml.eos_token_id", &v64) == EOS_OK)
        st->eos_id = (uint32_t)v64;
    /* Fall back to the first UNKNOWN-typed piece if no explicit id. */
    if (st->unk_id == UINT32_MAX) {
        for (i = 0; i < n_vocab; ++i) {
            if (st->type[i] == SPM_TT_UNKNOWN) { st->unk_id = i; break; }
        }
    }

    s = resolve_specials(st);
    if (s != EOS_OK) goto fail;

    *out_state = st;
    return EOS_OK;

oom:
    s = EOS_E_OUT_OF_MEMORY;
fail:
    eosi_free(st->vocab);
    eosi_free(st->vocab_len);
    eosi_free(st->score);
    eosi_free(st->type);
    eosi_free(st->hash_ids);
    eosi_free(st->spec_idx);
    eosi_free(st);
    return s;
}

static void spm_close(void *state) {
    spm_state_t *st = (spm_state_t *)state;
    if (st == NULL) return;
    eosi_free(st->vocab);
    eosi_free(st->vocab_len);
    eosi_free(st->score);
    eosi_free(st->type);
    eosi_free(st->hash_ids);
    eosi_free(st->spec_idx);
    eosi_free(st->dp_score);
    eosi_free(st->dp_bt_start);
    eosi_free(st->dp_bt_id);
    eosi_free(st->dp_npieces);
    eosi_free(st->scratch);
    eosi_free(st);
}

/* ------------------------------------------------------------------ */
/* Encode: unigram best-path (Viterbi)                                 */
/* ------------------------------------------------------------------ */

/* Grow dp arrays to hold at least (need) positions. */
static eos_status_t dp_reserve(spm_state_t *st, size_t need) {
    if (st->dp_cap >= need) return EOS_OK;
    {
        size_t newcap = st->dp_cap > 0 ? st->dp_cap : 64;
        float    *a; uint32_t *b, *c, *d, *e;
        while (newcap < need) {
            size_t up = newcap + (newcap >> 1);
            newcap = up > newcap ? up : newcap + 64;
        }
        a = (float    *)eosi_alloc(newcap * sizeof(float), 8);
        b = (uint32_t *)eosi_alloc(newcap * sizeof(uint32_t), 8);
        c = (uint32_t *)eosi_alloc(newcap * sizeof(uint32_t), 8);
        d = (uint32_t *)eosi_alloc(newcap * sizeof(uint32_t), 8);
        e = (uint32_t *)eosi_alloc(newcap * sizeof(uint32_t), 8);
        if (!a || !b || !c || !d || !e) {
            eosi_free(a); eosi_free(b); eosi_free(c);
            eosi_free(d); eosi_free(e);
            return EOS_E_OUT_OF_MEMORY;
        }
        eosi_free(st->dp_score);    st->dp_score    = a;
        eosi_free(st->dp_bt_start); st->dp_bt_start = b;
        eosi_free(st->dp_bt_id);    st->dp_bt_id    = c;
        eosi_free(st->dp_npieces);  st->dp_npieces  = d;
        eosi_free(st->scratch);     st->scratch     = e;
        st->dp_cap = newcap;
    }
    return EOS_OK;
}

/* Viterbi over a segment with no specials inside. Appends resulting
 * ids to out via the caller-supplied append, through st->scratch. The
 * segment's ids are written to st->scratch[0..*out_n). */
static eos_status_t encode_segment(spm_state_t *st,
                                   const char *text, size_t len,
                                   size_t *out_n) {
    size_t i, j;
    eos_status_t s;

    *out_n = 0;
    if (len == 0) return EOS_OK;

    s = dp_reserve(st, len + 1);
    if (s != EOS_OK) return s;

    st->dp_score[0]    = 0.0f;
    st->dp_bt_start[0] = 0;
    st->dp_bt_id[0]    = UINT32_MAX;
    st->dp_npieces[0]  = 0;
    for (i = 1; i <= len; ++i) {
        st->dp_bt_id[i] = UINT32_MAX;   /* UINT32_MAX = unreached */
    }

    for (i = 1; i <= len; ++i) {
        /* Try every piece ending at byte position i. */
        for (j = 0; j < i; ++j) {
            uint32_t id;
            float cand; uint32_t npc;
            if (st->dp_bt_id[j] == UINT32_MAX && j != 0) continue; /* j unreached */
            id = find_token(st, text + j, (uint32_t)(i - j));
            if (id == UINT32_MAX) continue;
            /* Skip control/user-defined pieces inside the LM pass — those
             * are only produced by the greedy special scan, never by
             * splitting ordinary text. */
            if (st->type[id] == SPM_TT_CONTROL
                || st->type[id] == SPM_TT_USER_DEFINED
                || st->type[id] == SPM_TT_UNKNOWN) continue;
            cand = st->dp_score[j] + st->score[id];
            npc  = st->dp_npieces[j] + 1;
            if (st->dp_bt_id[i] == UINT32_MAX
                || cand > st->dp_score[i]
                || (cand == st->dp_score[i] && npc < st->dp_npieces[i])) {
                st->dp_score[i]    = cand;
                st->dp_bt_start[i] = (uint32_t)j;
                st->dp_bt_id[i]    = id;
                st->dp_npieces[i]  = npc;
            }
        }
        /* No vocab piece reaches i: take a single-byte fallback step
         * from i-1 (byte piece if present, else <unk>). This guarantees
         * the path is always complete. */
        if (st->dp_bt_id[i] == UINT32_MAX) {
            uint32_t fb = st->byte_id[(uint8_t)text[i - 1]];
            if (fb == UINT32_MAX) fb = st->unk_id;
            if (fb == UINT32_MAX) {
                EOSI_LOG_ERROR("spm_encode: no vocab piece, no byte-fallback "
                               "and no <unk> token to cover input");
                return EOS_E_FORMAT;
            }
            st->dp_score[i]    = st->dp_score[i - 1] + st->min_score;
            st->dp_bt_start[i] = (uint32_t)(i - 1);
            st->dp_bt_id[i]    = fb;
            st->dp_npieces[i]  = st->dp_npieces[i - 1] + 1;
        }
    }

    /* Walk back-pointers from len to 0, collecting ids in reverse. */
    {
        size_t n = 0;
        size_t pos = len;
        while (pos > 0) {
            uint32_t id = st->dp_bt_id[pos];
            uint32_t start = st->dp_bt_start[pos];
            st->scratch[n++] = id;
            pos = start;
        }
        /* reverse in place */
        for (i = 0; i < n / 2; ++i) {
            uint32_t t = st->scratch[i];
            st->scratch[i] = st->scratch[n - 1 - i];
            st->scratch[n - 1 - i] = t;
        }
        *out_n = n;
    }
    return EOS_OK;
}

static void append_ids(uint32_t *out_ids, size_t cap, size_t *out,
                       const uint32_t *src, size_t n) {
    size_t i;
    if (out_ids != NULL) {
        for (i = 0; i < n && *out + i < cap; ++i) out_ids[*out + i] = src[i];
    }
    *out += n;
}

static eos_status_t spm_encode(void *state, const char *text, size_t text_len,
                               uint32_t *out_ids, size_t *io_len) {
    spm_state_t *st = (spm_state_t *)state;
    size_t cap, out = 0, pos = 0;
    eos_status_t s;

    if (st == NULL || text == NULL || io_len == NULL) {
        EOSI_LOG_ERROR("spm_encode: NULL state, text, or io_len argument");
        return EOS_E_INVALID_ARG;
    }
    if (out_ids == NULL && *io_len != 0) {
        EOSI_LOG_ERROR("spm_encode: out_ids NULL but *io_len != 0 "
                       "(query-size mode requires *io_len == 0)");
        return EOS_E_INVALID_ARG;
    }
    cap = (out_ids != NULL) ? *io_len : 0;

    while (pos < text_len) {
        uint32_t sid; size_t slen;
        if (try_special_at(st, text, pos, text_len, &sid, &slen)) {
            uint32_t one = sid;
            append_ids(out_ids, cap, &out, &one, 1);
            pos += slen;
            continue;
        }
        {
            size_t seg_end = pos + 1;
            uint32_t sid2; size_t slen2;
            size_t nseg;
            while (seg_end < text_len) {
                if (try_special_at(st, text, seg_end, text_len, &sid2, &slen2))
                    break;
                seg_end++;
            }
            s = encode_segment(st, text + pos, seg_end - pos, &nseg);
            if (s != EOS_OK) return s;
            append_ids(out_ids, cap, &out, st->scratch, nseg);
            pos = seg_end;
        }
    }

    if (out_ids != NULL && out > cap) { *io_len = out; return EOS_E_OUT_OF_MEMORY; }
    *io_len = out;
    return EOS_OK;
}

/* ------------------------------------------------------------------ */
/* Decode: ids -> text                                                 */
/* ------------------------------------------------------------------ */

/* Emit one byte into out_text if there is room; always advance *pos. */
static void emit_byte(char *out_text, size_t io_len, size_t *pos, char b) {
    if (out_text != NULL && *pos < io_len) out_text[*pos] = b;
    (*pos)++;
}

static eos_status_t spm_decode(void *state, const uint32_t *ids, size_t n_ids,
                               char *out_text, size_t *io_len) {
    spm_state_t *st = (spm_state_t *)state;
    size_t pos = 0, i;
    if (st == NULL || ids == NULL || io_len == NULL) {
        EOSI_LOG_ERROR("spm_decode: NULL state, ids, or io_len argument");
        return EOS_E_INVALID_ARG;
    }
    for (i = 0; i < n_ids; ++i) {
        uint32_t id = ids[i];
        const char *src; uint32_t len, k;
        int byte;
        if (id >= st->vocab_size) continue;
        /* Control / user-defined pieces: emit verbatim (their string
         * is the literal special token, matching bpe.c decode). */
        src = st->vocab[id];
        len = st->vocab_len[id];
        byte = parse_byte_token(src, len);
        if (byte >= 0 && st->type[id] == SPM_TT_BYTE) {
            emit_byte(out_text, *io_len, &pos, (char)byte);
            continue;
        }
        if (src == NULL) continue;
        /* Translate each U+2581 marker to a space; copy other bytes. */
        for (k = 0; k < len; ) {
            if (k + 3 <= len && memcmp(src + k, SPM_SPACE, 3) == 0) {
                emit_byte(out_text, *io_len, &pos, ' ');
                k += 3;
            } else {
                emit_byte(out_text, *io_len, &pos, src[k]);
                k += 1;
            }
        }
    }
    {
        eos_status_t s = (out_text != NULL && pos > *io_len)
                         ? EOS_E_OUT_OF_MEMORY : EOS_OK;
        *io_len = pos;
        return s;
    }
}

/* ------------------------------------------------------------------ */
/* Registration                                                        */
/* ------------------------------------------------------------------ */

static eos_status_t spm_open_blob(const void *blob, size_t blob_len,
                                  void **out_state) {
    (void)blob_len;
    if (blob == NULL || out_state == NULL) {
        EOSI_LOG_ERROR("spm vt open: NULL blob or out_state argument");
        return EOS_E_INVALID_ARG;
    }
    return spm_open_from_model((eos_model_t *)blob, out_state);
}

static const eos_tokenizer_vt_t k_spm = {
    "spm", spm_open_blob, spm_encode, spm_decode, spm_close
};

eos_status_t eosi_tokenizer_spm_register(void) {
    return eos_tokenizer_register(&k_spm);
}

#else /* !EOSLLM_HAVE_TOKENIZER_SPM */

eos_status_t eosi_tokenizer_spm_register(void) { return EOS_E_UNSUPPORTED; }

#endif
