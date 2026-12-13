/*
 * src/os/baremetal.c — bare-metal / freestanding OS shim (Phase 4).
 *
 * Bare-metal targets have no libc malloc, no OS clock, and no
 * filesystem. This shim defines a minimal, self-contained contract the
 * host wires up before calling eosi_os_use_baremetal():
 *
 *   - alloc/free: a caller-provided static arena. We never free
 *     individual blocks (a monotonic bump allocator); eos only
 *     allocates a handful of times per session, and
 *     eos_bm_arena_reset() rewinds the whole arena between sessions.
 *     Allocation is alignment-aware. free() is a no-op.
 *
 *   - now_ns: a caller-provided tick/cycle counter hook. The host
 *     registers a function returning a monotonic nanosecond count
 *     (typically a hardware cycle counter scaled by the core clock, or
 *     a SysTick-derived value). If none is registered now_ns returns 0.
 *
 *   - file I/O: a caller-supplied in-memory blob (model image in SPI
 *     flash / XIP ROM). file_open ignores the path and returns a cursor
 *     over the registered blob; file_read/seek/size operate on it.
 *     If no blob is registered, file_open fails and the host is expected
 *     to stream the model via a custom eos_stream_t instead.
 *
 * This file compiles freestanding: it pulls in only <stddef.h> and
 * <stdint.h> (both freestanding headers in C99) plus eosllm's own
 * headers. It makes no libc calls. It is only compiled when
 * EOSLLM_HAVE_BAREMETAL=1, which stays OFF in the default build.
 */
#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/os.h"
#include "os_internal.h"

#if EOSLLM_HAVE_BAREMETAL

/* ---- host-registered backends -------------------------------------- */

/* Static arena. Single bump pointer; free() is a no-op. */
static unsigned char *g_bm_arena_base = NULL;
static size_t         g_bm_arena_cap  = 0;
static size_t         g_bm_arena_used = 0;

/* Monotonic ns counter hook. */
static uint64_t (*g_bm_now_ns)(void) = NULL;

/* Read-only model blob. */
static const unsigned char *g_bm_blob_base = NULL;
static size_t               g_bm_blob_len  = 0;

/* Cursor handed back from file_open; references g_bm_blob_base. We use a
 * single static cursor because the engine opens at most one model file
 * at a time on an MCU. */
typedef struct bm_file {
    size_t pos;
    int    open;
} bm_file_t;

static bm_file_t g_bm_file = { 0, 0 };

/* ---- public host wiring (prototypes in os_internal.h) --------------- */

void eosi_os_bm_set_arena(void *base, size_t cap) {
    g_bm_arena_base = (unsigned char *)base;
    g_bm_arena_cap  = (base != NULL) ? cap : 0;
    g_bm_arena_used = 0;
}

void eosi_os_bm_reset_arena(void) {
    g_bm_arena_used = 0;
}

void eosi_os_bm_set_clock(uint64_t (*now_ns)(void)) {
    g_bm_now_ns = now_ns;
}

void eosi_os_bm_set_blob(const void *base, size_t len) {
    g_bm_blob_base = (const unsigned char *)base;
    g_bm_blob_len  = (base != NULL) ? len : 0;
}

/* ---- shim hooks ---------------------------------------------------- */

static void *bm_alloc(size_t bytes, size_t alignment) {
    size_t base, aligned, mask;
    if (g_bm_arena_base == NULL) return NULL;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    /* alignment is always a power of two from the runtime. */
    mask    = alignment - 1u;
    base    = (size_t)g_bm_arena_base + g_bm_arena_used;
    aligned = (base + mask) & ~mask;
    /* Padding introduced by alignment, relative to the arena cursor. */
    {
        size_t pad   = aligned - base;
        size_t need  = pad + bytes;
        /* Overflow-safe capacity check. */
        if (bytes > g_bm_arena_cap) return NULL;
        if (pad   > g_bm_arena_cap - bytes) return NULL;
        if (need  > g_bm_arena_cap - g_bm_arena_used) return NULL;
        g_bm_arena_used += need;
        return (void *)aligned;
    }
}

static void bm_free(void *ptr) {
    /* Bump allocator: individual frees are no-ops. The arena is rewound
     * wholesale with eosi_os_bm_reset_arena() between sessions. */
    (void)ptr;
}

static uint64_t bm_now_ns(void) {
    return (g_bm_now_ns != NULL) ? g_bm_now_ns() : 0u;
}

static int bm_file_open(const char *path, void **out_handle) {
    (void)path; /* MCU image ignores the path: one registered blob. */
    if (out_handle == NULL) return -1;
    if (g_bm_blob_base == NULL) return -1;
    if (g_bm_file.open) return -1; /* single concurrent file */
    g_bm_file.pos  = 0;
    g_bm_file.open = 1;
    *out_handle = &g_bm_file;
    return 0;
}

static int64_t bm_file_read(void *handle, void *buf, size_t len) {
    bm_file_t *f = (bm_file_t *)handle;
    size_t avail, n, i;
    unsigned char       *dst = (unsigned char *)buf;
    const unsigned char *src;
    if (f == NULL || buf == NULL || !f->open) return -1;
    if (f->pos >= g_bm_blob_len) return 0; /* EOF */
    avail = g_bm_blob_len - f->pos;
    n     = (len < avail) ? len : avail;
    src   = g_bm_blob_base + f->pos;
    for (i = 0; i < n; i++) dst[i] = src[i];
    f->pos += n;
    return (int64_t)n;
}

static int bm_file_seek(void *handle, int64_t offset) {
    bm_file_t *f = (bm_file_t *)handle;
    if (f == NULL || !f->open) return -1;
    if (offset < 0) return -1;
    if ((uint64_t)offset > (uint64_t)g_bm_blob_len) return -1;
    f->pos = (size_t)offset;
    return 0;
}

static int64_t bm_file_size(void *handle) {
    bm_file_t *f = (bm_file_t *)handle;
    if (f == NULL || !f->open) return -1;
    return (int64_t)g_bm_blob_len;
}

static void bm_file_close(void *handle) {
    bm_file_t *f = (bm_file_t *)handle;
    if (f != NULL) {
        f->pos  = 0;
        f->open = 0;
    }
}

/* No logging sink on bare metal by default; the host can swap in its
 * own by providing a full shim. NULL is valid (log lines are dropped). */

static const eos_os_shim_t k_baremetal_shim = {
    bm_alloc,
    bm_free,
    bm_now_ns,
    bm_file_open,
    bm_file_read,
    bm_file_seek,
    bm_file_size,
    bm_file_close,
    NULL /* log */
};

eos_status_t eosi_os_use_baremetal(void) {
    return eos_os_provide(&k_baremetal_shim);
}

#else /* !EOSLLM_HAVE_BAREMETAL */

eos_status_t eosi_os_use_baremetal(void) { return EOS_E_UNSUPPORTED; }

#endif
