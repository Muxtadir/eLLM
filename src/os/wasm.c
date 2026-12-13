/*
 * src/os/wasm.c — Emscripten / WASM OS shim (Phase 4).
 *
 * A WASM module has no synchronous host filesystem and no POSIX clock.
 * The model image is handed to the module as an in-memory blob (fetched
 * asynchronously by JS, then passed in), and timing comes from the host
 * environment. This shim therefore:
 *
 *   - alloc/free: WASM linear memory does have a working malloc/free
 *     (emscripten's dlmalloc, or wasi-libc's allocator). We use
 *     aligned allocation: C11 aligned_alloc when available, otherwise a
 *     manual over-allocate-and-store-base scheme so it also builds on a
 *     bare `--target=wasm32` with a minimal libc. free() recovers the
 *     original base.
 *
 *   - now_ns: on Emscripten, emscripten_get_now() returns a monotonic
 *     double in milliseconds (performance.now()); we scale to ns. On a
 *     non-Emscripten wasm build the host registers a clock via
 *     eosi_os_wasm_set_clock(); if none is set, now_ns returns 0.
 *
 *   - file I/O: a host-registered in-memory blob (the fetched GGUF).
 *     file_open ignores the path and returns a cursor over the blob.
 *     No host FS is touched.
 *
 * Compiled only when EOSLLM_HAVE_OS_WASM=1, which stays OFF in the
 * default POSIX build.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>   /* malloc/free/aligned_alloc on a wasm libc */
#include <string.h>   /* memcpy */

#include "eosllm/eosllm.h"
#include "eosllm/os.h"
#include "os_internal.h"

#if EOSLLM_HAVE_OS_WASM

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif

/* ---- host-registered backends -------------------------------------- */

static uint64_t (*g_wasm_now_ns)(void) = NULL;

static const unsigned char *g_wasm_blob_base = NULL;
static size_t               g_wasm_blob_len  = 0;

typedef struct wasm_file {
    size_t pos;
    int    open;
} wasm_file_t;

static wasm_file_t g_wasm_file = { 0, 0 };

/* ---- public host wiring (prototypes in os_internal.h) --------------- */

void eosi_os_wasm_set_clock(uint64_t (*now_ns)(void)) {
    g_wasm_now_ns = now_ns;
}

void eosi_os_wasm_set_blob(const void *base, size_t len) {
    g_wasm_blob_base = (const unsigned char *)base;
    g_wasm_blob_len  = (base != NULL) ? len : 0;
}

/* ---- shim hooks ---------------------------------------------------- */

static void *wasm_alloc(size_t bytes, size_t alignment) {
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__EMSCRIPTEN__)
    /* aligned_alloc requires size to be a multiple of alignment. */
    {
        size_t rem  = bytes % alignment;
        size_t size = (rem == 0) ? bytes : bytes + (alignment - rem);
        return aligned_alloc(alignment, size);
    }
#else
    /* Portable over-allocate: reserve alignment + a slot to store the
     * original malloc base so free() can recover it. */
    {
        void   *raw;
        void   *aligned;
        size_t  mask = alignment - 1u;
        size_t  total;
        /* Overflow guard. */
        if (bytes > (size_t)-1 - (alignment + sizeof(void *))) return NULL;
        total = bytes + alignment + sizeof(void *);
        raw   = malloc(total);
        if (raw == NULL) return NULL;
        aligned = (void *)(((size_t)raw + sizeof(void *) + mask) & ~mask);
        /* Stash the raw base immediately before the aligned pointer. */
        ((void **)aligned)[-1] = raw;
        return aligned;
    }
#endif
}

static void wasm_free(void *ptr) {
    if (ptr == NULL) return;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__EMSCRIPTEN__)
    free(ptr);
#else
    free(((void **)ptr)[-1]);
#endif
}

static uint64_t wasm_now_ns(void) {
#if defined(__EMSCRIPTEN__)
    /* emscripten_get_now() is milliseconds as a double (performance.now). */
    return (uint64_t)(emscripten_get_now() * 1.0e6);
#else
    return (g_wasm_now_ns != NULL) ? g_wasm_now_ns() : 0u;
#endif
}

static int wasm_file_open(const char *path, void **out_handle) {
    (void)path; /* in-memory blob only; no host FS. */
    if (out_handle == NULL) return -1;
    if (g_wasm_blob_base == NULL) return -1;
    if (g_wasm_file.open) return -1;
    g_wasm_file.pos  = 0;
    g_wasm_file.open = 1;
    *out_handle = &g_wasm_file;
    return 0;
}

static int64_t wasm_file_read(void *handle, void *buf, size_t len) {
    wasm_file_t *f = (wasm_file_t *)handle;
    size_t avail, n;
    if (f == NULL || buf == NULL || !f->open) return -1;
    if (f->pos >= g_wasm_blob_len) return 0; /* EOF */
    avail = g_wasm_blob_len - f->pos;
    n     = (len < avail) ? len : avail;
    memcpy(buf, g_wasm_blob_base + f->pos, n);
    f->pos += n;
    return (int64_t)n;
}

static int wasm_file_seek(void *handle, int64_t offset) {
    wasm_file_t *f = (wasm_file_t *)handle;
    if (f == NULL || !f->open) return -1;
    if (offset < 0) return -1;
    if ((uint64_t)offset > (uint64_t)g_wasm_blob_len) return -1;
    f->pos = (size_t)offset;
    return 0;
}

static int64_t wasm_file_size(void *handle) {
    wasm_file_t *f = (wasm_file_t *)handle;
    if (f == NULL || !f->open) return -1;
    return (int64_t)g_wasm_blob_len;
}

static void wasm_file_close(void *handle) {
    wasm_file_t *f = (wasm_file_t *)handle;
    if (f != NULL) {
        f->pos  = 0;
        f->open = 0;
    }
}

static const eos_os_shim_t k_wasm_shim = {
    wasm_alloc,
    wasm_free,
    wasm_now_ns,
    wasm_file_open,
    wasm_file_read,
    wasm_file_seek,
    wasm_file_size,
    wasm_file_close,
    NULL /* log: dropped; host can provide a full shim to capture */
};

eos_status_t eosi_os_use_wasm(void) {
    return eos_os_provide(&k_wasm_shim);
}

#else /* !EOSLLM_HAVE_OS_WASM */

eos_status_t eosi_os_use_wasm(void) { return EOS_E_UNSUPPORTED; }

#endif
