/*
 * tests/unit/test_os_baremetal.c — runnable test of the bare-metal OS
 * shim.
 *
 * This is a REAL, host-runnable test: the bare-metal shim is pure C99
 * with no RTOS or OS dependency (its heap is a caller-supplied static
 * arena, its clock is a caller-supplied hook, its "file" is a
 * caller-supplied in-memory blob), so every path runs on the host.
 *
 * It is NOT part of the default `make test` runner, because that runner
 * links libeosllm.a built with EOSLLM_HAVE_BAREMETAL=0 (the shim
 * compiles to EOS_E_UNSUPPORTED there). This file is built and run by
 * `make check-os-shims`, which compiles baremetal.c + the core registry
 * with EOSLLM_HAVE_BAREMETAL=1.
 *
 * The WASM shim's non-emscripten path is compile-smoked (not run) by
 * the same target; the Zephyr/FreeRTOS shims get a structural syntax
 * check against stub headers — see tools/check_os_shims.sh. We do NOT
 * fake a runtime test for shims whose platform is absent.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "eosllm/os.h"
#include "../../src/core/internal.h"
#include "../../src/os/os_internal.h"

static int g_fail = 0;
#define CHECK(cond, name)                                        \
    do {                                                         \
        if (cond) {                                              \
            printf("[os-bm] %-40s ok\n", (name));                \
        } else {                                                 \
            printf("[os-bm] %-40s FAIL\n", (name));              \
            g_fail = 1;                                          \
        }                                                        \
    } while (0)

/* A deterministic fake cycle counter for the clock hook. */
static uint64_t g_fake_ticks = 0;
static uint64_t fake_now_ns(void) { g_fake_ticks += 1000u; return g_fake_ticks; }

int main(void) {
    static unsigned char arena[4096];
    static const unsigned char blob[] = "EOSLLM-FAKE-MODEL-BLOB-0123456789";
    const size_t blob_len = sizeof(blob) - 1u;

    void *a, *b;
    uint64_t t0, t1;
    const eos_os_shim_t *shim;
    void *fh = NULL;
    unsigned char rbuf[8];
    int64_t n;

    /* Wire the bare-metal backends, then install the shim. */
    eosi_os_bm_set_arena(arena, sizeof(arena));
    eosi_os_bm_set_clock(fake_now_ns);
    eosi_os_bm_set_blob(blob, blob_len);
    CHECK(eosi_os_use_baremetal() == EOS_OK, "use_baremetal installs shim");

    /* Allocation via the registry wrapper the engine actually calls. */
    a = eosi_alloc(64, 64);
    CHECK(a != NULL, "alloc returns non-NULL");
    CHECK(((size_t)a % 64u) == 0u, "alloc honours 64-byte alignment");
    b = eosi_alloc(128, 16);
    CHECK(b != NULL && b != a, "second alloc is distinct");
    CHECK(((size_t)b % 16u) == 0u, "alloc honours 16-byte alignment");
    eosi_free(a); /* no-op for a bump allocator; must not crash */
    eosi_free(b);

    /* Arena exhaustion returns NULL rather than overrunning. */
    CHECK(eosi_alloc(sizeof(arena) * 2u, 16) == NULL, "oversized alloc fails cleanly");

    /* Reset rewinds the whole arena. */
    eosi_os_bm_reset_arena();
    a = eosi_alloc(32, 16);
    CHECK(a != NULL, "alloc works after arena reset");

    /* Monotonic clock hook. */
    t0 = eosi_now_ns();
    t1 = eosi_now_ns();
    CHECK(t1 > t0, "now_ns is monotonic via the registered hook");

    /* File I/O over the in-memory blob. The engine calls these through
     * the installed shim; we read the shim back out of the registry. */
    shim = &eosi_registry()->os;
    CHECK(shim->file_open != NULL, "file_open hook wired");
    CHECK(shim->file_open("ignored/path.gguf", &fh) == 0 && fh != NULL,
          "file_open opens the blob");
    CHECK(shim->file_size(fh) == (int64_t)blob_len, "file_size == blob length");

    n = shim->file_read(fh, rbuf, sizeof(rbuf));
    CHECK(n == (int64_t)sizeof(rbuf), "file_read returns requested bytes");
    CHECK(memcmp(rbuf, blob, sizeof(rbuf)) == 0, "file_read bytes match blob head");

    CHECK(shim->file_seek(fh, (int64_t)blob_len) == 0, "file_seek to EOF ok");
    CHECK(shim->file_read(fh, rbuf, sizeof(rbuf)) == 0, "read at EOF returns 0");
    CHECK(shim->file_seek(fh, -1) != 0, "negative seek rejected");

    shim->file_close(fh);
    CHECK(shim->file_open("x", &fh) == 0, "file reusable after close");
    shim->file_close(fh);

    if (g_fail) { printf("[os-bm] FAILED\n"); return 1; }
    printf("[os-bm] OK\n");
    return 0;
}
