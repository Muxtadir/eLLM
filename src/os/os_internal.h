/*
 * src/os/os_internal.h — internal OS shim entry points for non-POSIX
 * targets (zephyr, freertos, baremetal). The default POSIX shim has
 * its public eos_os_use_posix() in include/eosllm/os.h.
 */
#ifndef EOSI_OS_INTERNAL_H
#define EOSI_OS_INTERNAL_H

#include "eosllm/eosllm.h"

eos_status_t eosi_os_use_zephyr   (void);
eos_status_t eosi_os_use_freertos (void);
eos_status_t eosi_os_use_baremetal(void);
eos_status_t eosi_os_use_win32    (void);
eos_status_t eosi_os_use_wasm     (void);

/*
 * Bare-metal host wiring. A freestanding host has no libc heap, no OS
 * clock and no filesystem, so it must register these backends before
 * calling eosi_os_use_baremetal(). See src/os/baremetal.c for the
 * contract. Only defined when EOSLLM_HAVE_BAREMETAL=1.
 */
#if EOSLLM_HAVE_BAREMETAL
#include <stddef.h>
#include <stdint.h>
void eosi_os_bm_set_arena  (void *base, size_t cap);
void eosi_os_bm_reset_arena(void);
void eosi_os_bm_set_clock  (uint64_t (*now_ns)(void));
void eosi_os_bm_set_blob   (const void *base, size_t len);
#endif

/*
 * WASM/WASI host wiring. The browser/WASI host registers a monotonic
 * clock (emscripten_get_now scaled to ns, or a JS-supplied epoch) and
 * an in-memory model blob, since there is no synchronous host FS.
 * See src/os/wasm.c. Only defined when EOSLLM_HAVE_OS_WASM=1.
 */
#if EOSLLM_HAVE_OS_WASM
#include <stddef.h>
#include <stdint.h>
void eosi_os_wasm_set_clock(uint64_t (*now_ns)(void));
void eosi_os_wasm_set_blob (const void *base, size_t len);
#endif

#endif
