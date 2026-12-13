/* STUB — not the real Zephyr kernel.h. Declares only the symbols
 * src/os/zephyr.c references, for a -fsyntax-only structural check on a
 * host with no Zephyr SDK. See tests/os_stubs/README.md. */
#ifndef STUB_ZEPHYR_KERNEL_H
#define STUB_ZEPHYR_KERNEL_H

#include <stddef.h>
#include <stdint.h>

typedef int64_t k_ticks_t;

void *k_malloc(size_t size);
void  k_free(void *ptr);

k_ticks_t k_uptime_ticks(void);
int64_t   k_ticks_to_ns_floor64(k_ticks_t ticks);

int printk(const char *fmt, ...);

#endif
