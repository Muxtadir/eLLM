/* STUB — not the real FreeRTOS.h. Declares only the symbols
 * src/os/freertos.c references, for a -fsyntax-only structural check on
 * a host with no FreeRTOS kernel. See tests/os_stubs/README.md. */
#ifndef STUB_FREERTOS_H
#define STUB_FREERTOS_H

#include <stddef.h>
#include <stdint.h>

#define configTICK_RATE_HZ 1000u

void *pvPortMalloc(size_t xWantedSize);
void  vPortFree(void *pv);

#endif
