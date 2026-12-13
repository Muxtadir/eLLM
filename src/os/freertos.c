/*
 * src/os/freertos.c — FreeRTOS OS shim (Phase 4).
 *
 * WRITTEN AGAINST THE FreeRTOS + FatFs API; NOT COMPILE-TESTED HERE.
 * No FreeRTOS kernel headers or a target toolchain are installed on
 * the macOS development host, so this shim is reviewed against the
 * documented interface rather than built locally. A FreeRTOS CI leg is
 * the follow-up that will compile it. It stays behind
 * EOSLLM_HAVE_FREERTOS (OFF by default), so the POSIX build is
 * unaffected.
 *
 * Backing APIs:
 *   - alloc : pvPortMalloc / vPortFree    ("FreeRTOS.h", heap_4.c)
 *   - clock : xTaskGetTickCount() * (1e9 / configTICK_RATE_HZ)
 *             -> monotonic ns since the scheduler started. Tick-rate
 *             granularity (commonly 1 kHz) is fine for the coarse
 *             deadline accounting eos uses.
 *   - file  : FatFs (ff.h) f_open / f_read / f_lseek / f_size / f_close,
 *             the de-facto FS on FreeRTOS + SD/eMMC. Hosts without a
 *             filesystem leave file I/O NULL and stream the model via a
 *             custom eos_stream_t.
 *
 * pvPortMalloc has no alignment argument, so we over-allocate and store
 * the original base before the aligned pointer, recovered by vPortFree.
 */
#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/os.h"
#include "os_internal.h"

#if EOSLLM_HAVE_FREERTOS

#include "FreeRTOS.h"
#include "task.h"
#include "ff.h"       /* FatFs */

static void *freertos_alloc(size_t bytes, size_t alignment) {
    void   *raw;
    void   *aligned;
    size_t  mask;
    size_t  total;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    mask = alignment - 1u;
    if (bytes > (size_t)-1 - (alignment + sizeof(void *))) return NULL;
    total = bytes + alignment + sizeof(void *);
    raw = pvPortMalloc(total);
    if (raw == NULL) return NULL;
    aligned = (void *)(((size_t)raw + sizeof(void *) + mask) & ~mask);
    ((void **)aligned)[-1] = raw;
    return aligned;
}

static void freertos_free(void *ptr) {
    if (ptr != NULL) vPortFree(((void **)ptr)[-1]);
}

static uint64_t freertos_now_ns(void) {
    /* Ticks since scheduler start -> ns. configTICK_RATE_HZ is the tick
     * frequency; the division is folded by the compiler to a constant
     * when the rate is known at build time. */
    uint64_t ticks = (uint64_t)xTaskGetTickCount();
    return ticks * (1000000000ull / (uint64_t)configTICK_RATE_HZ);
}

/* FatFs FIL is a value type; box one per open file and return the box. */
static int freertos_file_open(const char *path, void **out_handle) {
    FIL   *fp;
    FRESULT fr;
    if (path == NULL || out_handle == NULL) return -1;
    fp = (FIL *)pvPortMalloc(sizeof(*fp));
    if (fp == NULL) return -1;
    fr = f_open(fp, path, FA_READ);
    if (fr != FR_OK) {
        vPortFree(fp);
        return -1;
    }
    *out_handle = fp;
    return 0;
}

static int64_t freertos_file_read(void *handle, void *buf, size_t len) {
    FIL   *fp = (FIL *)handle;
    UINT   br = 0;
    FRESULT fr;
    if (fp == NULL || buf == NULL) return -1;
    /* FatFs reads up to UINT bytes per call; clamp len to UINT range. */
    if (len > (size_t)(UINT)-1) len = (size_t)(UINT)-1;
    fr = f_read(fp, buf, (UINT)len, &br);
    if (fr != FR_OK) return -1;
    return (int64_t)br;
}

static int freertos_file_seek(void *handle, int64_t offset) {
    FIL *fp = (FIL *)handle;
    if (fp == NULL || offset < 0) return -1;
    return (f_lseek(fp, (FSIZE_t)offset) == FR_OK) ? 0 : -1;
}

static int64_t freertos_file_size(void *handle) {
    FIL *fp = (FIL *)handle;
    if (fp == NULL) return -1;
    return (int64_t)f_size(fp); /* f_size is a macro over the FIL obj */
}

static void freertos_file_close(void *handle) {
    FIL *fp = (FIL *)handle;
    if (fp != NULL) {
        f_close(fp);
        vPortFree(fp);
    }
}

/* No portable stdio sink on FreeRTOS; leave logging to a host-provided
 * full shim. NULL means log lines are dropped. */

static const eos_os_shim_t k_freertos_shim = {
    freertos_alloc,
    freertos_free,
    freertos_now_ns,
    freertos_file_open,
    freertos_file_read,
    freertos_file_seek,
    freertos_file_size,
    freertos_file_close,
    NULL /* log */
};

eos_status_t eosi_os_use_freertos(void) {
    return eos_os_provide(&k_freertos_shim);
}

#else /* !EOSLLM_HAVE_FREERTOS */

eos_status_t eosi_os_use_freertos(void) { return EOS_E_UNSUPPORTED; }

#endif
