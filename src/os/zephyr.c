/*
 * src/os/zephyr.c — Zephyr RTOS OS shim (Phase 4).
 *
 * WRITTEN AGAINST THE ZEPHYR KERNEL API; NOT COMPILE-TESTED HERE.
 * The Zephyr SDK is not installed on the macOS development host, so
 * this shim is reviewed against the documented interface rather than
 * built locally. A Zephyr CI leg (west/CMake build against a board
 * target) is the follow-up that will actually compile it. The shim
 * stays behind EOSLLM_HAVE_ZEPHYR, which is OFF in the default build,
 * so none of this touches the POSIX build.
 *
 * Backing APIs (all from <zephyr/...>):
 *   - alloc : k_malloc / k_free        (<zephyr/kernel.h>)
 *   - clock : k_uptime_ticks + k_ticks_to_ns_floor64
 *             (k_uptime_get_ns() exists on newer Zephyr; we compute it
 *             from ticks for portability across LTS versions)
 *   - file  : fs_open / fs_read / fs_seek / fs_tell / fs_close
 *             (<zephyr/fs/fs.h>) against a mounted filesystem
 *             (LittleFS / FAT on SD). Hosts with no FS leave file I/O
 *             NULL and stream the model via a custom eos_stream_t.
 *
 * k_malloc has no alignment argument. The engine asks for 16- or
 * 64-byte alignment for SIMD/cache-line reasons, so we over-allocate
 * and store the original base just before the aligned pointer, exactly
 * like the portable path in wasm.c. k_free then recovers it.
 */
#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/os.h"
#include "os_internal.h"

#if EOSLLM_HAVE_ZEPHYR

#include <zephyr/kernel.h>
#include <zephyr/fs/fs.h>

static void *zephyr_alloc(size_t bytes, size_t alignment) {
    void   *raw;
    void   *aligned;
    size_t  mask;
    size_t  total;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    mask = alignment - 1u;
    /* Overflow guard before the k_malloc request. */
    if (bytes > (size_t)-1 - (alignment + sizeof(void *))) return NULL;
    total = bytes + alignment + sizeof(void *);
    raw = k_malloc(total);
    if (raw == NULL) return NULL;
    aligned = (void *)(((size_t)raw + sizeof(void *) + mask) & ~mask);
    ((void **)aligned)[-1] = raw;
    return aligned;
}

static void zephyr_free(void *ptr) {
    if (ptr != NULL) k_free(((void **)ptr)[-1]);
}

static uint64_t zephyr_now_ns(void) {
    /* k_uptime_ticks() is monotonic since boot; convert ticks -> ns.
     * k_ticks_to_ns_floor64 accounts for the configured tick rate
     * (CONFIG_SYS_CLOCK_TICKS_PER_SEC). */
    return (uint64_t)k_ticks_to_ns_floor64(k_uptime_ticks());
}

/* Zephyr's fs_file_t is a value type the caller owns; the engine wants
 * an opaque handle pointer. We box one per open file in k_malloc'd
 * storage and hand back the box pointer. */
static int zephyr_file_open(const char *path, void **out_handle) {
    struct fs_file_t *fp;
    int rc;
    if (path == NULL || out_handle == NULL) return -1;
    fp = (struct fs_file_t *)k_malloc(sizeof(*fp));
    if (fp == NULL) return -1;
    fs_file_t_init(fp);
    rc = fs_open(fp, path, FS_O_READ);
    if (rc < 0) {
        k_free(fp);
        return -1;
    }
    *out_handle = fp;
    return 0;
}

static int64_t zephyr_file_read(void *handle, void *buf, size_t len) {
    struct fs_file_t *fp = (struct fs_file_t *)handle;
    ssize_t n;
    if (fp == NULL || buf == NULL) return -1;
    n = fs_read(fp, buf, len);
    if (n < 0) return -1;
    return (int64_t)n;
}

static int zephyr_file_seek(void *handle, int64_t offset) {
    struct fs_file_t *fp = (struct fs_file_t *)handle;
    if (fp == NULL || offset < 0) return -1;
    return (fs_seek(fp, (off_t)offset, FS_SEEK_SET) == 0) ? 0 : -1;
}

static int64_t zephyr_file_size(void *handle) {
    struct fs_file_t *fp = (struct fs_file_t *)handle;
    off_t here, end;
    if (fp == NULL) return -1;
    here = fs_tell(fp);
    if (here < 0) return -1;
    if (fs_seek(fp, 0, FS_SEEK_END) != 0) return -1;
    end = fs_tell(fp);
    if (fs_seek(fp, here, FS_SEEK_SET) != 0) return -1;
    return (int64_t)end;
}

static void zephyr_file_close(void *handle) {
    struct fs_file_t *fp = (struct fs_file_t *)handle;
    if (fp != NULL) {
        fs_close(fp);
        k_free(fp);
    }
}

static void zephyr_log(int level, const char *msg) {
    /* Route through printk; Zephyr's LOG_* macros are compile-unit
     * scoped and need a registered module, so printk is the portable
     * sink for a library shim. */
    static const char *prefix[4] = { "[debug] ", "[info]  ", "[warn]  ", "[error] " };
    const char *p = (level >= 0 && level <= 3) ? prefix[level] : "[?]     ";
    printk("%s%s\n", p, msg ? msg : "");
}

static const eos_os_shim_t k_zephyr_shim = {
    zephyr_alloc,
    zephyr_free,
    zephyr_now_ns,
    zephyr_file_open,
    zephyr_file_read,
    zephyr_file_seek,
    zephyr_file_size,
    zephyr_file_close,
    zephyr_log
};

eos_status_t eosi_os_use_zephyr(void) {
    return eos_os_provide(&k_zephyr_shim);
}

#else /* !EOSLLM_HAVE_ZEPHYR */

eos_status_t eosi_os_use_zephyr(void) { return EOS_E_UNSUPPORTED; }

#endif
