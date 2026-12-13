/* STUB — not the real Zephyr fs/fs.h. Declares only the FS symbols
 * src/os/zephyr.c references. See tests/os_stubs/README.md. */
#ifndef STUB_ZEPHYR_FS_H
#define STUB_ZEPHYR_FS_H

#include <stddef.h>
#include <sys/types.h>  /* off_t, ssize_t */

struct fs_file_t {
    void *mp;
    void *filep;
    int   flags;
};

#define FS_O_READ    0x01
#define FS_SEEK_SET  0
#define FS_SEEK_END  2

void    fs_file_t_init(struct fs_file_t *zfp);
int     fs_open (struct fs_file_t *zfp, const char *file_name, int flags);
ssize_t fs_read (struct fs_file_t *zfp, void *ptr, size_t size);
int     fs_seek (struct fs_file_t *zfp, off_t offset, int whence);
off_t   fs_tell (struct fs_file_t *zfp);
int     fs_close(struct fs_file_t *zfp);

#endif
