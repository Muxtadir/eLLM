/* STUB — not the real FatFs ff.h. Declares only the symbols
 * src/os/freertos.c references. See tests/os_stubs/README.md. */
#ifndef STUB_FATFS_FF_H
#define STUB_FATFS_FF_H

#include <stddef.h>
#include <stdint.h>

typedef unsigned int  UINT;
typedef uint64_t      FSIZE_t;

typedef enum { FR_OK = 0, FR_DISK_ERR = 1 } FRESULT;

#define FA_READ 0x01

typedef struct {
    FSIZE_t obj_size;
    FSIZE_t fptr;
} FIL;

/* f_size is a macro over the FIL object in real FatFs. */
#define f_size(fp) ((fp)->obj_size)

FRESULT f_open (FIL *fp, const char *path, unsigned char mode);
FRESULT f_read (FIL *fp, void *buff, UINT btr, UINT *br);
FRESULT f_lseek(FIL *fp, FSIZE_t ofs);
FRESULT f_close(FIL *fp);

#endif
