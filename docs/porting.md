# Porting eosllm to a new ISA, OS, or NPU

The engine's "everything independent" rule means each port is one new
translation unit plus a few build-flag entries. You never modify the
core to add a backend.

## Port a new ISA backend

1. Create `src/kernels/<isa>/<isa>.c`. Implement an `eos_backend_vt_t`
   with `name`, `priority`, optional `probe`, and a partial `ops`
   table. Any `NULL` op falls back to scalar. Gate the file with
   `EOSLLM_HAVE_KERNEL_<ISA>`.
2. Add an entry to `src/kernels/kernels_internal.h` and register from
   `src/kernels/register_all.c`.
3. Add `<isa>` to the `SRC`, `FLAGS`, and ISA-specific compile-flag
   sections of the top-level `Makefile`.
4. Add a default flag in `build/config.mk.in`.
5. Add an oracle-parity test under `tests/unit/`: feed random inputs
   to your kernel and to `eosi_scalar_*`, assert bit-equality.

See `src/kernels/avx2/avx2.c` and `src/kernels/neon/neon.c` for the
template.

## Port a new OS shim

1. Create `src/os/<os>.c` implementing the `eos_os_shim_t` function
   pointers plus an `eosi_os_use_<os>()` registration function. Gate
   with `EOSLLM_HAVE_<OS>`.
2. Add to `src/os/os_internal.h` and to the `SRC` list in the
   `Makefile`.
3. The hot path **must not** call any platform API not declared in
   `eos_os_shim_t` — that is the porting contract.

### Shipped shims and their host contracts

All non-POSIX shims stay **OFF by default** (`build/config.mk.in`), so
the default POSIX build and suite are unaffected. Each is one
translation unit in `src/os/`:

| Shim | Flag | Backing API | Host wiring needed first |
|------|------|-------------|--------------------------|
| `posix.c`     | `EOSLLM_HAVE_POSIX`     | `posix_memalign`, `clock_gettime`, `fopen` | none (`eos_os_use_posix()`) |
| `win32.c`     | `EOSLLM_HAVE_WIN32`     | `_aligned_malloc`, `QueryPerformanceCounter`, `_fseeki64` | none (`eosi_os_use_win32()`) |
| `baremetal.c` | `EOSLLM_HAVE_BAREMETAL` | caller-supplied static arena + cycle counter + in-memory blob | `eosi_os_bm_set_arena/clock/blob` |
| `wasm.c`      | `EOSLLM_HAVE_OS_WASM`   | wasm libc `malloc`, `emscripten_get_now` (or host clock), in-memory blob | `eosi_os_wasm_set_clock/blob` (non-emscripten) |
| `zephyr.c`    | `EOSLLM_HAVE_ZEPHYR`    | `k_malloc`, `k_uptime_ticks`, `fs_*` | FS mount for file I/O (else stream the model) |
| `freertos.c`  | `EOSLLM_HAVE_FREERTOS`  | `pvPortMalloc`, `xTaskGetTickCount`, FatFs `f_*` | FatFs volume for file I/O (else stream the model) |

**Bare-metal contract.** No libc heap, no OS clock, no filesystem. The
host registers them before `eosi_os_use_baremetal()`:

```c
eosi_os_bm_set_arena(buf, sizeof buf);   /* bump allocator; free() is a no-op */
eosi_os_bm_set_clock(my_cycle_ns);       /* monotonic ns, e.g. DWT->CYCCNT scaled */
eosi_os_bm_set_blob(model_ptr, model_len); /* XIP flash / ROM image; path ignored */
eosi_os_bm_reset_arena();                /* rewind the arena between sessions */
```

File I/O is optional: with no blob registered, the host streams the
model through a custom `eos_stream_t` instead.

**WASM contract.** On Emscripten, `now_ns` uses `emscripten_get_now()`
automatically. On a plain `wasm32` build the host registers a clock and
the fetched GGUF blob via `eosi_os_wasm_set_clock/blob`.

**RTOS alignment note.** `k_malloc` / `pvPortMalloc` take no alignment
argument, so those shims over-allocate and stash the original base just
before the aligned pointer (recovered on free). This keeps the 16-/64-
byte alignment the engine asks for.

### Verifying a shim without its toolchain

`make check-os-shims` verifies the non-POSIX shims to the extent each
platform allows on a generic host, and is explicit about what runs vs
what is only syntax-checked:

- **bare-metal** — freestanding compile under strict flags **plus** a
  real runtime test (`tests/unit/test_os_baremetal.c`), since the shim
  is pure C99 with no platform dependency.
- **wasm** — compile-smoke of the portable path (or a `--target=wasm32`
  compile when a wasm sysroot is present). Not executed on-device.
- **zephyr / freertos** — `-fsyntax-only` against stub headers
  (`tests/os_stubs/`) that declare exactly the symbols each shim calls.
  This is a **structural** check only; building and running them needs
  the real Zephyr SDK / FreeRTOS + FatFs and is a CI follow-up. We do
  **not** add a test that pretends to exercise an absent platform.

## Port a new NPU delegate

NPU "backends" don't supply per-op kernels; they supply a whole
sub-graph delegate. The Phase 4 `src/kernels/npu/` skeleton is the
template — once finished it will expose a single op,
`run_subgraph(prepacked_blob, inputs, outputs)`, and the session's
graph builder will pack the matching layers ahead of time.

## CI matrix

`.github/workflows/ci.yml` holds the matrix. New ports should add a
job that:

- builds `lib` with the port flag enabled;
- runs `make test` (under qemu / a simulator if needed);
- runs `make sanitize` if the port targets a sanitizer-capable
  toolchain (i.e. anything that ships clang / gcc on Linux or macOS);
- records stripped-binary size for the canonical build.

When passing extra compile or link flags to a cross-build, prefer
`CFLAGS_EXTRA=...` / `LDFLAGS_EXTRA=...` over overriding `CFLAGS` /
`LDFLAGS` directly. Overriding `CFLAGS` discards the
`-DEOSLLM_HAVE_*` defines the Makefile auto-generates and produces a
non-functional library.
