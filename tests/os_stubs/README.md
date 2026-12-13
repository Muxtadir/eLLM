# RTOS stub headers for structural syntax checks

These are **not** real RTOS headers and never compile a working shim.
They declare just enough of each RTOS/FatFs API surface — the exact
symbols `src/os/zephyr.c` and `src/os/freertos.c` call — so the
compiler can run a `-fsyntax-only` pass over those shims on a host with
no Zephyr SDK / FreeRTOS kernel installed.

Purpose: catch typos, wrong signatures, and missing prototypes in the
RTOS shims by review-time structural checking. It does **not** prove the
shim links or runs on-device; that is a maintainer/infra CI follow-up
with the real toolchains. `tools/check_os_shims.sh` drives the pass.
