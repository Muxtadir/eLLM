#!/bin/bash
# tools/check_os_shims.sh — verification for the non-POSIX OS shims.
#
# The default POSIX build (make/make test) does NOT compile these shims;
# each is behind its own EOSLLM_HAVE_* flag that stays OFF by default.
# This script verifies them to the extent each platform allows on a
# generic developer/CI host, and is HONEST about which are compiled/run
# vs only syntax-checked:
#
#   baremetal : freestanding compile (strict flags) + a real runtime
#               test (tests/unit/test_os_baremetal.c). Fully exercised.
#   wasm      : host compile of the portable (non-emscripten) path under
#               strict flags; or a --target=wasm32 compile if a wasm
#               sysroot is present. Compile-smoke, not run on-device.
#   zephyr    : -fsyntax-only against STUB headers (tests/os_stubs).
#               Structural check only — needs the Zephyr SDK to build/run.
#   freertos  : -fsyntax-only against STUB headers (tests/os_stubs).
#               Structural check only — needs FreeRTOS + FatFs to build/run.
#
# Exit 0 if every check that CAN run on this host passes; 1 otherwise.
set -uo pipefail
cd "$(dirname "$0")/.."

CC="${CC:-cc}"
STRICT="-std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes -Wmissing-prototypes"
INC="-Iinclude -Isrc"
TMP="${TMPDIR:-/tmp}/eosllm-os-shims.$$"
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT

fail=0

echo "==== bare-metal: freestanding compile (strict) ===="
if $CC $STRICT $INC -ffreestanding -DEOSLLM_HAVE_BAREMETAL=1 \
       -c src/os/baremetal.c -o "$TMP/baremetal.o"; then
    echo "  OK: baremetal.c compiles freestanding, warning-clean"
else
    echo "  FAIL: baremetal.c freestanding compile"; fail=1
fi

echo "==== bare-metal: runtime test ===="
if $CC $STRICT $INC -DEOSLLM_HAVE_BAREMETAL=1 -DEOSLLM_HAVE_POSIX=0 \
       tests/unit/test_os_baremetal.c \
       src/os/baremetal.c src/core/registry.c src/core/status.c src/core/error.c \
       -lm -o "$TMP/test_os_bm"; then
    if "$TMP/test_os_bm"; then
        echo "  OK: baremetal runtime test passed"
    else
        echo "  FAIL: baremetal runtime test"; fail=1
    fi
else
    echo "  FAIL: baremetal runtime test did not compile"; fail=1
fi

echo "==== wasm: compile-smoke ===="
# Prefer a real wasm32 target if a sysroot with <stdlib.h> is available;
# otherwise fall back to a host compile of the portable path.
if $CC --target=wasm32 $STRICT $INC -DEOSLLM_HAVE_OS_WASM=1 \
       -c src/os/wasm.c -o "$TMP/wasm_t.o" 2>/dev/null; then
    echo "  OK: wasm.c compiles for --target=wasm32 (sysroot present)"
elif $CC $STRICT $INC -DEOSLLM_HAVE_OS_WASM=1 \
         -c src/os/wasm.c -o "$TMP/wasm_h.o"; then
    echo "  OK: wasm.c portable path compiles host-side, warning-clean"
    echo "      (no wasm sysroot here; --target=wasm32 build is CI follow-up)"
else
    echo "  FAIL: wasm.c compile-smoke"; fail=1
fi

echo "==== zephyr: structural syntax check (stub headers) ===="
if $CC $STRICT $INC -Itests/os_stubs -fsyntax-only \
       -DEOSLLM_HAVE_ZEPHYR=1 src/os/zephyr.c; then
    echo "  OK: zephyr.c is structurally consistent with the Zephyr API"
    echo "      (stub headers; real Zephyr SDK build/run is a CI follow-up)"
else
    echo "  FAIL: zephyr.c structural check"; fail=1
fi

echo "==== freertos: structural syntax check (stub headers) ===="
if $CC $STRICT $INC -Itests/os_stubs -Itests/os_stubs/freertos -fsyntax-only \
       -DEOSLLM_HAVE_FREERTOS=1 src/os/freertos.c; then
    echo "  OK: freertos.c is structurally consistent with FreeRTOS+FatFs"
    echo "      (stub headers; real FreeRTOS build/run is a CI follow-up)"
else
    echo "  FAIL: freertos.c structural check"; fail=1
fi

echo ""
if [ "$fail" -ne 0 ]; then
    echo "check-os-shims: FAILED"
    exit 1
fi
echo "check-os-shims: OK"
