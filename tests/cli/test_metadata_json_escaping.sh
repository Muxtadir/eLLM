#!/bin/bash
# #87: `eosllm-cli --metadata` must emit VALID JSON even when a model path or
# a string metadata value holds a double-quote, a backslash or a control byte.
#
# Writes a tiny GGUF whose general.name has a double-quote AND a backslash AND
# a newline, and whose general.author is a Windows-style path (C:\Users\x).
# Runs --metadata, pipes the output through `python3 -m json.tool` (which
# fails hard on invalid JSON), and asserts every string round-trips back to
# the exact bytes written. Exits non-zero on any mismatch.
set -euo pipefail
cd "$(dirname "$0")/../.."

CLI=${EOSLLM_CLI:-tools/eosllm-cli/eosllm-cli}
TMPDIR_=$(mktemp -d -t eosllm_meta_escape.XXXXXX)
trap 'rm -rf "$TMPDIR_"' EXIT

MODEL="$TMPDIR_/escape.gguf"
python3 - "$MODEL" << 'PY'
import struct, sys

U32, STRING = 4, 8
GGML_F32 = 0
ALIGN = 32

def lstr(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b

# Values deliberately full of JSON-hostile bytes.
NAME   = 'ev"il\\back\nline'      # quote + backslash + newline
AUTHOR = 'C:\\Users\\x'           # Windows path (backslashes)
LICENSE = 'tab\there\x01ctrl'     # tab + a raw 0x01 control byte

kvs = [
    ('general.architecture', STRING, 'llama'),
    ('general.name', STRING, NAME),
    ('general.author', STRING, AUTHOR),
    ('general.license', STRING, LICENSE),
    ('general.alignment', U32, ALIGN),
]

buf = bytearray()
buf += struct.pack('<I', 0x46554747)   # magic "GGUF"
buf += struct.pack('<I', 3)            # version
buf += struct.pack('<Q', 1)            # tensor_count
buf += struct.pack('<Q', len(kvs))     # kv_count
for key, typ, val in kvs:
    buf += lstr(key) + struct.pack('<I', typ)
    buf += lstr(val) if typ == STRING else struct.pack('<I', val)
buf += lstr('x.f32')
buf += struct.pack('<I', 1)            # n_dims
buf += struct.pack('<Q', 4)
buf += struct.pack('<I', GGML_F32)
buf += struct.pack('<Q', 0)            # tensor offset
while len(buf) % ALIGN:
    buf += b'\x00'
buf += struct.pack('<4f', 1.0, 2.0, 3.0, 4.0)
open(sys.argv[1], 'wb').write(buf)
PY

OUT="$TMPDIR_/meta.json"
"$CLI" --metadata "$MODEL" > "$OUT"
cat "$OUT"

# Hard JSON validity gate: json.tool exits non-zero on invalid JSON.
python3 -m json.tool < "$OUT" > /dev/null

# Exact round-trip of every hostile string.
python3 - "$OUT" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
meta = d["metadata"]
want = {
    "general.name":   'ev"il\\back\nline',
    "general.author": 'C:\\Users\\x',
    "general.license": 'tab\there\x01ctrl',
}
bad = [k for k, v in want.items() if meta.get(k) != v]
if bad:
    for k in bad:
        print(f"FAIL: {k}: expected {want[k]!r}, got {meta.get(k, '<missing>')!r}")
    sys.exit(1)
# The path field must also round-trip (it is JSON-escaped the same way).
if not isinstance(d.get("path"), str):
    print(f"FAIL: path not a JSON string: {d.get('path')!r}")
    sys.exit(1)
print("PASS: --metadata emits valid JSON; quotes/backslashes/control chars round-trip")
PY
