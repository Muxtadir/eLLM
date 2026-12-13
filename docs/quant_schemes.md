# Quant Schemes

Each scheme is a translation unit under `src/quant/` and registers with
the engine via `eos_quant_register()`. The scalar reference matmul in
`src/kernels/scalar/` is the always-correct oracle every accelerated
backend is tested against bit-exactly.

## Implemented (Phase 1)

| Scheme | dtype enum     | Block elems | Bytes/block | Status                              |
|--------|----------------|-------------|-------------|-------------------------------------|
| q8_0   | `EOS_DT_Q8_0`  | 32          | 34          | Full: dequant + quant + matmul (GGUF-compat: `f16` scale + 32 `int8`). |
| q4_k   | `EOS_DT_Q4_K`  | 256         | 144         | Dequant + matmul implemented (GGUF-compat super-block). Quantize is convert-tool-only. |

### AVX2 `matmul_q4_k` paths

The AVX2 backend ships two implementations of the Q4_K matmul kernel,
both bit-compared against the scalar reference oracle on every PR:

| Function                            | Tolerance vs scalar | Notes |
|-------------------------------------|---------------------|-------|
| `eosi_avx2_matmul_q4_k`             | 1e-4 absolute       | Per-element f32 dequant + FMA. Always exact within float ULP × K. |
| `eosi_avx2_matmul_q4_k_int8`        | 5e-3 relative       | Activation block-quantized to int8 (per 32-element sub-block, scale = max\|a\|/127). Adds ~1 i8 ULP / 127 ≈ 0.4% relative noise per sub-block; the residual after summing 8 sub-blocks per super-block stays within 5e-3 of the scalar result for typical activations. The vtable dispatcher (`eosi_avx2_matmul_q`) routes Q4_K to the int8 path for n≥4 (where activation block-quantize amortizes), and falls back to the f32-dequant path for n<4. |

The int8 path delivers **+37%–+90%** throughput vs the f32-dequant
path on production shapes (n≥8, k up to 4096) on Threadripper-class
x86; `make bench-diff` re-evaluates this on every PR.

## Implemented (Phase 2)

| Scheme | dtype enum     | Block elems | Bytes/block | Status                              |
|--------|----------------|-------------|-------------|-------------------------------------|
| q1_58  | `EOS_DT_Q1_58` | 160         | 36          | Full: BitNet-style ternary {-1,0,+1}, 5 trits/byte (3⁵=243<256), absmean quant. |
| q2_k   | `EOS_DT_Q2_K`  | 256         | 84          | Full: dequant + quant + scalar matmul (GGUF-compat `block_q2_K`: 16 sub-blocks of 16, 4-bit scale + 4-bit min each, two `f16` super-block scales `d`/`dmin`). |

### q2_k block layout

GGUF `block_q2_K` (84 bytes / 256 elements), field order matched exactly:

```
uint8_t     scales[16];   // per 16-elem sub-block: low nibble = 4-bit scale,
                          //                        high nibble = 4-bit min
uint8_t     qs[64];       // 256 2-bit quants, 4 per byte
eosi_f16_t  d;            // super-block scale for the sub-block scales
eosi_f16_t  dmin;         // super-block scale for the sub-block mins
```

Dequant mirrors ggml `dequantize_row_q2_K`: four passes `p = 0..3` over each
run of 128 elements with `shift = 2p`, two 16-element groups per pass
(`qs[0..15]`, `qs[16..31]`), `qs` advancing 32 bytes per run. For a group
whose scale byte is `sc`: `dl = d·(sc & 0xF)`, `ml = dmin·(sc >> 4)`, and
`y = dl·((q >> shift) & 3) − ml`.

The runtime `quantize` is a deterministic affine reference encoder (per
sub-block min/max → 4 levels), self-consistent with the dequant for
round-trip tests. Production-quality q2_k encoding (imatrix search) remains
`tools/eosllm-convert`'s job, as with q4_k. Round-trip tolerance for a
signal of range ≤ 2 is ≤ 0.5 absolute; the scalar matmul equals
`matmul_f32(dequant(W), x)` within 1e-3.

## Scaffolded (Phase 2 follow-ups)

- `mixed` — per-tensor / per-channel scheme dispatch via `.eosm` manifest.
- `calibrated` — AWQ/GPTQ-style applied at convert time; runtime
  multiplies the underlying scheme's dequant by per-group scales.

## Adding a new scheme

1. Create `src/quant/<name>.c` implementing the `eos_quant_vt_t` vtable:
   `layout`, `dequantize`, `quantize`. Gate the file with
   `EOSLLM_HAVE_QUANT_<NAME>`.
2. Add `<name>.c` to `SRC` in the top-level `Makefile` and a default
   flag in `build/config.mk.in`.
3. Add a registration entry point `eosi_quant_<name>_register()` and
   wire it into `src/quant/register_all.c`.
4. Add the dtype to the `EOS_DT_*` enum in `include/eosllm/tensor.h`
   and to the scalar matmul dispatcher in
   `src/kernels/scalar/register.c`.
5. Add a roundtrip + oracle-parity test under `tests/unit/`.
6. Bump `EOSLLM_ABI_VERSION` and document in `CHANGELOG.md`.
