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
| mixed  | `EOS_DT_MIXED` | 160 (seg)   | variable    | Full: meta-scheme. Each 160-element segment is stored at a concrete type (q8_0 or q1_58) chosen by a dynamic-range policy; a self-describing manifest header records the per-segment dtype so dequant routes each segment to the right per-type kernel. Reuses the existing q8_0 / q1_58 encode+decode verbatim. |
| calibrated | `EOS_DT_CALIBRTD` | 160 (group) | 162     | Minimal calibrated path: per-group (160) activation-aware int8 scale, self-describing header (`f16` scale + 160 `int8` codes per group). Decodes correctly and beats a single global uniform scale whenever per-group ranges differ. |

### `mixed` on-disk format

A `mixed` buffer is self-describing — no external `.eosm` manifest is
needed to decode it:

```
header:   u32 magic("EMIX") | u32 version | u32 policy | u32 n_seg
per seg:  u32 dtype | u32 n_elements          (× n_seg)
payload:  each segment's packed bytes, back-to-back, sized by that
          scheme's own layout (elements_per_block / bytes_per_block)
```

The encoder's built-in policy (`POLICY_DYNRANGE`) sends near-ternary
segments (peak close to abs-mean) to `q1_58` and everything else to
`q8_0`. Decode trusts the per-segment dtype, not the policy id, so a new
policy can be added without a format break. Multi-byte header fields are
packed little-endian via fixed byte-wise helpers for host portability.

### `calibrated` scope: implemented vs deferred

**Implemented (this change):** the runtime-decodable calibrated *format*
and a correct, self-contained encode that gives each 160-element group
its own scale derived from the group's max-abs. Per-group range
adaptation is the core move AWQ/GPTQ make — it stops a loud group from
crushing a quiet neighbour — and it provably beats a single global
("naive uniform") scale when per-group ranges differ (see the
`test_calibrated_roundtrip_and_beats_uniform` unit test, where the quiet
group's error drops >100×).

**Deferred (full AWQ/GPTQ):** the *source* of each group's scale. True
AWQ/GPTQ derive per-channel scales from calibration activation
statistics gathered by running sample inputs through the model, which is
a tool-side pass (`tools/eosllm-quant-lab`) needing sample data the
runtime does not carry. Swapping calibration-derived scales in is an
**encode-only** change that keeps this exact on-disk format, so the
runtime decode path does not change when it lands.

## Scaffolded (Phase 2 follow-ups)

- `q2_k` — GGUF 2-bit K-quant; planned implementation mirrors q4_k.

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
