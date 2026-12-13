# SentencePiece (unigram) tokenizer

`src/tokenizer/spm.c` implements the SentencePiece **unigram** language-model
tokenizer: a vocabulary of token pieces, each with a log-probability
("score"), and a best-path (Viterbi) segmentation that picks the
highest-total-score sequence of pieces covering the input. It is pure ISO C99
with no new dependency, and is enabled by default
(`EOSLLM_HAVE_TOKENIZER_SPM=1`). `eos_caps().have_t_spm` and `--caps`
(`"tokenizers": { "spm": 1 }`) report it as both compiled in and usable.

It mirrors the structure of the byte-level BPE tokenizer
(`src/tokenizer/bpe.c`): the same FNV-1a open-addressing vocab hash, the same
longest-match special-token scan, the same `<0xNN>` byte-fallback convention,
and the same `eos_tokenizer_vt_t` vtable shape (`open` / `encode` / `decode`
/ `close`).

## Routing

`eos_session_open()` selects the tokenizer from the model's
`tokenizer.ggml.model` metadata string:

| `tokenizer.ggml.model`      | tokenizer used |
|-----------------------------|----------------|
| `spm`, `unigram`, `llama`   | SPM unigram    |
| anything else, or absent    | byte-level BPE |

If the preferred tokenizer is not compiled in / not registered, the session
falls back to BPE so a model still opens.

## Metadata keys

Read through the model handle (the same `eos_model_meta_*` accessors a GGUF or
`.eosm` reader exposes):

| Key                                | Type       | Required | Meaning |
|------------------------------------|------------|----------|---------|
| `tokenizer.ggml.model`             | string     | routing  | Tokenizer family (see above). |
| `tokenizer.ggml.tokens`            | string[]   | yes      | Vocab pieces. A word-initial piece carries the SentencePiece space marker U+2581 (`▁`, bytes `E2 96 81`) in place of a leading space. |
| `tokenizer.ggml.scores`            | u32[]      | no       | Per-token log-probabilities. See the scores schema below. Absent ⇒ all scores default to 0.0, which degrades best-path to shortest-piece-count. |
| `tokenizer.ggml.token_type`        | u32[]      | no       | SentencePiece piece types: 1 NORMAL, 2 UNKNOWN, 3 CONTROL, 4 USER_DEFINED, 6 BYTE. |
| `tokenizer.ggml.unknown_token_id`  | u64        | no       | Explicit `<unk>` id. Absent ⇒ first UNKNOWN-typed piece. |
| `tokenizer.ggml.bos_token_id`      | u64        | no       | Beginning-of-sequence id (added to the special-token set). |
| `tokenizer.ggml.eos_token_id`      | u64        | no       | End-of-sequence id (added to the special-token set). |

### Scores schema (why `tokenizer.ggml.scores` is a `u32[]`)

SentencePiece scores are floats. The engine's model-ops layer
(`eosi_model_ops_t`) exposes string arrays (`meta_arr_str`) and `u32` arrays
(`meta_arr_u32`) but has **no float-array accessor**, and the file-format
readers (`src/format/`) are outside the scope of this change. So this tokenizer
carries the per-token scores as `tokenizer.ggml.scores`, a `u32` array in which
each element is the host-endian IEEE-754 bit pattern of the float score. The
loader reads it with `meta_arr_u32` and reinterprets each element with `memcpy`
into a `float`. This keeps the change additive to the ABI (no new accessor, no
format-reader edit) while remaining protobuf-free.

A richer path — a native `meta_arr_f32` accessor plus a GGUF `F32`-array reader
so a stock SentencePiece GGUF's `tokenizer.ggml.scores` (stored as `F32[]`) is
read directly — is a separate, format-layer change and is intentionally not
done here. When the key length does not match the vocab size the scores are
ignored (with a WARN) rather than misread.

## Encode (unigram Viterbi)

1. Scan the input for CONTROL / USER_DEFINED special tokens (longest-match),
   exactly like BPE; each hit emits its id and is skipped.
2. For each remaining segment, run a best-path dynamic program over byte
   positions: `dp[i]` is the best total score of a segmentation of `bytes[0..i)`.
   For each end `i`, every start `j < i` whose substring `bytes[j..i)` is a
   NORMAL vocab piece relaxes `dp[i]` (`dp[j] + score(piece)`). Ties break toward
   fewer pieces, deterministically.
3. If no vocab piece reaches a position, take a single-byte fallback step: the
   `<0xNN>` byte piece if present, else the `<unk>` piece. This guarantees a
   complete path for any input.
4. Walk back-pointers to recover the piece ids.

## Decode (ids → text)

Concatenate the piece strings, translating each U+2581 marker back to an ASCII
space and each `<0xNN>` byte piece back to its raw byte. Because SentencePiece
prefixes the first word with U+2581, a round-trip of normalized text is exact.

## Tests

`tests/unit/test_runner.c::test_spm_synthetic` builds a small hand-crafted
unigram vocab and checks, deterministically:

- fixed-input known-ids (`▁hello` → best path `[▁he, llo]` beating the
  single-char and `[▁hell, o]` paths on total score),
- a single-piece encode (`▁world` → one id),
- a decode→encode and encode→decode round-trip (`[4,5,8]` ↔ `▁hello▁world`),
- U+2581 space handling (a lone marker decodes to one space),
- byte-fallback (`!` → `<0x21>` and back),
- greedy special-token matching (`<s>▁world`),
- query-size mode (`out_ids = NULL`, `*io_len = 0`).
