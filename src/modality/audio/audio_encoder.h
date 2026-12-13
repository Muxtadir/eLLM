/*
 * src/modality/audio/audio_encoder.h — internal interface for the
 * Whisper-class audio encoder.
 *
 * Pipeline:
 *   PCM (s16/f32, mono, 16 kHz)
 *     -> log-mel spectrogram (Hann window + deterministic DFT + mel bank)
 *     -> conv1d (stride 1, GELU)  -> conv1d (stride 2, GELU)
 *     -> + positional embedding
 *     -> N x transformer encoder block (prenorm LayerNorm, bidirectional
 *        multi-head self-attention, GELU MLP)
 *     -> final LayerNorm
 *     -> per-frame embeddings [n_frames, n_embd]
 *
 * The encoder reads its weights from GGUF-style tensors (see the key
 * names in audio.c). A caller that has no such tensors (the common
 * "just flip the capability bit" case) can still run the signal-level
 * front end (log-mel) and the pure-math helpers, which the unit tests
 * drive directly against a scalar reference.
 */
#ifndef EOSI_MODALITY_AUDIO_ENCODER_H
#define EOSI_MODALITY_AUDIO_ENCODER_H

#include <stddef.h>
#include <stdint.h>

#include "eosllm/eosllm.h"
#include "eosllm/model.h"
#include "eosllm/tensor.h"
#include "eosllm/backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Fixed front-end geometry (Whisper defaults).                        */
/* ------------------------------------------------------------------ */

#define EOSI_AUDIO_SAMPLE_RATE 16000u
#define EOSI_AUDIO_N_FFT       400u   /* 25 ms window at 16 kHz */
#define EOSI_AUDIO_HOP         160u   /* 10 ms hop at 16 kHz    */
#define EOSI_AUDIO_N_FREQ      (EOSI_AUDIO_N_FFT / 2u + 1u) /* 201 bins */

/* ------------------------------------------------------------------ */
/* Signal front end (pure C99, no model needed).                       */
/* ------------------------------------------------------------------ */

/*
 * Fill `window` (length EOSI_AUDIO_N_FFT) with a periodic Hann window:
 *   w[n] = 0.5 * (1 - cos(2*pi*n / N)),  n = 0 .. N-1.
 * Deterministic: a fixed, documented evaluation order.
 */
void eosi_audio_hann_window(float *window);

/*
 * Build a slaney-style mel filterbank: `n_mel` triangular filters laid
 * over EOSI_AUDIO_N_FREQ linear-frequency bins between `fmin` and
 * `fmax` Hz. `filters` is row-major [n_mel][EOSI_AUDIO_N_FREQ] and the
 * caller owns it. Returns EOS_OK or EOS_E_INVALID_ARG.
 */
eos_status_t eosi_audio_mel_filterbank(uint32_t n_mel, float fmin, float fmax,
                                       float *filters);

/*
 * Compute the power spectrum of one frame via a direct (O(N^2)) DFT.
 * `frame` is EOSI_AUDIO_N_FFT real samples (already windowed). `power`
 * receives EOSI_AUDIO_N_FREQ magnitude-squared values. The summation
 * order over k is fixed so the result is byte-identical across runs.
 */
void eosi_audio_dft_power(const float *frame, float *power);

/*
 * Full log-mel front end. `pcm` is `n_samples` f32 samples (mono,
 * 16 kHz, already converted from s16 if needed). Produces a log-mel
 * spectrogram with `n_mel` rows per frame, row-major
 * [n_frames][n_mel], into `out` (caller-sized). The number of frames
 * is written to *out_frames. Framing: centered, hop = EOSI_AUDIO_HOP,
 * window = EOSI_AUDIO_N_FFT, reflect-padded by N_FFT/2 on each end.
 * `log_floor` clamps the mel energy before log10 (Whisper uses 1e-10).
 *
 * Returns the number of frames that `out` must hold; call once with
 * out=NULL to size the buffer, then again to fill it.
 */
size_t eosi_audio_num_frames(size_t n_samples);

eos_status_t eosi_audio_log_mel(const float *pcm, size_t n_samples,
                                uint32_t n_mel, const float *filterbank,
                                const float *window, float log_floor,
                                float *out, size_t *out_frames);

/* ------------------------------------------------------------------ */
/* Neural building blocks (scalar reference; also used by encode_).    */
/* ------------------------------------------------------------------ */

/*
 * 1-D convolution over a [in_len][in_ch] row-major signal.
 *   out[t][oc] = bias[oc] + sum_{k,ic} in[t*stride + k - pad][ic]
 *                                       * weight[oc][k][ic]
 * `weight` is row-major [out_ch][kernel][in_ch]. Zero-padded by `pad`
 * on both ends. Output length = (in_len + 2*pad - kernel)/stride + 1,
 * written to *out_len. `out` is caller-sized [out_len][out_ch].
 * Deterministic accumulation order: k outer, ic inner.
 */
eos_status_t eosi_audio_conv1d(const float *in, uint32_t in_len,
                               uint32_t in_ch,
                               const float *weight, const float *bias,
                               uint32_t out_ch, uint32_t kernel,
                               uint32_t stride, uint32_t pad,
                               float *out, uint32_t *out_len);

/*
 * LayerNorm over the last axis:
 *   y[r][c] = (x[r][c] - mean_r) / sqrt(var_r + eps) * gamma[c] + beta[c]
 * Population variance (divide by cols). `gamma`/`beta` length `cols`.
 */
eos_status_t eosi_audio_layernorm(const float *x, const float *gamma,
                                  const float *beta, float eps,
                                  float *y, uint32_t rows, uint32_t cols);

/*
 * Bidirectional (unmasked) multi-head self-attention, scalar reference.
 *   x      : [n_tok][d_model] row-major input (already projected? no —
 *            this takes raw x and the four weight matrices).
 *   wq/wk/wv/wo : [d_model][d_model] row-major; bq/bk/bv/bo length
 *            d_model (bias may be NULL).
 *   n_head : d_model must be divisible by n_head.
 *   scratch: caller-provided work buffer, >= attn_scratch_floats(...).
 *   out    : [n_tok][d_model].
 * Softmax scaling is 1/sqrt(head_dim); summation orders are fixed.
 */
size_t eosi_audio_attn_scratch_floats(uint32_t n_tok, uint32_t d_model);

eos_status_t eosi_audio_mha(const float *x, uint32_t n_tok, uint32_t d_model,
                            uint32_t n_head,
                            const float *wq, const float *bq,
                            const float *wk, const float *bk,
                            const float *wv, const float *bv,
                            const float *wo, const float *bo,
                            float *out, float *scratch);

/*
 * One transformer encoder block (prenorm):
 *   h = x + MHA(LN1(x))
 *   y = h + MLP(LN2(h)),  MLP = GELU(h·W1^T + b1)·W2^T + b2
 * `w_fc1` is [d_ff][d_model], `w_fc2` is [d_model][d_ff].
 * `scratch` >= block_scratch_floats(...).
 */
size_t eosi_audio_block_scratch_floats(uint32_t n_tok, uint32_t d_model,
                                       uint32_t d_ff);

eos_status_t eosi_audio_encoder_block(
    const float *x, uint32_t n_tok, uint32_t d_model, uint32_t n_head,
    uint32_t d_ff,
    const float *ln1_g, const float *ln1_b,
    const float *wq, const float *bq, const float *wk, const float *bk,
    const float *wv, const float *bv, const float *wo, const float *bo,
    const float *ln2_g, const float *ln2_b,
    const float *w_fc1, const float *b_fc1,
    const float *w_fc2, const float *b_fc2,
    float eps, float *out, float *scratch);

/* ------------------------------------------------------------------ */
/* Module registration.                                                */
/* ------------------------------------------------------------------ */

eos_status_t eosi_modality_audio_register(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EOSI_MODALITY_AUDIO_ENCODER_H */
