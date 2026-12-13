/*
 * src/modality/audio/audio_encoder.c — Whisper-class audio encoder
 * building blocks: log-mel front end, conv1d, LayerNorm, multi-head
 * self-attention, transformer encoder block.
 *
 * Everything here is a deterministic scalar reference in portable ISO
 * C99. All reductions use a fixed, documented evaluation order so that
 * `make determinism` stays byte-identical. A faster FFT and SIMD paths
 * are deferred (see the PR notes); the DFT below is O(N^2) but exact
 * and correct.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "eosllm/eosllm.h"
#include "audio_encoder.h"
#include "../../core/internal.h"

#if EOSLLM_HAVE_MODALITY_AUDIO

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------ */
/* Front end: Hann window, mel filterbank, DFT power, log-mel.         */
/* ------------------------------------------------------------------ */

void eosi_audio_hann_window(float *window) {
    uint32_t n;
    const double twopi_over_n = 2.0 * M_PI / (double)EOSI_AUDIO_N_FFT;
    for (n = 0; n < EOSI_AUDIO_N_FFT; ++n) {
        double w = 0.5 * (1.0 - cos(twopi_over_n * (double)n));
        window[n] = (float)w;
    }
}

/* Hz <-> mel (HTK convention, matches Whisper's slaney=False path uses
 * the slaney scale; Whisper actually uses the slaney mel scale). We use
 * the slaney (linear below 1 kHz, log above) scale to match Whisper. */
static double hz_to_mel(double f) {
    const double f_min = 0.0;
    const double f_sp  = 200.0 / 3.0;          /* 66.667 Hz per mel below 1 kHz */
    const double min_log_hz  = 1000.0;
    const double min_log_mel = (min_log_hz - f_min) / f_sp;
    const double logstep = log(6.4) / 27.0;    /* step in the log region */
    if (f >= min_log_hz)
        return min_log_mel + log(f / min_log_hz) / logstep;
    return (f - f_min) / f_sp;
}

static double mel_to_hz(double m) {
    const double f_min = 0.0;
    const double f_sp  = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = (min_log_hz - f_min) / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (m >= min_log_mel)
        return min_log_hz * exp(logstep * (m - min_log_mel));
    return f_min + f_sp * m;
}

eos_status_t eosi_audio_mel_filterbank(uint32_t n_mel, float fmin, float fmax,
                                       float *filters) {
    uint32_t m, k;
    double mel_min, mel_max;
    double *mel_pts;   /* n_mel + 2 band edges in Hz */
    const double bin_hz = (double)EOSI_AUDIO_SAMPLE_RATE / (double)EOSI_AUDIO_N_FFT;

    if (n_mel == 0 || filters == NULL || fmax <= fmin) return EOS_E_INVALID_ARG;

    mel_pts = (double *)eosi_alloc((size_t)(n_mel + 2) * sizeof(double), 8);
    if (mel_pts == NULL) return EOS_E_OUT_OF_MEMORY;

    mel_min = hz_to_mel((double)fmin);
    mel_max = hz_to_mel((double)fmax);
    for (m = 0; m < n_mel + 2; ++m) {
        double mel = mel_min + (mel_max - mel_min) * (double)m / (double)(n_mel + 1);
        mel_pts[m] = mel_to_hz(mel);   /* band edge in Hz */
    }

    memset(filters, 0, (size_t)n_mel * EOSI_AUDIO_N_FREQ * sizeof(float));
    for (m = 0; m < n_mel; ++m) {
        double lo = mel_pts[m];
        double ce = mel_pts[m + 1];
        double hi = mel_pts[m + 2];
        float *row = filters + (size_t)m * EOSI_AUDIO_N_FREQ;
        for (k = 0; k < EOSI_AUDIO_N_FREQ; ++k) {
            double freq = (double)k * bin_hz;
            double up   = (freq - lo) / (ce - lo);     /* rising edge  */
            double down = (hi - freq) / (hi - ce);     /* falling edge */
            double w = up < down ? up : down;
            if (w < 0.0) w = 0.0;
            row[k] = (float)w;
        }
    }

    eosi_free(mel_pts);
    return EOS_OK;
}

void eosi_audio_dft_power(const float *frame, float *power) {
    uint32_t bin, n;
    /* Real-input DFT, only the first N/2+1 bins. Fixed order: for each
     * output bin, accumulate over all input samples in ascending n. */
    for (bin = 0; bin < EOSI_AUDIO_N_FREQ; ++bin) {
        double re = 0.0, im = 0.0;
        const double w = -2.0 * M_PI * (double)bin / (double)EOSI_AUDIO_N_FFT;
        for (n = 0; n < EOSI_AUDIO_N_FFT; ++n) {
            double ang = w * (double)n;
            re += (double)frame[n] * cos(ang);
            im += (double)frame[n] * sin(ang);
        }
        power[bin] = (float)(re * re + im * im);
    }
}

size_t eosi_audio_num_frames(size_t n_samples) {
    /* Center-padded framing: pad N_FFT/2 each side, hop = HOP.
     * frames = 1 + floor((padded - N_FFT) / HOP), padded = n + N_FFT. */
    size_t padded = n_samples + EOSI_AUDIO_N_FFT;
    if (padded < EOSI_AUDIO_N_FFT) return 0;
    return 1 + (padded - EOSI_AUDIO_N_FFT) / EOSI_AUDIO_HOP;
}

/* Reflect-pad index into [0, n_samples) for a centered frame. */
static float padded_sample(const float *pcm, size_t n_samples, long idx) {
    long n = (long)n_samples;
    if (n <= 1) return (n == 1) ? pcm[0] : 0.0f;
    /* Reflect: mirror at the boundaries (like numpy 'reflect'). */
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * (n - 1) - idx;
    }
    return pcm[idx];
}

eos_status_t eosi_audio_log_mel(const float *pcm, size_t n_samples,
                                uint32_t n_mel, const float *filterbank,
                                const float *window, float log_floor,
                                float *out, size_t *out_frames) {
    size_t n_frames, f;
    uint32_t m, k;
    float *frame, *power;
    const long pad = (long)EOSI_AUDIO_N_FFT / 2;

    if (pcm == NULL || filterbank == NULL || window == NULL ||
        out == NULL || out_frames == NULL || n_mel == 0)
        return EOS_E_INVALID_ARG;

    n_frames = eosi_audio_num_frames(n_samples);
    *out_frames = n_frames;
    if (n_frames == 0) return EOS_OK;

    frame = (float *)eosi_alloc(EOSI_AUDIO_N_FFT * sizeof(float), 16);
    power = (float *)eosi_alloc(EOSI_AUDIO_N_FREQ * sizeof(float), 16);
    if (frame == NULL || power == NULL) {
        eosi_free(frame); eosi_free(power);
        return EOS_E_OUT_OF_MEMORY;
    }

    for (f = 0; f < n_frames; ++f) {
        long start = (long)(f * EOSI_AUDIO_HOP) - pad;
        uint32_t n;
        float *mel_row = out + f * n_mel;
        for (n = 0; n < EOSI_AUDIO_N_FFT; ++n)
            frame[n] = padded_sample(pcm, n_samples, start + (long)n) * window[n];
        eosi_audio_dft_power(frame, power);
        for (m = 0; m < n_mel; ++m) {
            const float *fb = filterbank + (size_t)m * EOSI_AUDIO_N_FREQ;
            double energy = 0.0;
            for (k = 0; k < EOSI_AUDIO_N_FREQ; ++k)
                energy += (double)fb[k] * (double)power[k];
            if (energy < (double)log_floor) energy = (double)log_floor;
            mel_row[m] = (float)(log10(energy));
        }
    }

    eosi_free(frame);
    eosi_free(power);
    return EOS_OK;
}

/* ------------------------------------------------------------------ */
/* conv1d                                                              */
/* ------------------------------------------------------------------ */

eos_status_t eosi_audio_conv1d(const float *in, uint32_t in_len,
                               uint32_t in_ch,
                               const float *weight, const float *bias,
                               uint32_t out_ch, uint32_t kernel,
                               uint32_t stride, uint32_t pad,
                               float *out, uint32_t *out_len) {
    uint32_t ol, t, oc, k, ic;
    if (in == NULL || weight == NULL || out == NULL || out_len == NULL ||
        stride == 0 || kernel == 0 || out_ch == 0 || in_ch == 0)
        return EOS_E_INVALID_ARG;
    if (in_len + 2u * pad < kernel) { *out_len = 0; return EOS_OK; }

    ol = (in_len + 2u * pad - kernel) / stride + 1u;
    *out_len = ol;

    for (t = 0; t < ol; ++t) {
        long base = (long)t * (long)stride - (long)pad;
        for (oc = 0; oc < out_ch; ++oc) {
            double acc = (bias != NULL) ? (double)bias[oc] : 0.0;
            const float *wrow = weight + (size_t)oc * kernel * in_ch;
            for (k = 0; k < kernel; ++k) {
                long idx = base + (long)k;
                if (idx < 0 || idx >= (long)in_len) continue;
                {
                    const float *inv = in + (size_t)idx * in_ch;
                    const float *wk  = wrow + (size_t)k * in_ch;
                    for (ic = 0; ic < in_ch; ++ic)
                        acc += (double)inv[ic] * (double)wk[ic];
                }
            }
            out[(size_t)t * out_ch + oc] = (float)acc;
        }
    }
    return EOS_OK;
}

/* ------------------------------------------------------------------ */
/* LayerNorm                                                           */
/* ------------------------------------------------------------------ */

eos_status_t eosi_audio_layernorm(const float *x, const float *gamma,
                                  const float *beta, float eps,
                                  float *y, uint32_t rows, uint32_t cols) {
    uint32_t r, c;
    if (x == NULL || gamma == NULL || y == NULL || cols == 0)
        return EOS_E_INVALID_ARG;
    for (r = 0; r < rows; ++r) {
        const float *xr = x + (size_t)r * cols;
        float *yr = y + (size_t)r * cols;
        double mean = 0.0, var = 0.0, inv;
        for (c = 0; c < cols; ++c) mean += (double)xr[c];
        mean /= (double)cols;
        for (c = 0; c < cols; ++c) {
            double d = (double)xr[c] - mean;
            var += d * d;
        }
        var /= (double)cols;
        inv = 1.0 / sqrt(var + (double)eps);
        for (c = 0; c < cols; ++c) {
            double norm = ((double)xr[c] - mean) * inv;
            double b = (beta != NULL) ? (double)beta[c] : 0.0;
            yr[c] = (float)(norm * (double)gamma[c] + b);
        }
    }
    return EOS_OK;
}

/* ------------------------------------------------------------------ */
/* Linear helper: y[r][o] = bias[o] + sum_i x[r][i] * w[o][i]          */
/* w is row-major [out_dim][in_dim] (matches GGUF weight layout).      */
/* ------------------------------------------------------------------ */

static void linear(const float *x, const float *w, const float *bias,
                   float *y, uint32_t rows, uint32_t out_dim, uint32_t in_dim) {
    uint32_t r, o, i;
    for (r = 0; r < rows; ++r) {
        const float *xr = x + (size_t)r * in_dim;
        float *yr = y + (size_t)r * out_dim;
        for (o = 0; o < out_dim; ++o) {
            const float *wo = w + (size_t)o * in_dim;
            double acc = (bias != NULL) ? (double)bias[o] : 0.0;
            for (i = 0; i < in_dim; ++i) acc += (double)xr[i] * (double)wo[i];
            yr[o] = (float)acc;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Multi-head self-attention (bidirectional / unmasked)               */
/* ------------------------------------------------------------------ */

size_t eosi_audio_attn_scratch_floats(uint32_t n_tok, uint32_t d_model) {
    /* q,k,v,ctx each [n_tok*d_model], plus scores [n_tok]. */
    return (size_t)4 * n_tok * d_model + n_tok;
}

eos_status_t eosi_audio_mha(const float *x, uint32_t n_tok, uint32_t d_model,
                            uint32_t n_head,
                            const float *wq, const float *bq,
                            const float *wk, const float *bk,
                            const float *wv, const float *bv,
                            const float *wo, const float *bo,
                            float *out, float *scratch) {
    uint32_t head_dim, h, i, j, d;
    float *q, *k, *v, *ctx, *scores;
    double scale;

    if (x == NULL || wq == NULL || wk == NULL || wv == NULL || wo == NULL ||
        out == NULL || scratch == NULL || n_head == 0 || d_model == 0)
        return EOS_E_INVALID_ARG;
    if (d_model % n_head != 0) return EOS_E_INVALID_ARG;
    head_dim = d_model / n_head;
    scale = 1.0 / sqrt((double)head_dim);

    q      = scratch;
    k      = q + (size_t)n_tok * d_model;
    v      = k + (size_t)n_tok * d_model;
    ctx    = v + (size_t)n_tok * d_model;
    scores = ctx + (size_t)n_tok * d_model;

    linear(x, wq, bq, q, n_tok, d_model, d_model);
    linear(x, wk, bk, k, n_tok, d_model, d_model);
    linear(x, wv, bv, v, n_tok, d_model, d_model);

    for (h = 0; h < n_head; ++h) {
        uint32_t off = h * head_dim;
        for (i = 0; i < n_tok; ++i) {
            const float *qi = q + (size_t)i * d_model + off;
            double maxv = -1e30, sum = 0.0;
            for (j = 0; j < n_tok; ++j) {
                const float *kj = k + (size_t)j * d_model + off;
                double dot = 0.0;
                for (d = 0; d < head_dim; ++d) dot += (double)qi[d] * (double)kj[d];
                dot *= scale;
                scores[j] = (float)dot;
                if (dot > maxv) maxv = dot;
            }
            for (j = 0; j < n_tok; ++j) {
                double e = exp((double)scores[j] - maxv);
                scores[j] = (float)e;
                sum += e;
            }
            {
                double inv = (sum > 0.0) ? 1.0 / sum : 0.0;
                float *ci = ctx + (size_t)i * d_model + off;
                for (d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (j = 0; j < n_tok; ++j) {
                        const float *vj = v + (size_t)j * d_model + off;
                        acc += (double)scores[j] * inv * (double)vj[d];
                    }
                    ci[d] = (float)acc;
                }
            }
        }
    }

    linear(ctx, wo, bo, out, n_tok, d_model, d_model);
    return EOS_OK;
}

/* ------------------------------------------------------------------ */
/* Transformer encoder block (prenorm)                                */
/* ------------------------------------------------------------------ */

size_t eosi_audio_block_scratch_floats(uint32_t n_tok, uint32_t d_model,
                                       uint32_t d_ff) {
    size_t ln   = (size_t)n_tok * d_model;        /* normed input       */
    size_t att  = (size_t)n_tok * d_model;        /* attention output   */
    size_t h    = (size_t)n_tok * d_model;        /* residual stream    */
    size_t ff1  = (size_t)n_tok * d_ff;           /* MLP hidden         */
    size_t ff2  = (size_t)n_tok * d_model;        /* MLP output         */
    size_t mha  = eosi_audio_attn_scratch_floats(n_tok, d_model);
    return ln + att + h + ff1 + ff2 + mha;
}

eos_status_t eosi_audio_encoder_block(
    const float *x, uint32_t n_tok, uint32_t d_model, uint32_t n_head,
    uint32_t d_ff,
    const float *ln1_g, const float *ln1_b,
    const float *wq, const float *bq, const float *wk, const float *bk,
    const float *wv, const float *bv, const float *wo, const float *bo,
    const float *ln2_g, const float *ln2_b,
    const float *w_fc1, const float *b_fc1,
    const float *w_fc2, const float *b_fc2,
    float eps, float *out, float *scratch) {
    float *normed, *att, *h, *ff1, *ff2, *mha_scratch;
    size_t nd = (size_t)n_tok * d_model;
    size_t nf = (size_t)n_tok * d_ff;
    size_t i, t;
    eos_status_t s;

    if (x == NULL || out == NULL || scratch == NULL) return EOS_E_INVALID_ARG;

    normed      = scratch;
    att         = normed + nd;
    h           = att + nd;
    ff1         = h + nd;
    ff2         = ff1 + nf;
    mha_scratch = ff2 + nd;

    /* h = x + MHA(LN1(x)) */
    s = eosi_audio_layernorm(x, ln1_g, ln1_b, eps, normed, n_tok, d_model);
    if (s != EOS_OK) return s;
    s = eosi_audio_mha(normed, n_tok, d_model, n_head,
                       wq, bq, wk, bk, wv, bv, wo, bo, att, mha_scratch);
    if (s != EOS_OK) return s;
    for (i = 0; i < nd; ++i) h[i] = x[i] + att[i];

    /* y = h + MLP(LN2(h)), MLP = GELU(h·W1^T+b1)·W2^T+b2 */
    s = eosi_audio_layernorm(h, ln2_g, ln2_b, eps, normed, n_tok, d_model);
    if (s != EOS_OK) return s;
    linear(normed, w_fc1, b_fc1, ff1, n_tok, d_ff, d_model);
    for (t = 0; t < nf; ++t) {
        /* GELU (tanh approximation), matching eosi_scalar_gelu. */
        double xv = (double)ff1[t];
        double inner = 0.7978845608028654 * (xv + 0.044715 * xv * xv * xv);
        ff1[t] = (float)(0.5 * xv * (1.0 + tanh(inner)));
    }
    linear(ff1, w_fc2, b_fc2, ff2, n_tok, d_model, d_ff);
    for (i = 0; i < nd; ++i) out[i] = h[i] + ff2[i];

    return EOS_OK;
}

#endif /* EOSLLM_HAVE_MODALITY_AUDIO */
