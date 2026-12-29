#include "ga_frontend.h"

#include "ga_math.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GA_K 3

static const int context_rows[4] = {2, 1, 1, 2};

/* torch [out, in, kt, kf] -> [out, kt, kf, in] */
static const float *permute_conv(ga_weights *w, const float *src, int out, int in)
{
    float *dst = ga_weights_alloc(w, (size_t)out * in * GA_K * GA_K * sizeof(float));
    if (!dst || !src)
        return NULL;
    for (int o = 0; o < out; o++)
        for (int i = 0; i < in; i++)
            for (int k = 0; k < GA_K * GA_K; k++)
                dst[((size_t)o * GA_K * GA_K + k) * in + i] =
                    src[((size_t)o * in + i) * GA_K * GA_K + k];
    return dst;
}

static int load_conv(ga_conv *c, ga_weights *w, const char *name)
{
    const ga_entry *e;
    char key[64];
    const float *raw;
    snprintf(key, sizeof(key), "frontend.%s.weight", name);
    e = ga_weights_find(w, key);
    if (!e || e->ndim != 4 || e->dims[2] != GA_K || e->dims[3] != GA_K) {
        ga_weights_fail(w, "bad conv %s", key);
        return -1;
    }
    c->out = (int)e->dims[0];
    c->in = (int)e->dims[1];
    raw = ga_weights_flat(w, (size_t)c->out * c->in * GA_K * GA_K, "%s", key);
    c->weight = permute_conv(w, raw, c->out, c->in);
    c->bias = ga_weights_mat(w, c->out, 0, "frontend.%s.bias", name);
    return ga_weights_failed(w) ? -1 : 0;
}

int ga_frontend_init(ga_frontend *f, ga_weights *w)
{
    static const char *names[3] = {"conv1", "conv2", "conv3"};
    const ga_entry *e;
    const float *raw;
    float *weight;
    int channels, flat, count;
    const int32_t *mels = ga_weights_i32(w, "config.n_mels", &count);
    memset(f, 0, sizeof(*f));
    if (!mels)
        return -1;
    f->n_mels = mels[0];
    for (int i = 0; i < 3; i++)
        if (load_conv(&f->conv[i], w, names[i]) != 0)
            return -1;
    if (f->conv[0].in != 1 || f->conv[1].in != f->conv[0].out ||
        f->conv[2].in != f->conv[1].out) {
        ga_weights_fail(w, "unexpected frontend channels");
        return -1;
    }
    f->freq[0] = f->n_mels;
    f->freq[1] = (f->freq[0] - GA_K) / 2 + 1;
    f->freq[2] = (f->freq[1] - GA_K) / 2 + 1;
    channels = f->conv[2].out;
    flat = f->freq[2] * channels;

    raw = ga_weights_flat(w, (size_t)channels * GA_K * GA_K,
                          "frontend.convnext.depthwise_conv.weight");
    weight = ga_weights_alloc(w, (size_t)channels * GA_K * GA_K * sizeof(float));
    f->dw_bias = ga_weights_mat(w, channels, 0, "frontend.convnext.depthwise_conv.bias");
    e = ga_weights_find(w, "frontend.convnext.pointwise_conv1.weight");
    if (ga_weights_failed(w) || !e || e->ndim != 2) {
        ga_weights_fail(w, "bad ConvNeXt weights");
        return -1;
    }
    for (int c = 0; c < channels; c++)
        for (int k = 0; k < GA_K * GA_K; k++)
            weight[(size_t)k * channels + c] = raw[(size_t)c * GA_K * GA_K + k];
    f->dw_weight = weight;
    f->hidden = (int)e->dims[0];
    f->pw1_weight =
        ga_weights_mat(w, f->hidden, channels, "frontend.convnext.pointwise_conv1.weight");
    f->pw1_bias = ga_weights_mat(w, f->hidden, 0, "frontend.convnext.pointwise_conv1.bias");
    f->pw2_weight =
        ga_weights_mat(w, channels, f->hidden, "frontend.convnext.pointwise_conv2.weight");
    f->pw2_bias = ga_weights_mat(w, channels, 0, "frontend.convnext.pointwise_conv2.bias");

    e = ga_weights_find(w, "frontend.out.weight");
    if (!e || e->ndim != 2 || (int)e->dims[1] != flat) {
        ga_weights_fail(w, "bad frontend.out.weight");
        return -1;
    }
    f->dim = (int)e->dims[0];
    raw = ga_weights_mat(w, f->dim, flat, "frontend.out.weight");
    weight = ga_weights_alloc(w, (size_t)f->dim * flat * sizeof(float));
    f->out_bias = ga_weights_mat(w, f->dim, 0, "frontend.out.bias");
    if (ga_weights_failed(w))
        return -1;
    /* torch flattens (channel, freq); rows here are (freq, channel) */
    for (int o = 0; o < f->dim; o++)
        for (int c = 0; c < channels; c++)
            for (int q = 0; q < f->freq[2]; q++)
                weight[(size_t)o * flat + q * channels + c] =
                    raw[(size_t)o * flat + c * f->freq[2] + q];
    f->out_weight = weight;
    return 0;
}

/* Row width (floats) of the input to stage 0..3. */
static size_t row_width(const ga_frontend *f, int stage)
{
    switch (stage) {
    case 0:
        return (size_t)f->n_mels;
    case 1:
        return (size_t)f->freq[0] * f->conv[0].out;
    case 2:
        return (size_t)f->freq[1] * f->conv[1].out;
    default:
        return (size_t)f->freq[2] * f->conv[2].out;
    }
}

static size_t joined_rows(const ga_frontend_state *s, int stage)
{
    int frames = stage < 2 ? s->max_frames : s->max_frames / (stage == 2 ? 2 : 4);
    return (size_t)frames + context_rows[stage];
}

void ga_frontend_state_reset(const ga_frontend *f, ga_frontend_state *s)
{
    for (int i = 0; i < 4; i++)
        memset(s->joined[i], 0, joined_rows(s, i) * row_width(f, i) * sizeof(float));
}

void ga_frontend_state_free(ga_frontend_state *s)
{
    for (int i = 0; i < 4; i++)
        free(s->joined[i]);
    free(s->patches);
    free(s->work);
    free(s->hidden);
    memset(s, 0, sizeof(*s));
}

int ga_frontend_state_init(const ga_frontend *f, ga_frontend_state *s, int max_frames)
{
    size_t patches = 0, positions;
    int frames[3];
    memset(s, 0, sizeof(*s));
    s->max_frames = max_frames;
    frames[0] = max_frames;
    frames[1] = max_frames / 2;
    frames[2] = max_frames / 4;
    for (int i = 0; i < 3; i++) {
        size_t need =
            (size_t)frames[i] * f->freq[i] * GA_K * GA_K * f->conv[i].in;
        if (need > patches)
            patches = need;
    }
    positions = (size_t)frames[2] * f->freq[2];
    for (int i = 0; i < 4; i++)
        s->joined[i] = malloc(joined_rows(s, i) * row_width(f, i) * sizeof(float));
    s->patches = malloc(patches * sizeof(float));
    s->work = malloc(positions * f->conv[2].out * sizeof(float));
    s->hidden = malloc(positions * f->hidden * sizeof(float));
    if (!s->joined[0] || !s->joined[1] || !s->joined[2] || !s->joined[3] || !s->patches ||
        !s->work || !s->hidden) {
        ga_frontend_state_free(s);
        return -1;
    }
    ga_frontend_state_reset(f, s);
    return 0;
}

/* Bias, SiLU, then zero the rows past `valid`. */
static void activate(float *x, int rows, int valid, size_t width, int channels,
                     const float *bias, ga_pool *pool)
{
    size_t total = (size_t)rows * width;
    for (size_t i = 0; i < total; i += (size_t)channels)
        for (int c = 0; c < channels; c++)
            x[i + c] += bias[c];
    ga_silu(x, total, pool);
    if (valid < rows)
        memset(x + (size_t)valid * width, 0, (size_t)(rows - valid) * width * sizeof(float));
}

/* Keep the last `context` valid rows in front for the next call. */
static void keep_tail(float *joined, int valid, int context, size_t width)
{
    memmove(joined, joined + (size_t)valid * width, (size_t)context * width * sizeof(float));
}

/* conv1: stride 1, frequency padded by 1 */
static void conv_first(const ga_frontend *f, ga_frontend_state *s, int frames, float *out,
                       ga_pool *pool)
{
    int bins = f->n_mels;
    const float *in = s->joined[0];
    float *patch = s->patches;
    for (int t = 0; t < frames; t++)
        for (int q = 0; q < bins; q++)
            for (int kt = 0; kt < GA_K; kt++)
                for (int kf = 0; kf < GA_K; kf++) {
                    int col = q + kf - 1;
                    *patch++ = col < 0 || col >= bins ? 0.0f : in[(size_t)(t + kt) * bins + col];
                }
    ga_gemm_nt(frames * bins, f->conv[0].out, GA_K * GA_K, 1.0f, s->patches, GA_K * GA_K,
               f->conv[0].weight, GA_K * GA_K, 0.0f, out, f->conv[0].out, pool);
}

/* conv2/conv3: stride 2 in time and frequency, one cached row of past */
static void conv_stride(const ga_conv *c, const float *in, int in_bins, int out_frames,
                        int out_bins, float *patches, float *out, ga_pool *pool)
{
    size_t row = (size_t)in_bins * c->in;
    size_t span = (size_t)GA_K * c->in;
    int width = GA_K * GA_K * c->in;
    float *patch = patches;
    for (int t = 0; t < out_frames; t++)
        for (int q = 0; q < out_bins; q++)
            for (int kt = 0; kt < GA_K; kt++) {
                memcpy(patch, in + (size_t)(2 * t + kt) * row + (size_t)(2 * q) * c->in,
                       span * sizeof(float));
                patch += span;
            }
    ga_gemm_nt(out_frames * out_bins, c->out, width, 1.0f, patches, width, c->weight, width,
               0.0f, out, c->out, pool);
}

/* ConvNeXt block on joined[3]; result[frames, bins * channels] in s->work */
static void convnext(const ga_frontend *f, ga_frontend_state *s, int frames, ga_pool *pool)
{
    int bins = f->freq[2], channels = f->conv[2].out;
    size_t row = (size_t)bins * channels;
    int positions = frames * bins;
    const float *in = s->joined[3];
    float *y = s->work;
    for (int t = 0; t < frames; t++)
        for (int q = 0; q < bins; q++) {
            float *dst = y + (size_t)t * row + (size_t)q * channels;
            memcpy(dst, f->dw_bias, (size_t)channels * sizeof(float));
            for (int kt = 0; kt < GA_K; kt++)
                for (int kf = 0; kf < GA_K; kf++) {
                    int col = q + kf - 1;
                    const float *src, *weight;
                    if (col < 0 || col >= bins)
                        continue;
                    src = in + (size_t)(t + kt) * row + (size_t)col * channels;
                    weight = f->dw_weight + (size_t)(kt * GA_K + kf) * channels;
                    for (int c = 0; c < channels; c++)
                        dst[c] += weight[c] * src[c];
                }
        }
    ga_linear(y, positions, channels, f->pw1_weight, f->pw1_bias, f->hidden, s->hidden,
              pool);
    ga_silu(s->hidden, (size_t)positions * f->hidden, pool);
    ga_linear(s->hidden, positions, f->hidden, f->pw2_weight, f->pw2_bias, channels, y,
              pool);
    in += 2 * row;
    for (size_t i = 0; i < (size_t)frames * row; i++)
        y[i] += in[i];
}

int ga_frontend_step(const ga_frontend *f, ga_frontend_state *s, const float *mel, int frames,
                     int count, float *out, ga_pool *pool)
{
    int half = frames / 2, quarter = frames / 4;
    int len2 = (count + 1) / 2, len3 = (len2 + 1) / 2;
    size_t w0 = row_width(f, 0), w1 = row_width(f, 1), w2 = row_width(f, 2),
           w3 = row_width(f, 3);
    float *x0 = s->joined[0] + 2 * w0;
    float *x1 = s->joined[1] + w1;
    float *x2 = s->joined[2] + w2;
    float *x3 = s->joined[3] + 2 * w3;

    memcpy(x0, mel, (size_t)count * w0 * sizeof(float));
    memset(x0 + (size_t)count * w0, 0, (size_t)(frames - count) * w0 * sizeof(float));

    conv_first(f, s, frames, x1, pool);
    activate(x1, frames, count, w1, f->conv[0].out, f->conv[0].bias, pool);
    conv_stride(&f->conv[1], s->joined[1], f->freq[0], half, f->freq[1], s->patches, x2,
                pool);
    activate(x2, half, len2, w2, f->conv[1].out, f->conv[1].bias, pool);
    conv_stride(&f->conv[2], s->joined[2], f->freq[1], quarter, f->freq[2], s->patches, x3,
                pool);
    activate(x3, quarter, len3, w3, f->conv[2].out, f->conv[2].bias, pool);
    convnext(f, s, quarter, pool);

    ga_linear(s->work, quarter, (int)w3, f->out_weight, f->out_bias, f->dim, out, pool);
    if (len3 < quarter)
        memset(out + (size_t)len3 * f->dim, 0,
               (size_t)(quarter - len3) * f->dim * sizeof(float));

    keep_tail(s->joined[0], count, 2, w0);
    keep_tail(s->joined[1], count, 1, w1);
    keep_tail(s->joined[2], len2, 1, w2);
    keep_tail(s->joined[3], len3, 2, w3);
    return len3;
}
