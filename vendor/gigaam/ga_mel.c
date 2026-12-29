#include "ga_mel.h"

#include <math.h>
#include <string.h>

#define GA_PI 3.14159265358979323846

static int config_int(ga_weights *w, const char *name)
{
    int count;
    const int32_t *value = ga_weights_i32(w, name, &count);
    return value && count == 1 ? value[0] : 0;
}

int ga_mel_init(ga_mel *m, ga_weights *w)
{
    const float *window;
    memset(m, 0, sizeof(*m));
    m->sample_rate = config_int(w, "config.sample_rate");
    m->n_fft = config_int(w, "config.n_fft");
    m->hop = config_int(w, "config.hop_length");
    m->n_mels = config_int(w, "config.n_mels");
    m->n_freqs = m->n_fft / 2 + 1;
    if (ga_weights_failed(w) || m->n_fft <= 0 || m->hop <= 0 || m->n_mels <= 0)
        return -1;
    window = ga_weights_mat(w, m->n_fft, 0, "mel.window");
    m->filterbank = ga_weights_mat(w, m->n_mels, m->n_freqs, "mel.filterbank");
    m->cos_table = ga_weights_alloc(w, (size_t)m->n_fft * m->n_freqs * sizeof(double));
    m->sin_table = ga_weights_alloc(w, (size_t)m->n_fft * m->n_freqs * sizeof(double));
    if (ga_weights_failed(w))
        return -1;
    for (int n = 0; n < m->n_fft; n++)
        for (int k = 0; k < m->n_freqs; k++) {
            double angle = 2.0 * GA_PI * (double)((long)n * k % m->n_fft) / m->n_fft;
            m->cos_table[(size_t)n * m->n_freqs + k] = window[n] * cos(angle);
            m->sin_table[(size_t)n * m->n_freqs + k] = window[n] * sin(angle);
        }
    return 0;
}

size_t ga_mel_scratch(const ga_mel *m)
{
    return 2 * (size_t)m->n_freqs;
}

void ga_mel_frame(const ga_mel *m, const float *pcm, float *out, double *scratch)
{
    int bins = m->n_freqs;
    double *re = scratch;
    double *im = scratch + bins;
    memset(scratch, 0, 2 * (size_t)bins * sizeof(double));
    for (int n = 0; n < m->n_fft; n++) {
        double sample = pcm[n];
        const double *c = m->cos_table + (size_t)n * bins;
        const double *s = m->sin_table + (size_t)n * bins;
        for (int k = 0; k < bins; k++) {
            re[k] += sample * c[k];
            im[k] += sample * s[k];
        }
    }
    for (int k = 0; k < bins; k++)
        re[k] = re[k] * re[k] + im[k] * im[k];
    for (int j = 0; j < m->n_mels; j++) {
        const float *row = m->filterbank + (size_t)j * bins;
        double sum = 0.0;
        float value;
        for (int k = 0; k < bins; k++)
            sum += row[k] * re[k];
        value = (float)sum;
        if (value < 1e-9f)
            value = 1e-9f;
        if (value > 1e9f)
            value = 1e9f;
        out[j] = logf(value);
    }
}
