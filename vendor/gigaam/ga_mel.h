/* Log-mel features (torchaudio MelSpectrogram, center=False). */
#ifndef GA_MEL_H
#define GA_MEL_H

#include "ga_weights.h"

typedef struct ga_mel {
    int sample_rate;
    int n_fft;
    int hop;
    int n_mels;
    int n_freqs;
    const float *filterbank; /* [n_mels, n_freqs] */
    double *cos_table;       /* [n_fft, n_freqs], window folded in */
    double *sin_table;
} ga_mel;

int ga_mel_init(ga_mel *m, ga_weights *w);
/* Number of doubles ga_mel_frame needs as scratch. */
size_t ga_mel_scratch(const ga_mel *m);
/* pcm[n_fft] -> out[n_mels] */
void ga_mel_frame(const ga_mel *m, const float *pcm, float *out, double *scratch);

#endif
