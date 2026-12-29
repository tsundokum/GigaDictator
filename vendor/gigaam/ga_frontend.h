/* Causal Conv2d subsampling frontend (x4) with streaming caches. */
#ifndef GA_FRONTEND_H
#define GA_FRONTEND_H

#include "ga_pool.h"
#include "ga_weights.h"

typedef struct ga_conv {
    const float *weight; /* [out, kt * kf * in] */
    const float *bias;
    int in;
    int out;
} ga_conv;

typedef struct ga_frontend {
    int n_mels;
    int freq[3]; /* frequency bins after conv1..conv3 */
    int dim;
    ga_conv conv[3];
    const float *dw_weight; /* [9, c3] */
    const float *dw_bias;
    const float *pw1_weight, *pw1_bias, *pw2_weight, *pw2_bias;
    int hidden;
    const float *out_weight; /* [dim, freq[2] * c3] */
    const float *out_bias;
} ga_frontend;

typedef struct ga_frontend_state {
    int max_frames;
    float *joined[4]; /* stage inputs with the cached rows in front */
    float *patches;
    float *work;
    float *hidden;
} ga_frontend_state;

int ga_frontend_init(ga_frontend *f, ga_weights *w);
int ga_frontend_state_init(const ga_frontend *f, ga_frontend_state *s, int max_frames);
void ga_frontend_state_reset(const ga_frontend *f, ga_frontend_state *s);
void ga_frontend_state_free(ga_frontend_state *s);
/* mel[frames, n_mels] with `count` valid rows -> out[frames / 4, dim]; returns valid rows.
 * pool (may be NULL) splits the work; results do not depend on it. */
int ga_frontend_step(const ga_frontend *f, ga_frontend_state *s, const float *mel, int frames,
                     int count, float *out, ga_pool *pool);

#endif
