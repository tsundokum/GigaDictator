#include "gigaam.h"

#include "ga_decoder.h"
#include "ga_encoder.h"
#include "ga_frontend.h"
#include "ga_math.h"
#include "ga_mel.h"
#include "ga_pool.h"
#include "ga_weights.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GA_MAX_HEADS 8
#define GA_I16_BLOCK 2048
#define GA_MEL_SPLIT 8

struct gigaam_model {
    ga_weights weights;
    ga_mel mel;
    ga_frontend frontend;
    ga_encoder encoder;
    ga_head heads[GA_MAX_HEADS];
    int n_heads;
    int subsampling;
    int n_contexts;
    const int32_t *context_frames;
    const int32_t *left_context;
};

/* Runs one step for up to `max` streams of one context: shared rows, scratch and pool. */
struct gigaam_batch {
    const gigaam_model *model;
    int context;   /* index into the model's contexts */
    int chunk;     /* encoder frames per step */
    int mel_chunk; /* mel frames per step */
    int max;
    ga_pool *pool;
    ga_encoder_work work;
    float *x; /* [max * chunk, dim]: frontend out, encoder in place, decoder in */
    int *valid;
    int *mel_counts;
    int *status;
    ga_encoder_state **states;
};

struct gigaam_stream {
    const gigaam_model *model;
    int context;
    int chunk;      /* encoder frames per step */
    int mel_chunk;  /* mel frames per step */
    unsigned head_mask;
    int finished;
    long frames;
    ga_frontend_state frontend;
    ga_encoder_state encoder;
    gigaam_batch *solo; /* batch of one: this stream's own steps and pool */
    ga_head_state heads[GA_MAX_HEADS];
    float *wave;
    size_t wave_len, wave_cap;
    float *mel;
    int mel_len, mel_cap;
    double *mel_scratch;
    gigaam_tap_fn tap;
    void *tap_user;
};

static int frame_ms(const gigaam_model *m)
{
    return 1000 * m->mel.hop * m->subsampling / m->mel.sample_rate;
}

static int load_heads(gigaam_model *m)
{
    size_t size, at = 0;
    const uint8_t *names = ga_weights_u8(&m->weights, "config.head_names", &size);
    if (!names || !size || names[size - 1] != 0)
        return -1;
    while (at < size) {
        const char *name = (const char *)names + at;
        if (m->n_heads == GA_MAX_HEADS ||
            ga_head_init(&m->heads[m->n_heads], &m->weights, name, m->n_heads,
                         m->frontend.dim) != 0)
            return -1;
        m->n_heads++;
        at += strlen(name) + 1;
    }
    return m->n_heads ? 0 : -1;
}

static int load_config(gigaam_model *m)
{
    int count;
    const int32_t *subsampling = ga_weights_i32(&m->weights, "config.subsampling", &count);
    m->context_frames = ga_weights_i32(&m->weights, "config.context_frames", &m->n_contexts);
    m->left_context = ga_weights_i32(&m->weights, "config.left_context", &count);
    if (!subsampling || !m->context_frames || !m->left_context || count != m->n_contexts ||
        subsampling[0] != 4 || m->mel.hop > m->mel.n_fft) {
        ga_weights_fail(&m->weights, "unsupported streaming config");
        return -1;
    }
    m->subsampling = subsampling[0];
    return 0;
}

static void model_free(gigaam_model *m)
{
    if (!m)
        return;
    ga_weights_close(&m->weights);
    free(m);
}

static gigaam_model *model_new(char *err, size_t err_size)
{
    gigaam_model *m = calloc(1, sizeof(*m));
    if (!m && err && err_size)
        snprintf(err, err_size, "out of memory");
    return m;
}

/* opened: result of ga_weights_open*; frees m on failure. */
static gigaam_model *model_init(gigaam_model *m, int opened, char *err, size_t err_size)
{
    if (opened != 0 || ga_mel_init(&m->mel, &m->weights) != 0 ||
        ga_frontend_init(&m->frontend, &m->weights) != 0 ||
        ga_encoder_init(&m->encoder, &m->weights, m->frontend.dim) != 0 ||
        load_config(m) != 0 || load_heads(m) != 0) {
        ga_weights_fail(&m->weights, "invalid model file");
        if (err && err_size)
            snprintf(err, err_size, "%s", m->weights.err);
        model_free(m);
        return NULL;
    }
    return m;
}

static gigaam_model *model_load(const char *path, char *err, size_t err_size)
{
    gigaam_model *m = model_new(err, err_size);
    if (!m)
        return NULL;
    return model_init(m, ga_weights_open(&m->weights, path), err, err_size);
}

static gigaam_model *model_load_memory(const void *data, size_t size, char *err,
                                       size_t err_size)
{
    gigaam_model *m = model_new(err, err_size);
    if (!m)
        return NULL;
    return model_init(m, ga_weights_open_memory(&m->weights, data, size), err, err_size);
}

static int model_head(const gigaam_model *m, const char *name)
{
    for (int i = 0; i < m->n_heads; i++)
        if (strcmp(m->heads[i].name, name) == 0)
            return i;
    return -1;
}

static int head_enabled(const gigaam_stream *s, int head)
{
    return head >= 0 && head < s->model->n_heads && (s->head_mask >> head & 1u);
}

static void batch_free(gigaam_batch *b)
{
    if (!b)
        return;
    ga_encoder_work_free(&b->work);
    ga_pool_free(b->pool);
    free(b->x);
    free(b->valid);
    free(b->mel_counts);
    free(b->status);
    free(b->states);
    free(b);
}

static gigaam_batch *batch_new(const gigaam_model *m, int context, int max, int threads)
{
    gigaam_batch *b;
    if (context < 0 || max < 1)
        return NULL;
    b = calloc(1, sizeof(*b));
    if (!b)
        return NULL;
    b->model = m;
    b->context = context;
    b->chunk = m->context_frames[context];
    b->mel_chunk = b->chunk * m->subsampling;
    b->max = max;
    b->x = malloc((size_t)max * b->chunk * m->frontend.dim * sizeof(float));
    b->valid = calloc((size_t)max, sizeof(int));
    b->mel_counts = calloc((size_t)max, sizeof(int));
    b->status = calloc((size_t)max, sizeof(int));
    b->states = calloc((size_t)max, sizeof(ga_encoder_state *));
    b->pool = threads > 1 ? ga_pool_new(threads) : NULL;
    if (!b->x || !b->valid || !b->mel_counts || !b->status || !b->states || (threads > 1 && !b->pool) ||
        ga_encoder_work_init(&m->encoder, &b->work, b->chunk, m->left_context[context], max) !=
            0) {
        batch_free(b);
        return NULL;
    }
    b->work.pool = b->pool;
    return b;
}

static void stream_reset(gigaam_stream *s)
{
    const gigaam_model *m = s->model;
    ga_frontend_state_reset(&m->frontend, &s->frontend);
    ga_encoder_state_reset(&m->encoder, &s->encoder);
    for (int i = 0; i < m->n_heads; i++)
        if (head_enabled(s, i))
            ga_head_state_reset(&m->heads[i], &s->heads[i]);
    s->wave_len = 0;
    s->mel_len = 0;
    s->finished = 0;
    s->frames = 0;
}

static void stream_free(gigaam_stream *s)
{
    if (!s)
        return;
    ga_frontend_state_free(&s->frontend);
    ga_encoder_state_free(&s->model->encoder, &s->encoder);
    batch_free(s->solo);
    for (int i = 0; i < s->model->n_heads; i++)
        ga_head_state_free(&s->heads[i]);
    free(s->wave);
    free(s->mel);
    free(s->mel_scratch);
    free(s);
}

/* Index of the requested context, or -1. */
static int find_context(const gigaam_model *m, int context_ms)
{
    int best = -1;
    for (int i = 0; i < m->n_contexts; i++) {
        if (context_ms && m->context_frames[i] * frame_ms(m) == context_ms)
            return i;
        if (!context_ms && (best < 0 || m->context_frames[i] > m->context_frames[best]))
            best = i;
    }
    return best;
}

static gigaam_stream *stream_new(const gigaam_model *m, const gigaam_stream_config *config)
{
    gigaam_stream *s;
    unsigned all = (1u << m->n_heads) - 1u;
    int context = find_context(m, config ? config->context_ms : 0);
    int ok;
    if (context < 0)
        return NULL;
    s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->model = m;
    s->context = context;
    s->chunk = m->context_frames[context];
    s->mel_chunk = s->chunk * m->subsampling;
    s->head_mask = config && (config->head_mask & all) ? config->head_mask & all : all;
    s->wave_cap = (size_t)m->mel.n_fft + (size_t)s->mel_chunk * m->mel.hop;
    s->mel_cap = s->mel_chunk + (int)(s->wave_cap / (size_t)m->mel.hop) + 1;
    s->wave = malloc(s->wave_cap * sizeof(float));
    s->mel = malloc((size_t)s->mel_cap * m->mel.n_mels * sizeof(float));
    s->solo = batch_new(m, context, 1, config ? config->threads : 1);
    ok = s->wave && s->mel && s->solo &&
         ga_frontend_state_init(&m->frontend, &s->frontend, s->mel_chunk) == 0 &&
         ga_encoder_state_init(&m->encoder, &s->encoder, s->chunk,
                               m->left_context[context]) == 0;
    for (int i = 0; ok && i < m->n_heads; i++)
        if (head_enabled(s, i))
            ok = ga_head_state_init(&m->heads[i], &s->heads[i], s->chunk) == 0;
    s->mel_scratch = ok ? malloc(ga_mel_scratch(&m->mel) *
                                 (size_t)ga_pool_size(s->solo->pool) * sizeof(double))
                        : NULL;
    ok = ok && s->mel_scratch;
    if (!ok) {
        stream_free(s);
        return NULL;
    }
    stream_reset(s);
    return s;
}

typedef struct step_task {
    gigaam_batch *batch;
    gigaam_stream *const *streams;
    const int *mel_counts;
    int count;
    ga_pool *inner; /* pool for work inside one stream, when streams run one by one */
} step_task;

static void frontend_part(void *arg, int part, int parts)
{
    const step_task *t = arg;
    const gigaam_model *m = t->batch->model;
    size_t rows = (size_t)t->batch->chunk * m->frontend.dim;
    for (int i = t->count * part / parts; i < t->count * (part + 1) / parts; i++) {
        gigaam_stream *s = t->streams[i];
        t->batch->valid[i] = ga_frontend_step(&m->frontend, &s->frontend, s->mel, s->mel_chunk,
                                              t->mel_counts[i], t->batch->x + i * rows, t->inner);
    }
}

static void decode_part(void *arg, int part, int parts)
{
    const step_task *t = arg;
    const gigaam_model *m = t->batch->model;
    size_t rows = (size_t)t->batch->chunk * m->frontend.dim;
    for (int i = t->count * part / parts; i < t->count * (part + 1) / parts; i++) {
        gigaam_stream *s = t->streams[i];
        t->batch->status[i] = GIGAAM_OK;
        for (int h = 0; h < m->n_heads; h++)
            if (head_enabled(s, h) &&
                ga_head_decode(&m->heads[h], &s->heads[h], t->batch->x + i * rows,
                               t->batch->valid[i]) != 0)
                t->batch->status[i] = GIGAAM_ERR_NOMEM;
    }
}

/* One model step for each stream on its first mel_counts[i] buffered mel frames (padded to
 * one chunk). Streams are independent: each gets the result it would get alone. */
static int batch_run(gigaam_batch *b, gigaam_stream *const *streams, int count,
                     const int *mel_counts)
{
    const gigaam_model *m = b->model;
    int width = m->mel.n_mels, dim = m->frontend.dim, status = GIGAAM_OK;
    size_t rows = (size_t)b->chunk * dim;
    step_task task = {b, streams, mel_counts, count, NULL};
    if (count < 1 || count > b->max)
        return GIGAAM_ERR_ARG;
    for (int i = 0; i < count; i++) {
        if (streams[i]->model != m || streams[i]->context != b->context)
            return GIGAAM_ERR_ARG;
        if (streams[i]->finished)
            return GIGAAM_ERR_FINISHED;
        b->states[i] = &streams[i]->encoder;
    }
    task.inner = count < ga_pool_size(b->pool) ? b->pool : NULL;
    if (task.inner)
        frontend_part(&task, 0, 1);
    else
        ga_pool_run(b->pool, frontend_part, &task);
    for (int i = 0; i < count; i++)
        if (streams[i]->tap)
            streams[i]->tap(streams[i]->tap_user, GIGAAM_TAP_MEL, streams[i]->mel,
                            mel_counts[i], width);
    ga_encoder_step(&m->encoder, b->states, count, &b->work, b->x, b->valid);
    for (int i = 0; i < count; i++)
        if (streams[i]->tap)
            streams[i]->tap(streams[i]->tap_user, GIGAAM_TAP_ENCODED, b->x + i * rows,
                            b->valid[i], dim);
    ga_pool_run(b->pool, decode_part, &task);
    for (int i = 0; i < count; i++) {
        gigaam_stream *s = streams[i];
        if (b->status[i] != GIGAAM_OK)
            status = b->status[i];
        s->frames += b->valid[i];
        s->mel_len -= mel_counts[i];
        memmove(s->mel, s->mel + (size_t)mel_counts[i] * width,
                (size_t)s->mel_len * width * sizeof(float));
    }
    return status;
}

/* Model steps buffered and ready to run. */
static int stream_ready(const gigaam_stream *s)
{
    return s->finished ? 0 : s->mel_len / s->mel_chunk;
}

static int batch_step(gigaam_batch *b, gigaam_stream *const *streams, int count)
{
    for (int i = 0; i < count && i < b->max; i++)
        if (stream_ready(streams[i]) < 1)
            return GIGAAM_ERR_ARG;
    for (int i = 0; i < count && i < b->max; i++)
        b->mel_counts[i] = streams[i]->mel_chunk;
    return batch_run(b, streams, count, b->mel_counts);
}

/* This stream's next step on its own batch. */
static int stream_step(gigaam_stream *s, int mel_count)
{
    return batch_run(s->solo, &s, 1, &mel_count);
}

typedef struct mel_task {
    gigaam_stream *s;
    size_t frames;
} mel_task;

/* Mel frames [lo, hi) of this part, each part with its own scratch. */
static void extract_part(void *arg, int part, int parts)
{
    const mel_task *t = arg;
    gigaam_stream *s = t->s;
    const ga_mel *mel = &s->model->mel;
    double *scratch = s->mel_scratch + (size_t)part * ga_mel_scratch(mel);
    size_t lo = t->frames * (size_t)part / (size_t)parts;
    size_t hi = t->frames * (size_t)(part + 1) / (size_t)parts;
    for (size_t i = lo; i < hi; i++)
        ga_mel_frame(mel, s->wave + i * (size_t)mel->hop,
                     s->mel + ((size_t)s->mel_len + i) * mel->n_mels, scratch);
}

/* Room for `frames` mel frames: push may buffer any number of steps. */
static int grow_mel(gigaam_stream *s, int frames)
{
    int cap = s->mel_cap;
    float *grown;
    if (frames <= cap)
        return 0;
    while (cap < frames)
        cap *= 2;
    grown = realloc(s->mel, (size_t)cap * s->model->mel.n_mels * sizeof(float));
    if (!grown)
        return -1;
    s->mel = grown;
    s->mel_cap = cap;
    return 0;
}

/* Turn every complete window in the wave buffer into a mel frame. */
static int stream_extract(gigaam_stream *s)
{
    const ga_mel *mel = &s->model->mel;
    mel_task task;
    size_t used;
    if (s->wave_len < (size_t)mel->n_fft)
        return 0;
    task.s = s;
    task.frames = (s->wave_len - (size_t)mel->n_fft) / (size_t)mel->hop + 1;
    if (grow_mel(s, s->mel_len + (int)task.frames) != 0)
        return -1;
    ga_pool_run(task.frames >= GA_MEL_SPLIT ? s->solo->pool : NULL, extract_part, &task);
    s->mel_len += (int)task.frames;
    used = task.frames * (size_t)mel->hop;
    s->wave_len -= used;
    memmove(s->wave, s->wave + used, s->wave_len * sizeof(float));
    return 0;
}

/* Buffer audio and compute its features; runs `steps` (may be NULL) per slice. */
static int stream_push(gigaam_stream *s, const float *pcm, size_t samples,
                       int (*steps)(gigaam_stream *))
{
    size_t slice = (size_t)s->mel_chunk * (size_t)s->model->mel.hop;
    if (s->finished)
        return GIGAAM_ERR_FINISHED;
    while (samples) {
        size_t take = samples < slice ? samples : slice;
        int status;
        memcpy(s->wave + s->wave_len, pcm, take * sizeof(float));
        s->wave_len += take;
        pcm += take;
        samples -= take;
        if (stream_extract(s) != 0)
            return GIGAAM_ERR_NOMEM;
        status = steps ? steps(s) : GIGAAM_OK;
        if (status != GIGAAM_OK)
            return status;
    }
    return GIGAAM_OK;
}

static int stream_push_i16(gigaam_stream *s, const int16_t *pcm, size_t samples,
                           int (*steps)(gigaam_stream *))
{
    float block[GA_I16_BLOCK];
    while (samples) {
        size_t take = samples < GA_I16_BLOCK ? samples : GA_I16_BLOCK;
        int status;
        for (size_t i = 0; i < take; i++)
            block[i] = (float)pcm[i] / 32768.0f;
        status = stream_push(s, block, take, steps);
        if (status != GIGAAM_OK)
            return status;
        pcm += take;
        samples -= take;
    }
    return GIGAAM_OK;
}

/* One ready step, on the stream's own batch. */
static int step_one(gigaam_stream *s)
{
    return stream_ready(s) > 0 ? stream_step(s, s->mel_chunk) : GIGAAM_ERR_ARG;
}

/* Every ready step, on the stream's own batch. */
static int run_ready(gigaam_stream *s)
{
    while (stream_ready(s) > 0) {
        int status = step_one(s);
        if (status != GIGAAM_OK)
            return status;
    }
    return GIGAAM_OK;
}

static int stream_flush(gigaam_stream *s)
{
    int status = GIGAAM_OK;
    if (s->finished)
        return GIGAAM_OK;
    if (s->mel_len > 0)
        status = stream_step(s, s->mel_len);
    s->finished = 1;
    return status;
}

static const char *stream_take(gigaam_stream *s, int head)
{
    ga_head_state *state = &s->heads[head];
    const char *fresh = state->text + state->text_taken;
    state->text_taken = state->text_len;
    return fresh;
}

const char *gigaam_backend(void)
{
    return ga_math_backend();
}

gigaam_model *gigaam_model_load(const char *path, char *err, size_t err_size)
{
    return model_load(path, err, err_size);
}

gigaam_model *gigaam_model_load_memory(const void *data, size_t size, char *err,
                                       size_t err_size)
{
    return model_load_memory(data, size, err, err_size);
}

void gigaam_model_free(gigaam_model *model)
{
    model_free(model);
}

int gigaam_model_sample_rate(const gigaam_model *model)
{
    return model->mel.sample_rate;
}

int gigaam_model_frame_ms(const gigaam_model *model)
{
    return frame_ms(model);
}

int gigaam_model_context_count(const gigaam_model *model)
{
    return model->n_contexts;
}

int gigaam_model_context_ms(const gigaam_model *model, int index)
{
    if (index < 0 || index >= model->n_contexts)
        return GIGAAM_ERR_ARG;
    return model->context_frames[index] * frame_ms(model);
}

int gigaam_model_head_count(const gigaam_model *model)
{
    return model->n_heads;
}

const char *gigaam_model_head_name(const gigaam_model *model, int head)
{
    return head >= 0 && head < model->n_heads ? model->heads[head].name : NULL;
}

int gigaam_model_head(const gigaam_model *model, const char *name)
{
    return model_head(model, name);
}

gigaam_stream *gigaam_stream_new(const gigaam_model *model, const gigaam_stream_config *config)
{
    return stream_new(model, config);
}

void gigaam_stream_free(gigaam_stream *stream)
{
    stream_free(stream);
}

void gigaam_stream_reset(gigaam_stream *stream)
{
    stream_reset(stream);
}

void gigaam_stream_set_tap(gigaam_stream *stream, gigaam_tap_fn tap, void *user)
{
    stream->tap = tap;
    stream->tap_user = user;
}

int gigaam_stream_feed(gigaam_stream *stream, const float *pcm, size_t samples)
{
    return stream_push(stream, pcm, samples, run_ready);
}

int gigaam_stream_feed_i16(gigaam_stream *stream, const int16_t *pcm, size_t samples)
{
    return stream_push_i16(stream, pcm, samples, run_ready);
}

int gigaam_stream_push(gigaam_stream *stream, const float *pcm, size_t samples)
{
    return stream_push(stream, pcm, samples, NULL);
}

int gigaam_stream_push_i16(gigaam_stream *stream, const int16_t *pcm, size_t samples)
{
    return stream_push_i16(stream, pcm, samples, NULL);
}

int gigaam_stream_ready(const gigaam_stream *stream)
{
    return stream_ready(stream);
}

int gigaam_stream_step(gigaam_stream *stream)
{
    return step_one(stream);
}

gigaam_batch *gigaam_batch_new(const gigaam_model *model, int context_ms, int max_streams,
                               int threads)
{
    return batch_new(model, find_context(model, context_ms), max_streams, threads);
}

void gigaam_batch_free(gigaam_batch *batch)
{
    batch_free(batch);
}

int gigaam_batch_step(gigaam_batch *batch, gigaam_stream *const *streams, int count)
{
    return batch_step(batch, streams, count);
}

int gigaam_stream_flush(gigaam_stream *stream)
{
    return stream_flush(stream);
}

const char *gigaam_stream_text(const gigaam_stream *stream, int head)
{
    return head_enabled(stream, head) ? stream->heads[head].text : NULL;
}

const char *gigaam_stream_take(gigaam_stream *stream, int head)
{
    return head_enabled(stream, head) ? stream_take(stream, head) : NULL;
}

const int *gigaam_stream_tokens(const gigaam_stream *stream, int head, size_t *count)
{
    if (!head_enabled(stream, head)) {
        *count = 0;
        return NULL;
    }
    *count = stream->heads[head].n_tokens;
    return stream->heads[head].tokens;
}

long gigaam_stream_frames(const gigaam_stream *stream)
{
    return stream->frames;
}
