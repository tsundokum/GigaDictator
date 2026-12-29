/* GigaAM-v4 streaming RNN-T runtime.
 *
 * A gigaam_model is immutable after load and may be shared by any number of
 * threads. A gigaam_stream holds all per-utterance state; use each stream from
 * one thread at a time.
 */
#ifndef GIGAAM_H
#define GIGAAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GIGAAM_OK 0
#define GIGAAM_ERR_ARG (-1)
#define GIGAAM_ERR_NOMEM (-2)
#define GIGAAM_ERR_FINISHED (-3)

#define GIGAAM_TAP_MEL 0
#define GIGAAM_TAP_ENCODED 1

typedef struct gigaam_model gigaam_model;
typedef struct gigaam_stream gigaam_stream;
typedef struct gigaam_batch gigaam_batch;

typedef struct gigaam_stream_config {
    int context_ms;      /* 0: the model's largest context */
    unsigned head_mask;  /* bit i enables head i; 0: all heads */
    int threads;         /* threads one step is split across, caller included; 0/1: caller only */
} gigaam_stream_config;

/* Debug hook: rows x cols floats produced inside a step. */
typedef void (*gigaam_tap_fn)(void *user, int kind, const float *data, int rows, int cols);

/* Math backend compiled in: "neon", "avx2", "scalar", "cblas" or "accelerate". */
const char *gigaam_backend(void);

gigaam_model *gigaam_model_load(const char *path, char *err, size_t err_size);
/* A .gigaam file already in memory (e.g. WebAssembly). Tensors are used in place, so
 * data must be 64-byte aligned and stay valid and unchanged until gigaam_model_free. */
gigaam_model *gigaam_model_load_memory(const void *data, size_t size, char *err,
                                       size_t err_size);
void gigaam_model_free(gigaam_model *model);
int gigaam_model_sample_rate(const gigaam_model *model);
int gigaam_model_frame_ms(const gigaam_model *model);
int gigaam_model_context_count(const gigaam_model *model);
int gigaam_model_context_ms(const gigaam_model *model, int index);
int gigaam_model_head_count(const gigaam_model *model);
const char *gigaam_model_head_name(const gigaam_model *model, int head);
/* Head index by name, or -1. */
int gigaam_model_head(const gigaam_model *model, const char *name);

gigaam_stream *gigaam_stream_new(const gigaam_model *model, const gigaam_stream_config *config);
void gigaam_stream_free(gigaam_stream *stream);
/* Start a new utterance on the same stream. */
void gigaam_stream_reset(gigaam_stream *stream);
void gigaam_stream_set_tap(gigaam_stream *stream, gigaam_tap_fn tap, void *user);

/* Mono PCM at the model sample rate, any packet size. */
int gigaam_stream_feed(gigaam_stream *stream, const float *pcm, size_t samples);
int gigaam_stream_feed_i16(gigaam_stream *stream, const int16_t *pcm, size_t samples);
/* Feeding in two halves, for batching: push buffers audio and computes features only;
 * the model then runs one step at a time via gigaam_stream_step or gigaam_batch_step.
 * feed == push + step while ready. */
int gigaam_stream_push(gigaam_stream *stream, const float *pcm, size_t samples);
int gigaam_stream_push_i16(gigaam_stream *stream, const int16_t *pcm, size_t samples);
/* Model steps buffered and ready to run. */
int gigaam_stream_ready(const gigaam_stream *stream);
/* Run one ready step on this stream alone. */
int gigaam_stream_step(gigaam_stream *stream);

/* Steps up to max_streams streams (all of context_ms) together, reading the weights once
 * per step instead of once per stream. threads as in gigaam_stream_config. A batch holds
 * scratch only: any streams may join any step, and each gets exactly the result it would
 * get alone. One step at a time per batch; use one batch per thread. */
gigaam_batch *gigaam_batch_new(const gigaam_model *model, int context_ms, int max_streams,
                               int threads);
void gigaam_batch_free(gigaam_batch *batch);
/* One step for each of `count` distinct streams; each needs gigaam_stream_ready > 0. */
int gigaam_batch_step(gigaam_batch *batch, gigaam_stream *const *streams, int count);

/* End of utterance: decode the buffered tail. Feeding afterwards needs a reset. */
int gigaam_stream_flush(gigaam_stream *stream);

/* Whole transcript so far. Valid until the next feed, flush, reset or free. */
const char *gigaam_stream_text(const gigaam_stream *stream, int head);
/* Text added since the previous take (the partial). Same lifetime. */
const char *gigaam_stream_take(gigaam_stream *stream, int head);
const int *gigaam_stream_tokens(const gigaam_stream *stream, int head, size_t *count);
/* Encoder frames decoded so far. */
long gigaam_stream_frames(const gigaam_stream *stream);

#ifdef __cplusplus
}
#endif

#endif
