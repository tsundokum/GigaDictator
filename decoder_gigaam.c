#include "decoder.h"
#include "gigaam.h"

const char decoder_name[] = "GigaAM-v4";
const char decoder_file[] = "gigaam-v4-rnnt.gigaam";
const char decoder_download[] = "make model";
const char *const decoder_hashes[] = {
    "a5376cd78124f01cb578939db07444cc4d912219dbce3e4b73e466678816e18c",
    "805ce4e333f58ef478a316ff4967ff97aed418a69a48b58ccbeece45b379d830",
    NULL
};

struct decoder {
    GMappedFile *weights;
    gigaam_model *model;
    gigaam_stream *stream;
    int head;
};

void decoder_close(struct decoder *d) {
    if (d->stream) gigaam_stream_free(d->stream);
    if (d->model) gigaam_model_free(d->model);
    g_mapped_file_unref(d->weights);
    g_free(d);
}

struct decoder *decoder_open(GMappedFile *weights, int threads) {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        g_printerr("GigaAM needs AVX2, FMA and F16C\n");
        return NULL;
    }
    struct decoder *d = g_new0(struct decoder, 1);
    d->weights = g_mapped_file_ref(weights);
    char err[256] = {0};
    d->model = gigaam_model_load_memory(g_mapped_file_get_contents(weights),
                                        g_mapped_file_get_length(weights),err,sizeof err);
    if (!d->model || (d->head = gigaam_model_head(d->model,"e2e")) < 0) {
        g_printerr("GigaAM load failed: %s\n",err);
        decoder_close(d);
        return NULL;
    }
    gigaam_stream_config cfg = {.threads=threads, .context_ms=640, .head_mask=1u << d->head};
    d->stream = gigaam_stream_new(d->model,&cfg);
    if (!d->stream) {
        g_printerr("GigaAM stream initialization failed\n");
        decoder_close(d);
        return NULL;
    }
    return d;
}

void decoder_reset(struct decoder *d) {
    gigaam_stream_reset(d->stream);
}

bool decoder_feed(struct decoder *d, const int16_t *pcm, size_t count, unsigned quiet_frames) {
    (void)quiet_frames;
    return gigaam_stream_feed_i16(d->stream,pcm,count) == GIGAAM_OK;
}

bool decoder_finish(struct decoder *d, GString *text) {
    if (gigaam_stream_flush(d->stream) != GIGAAM_OK) return false;
    const char *part = gigaam_stream_text(d->stream,d->head);
    if (!part) return false;
    if (*part) {
        if (text->len) g_string_append_c(text,' ');
        g_string_append(text,part);
    }
    return true;
}
