#include "speech.h"
#include "audio.h"
#include "gigaam.h"
#include <glib.h>

struct speech {
    GMappedFile *weights;
    gigaam_model *model;
    gigaam_stream *stream;
    int head;
    int16_t frame[SAMPLE_RATE / 50];
    size_t used;
    unsigned quiet, floor_power;
    GString *segments;
    bool active;
};

void speech_close(struct speech *s) {
    if (s->segments) g_string_free(s->segments,TRUE);
    if (s->stream) gigaam_stream_free(s->stream);
    if (s->model) gigaam_model_free(s->model);
    if (s->weights) g_mapped_file_unref(s->weights);
    g_free(s);
}

struct speech *speech_open(const char *path, int threads) {
    g_autofree char *default_path = NULL;
    if (!path) {
        default_path = g_build_filename(g_get_user_data_dir(), "gigadictator", "gigaam-v4-rnnt.gigaam", NULL);
        path = default_path;
    }
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        g_printerr("GigaAM needs AVX2, FMA and F16C\n");
        return NULL;
    }
    struct speech *s = g_new0(struct speech, 1);
    g_autofree char *digest = NULL;
    s->weights = g_mapped_file_new(path, FALSE, NULL);
    if (!s->weights) {
        g_printerr("Cannot open %s. Run 'make model' or check model_path.\n", path);
        goto fail;
    }
    const guchar *buf = (const guchar *)g_mapped_file_get_contents(s->weights);
    gsize len = g_mapped_file_get_length(s->weights);
    digest = g_compute_checksum_for_data(G_CHECKSUM_SHA256, buf, len);
    if (g_strcmp0(digest, "a5376cd78124f01cb578939db07444cc4d912219dbce3e4b73e466678816e18c") &&
        g_strcmp0(digest, "805ce4e333f58ef478a316ff4967ff97aed418a69a48b58ccbeece45b379d830")) {
        g_printerr("Unexpected model checksum. Run 'make model' again.\n");
        goto fail;
    }
    char err[256] = {0};
    s->model = gigaam_model_load_memory(buf, len, err, sizeof err);
    if (!s->model || (s->head = gigaam_model_head(s->model, "e2e")) < 0) {
        g_printerr("GigaAM load failed: %s\n", err);
        goto fail;
    }
    gigaam_stream_config cfg = {.threads=threads, .context_ms=640, .head_mask=1u << s->head};
    s->stream = gigaam_stream_new(s->model, &cfg);
    s->segments = g_string_new(NULL);
    int16_t silence[12000] = {0};
    if (!s->stream || !speech_feed(s, silence, G_N_ELEMENTS(silence)) || !speech_finish(s)) {
        g_printerr("GigaAM warm-up failed\n");
        goto fail;
    }
    speech_reset(s);
    g_printerr("GigaAM-v4 CPU ready (%d threads, %.8s)\n", threads, digest);
    return s;
fail:
    speech_close(s);
    return NULL;
}

void speech_reset(struct speech *s) {
    gigaam_stream_reset(s->stream);
    g_string_truncate(s->segments,0);
    s->quiet = 0;
    s->used = s->floor_power = 0;
    s->active = false;
}

static bool end_segment(struct speech *s) {
    if (gigaam_stream_flush(s->stream) != GIGAAM_OK) return false;
    const char *part = gigaam_stream_text(s->stream,s->head);
    if (!part) return false;
    if (*part) {
        if (s->segments->len) g_string_append_c(s->segments,' ');
        g_string_append(s->segments,part);
    }
    s->active = false;
    return true;
}

// Use complete 20 ms frames so packet boundaries and isolated peaks do not
// decide whether the decoder should keep its context.
static bool feed_frame(struct speech *s, size_t n) {
    unsigned power = frame_power(s->frame,n);
    // Limit adaptation so quiet voiced speech (S04) can still break a pause.
    unsigned threshold = CLAMP(2*s->floor_power, 24u*24, 32u*32);
    if (power <= threshold) {
        s->floor_power = (7*s->floor_power + power)/8;
        if (s->quiet == 100) return true;
        s->quiet++;
    } else {
        s->quiet = 0;
        s->active = true;
    }
    if (gigaam_stream_feed_i16(s->stream,s->frame,n)) return false;
    if (s->quiet == 100) {
        if (s->active && !end_segment(s)) return false;
        gigaam_stream_reset(s->stream);
    }
    return true;
}

bool speech_feed(struct speech *s, const int16_t *pcm, size_t count) {
    while (count) {
        size_t n = MIN(count, G_N_ELEMENTS(s->frame)-s->used);
        memcpy(s->frame+s->used,pcm,n*sizeof(*pcm));
        s->used += n;
        pcm += n;
        count -= n;
        if (s->used == G_N_ELEMENTS(s->frame)) {
            if (!feed_frame(s,s->used)) return false;
            s->used = 0;
        }
    }
    return true;
}

const char *speech_finish(struct speech *s) {
    if (s->used && !feed_frame(s,s->used)) return NULL;
    s->used = 0;
    if (s->active && !end_segment(s)) return NULL;
    return s->segments->str;
}
