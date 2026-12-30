#include "speech.h"
#include "audio.h"
#include "tstt.h"
#include <glib.h>
#include <string.h>

enum {
    FRAME = SAMPLE_RATE / 50,
    PAUSE = SAMPLE_RATE / 2,
    MARGIN = SAMPLE_RATE / 10
};

struct speech {
    GMappedFile *weights;
    tstt_model *model;
    GArray *pcm;
    GString *text;
    int16_t frame[FRAME];
    size_t used;
    unsigned last_voice, floor_power;
};

void speech_close(struct speech *s) {
    if (s->model) tstt_free(s->model);
    if (s->weights) g_mapped_file_unref(s->weights);
    if (s->pcm) g_array_free(s->pcm,TRUE);
    if (s->text) g_string_free(s->text,TRUE);
    g_free(s);
}

struct speech *speech_open(const char *path, int threads) {
    g_autofree char *default_path = NULL;
    if (!path) {
        default_path = g_build_filename(g_get_user_data_dir(), "gigadictator",
                                        "parakeet-tdt-0.6b-v3.q8.tstt", NULL);
        path = default_path;
    }
    struct speech *s = g_new0(struct speech,1);
    g_autofree char *digest = NULL;
    s->weights = g_mapped_file_new(path,FALSE,NULL);
    if (!s->weights) {
        g_printerr("Cannot open %s. Run 'make model MODEL=parakeet' or check model_path.\n",path);
        goto fail;
    }
    const guchar *buf = (const guchar *)g_mapped_file_get_contents(s->weights);
    gsize len = g_mapped_file_get_length(s->weights);
    digest = g_compute_checksum_for_data(G_CHECKSUM_SHA256,buf,len);
    if (g_strcmp0(digest,"256c88e09d236303e0c757c0bd62872e0d9d977bac828cae49b0ae3ff9ea9a99")) {
        g_printerr("Unexpected model checksum. Run 'make model MODEL=parakeet' again.\n");
        goto fail;
    }
    s->model = tstt_load_from_memory(buf,len);
    if (!s->model || tstt_set_threads(s->model,threads) < 1) {
        g_printerr("Parakeet initialization failed\n");
        goto fail;
    }
    float silence[12000] = {0};
    char discard[256];
    if (tstt_transcribe(s->model,silence,G_N_ELEMENTS(silence),discard,sizeof discard) < 0) {
        g_printerr("Parakeet warm-up failed\n");
        goto fail;
    }
    s->pcm = g_array_new(FALSE,FALSE,sizeof(float));
    s->text = g_string_new(NULL);
    g_printerr("Parakeet v3 INT8 CPU ready (%d threads, %.8s)\n",tstt_get_threads(s->model),digest);
    return s;
fail:
    speech_close(s);
    return NULL;
}

void speech_reset(struct speech *s) {
    g_array_set_size(s->pcm,0);
    g_string_truncate(s->text,0);
    s->used = s->last_voice = s->floor_power = 0;
}

// Decode complete phrases during capture. Bound attention memory for long
// uninterrupted speech by splitting at low-energy points inside tstt.
static bool end_segment(struct speech *s) {
    if (!s->last_voice) return true;
    unsigned n = MIN(s->pcm->len,s->last_voice + MARGIN);
    size_t cap = 4096 + n;
    g_autofree char *part = g_malloc(cap);
    int bytes = tstt_transcribe_chunked(s->model,(float *)s->pcm->data,n,20,part,cap);
    if (bytes < 0 || (size_t)bytes + 4 >= cap) return false;
    g_strstrip(part);
    if (*part) {
        if (s->text->len) g_string_append_c(s->text,' ');
        g_string_append(s->text,part);
    }
    g_array_set_size(s->pcm,0);
    s->last_voice = 0;
    return true;
}

static bool feed_frame(struct speech *s) {
    unsigned n = s->used;
    s->used = 0;
    unsigned power = frame_power(s->frame,n);
    unsigned threshold = CLAMP(2*s->floor_power,24u*24,32u*32);
    unsigned offset = s->pcm->len;
    g_array_set_size(s->pcm,offset + n);
    float *samples = (float *)s->pcm->data + offset;
    for (unsigned i=0; i<n; ++i) samples[i] = s->frame[i] / 32768.f;
    if (power > threshold) {
        s->last_voice = s->pcm->len;
    } else {
        s->floor_power = (7*s->floor_power + power)/8;
        // Keep a little context around each word without accumulating silence.
        if (!s->last_voice && s->pcm->len > MARGIN)
            g_array_remove_range(s->pcm,0,s->pcm->len - MARGIN);
        if (s->last_voice && s->pcm->len - s->last_voice >= PAUSE)
            return end_segment(s);
    }
    return true;
}

bool speech_feed(struct speech *s, const int16_t *pcm, size_t count) {
    while (count) {
        size_t n = MIN(count,FRAME - s->used);
        memcpy(s->frame + s->used,pcm,n*sizeof(*pcm));
        s->used += n;
        pcm += n;
        count -= n;
        if (s->used == FRAME && !feed_frame(s)) return false;
    }
    return true;
}

const char *speech_finish(struct speech *s) {
    if (s->used && !feed_frame(s)) return NULL;
    return end_segment(s) ? s->text->str : NULL;
}
