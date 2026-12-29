#include "speech.h"
#include "audio.h"
#include "decoder.h"

// A half-second pause separates sentences even when a speaker repeats one.
enum { PAUSE_FRAMES = 25 };

struct speech {
    struct decoder *decoder;
    int16_t frame[SAMPLE_RATE / 50];
    size_t used;
    unsigned quiet, floor_power;
    GString *segments;
    bool active;
};

void speech_close(struct speech *s) {
    g_string_free(s->segments,TRUE);
    decoder_close(s->decoder);
    g_free(s);
}

struct speech *speech_open(const char *path, int threads) {
    g_autofree char *default_path = NULL;
    if (!path) {
        default_path = g_build_filename(g_get_user_data_dir(),"gigadictator",decoder_file,NULL);
        path = default_path;
    }
    g_autoptr(GMappedFile) weights = g_mapped_file_new(path,FALSE,NULL);
    if (!weights) {
        g_printerr("Cannot open %s. Run '%s' or check model_path.\n",path,decoder_download);
        return NULL;
    }
    const guchar *buf = (const guchar *)g_mapped_file_get_contents(weights);
    g_autofree char *digest = g_compute_checksum_for_data(G_CHECKSUM_SHA256,buf,
                                                         g_mapped_file_get_length(weights));
    if (!g_strv_contains(decoder_hashes,digest)) {
        g_printerr("Unexpected model checksum. Run '%s' again.\n",decoder_download);
        return NULL;
    }
    struct decoder *decoder = decoder_open(weights,threads);
    if (!decoder) return NULL;
    struct speech *s = g_new0(struct speech,1);
    s->decoder = decoder;
    s->segments = g_string_new(NULL);
    int16_t silence[12000] = {0};
    if (!speech_feed(s,silence,G_N_ELEMENTS(silence)) || !speech_finish(s)) {
        g_printerr("%s warm-up failed\n",decoder_name);
        speech_close(s);
        return NULL;
    }
    speech_reset(s);
    g_printerr("%s CPU ready (%d threads, %.8s)\n",decoder_name,threads,digest);
    return s;
}

void speech_reset(struct speech *s) {
    decoder_reset(s->decoder);
    g_string_truncate(s->segments,0);
    s->quiet = 0;
    s->used = s->floor_power = 0;
    s->active = false;
}

static bool end_segment(struct speech *s) {
    s->active = false;
    return decoder_finish(s->decoder,s->segments);
}

// Use complete 20 ms frames so packet boundaries and isolated peaks do not
// decide whether the decoder should keep its context.
static bool feed_frame(struct speech *s, size_t n) {
    int64_t sum = 0, squares = 0;
    for (size_t i = 0; i < n; i++) {
        int sample = s->frame[i];
        sum += sample;
        squares += sample * sample;
    }
    unsigned power = (squares - sum * sum / (int64_t)n) / (int64_t)n;
    // Limit adaptation so quiet voiced speech (S04) can still break a pause.
    unsigned threshold = CLAMP(2*s->floor_power, 24u*24, 32u*32);
    if (power <= threshold) {
        s->floor_power = (7*s->floor_power + power)/8;
        if (s->quiet == PAUSE_FRAMES) return true;
        s->quiet++;
    } else {
        s->quiet = 0;
        s->active = true;
    }
    if (!decoder_feed(s->decoder,s->frame,n,s->quiet)) return false;
    if (s->quiet == PAUSE_FRAMES) {
        if (s->active && !end_segment(s)) return false;
        decoder_reset(s->decoder);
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
