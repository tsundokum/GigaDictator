#include "audio.h"
#include "decoder.h"
#include <whisper.h>

_Static_assert(SAMPLE_RATE == WHISPER_SAMPLE_RATE, "Whisper needs 16 kHz PCM");

const char decoder_name[] = "Whisper";
const char decoder_file[] = "ggml-small-q5_1.bin";
const char decoder_download[] = "make model MODEL=whisper";
const char *const decoder_hashes[] = {
    "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    NULL
};

struct decoder {
    struct whisper_context *ctx;
    struct whisper_full_params params;
    GArray *samples;
    bool attempted, ready;
};

// Library diagnostics can contain generated tokens. Only report our own errors.
static void discard_log(enum ggml_log_level level, const char *text, void *data) {
    (void)level;
    (void)text;
    (void)data;
}

void decoder_close(struct decoder *d) {
    whisper_free(d->ctx);
    g_array_unref(d->samples);
    g_free(d);
}

struct decoder *decoder_open(GMappedFile *weights, int threads) {
    whisper_log_set(discard_log,NULL);
    struct whisper_context_params cfg = whisper_context_default_params();
    cfg.use_gpu = false;
    struct whisper_context *ctx = whisper_init_from_buffer_with_params(
        g_mapped_file_get_contents(weights),g_mapped_file_get_length(weights),cfg);
    if (!ctx) {
        g_printerr("Whisper model initialization failed\n");
        return NULL;
    }
    struct decoder *d = g_new0(struct decoder,1);
    d->ctx = ctx;
    d->samples = g_array_new(FALSE,FALSE,sizeof(float));
    d->params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    d->params.language = NULL;
    d->params.n_threads = threads;
    d->params.translate = false;
    d->params.no_context = true;
    d->params.print_progress = false;
    d->params.print_timestamps = false;
    d->params.print_realtime = false;
    d->params.temperature_inc = 0;
    return d;
}

void decoder_reset(struct decoder *d) {
    g_array_set_size(d->samples,0);
    d->params.language = NULL;
    d->attempted = d->ready = false;
}

static bool detect_language(struct decoder *d) {
    // Rank the two supported languages. Short utterances can otherwise be
    // mistaken for a third language and transliterated into the wrong script.
    g_autofree float *probs = g_new0(float,whisper_lang_max_id()+1);
    int threads = d->params.n_threads;
    if (whisper_pcm_to_mel(d->ctx,(float *)d->samples->data,d->samples->len,threads) ||
        whisper_lang_auto_detect(d->ctx,0,threads,probs) < 0) return false;
    d->params.language = probs[whisper_lang_id("ru")] > probs[whisper_lang_id("en")] ? "ru" : "en";
    return true;
}

static bool decode(struct decoder *d) {
    if (!d->params.language && !detect_language(d)) return false;
    struct whisper_full_params p = d->params;
    int n = d->samples->len;
    // One encoder position per 20 ms. Avoid processing 30 s of padding for
    // short dictation. For long speech leave windowing to whisper_full.
    int frames = (n + 2*WHISPER_HOP_LENGTH - 1) / (2*WHISPER_HOP_LENGTH);
    p.audio_ctx = CLAMP(frames+50,512,whisper_n_audio_ctx(d->ctx));
    return whisper_full(d->ctx,p,(float *)d->samples->data,n) == 0;
}

bool decoder_feed(struct decoder *d, const int16_t *pcm, size_t count, unsigned quiet_frames) {
    guint offset = d->samples->len;
    if (count > G_MAXINT - offset) return false;
    g_array_set_size(d->samples,offset+count);
    float *dst = (float *)d->samples->data + offset;
    for (size_t i=0; i<count; ++i) dst[i] = pcm[i] / 32768.0f;

    // Overlap language detection with capture. Try decoding a short phrase
    // once during a 160 ms pause. Keep the PCM and invalidate that result
    // immediately if speech resumes before the segment ends.
    if (!quiet_frames) d->ready = false;
    if (d->samples->len < SAMPLE_RATE) return true;
    if (!d->params.language && !detect_language(d)) return false;
    if (quiet_frames == 8 && !d->attempted && d->samples->len <= 8*SAMPLE_RATE) {
        d->attempted = true;
        d->ready = decode(d);
    }
    return true;
}

bool decoder_finish(struct decoder *d, GString *text) {
    if (!d->ready && !decode(d)) return false;
    for (int i=0; i<whisper_full_n_segments(d->ctx); ++i) {
        const char *part = whisper_full_get_segment_text(d->ctx,i);
        if (!part || !g_utf8_validate(part,-1,NULL)) return false;
        g_autofree char *clean = g_strdup(part);
        if (!*g_strstrip(clean)) continue;
        if (text->len) g_string_append_c(text,' ');
        g_string_append(text,clean);
    }
    return true;
}
