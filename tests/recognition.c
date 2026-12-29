#include "gap.h"
#include "speech.h"
#include <glib.h>
#include <string.h>
#include <stdio.h>

int main(int argc, char **argv) {
    g_assert_cmpint(argc, ==, 2);
    gint64 start = g_get_monotonic_time();
    struct speech *s = speech_open(argv[1], 6);
    if (!s) return 1;
    printf("Model check + warm-up %.0f ms\n", (g_get_monotonic_time()-start)/1000.);
    const char *names[] = {"ru", "en", "ru"};
    const char *answers[] = {"Сегодня хорошая погода.", "Hello world.", "Сегодня хорошая погода."};
    // Artificial long silence is skipped by the recognizer.
    for (int i = 0; i < 3; ++i) {
        g_autofree char *name = g_strdup_printf("tests/fixtures/%s.pcm", names[i]);
        g_autofree char *data = NULL;
        gsize n;
        g_assert_true(g_file_get_contents(name, &data, &n, NULL));
        speech_reset(s);
        start = g_get_monotonic_time();
        // Deliberately use uneven packet boundaries and a long quiet lead-in.
        int16_t zero[16000] = {0};
        if (i == 2) for (int j = 0; j < 31; j++)
            g_assert_true(speech_feed(s, zero, 16000));
        for (size_t j = 0; j < n/2; j += 431)
            g_assert_true(speech_feed(s, (int16_t *)data+j, MIN(n/2-j,431)));
        const char *actual = speech_finish(s);
        g_assert_cmpstr(actual, ==, answers[i]);
        double seconds = (i == 2 ? 31 : 0) + n/32000.;
        printf("%s: exact phrase, %.2fs input including silence, %.1fx real time\n", names[i], seconds,
               seconds*1e6/(g_get_monotonic_time()-start));
    }
    g_autofree char *ru = NULL;
    gsize size;
    g_assert_true(g_file_get_contents("tests/fixtures/ru.pcm", &ru, &size, NULL));
    int16_t silence[16000] = {0};
    speech_reset(s);
    g_assert_true(speech_feed(s,(int16_t *)ru,size/2));
    for (int i = 0; i < 29; ++i) g_assert_true(speech_feed(s,silence,16000));
    g_assert_true(speech_feed(s,(int16_t *)ru,size/2));
    const char *both = speech_finish(s);
    g_assert_cmpstr(both, ==, "Сегодня хорошая погода. Сегодня хорошая погода.");
    for (int noisy = 0; noisy <= 1; ++noisy) {
        int16_t samples[48000];
        gap(samples, noisy);
        speech_reset(s);
        g_assert_true(speech_feed(s,(int16_t *)ru,size/2));
        for (size_t off = 0; off < 48000; off += 431)
            g_assert_true(speech_feed(s,samples+off,MIN(48000-off,431)));
        g_assert_true(speech_feed(s,(int16_t *)ru,size/2));
        g_assert_cmpstr(speech_finish(s), ==, "Сегодня хорошая погода. Сегодня хорошая погода.");
    }
    // S23. The same six seconds used in the paced X11 benchmark.
    int16_t phrase[2*16000] = {0};
    g_assert_cmpuint(size, <=, sizeof phrase);
    memcpy(phrase,ru,size);
    speech_reset(s);
    for (int i=0; i<3; ++i)
        g_assert_true(speech_feed(s,phrase,G_N_ELEMENTS(phrase)));
    g_assert_cmpstr(speech_finish(s), ==, "Сегодня хорошая погода. Сегодня хорошая погода. Сегодня хорошая погода.");
    // S24. Extend the silence between the second and third words at 1 s.
    g_assert_cmpuint(size, >, 32000);
    speech_reset(s);
    g_assert_true(speech_feed(s,(int16_t *)ru,16000));
    g_assert_true(speech_feed(s,silence,3840));
    g_assert_true(speech_feed(s,(int16_t *)ru+16000,size/2-16000));
    const char *resumed = speech_finish(s);
    g_assert_cmpstr(resumed, ==, "Сегодня хорошая погода.");
    speech_close(s);
}
