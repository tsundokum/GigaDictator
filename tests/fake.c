#include "speech.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct speech { int unused; };
static struct speech stub;
struct speech *speech_open(const char *path, int threads) {
    (void)path; (void)threads;
    return &stub;
}
void speech_reset(struct speech *s) { (void)s; }
void speech_close(struct speech *s) { (void)s; }
bool speech_feed(struct speech *s, const int16_t *pcm, size_t count) {
    (void)s; (void)pcm; (void)count;
    return true;
}
const char *speech_finish(struct speech *s) {
    (void)s;
    const char *gate = getenv("TEST_GATE");
    if (gate) {
        static char text[64];
        static int n;
        while (!access(gate,F_OK)) usleep(10000);
        // Exercise both bare transcripts and ones already ending in spaces.
        ++n;
        snprintf(text,sizeof text,"result %d%s",n,n % 2 ? "" : "  ");
        return text;
    }
    return "fake transcript";
}
