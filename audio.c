#include "audio.h"
#include <glib.h>

/* Look for 60 ms of sustained sound above the quiet background. Subtract the
 * mean of each 20 ms frame so microphone DC offset does not count as sound. */
bool detect(struct detector *s, const int16_t *samples, size_t count) {
    if (count < MIN_SAMPLES) return false;
    const int frame = SAMPLE_RATE / 50;
    const int min_power = 24 * 24, max_power = 160 * 160;
    if (!s->scanned) s->quietest = max_power;
    for (size_t end = s->scanned + frame; end <= count; end += frame) {
        int64_t sum = 0, squares = 0;
        for (size_t i = end - frame; i < end; i++) {
            int sample = samples[i];
            sum += sample;
            squares += sample * sample;
        }
        int power = (squares - sum * sum / frame) / frame;
        s->scanned = end;
        if (end >= 3 * (size_t)frame) {
            s->quietest = MIN(s->quietest, MAX(power, MAX(s->previous, s->before_previous)));
            s->sustained = MAX(s->sustained, MIN(power, MIN(s->previous, s->before_previous)));
            /* Require a 6 dB rise above the quiet background. Bound the threshold
             * so a word that fills the recording can pass without a silent lead-in. */
            if (s->sustained >= CLAMP(4 * s->quietest, min_power, max_power)) return true;
        }
        s->before_previous = s->previous;
        s->previous = power;
    }
    return false;
}
