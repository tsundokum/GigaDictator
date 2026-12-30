#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SAMPLE_RATE 16000
#define MIN_SAMPLES (SAMPLE_RATE * 150 / 1000)

// Mean square power after removing the DC offset of one nonempty frame.
static inline unsigned frame_power(const int16_t *pcm, size_t n) {
    int64_t sum = 0, squares = 0;
    for (size_t i = 0; i < n; ++i) {
        int sample = pcm[i];
        sum += sample;
        squares += sample * sample;
    }
    return (squares - sum * sum / (int64_t)n) / (int64_t)n;
}

struct detector {
    size_t scanned;
    int quietest, sustained, previous, before_previous;
};
bool detect(struct detector *state, const int16_t *samples, size_t count);
