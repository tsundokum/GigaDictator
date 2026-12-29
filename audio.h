#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SAMPLE_RATE 16000
#define MIN_SAMPLES (SAMPLE_RATE * 150 / 1000)
struct detector {
    size_t scanned;
    int quietest, sustained, previous, before_previous;
};
bool detect(struct detector *state, const int16_t *samples, size_t count);
