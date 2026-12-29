#pragma once
#include <stdint.h>
#include <stdlib.h>

// Reproducible low-level microphone noise at 16 kHz.
static void gap(int16_t samples[48000], int noisy) {
    srand(42);
    for (int i=0; i<48000; ++i) samples[i] = noisy ? rand()%65-32 : 0;
}
