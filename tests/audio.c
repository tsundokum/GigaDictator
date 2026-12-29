#include "audio.h"
#include <assert.h>
#include <string.h>
int main(void) {
    int16_t samples[3200] = {0};
    assert(!detect(&(struct detector){0}, samples, 3200));
    samples[100] = 32000;
    assert(!detect(&(struct detector){0}, samples, 3200));
    for (int i = 0; i < 3200; ++i) samples[i] = 1000;
    assert(!detect(&(struct detector){0}, samples, 3200));
    for (int i = 0; i < 960; ++i) samples[320+i] += i%2 ? 35 : -35;
    assert(detect(&(struct detector){0}, samples, 3200));
    assert(!detect(&(struct detector){0}, samples, 2399));
    assert(detect(&(struct detector){0}, samples, 2400));
    memset(samples,0,sizeof samples);
    for (int i = 0; i < 640; ++i) samples[i] = i%2 ? 32000 : -32000;
    assert(!detect(&(struct detector){0}, samples, 3200));
}
