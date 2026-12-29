#include "gap.h"
#include <stdio.h>

int main(void) {
    int16_t samples[48000];
    gap(samples, 1);
    return fwrite(samples, sizeof samples, 1, stdout) != 1;
}
