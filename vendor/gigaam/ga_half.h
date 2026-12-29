/* IEEE half -> float (exact). */
#ifndef GA_HALF_H
#define GA_HALF_H

#include <stdint.h>
#include <string.h>

#if defined(__FLT16_MANT_DIG__)
__extension__ typedef _Float16 ga_half;
#endif

static inline float ga_half_to_float(uint16_t h)
{
#if defined(__FLT16_MANT_DIG__)
    ga_half value;
    memcpy(&value, &h, sizeof(value));
    return (float)value;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t mantissa = h & 0x3ffu;
    uint32_t bits;
    float value;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 113;
            while (!(mantissa & 0x400u)) {
                mantissa <<= 1;
                exponent--;
            }
            bits = sign | (exponent << 23) | ((mantissa & 0x3ffu) << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    }
    memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

#endif
