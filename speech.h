#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
struct speech;
// A NULL path selects the linked decoder's default model under XDG_DATA_HOME.
struct speech *speech_open(const char *path, int threads);
void speech_reset(struct speech *s);
bool speech_feed(struct speech *s, const int16_t *pcm, size_t count);
// The returned UTF-8 string belongs to the stream until reset.
const char *speech_finish(struct speech *s);
void speech_close(struct speech *s);
