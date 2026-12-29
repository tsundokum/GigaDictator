#pragma once
#include <glib.h>
#include <stdbool.h>
#include <stdint.h>

// Link one CPU decoder. The stream owns framing, pause detection and delivery.
struct decoder;
extern const char decoder_name[], decoder_file[], decoder_download[];
extern const char *const decoder_hashes[];
struct decoder *decoder_open(GMappedFile *weights, int threads);
void decoder_close(struct decoder *d);
void decoder_reset(struct decoder *d);
bool decoder_feed(struct decoder *d, const int16_t *pcm, size_t count, unsigned quiet_frames);
bool decoder_finish(struct decoder *d, GString *text);
