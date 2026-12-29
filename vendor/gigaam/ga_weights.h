/* .gigaam tensor container. */
#ifndef GA_WEIGHTS_H
#define GA_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

typedef struct ga_entry {
    char name[96];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t nbytes;
} ga_entry;

typedef struct ga_weights {
    void *map;
    size_t size;
    int mapped; /* map came from mmap (else caller-owned memory) */
    uint32_t count;
    const ga_entry *entries;
    void **owned;
    size_t n_owned;
    char err[256];
} ga_weights;

int ga_weights_open(ga_weights *w, const char *path);
/* Caller-owned file bytes; must stay valid until ga_weights_close. */
int ga_weights_open_memory(ga_weights *w, const void *data, size_t size);
void ga_weights_close(ga_weights *w);
int ga_weights_failed(const ga_weights *w);
void ga_weights_fail(ga_weights *w, const char *fmt, ...);

/* Zeroed memory released by ga_weights_close. */
void *ga_weights_alloc(ga_weights *w, size_t bytes);

const ga_entry *ga_weights_find(const ga_weights *w, const char *name);

/* Float tensor of shape [rows, cols] (cols == 0: [rows]); f16 is widened. */
const float *ga_weights_mat(ga_weights *w, int rows, int cols, const char *fmt, ...);
/* f16 tensor [rows, cols] read in place from the file; NULL if stored as f32. */
const uint16_t *ga_weights_mat_f16(ga_weights *w, int rows, int cols, const char *fmt, ...);
/* int8 tensor [rows, cols] read in place; NULL if stored otherwise. */
const int8_t *ga_weights_mat_i8(ga_weights *w, int rows, int cols, const char *fmt, ...);
/* Float tensor of any shape with exactly `count` elements. */
const float *ga_weights_flat(ga_weights *w, size_t count, const char *fmt, ...);
const int32_t *ga_weights_i32(ga_weights *w, const char *name, int *count);
const uint8_t *ga_weights_u8(ga_weights *w, const char *name, size_t *count);

#endif
