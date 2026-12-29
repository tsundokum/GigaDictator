/* Fork-join worker pool for splitting one stream's work. */
#ifndef GA_POOL_H
#define GA_POOL_H

typedef struct ga_pool ga_pool;

/* One share of a task; parts may get no work. */
typedef void (*ga_pool_fn)(void *arg, int part, int parts);

/* threads includes the caller; NULL when threads <= 1 or on failure. */
ga_pool *ga_pool_new(int threads);
void ga_pool_free(ga_pool *pool);
/* Threads including the caller (1 for a NULL pool). */
int ga_pool_size(const ga_pool *pool);
/* fn(arg, part, size) for every part, the caller doing part 0; NULL pool runs it inline. */
void ga_pool_run(ga_pool *pool, ga_pool_fn fn, void *arg);

#endif
