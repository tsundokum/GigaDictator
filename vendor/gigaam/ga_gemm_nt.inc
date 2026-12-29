/* gemm_nt kernels, included by ga_kernels.c once per weight type.
 * Expects B_T (weight element), B_AT(p) (scalar load), SUFFIX, and with SIMD LOAD_B(p).
 * Optional DOT_6XN: a 6-row block kernel (needs 29 vector registers). Every block shape
 * accumulates each output element in one chain in the same order, so mixing them never
 * changes results.
 */
#define GA_CAT_(a, b) a##_##b
#define GA_CAT(a, b) GA_CAT_(a, b)
#define FN(name) GA_CAT(name, SUFFIX)
#ifndef GA_NOINLINE
#define GA_NOINLINE __attribute__((noinline))
#endif

#if defined(VW)

/* 4 rows of A against NR rows of B: one accumulator per pair. Every output element is
 * computed the same way wherever its row sits, so results do not depend on m. */
GA_NOINLINE static void FN(dot_4xn)(const float *const *rows, const B_T *b, int ldb, int k,
                                    float *out)
{
    const float *a0 = rows[0], *a1 = rows[1], *a2 = rows[2], *a3 = rows[3];
    int p = 0;
    COLS(DECLARE_4)
    for (; p + VW <= k; p += VW) {
        vf x0 = vf_load(a0 + p), x1 = vf_load(a1 + p);
        vf x2 = vf_load(a2 + p), x3 = vf_load(a3 + p);
        COLS(STEP_4)
    }
    COLS(FINISH_4)
    for (; p < k; p++)
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < NR; j++)
                out[i * NR + j] += rows[i][p] * B_AT(b + (long)j * ldb + p);
}

#if defined(DOT_6XN)
/* 6 rows of A against NR rows of B; row-major steps keep one A vector live. */
GA_NOINLINE static void FN(dot_6xn)(const float *const *rows, const B_T *b, int ldb, int k,
                                    float *out)
{
    const float *a0 = rows[0], *a1 = rows[1], *a2 = rows[2];
    const float *a3 = rows[3], *a4 = rows[4], *a5 = rows[5];
    int p = 0;
    COLS(DECLARE_6)
    for (; p + VW <= k; p += VW) {
        COLS(LOAD_COL)
        ROW_STEP(0, a0) ROW_STEP(1, a1) ROW_STEP(2, a2)
        ROW_STEP(3, a3) ROW_STEP(4, a4) ROW_STEP(5, a5)
    }
    COLS(FINISH_6)
    for (; p < k; p++)
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < NR; j++)
                out[i * NR + j] += rows[i][p] * B_AT(b + (long)j * ldb + p);
}
#endif

#if defined(DOT_6XN)
/* 6-row blocks to use for m rows, the rest in (padded) 4-row blocks. Cost per block
 * measured ~4:3 (6-row : 4-row), so e.g. m=8 -> 4+4, m=16 -> 6+6+4. */
static int FN(six_blocks)(int m)
{
    int best = 0, best_cost = 3 * ((m + 3) / 4);
    for (int six = 1; six <= m / 6; six++) {
        int cost = 4 * six + 3 * ((m - 6 * six + 3) / 4);
        if (cost < best_cost) {
            best = six;
            best_cost = cost;
        }
    }
    return best;
}
#endif

static float FN(dot_1x1)(const float *a, const B_T *b, int k)
{
    vf s0 = vf_zero(), s1 = vf_zero(), s2 = vf_zero(), s3 = vf_zero();
    vf s4 = vf_zero(), s5 = vf_zero(), s6 = vf_zero(), s7 = vf_zero();
    float sum;
    int p = 0;
    for (; p + 8 * VW <= k; p += 8 * VW) {
        s0 = vf_fma(s0, vf_load(a + p), LOAD_B(b + p));
        s1 = vf_fma(s1, vf_load(a + p + VW), LOAD_B(b + p + VW));
        s2 = vf_fma(s2, vf_load(a + p + 2 * VW), LOAD_B(b + p + 2 * VW));
        s3 = vf_fma(s3, vf_load(a + p + 3 * VW), LOAD_B(b + p + 3 * VW));
        s4 = vf_fma(s4, vf_load(a + p + 4 * VW), LOAD_B(b + p + 4 * VW));
        s5 = vf_fma(s5, vf_load(a + p + 5 * VW), LOAD_B(b + p + 5 * VW));
        s6 = vf_fma(s6, vf_load(a + p + 6 * VW), LOAD_B(b + p + 6 * VW));
        s7 = vf_fma(s7, vf_load(a + p + 7 * VW), LOAD_B(b + p + 7 * VW));
    }
    for (; p + VW <= k; p += VW)
        s0 = vf_fma(s0, vf_load(a + p), LOAD_B(b + p));
    sum = vf_sum(vf_add(vf_add(vf_add(s0, s1), vf_add(s2, s3)),
                        vf_add(vf_add(s4, s5), vf_add(s6, s7))));
    for (; p < k; p++)
        sum += a[p] * B_AT(b + p);
    return sum;
}

/* All rows of A against the NR rows of B at `rows`, written to c[:, 0:NR]. */
static void FN(row_block)(int m, int k, float alpha, const float *a, int lda,
                          const B_T *rows, int ldb, float beta, float *c, int ldc)
{
    float block[6 * NR];
    int i = 0;
#if defined(DOT_6XN)
    for (int six = FN(six_blocks)(m); six > 0; six--, i += 6) {
        const float *a_rows[6];
        for (int r = 0; r < 6; r++)
            a_rows[r] = a + (long)(i + r) * lda;
        FN(dot_6xn)(a_rows, rows, ldb, k, block);
        for (int r = 0; r < 6; r++)
            for (int s = 0; s < NR; s++)
                store(&c[(long)(i + r) * ldc + s], block[r * NR + s], alpha, beta);
    }
#endif
    for (; i < m; i += 4) {
        int live = m - i < 4 ? m - i : 4;
        const float *a_rows[4];
        for (int r = 0; r < 4; r++)
            a_rows[r] = a + (long)(i + (r < live ? r : live - 1)) * lda;
        FN(dot_4xn)(a_rows, rows, ldb, k, block);
        for (int r = 0; r < live; r++)
            for (int s = 0; s < NR; s++)
                store(&c[(long)(i + r) * ldc + s], block[r * NR + s], alpha, beta);
    }
}

/* B (the weights) is walked once, NR rows at a time; A stays in cache. */
static void FN(gemm_nt)(int m, int n, int k, float alpha, const float *a, int lda,
                        const B_T *b, int ldb, float beta, float *c, int ldc)
{
    int j = 0;
    for (; j + NR <= n; j += NR) {
        const B_T *rows = b + (long)j * ldb;
        FN(row_block)(m, k, alpha, a, lda, rows, ldb, beta, c + j, ldc);
    }
    for (; j < n; j++)
        for (int i = 0; i < m; i++)
            store(&c[(long)i * ldc + j],
                  FN(dot_1x1)(a + (long)i * lda, b + (long)j * ldb, k), alpha, beta);
}

#else

static float FN(dot_scalar)(const float *a, const B_T *b, int k)
{
    float acc[8] = {0};
    float sum = 0.0f;
    int p = 0;
    for (; p + 8 <= k; p += 8)
        for (int u = 0; u < 8; u++)
            acc[u] += a[p + u] * B_AT(b + p + u);
    for (; p < k; p++)
        sum += a[p] * B_AT(b + p);
    for (int u = 0; u < 8; u++)
        sum += acc[u];
    return sum;
}

static void FN(gemm_nt)(int m, int n, int k, float alpha, const float *a, int lda,
                        const B_T *b, int ldb, float beta, float *c, int ldc)
{
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
            store(&c[(long)i * ldc + j],
                  FN(dot_scalar)(a + (long)i * lda, b + (long)j * ldb, k), alpha, beta);
}

#endif

#undef FN
#undef GA_CAT
#undef GA_CAT_
#undef B_T
#undef B_AT
#undef SUFFIX
#ifdef DOT_6XN
#undef DOT_6XN
#endif
#ifdef LOAD_B
#undef LOAD_B
#endif
