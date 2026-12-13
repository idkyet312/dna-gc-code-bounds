/* dna_extend: exhaustive search for words that can be added to a DNA code with constant GC-content.
   For every word x of length n with exactly w letters in {C,G}, test d(x, c) >= d for all codewords c
   (and with "rc": d(x, rc(c)) >= d, d(rc(x), c)... i.e. d(x, rc(c)) >= d for all c and d(x, rc(x)) >= d).
   Prints the number of addable words and the first few.
   usage: dna_extend FILE d w [rc]          (n <= 24) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#ifdef _MSC_VER
#include <intrin.h>
static __inline int pc(unsigned x) { return (int)__popcnt(x); }
#else
static inline int pc(unsigned x) { return __builtin_popcount(x); }
#endif
typedef unsigned int u32;
static int N;
static u32 rev(u32 x) { u32 r = 0; for (int i = 0; i < N; i++) if (x >> i & 1) r |= 1u << (N - 1 - i); return r; }

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: dna_extend FILE d w [rc]\n"); return 2; }
    int D = atoi(argv[2]), W = atoi(argv[3]), RC = argc > 4 && !strcmp(argv[4], "rc");
    FILE *f = fopen(argv[1], "r"); if (!f) return 2;
    u32 H[8192], L[8192]; int m = 0; char buf[64];
    while (fscanf(f, "%63s", buf) == 1) {
        N = (int)strlen(buf); u32 h = 0, l = 0;
        for (int p = 0; p < N; p++) { char c = buf[p]; int v = c == 'A' ? 0 : c == 'T' ? 1 : c == 'C' ? 2 : 3; h |= (u32)(v >> 1) << p; l |= (u32)(v & 1) << p; }
        H[m] = h; L[m] = l; m++;
        if (RC) { H[m] = rev(h); L[m] = rev(l ^ ((1u << N) - 1)); m++; }   /* x must also avoid rc(c) */
    }
    fclose(f);
    u32 FULL = (1u << N) - 1;
    /* list of GC patterns */
    int np = 0; u32 *pat = malloc(sizeof(u32) * 3000000);
    for (u32 h = 0; h <= FULL; h++) if (pc(h) == W) pat[np++] = h;
    printf("%d codewords%s, n = %d, %d GC patterns, testing %.3g words\n", RC ? m / 2 : m, RC ? " (plus rc images)" : "", N, np, (double)np * (FULL + 1.0));
    fflush(stdout);
    long long found = 0; double t0 = omp_get_wtime();
    int i;
    #pragma omp parallel for schedule(dynamic, 64) reduction(+:found)
    for (i = 0; i < np; i++) {
        u32 h = pat[i]; int a[8192]; u32 mask[8192];
        int ok = 1;
        for (int j = 0; j < m; j++) { a[j] = pc(h ^ H[j]); mask[j] = ~(h ^ H[j]) & FULL; if (a[j] < D && N - a[j] + a[j] < D) ok = 0; }
        if (!ok) continue;
        for (u32 l = 0; l <= FULL; l++) {
            int j;
            for (j = 0; j < m; j++) if (a[j] + pc((l ^ L[j]) & mask[j]) < D) break;
            if (j < m) continue;
            if (RC) { u32 rh = rev(h), rl = rev(l ^ FULL); if (pc((h ^ rh) | (l ^ rl)) < D) continue; }
            found++;
            #pragma omp critical
            {
                if (found <= 5) {
                    const char Lt[4] = {'A', 'T', 'C', 'G'}; char s[40];
                    for (int p = 0; p < N; p++) s[p] = Lt[((h >> p & 1) << 1) | (l >> p & 1)]; s[N] = 0;
                    printf("addable: %s\n", s); fflush(stdout);
                }
            }
        }
    }
    printf("%lld addable words (%.1f s)\n", found, omp_get_wtime() - t0);
    return 0;
}
