/* dna_check: independent checker for a DNA code file (one word per line, letters ACGT).
   usage: dna_check FILE d w [rc]
   Checks: all words have equal length n, exactly w letters in {C,G}, all words distinct,
   pairwise Hamming distance >= d, and with "rc": d(x, rc(y)) >= d for all x, y including x = y. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char comp(char c) { return c == 'A' ? 'T' : c == 'T' ? 'A' : c == 'C' ? 'G' : 'C'; }

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: dna_check FILE d w [rc]\n"); return 2; }
    int d = atoi(argv[2]), w = atoi(argv[3]), rc = argc > 4 && !strcmp(argv[4], "rc");
    FILE *f = fopen(argv[1], "r"); if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    int cap = 1024, m = 0, n = -1; char **x = malloc(sizeof(char *) * cap); char buf[256];
    while (fscanf(f, "%255s", buf) == 1) {
        int L = (int)strlen(buf);
        if (n < 0) n = L; else if (L != n) { printf("FAIL: word %d has length %d, expected %d\n", m + 1, L, n); return 1; }
        int gc = 0;
        for (int i = 0; i < L; i++) {
            if (!strchr("ACGT", buf[i])) { printf("FAIL: word %d has letter %c\n", m + 1, buf[i]); return 1; }
            gc += buf[i] == 'C' || buf[i] == 'G';
        }
        if (gc != w) { printf("FAIL: word %d has GC-content %d, expected %d\n", m + 1, gc, w); return 1; }
        if (m == cap) { cap *= 2; x = realloc(x, sizeof(char *) * cap); }
        x[m] = malloc(n + 1); strcpy(x[m], buf); m++;
    }
    fclose(f);
    char **r = malloc(sizeof(char *) * m);
    for (int i = 0; i < m; i++) { r[i] = malloc(n + 1); for (int p = 0; p < n; p++) r[i][p] = comp(x[i][n - 1 - p]); r[i][n] = 0; }
    int mind = n + 1;
    for (int i = 0; i < m; i++)
        for (int j = i; j < m; j++) {
            if (j > i) {
                int h = 0; for (int p = 0; p < n; p++) h += x[i][p] != x[j][p];
                if (h < mind) mind = h;
                if (h < d) { printf("FAIL: words %d and %d at distance %d\n", i + 1, j + 1, h); return 1; }
            }
            if (rc) {
                int h = 0; for (int p = 0; p < n; p++) h += x[i][p] != r[j][p];
                if (h < d) { printf("FAIL: word %d and rc(word %d) at distance %d\n", i + 1, j + 1, h); return 1; }
                if (j > i) { h = 0; for (int p = 0; p < n; p++) h += x[j][p] != r[i][p]; if (h < d) { printf("FAIL: word %d and rc(word %d) at distance %d\n", j + 1, i + 1, h); return 1; } }
            }
        }
    printf("OK: %d words, length %d, GC %d, min distance %d >= %d%s\n", m, n, w, mind, d, rc ? ", reverse-complement condition holds" : "");
    return 0;
}
