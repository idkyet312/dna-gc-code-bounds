/* dna_clique: DNA codes with constant GC-content as unions of orbits, chosen by clique search.
   Group G acts on positions by affine maps i -> a*i + b (mod n), a in the cyclic subgroup <A>
   of units mod n, b in Z_n; optionally times the complement map (A<->T, C<->G everywhere).
   All of G preserves GC-content and Hamming distance.

   Phase 1: sample random words; keep the orbits whose words are pairwise at distance >= d
            (and, with -rc, d(x, rc(y)) >= d inside the orbit). Orbits are stored by a
            canonical representative (smallest encoding in the orbit).
   Phase 2: compatibility graph on the kept orbits (all cross distances >= d, plus the rc
            condition with -rc).
   Phase 3: maximum-weight clique (weight = orbit size) by randomised greedy with
            perturbation, all threads; best code is written and printed.

   usage: dna_orbit_clique -n N -d D [-w W] [-rc] [-a A] [-comp] [-samp SEC] [-maxorb M] [-time SEC] [-seed S] [-out DIR]
   Word encoding: hi bit = C or G, lo bit: A=00 T=01 C=10 G=11 (hi,lo). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#ifdef _MSC_VER
#include <intrin.h>
static __inline int pc(unsigned x) { return (int)__popcnt(x); }
#else
static inline int pc(unsigned x) { return __builtin_popcount(x); }
#define __popcnt64 __builtin_popcountll
#endif
typedef unsigned int u32; typedef unsigned long long u64;

static int N, D, W, RC, COMP, MULT = 1, G, NP, STEP = 1, NLT = 1; static int LT[8] = {0}; /* NP = number of position maps */
static u32 FULL;
static int perm[1024][32];

static u64 rng(u64 *s) { u64 x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }
static int rnd(u64 *s, int n) { return (int)(rng(s) % (u64)n); }
static inline int dist(u32 h1, u32 l1, u32 h2, u32 l2) { return pc((h1 ^ h2) | (l1 ^ l2)); }
static inline u32 apply(u32 x, int p) { u32 r = 0; for (int i = 0; i < N; i++) if (x >> i & 1) r |= 1u << perm[p][i]; return r; }
static inline u32 rev(u32 x) { u32 r = 0; for (int i = 0; i < N; i++) if (x >> i & 1) r |= 1u << (N - 1 - i); return r; }

/* images of (h,l) under all of G; returns count G (with repeats if stabiliser nontrivial) */
static void images(u32 h, u32 l, u32 *oh, u32 *ol)
{
    int k = 0;
    for (int p = 0; p < NP; p++) {
        u32 ph = apply(h, p), plw = apply(l, p);
        for (int t = 0; t < NLT; t++) {
            u32 hh = ph, ll = plw; int c = LT[t];
            if (c & 1) ll ^= ~hh & FULL;   /* A<->T */
            if (c & 2) ll ^= hh;           /* C<->G */
            if (c & 4) hh ^= FULL;         /* A<->C, T<->G (needs w = n/2) */
            oh[k] = hh; ol[k] = ll; k++;
        }
    }
}

typedef struct { u32 h, l; int size; } Orb;

/* check orbit: distinct images pairwise >= D (via d(x, g x)), rc condition; return orbit size or 0 */
static int orbit_ok(u32 h, u32 l, u32 *ch, u32 *cl)
{
    u32 oh[2048], ol[2048];
    images(h, l, oh, ol);
    int size = 0; u64 best = ~0ULL;
    /* distinct images: count those different from earlier ones (G small enough for O(G^2)? use d(x,gx)) */
    int same = 0;
    for (int g = 0; g < G; g++) {
        int dd = dist(h, l, oh[g], ol[g]);
        if (dd == 0) { same++; }
        else if (dd < D) return 0;
        u64 key = ((u64)oh[g] << 32) | ol[g]; if (key < best) best = key;
    }
    size = G / same;
    if (RC) {
        u32 rh = rev(h), rl = rev(l ^ FULL), rh2[2048], rl2[2048];
        images(rh, rl, rh2, rl2);
        for (int g = 0; g < G; g++) if (dist(h, l, rh2[g], rl2[g]) < D) return 0;
    }
    *ch = (u32)(best >> 32); *cl = (u32)best;
    return size;
}

static int compatible(const Orb *a, const Orb *b)
{
    u32 oh[2048], ol[2048];
    images(b->h, b->l, oh, ol);
    for (int g = 0; g < G; g++) if (dist(a->h, a->l, oh[g], ol[g]) < D) return 0;
    if (RC) {
        images(rev(b->h), rev(b->l ^ FULL), oh, ol);
        for (int g = 0; g < G; g++) if (dist(a->h, a->l, oh[g], ol[g]) < D) return 0;
    }
    return 1;
}

/* number of group elements g with 0 < d(x, g x) < D, plus rc violations */
static int orbit_viol(u32 h, u32 l)
{
    u32 oh[2048], ol[2048]; int v = 0;
    images(h, l, oh, ol);
    for (int g = 0; g < G; g++) { int dd = dist(h, l, oh[g], ol[g]); if (dd > 0 && dd < D) v++; }
    if (RC) { images(rev(h), rev(l ^ FULL), oh, ol); for (int g = 0; g < G; g++) if (dist(h, l, oh[g], ol[g]) < D) v++; }
    return v;
}
static int LS = 0;
static void ls_move(u64 *s, u32 *h, u32 *l)
{
    if (rnd(s, 2)) { *l ^= 1u << rnd(s, N); }
    else { int p, q; do p = rnd(s, N); while (!(*h >> p & 1)); do q = rnd(s, N); while (*h >> q & 1); *h ^= (1u << p) | (1u << q); if (rnd(s, 2)) *l ^= 1u << p; if (rnd(s, 2)) *l ^= 1u << q; }
}

/* precomputed images: IH/IL[i*GI + g] for orbit i (g < G), then rc images (g < G) if RC */
static u32 *IH, *IL; static int GI;
static int compatible_pre(const Orb *a, int b)
{
    const u32 *bh = IH + (size_t)b * GI, *bl = IL + (size_t)b * GI;
    for (int g = 0; g < GI; g++) if (pc((a->h ^ bh[g]) | (a->l ^ bl[g])) < D) return 0;
    return 1;
}

/* hash set of u64 keys */
static u64 *hs; static u64 hcap;
static int hs_insert(u64 key)
{
    u64 i = (key * 0x9E3779B97F4A7C15ULL) & (hcap - 1);
    while (hs[i]) { if (hs[i] == key) return 0; i = (i + 1) & (hcap - 1); }
    hs[i] = key; return 1;
}

int main(int argc, char **argv)
{
    double samp = 30, tl = 60; int maxorb = 4000; u64 seed = 12345; const char *out = ".";
    W = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n")) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-d")) D = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-w")) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-rc")) RC = 1;
        else if (!strcmp(argv[i], "-a")) MULT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-comp")) { COMP = 1; NLT = 2; LT[0] = 0; LT[1] = 3; }
        else if (!strcmp(argv[i], "-lt")) { NLT = 0; char *s = argv[++i]; while (*s) { if (*s >= 48 && *s <= 55) LT[NLT++] = *s - 48; s++; } }
        else if (!strcmp(argv[i], "-step")) STEP = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-samp")) samp = atof(argv[++i]);
        else if (!strcmp(argv[i], "-maxorb")) maxorb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-time")) tl = atof(argv[++i]);
        else if (!strcmp(argv[i], "-seed")) seed = strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "-out")) out = argv[++i];
        else if (!strcmp(argv[i], "-ls")) LS = atoi(argv[++i]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    if (W < 0) W = N / 2;
    if (N < 3 || N > 31 || D < 1) { fprintf(stderr, "usage: dna_orbit_clique -n N -d D [-w W] [-rc] [-a A] [-comp] [-samp SEC] [-maxorb M] [-time SEC] [-seed S] [-out DIR]\n"); return 1; }
    FULL = (1u << N) - 1;
    /* multiplier subgroup <MULT> mod N */
    int mults[64], nm = 0, a = 1;
    do { mults[nm++] = a; a = (a * MULT) % N; } while (a != 1 && nm < 64);
    if (a != 1) { fprintf(stderr, "multiplier %d is not a unit mod %d\n", MULT, N); return 1; }
    NP = 0;
    for (int m = 0; m < nm; m++) for (int b = 0; b < N; b += STEP) { for (int i = 0; i < N; i++) perm[NP][i] = (mults[m] * i + b) % N; NP++; }
    G = NP * NLT;
    for (int t = 0; t < NLT; t++) if ((LT[t] & 4) && 2 * W != N) { fprintf(stderr, "letter map %d needs w = n/2\n", LT[t]); return 1; }
    printf("%s(%d,%d,%d): group of order %d (multipliers <%d> of order %d, shifts step %d, %d letter maps)\n", RC ? "A4GC,RC" : "A4GC", N, D, W, G, MULT, nm, STEP, NLT);
    fflush(stdout);

    /* phase 1: sampling */
    hcap = 1; while (hcap < (u64)maxorb * 4) hcap <<= 1; hs = calloc(hcap, sizeof(u64));
    Orb *orbs = malloc(sizeof(Orb) * maxorb); int no = 0; long long tried = 0;
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        u64 rs = seed * 0x9E3779B97F4A7C15ULL + (omp_get_thread_num() + 1) * 0xBF58476D1CE4E5B9ULL; for (int i = 0; i < 8; i++) rng(&rs);
        long long my = 0;
        while (omp_get_wtime() - t0 < samp && no < maxorb) {
            for (int rep = 0; rep < 256; rep++) {
                u32 h = 0; int k = 0; while (k < W) { int p = rnd(&rs, N); if (!(h >> p & 1)) { h |= 1u << p; k++; } }
                u32 l = (u32)rng(&rs) & FULL, ch, cl;
                if (LS) { int v = orbit_viol(h, l); for (int st = 0; st < LS && v > 0; st++) { u32 h2 = h, l2 = l; ls_move(&rs, &h2, &l2); int v2 = orbit_viol(h2, l2); if (v2 <= v) { h = h2; l = l2; v = v2; } } if (v > 0) { my++; continue; } }
                int sz = orbit_ok(h, l, &ch, &cl); my++;
                if (sz) {
                    u64 key = ((u64)ch << 32) | cl | (1ULL << 63);
                    #pragma omp critical(ins)
                    { if (no < maxorb && hs_insert(key)) { orbs[no].h = ch; orbs[no].l = cl; orbs[no].size = sz; no++; } }
                }
            }
        }
        #pragma omp atomic
        tried += my;
    }
    printf("phase 1: %lld words sampled in %.1f s, %d good orbits kept\n", tried, omp_get_wtime() - t0, no);
    fflush(stdout);
    if (no == 0) { printf("no good orbit found\n"); return 0; }

    /* phase 2: compatibility graph as bitsets */
    int words = (no + 63) / 64;
    u64 *adj = calloc((size_t)no * words, sizeof(u64));
    GI = G * (RC ? 2 : 1); IH = malloc(sizeof(u32) * (size_t)no * GI); IL = malloc(sizeof(u32) * (size_t)no * GI);
    for (int q = 0; q < no; q++) { images(orbs[q].h, orbs[q].l, IH + (size_t)q * GI, IL + (size_t)q * GI); if (RC) images(rev(orbs[q].h), rev(orbs[q].l ^ FULL), IH + (size_t)q * GI + G, IL + (size_t)q * GI + G); }
    double t1 = omp_get_wtime();
    int i;
    #pragma omp parallel for schedule(dynamic, 16)
    for (i = 0; i < no; i++)
        for (int j = i + 1; j < no; j++)
            if (compatible_pre(&orbs[i], j)) {
                #pragma omp critical(adj)
                { adj[(size_t)i * words + j / 64] |= 1ULL << (j % 64); adj[(size_t)j * words + i / 64] |= 1ULL << (i % 64); }
            }
    long long edges = 0; for (size_t q = 0; q < (size_t)no * words; q++) edges += __popcnt64(adj[q]);
    printf("phase 2: graph built in %.1f s, %lld edges (density %.4f)\n", omp_get_wtime() - t1, edges / 2, no > 1 ? (double)edges / ((double)no * (no - 1)) : 0);
    fflush(stdout);

    /* phase 3: randomised greedy max-weight clique with perturbation */
    int bestw = 0; int *bestset = malloc(sizeof(int) * no); int bestn = 0;
    double t2 = omp_get_wtime();
    #pragma omp parallel
    {
        u64 rs = seed ^ (0xA5A5A5A5ULL * (omp_get_thread_num() + 7)); for (int i = 0; i < 8; i++) rng(&rs);
        u64 *cand = malloc(sizeof(u64) * words); int *cl = malloc(sizeof(int) * no), *keep = malloc(sizeof(int) * no);
        int ncl = 0;
        while (omp_get_wtime() - t2 < tl) {
            /* perturb: keep a random part of the current clique */
            int nk = 0; for (int i = 0; i < ncl; i++) if (rnd(&rs, 4)) keep[nk++] = cl[i];
            ncl = 0;
            for (int i = 0; i < words; i++) cand[i] = ~0ULL;
            if (no % 64) cand[words - 1] = (1ULL << (no % 64)) - 1;
            for (int i = 0; i < nk; i++) { int v = keep[i]; cl[ncl++] = v; for (int x = 0; x < words; x++) cand[x] &= adj[(size_t)v * words + x]; }
            /* greedy: repeatedly pick the candidate with most candidate-neighbours among a random sample */
            for (;;) {
                int any = 0; for (int x = 0; x < words; x++) if (cand[x]) { any = 1; break; }
                if (!any) break;
                int bv = -1, bs = -1;
                for (int s = 0; s < 8; s++) {
                    int v; do v = rnd(&rs, no); while (!(cand[v / 64] >> (v % 64) & 1));
                    int sc = 0; for (int x = 0; x < words; x++) sc += (int)__popcnt64(cand[x] & adj[(size_t)v * words + x]);
                    sc = sc * 4 + orbs[v].size;
                    if (sc > bs) { bs = sc; bv = v; }
                }
                cl[ncl++] = bv; for (int x = 0; x < words; x++) cand[x] &= adj[(size_t)bv * words + x];
            }
            int wsum = 0; for (int i = 0; i < ncl; i++) wsum += orbs[cl[i]].size;
            if (wsum > bestw) {
                #pragma omp critical(best)
                {
                    if (wsum > bestw) {
                        bestw = wsum; bestn = ncl; memcpy(bestset, cl, sizeof(int) * ncl);
                        printf("[%7.1f s] code with %d words (%d orbits)\n", omp_get_wtime() - t2, wsum, ncl); fflush(stdout);
                    }
                }
            }
        }
    }
    /* write best */
    char fn[512]; sprintf(fn, "%s/%s_n%d_d%d_w%d_M%d.txt", out, RC ? "GCRC" : "GC", N, D, W, bestw);
    FILE *f = fopen(fn, "w"); const char L[4] = {'A', 'T', 'C', 'G'};
    u64 *seen = calloc(1 << 20, sizeof(u64)); /* dedupe images of non-regular orbits */
    for (int i = 0; i < bestn; i++) {
        u32 oh[2048], ol[2048]; images(orbs[bestset[i]].h, orbs[bestset[i]].l, oh, ol);
        for (int g = 0; g < G; g++) {
            int dup = 0; for (int e = 0; e < g; e++) if (oh[e] == oh[g] && ol[e] == ol[g]) { dup = 1; break; }
            if (dup) continue;
            for (int p = 0; p < N; p++) fputc(L[((oh[g] >> p & 1) << 1) | (ol[g] >> p & 1)], f);
            fputc('\n', f);
        }
    }
    fclose(f);
    printf("best: %d words, written to %s\n", bestw, fn);
    return 0;
}
