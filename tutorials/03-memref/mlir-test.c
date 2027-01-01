// Test harness for the memref exercises. Build one exercise at a time:
//   ./run.sh 7
#include <math.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef EX
#error "build with -DEX=<exercise number>"
#endif

// ---------------------------------------------------------------- memref descriptors
// This is what a memref is at run time. --llvm-request-c-wrappers makes MLIR
// emit _mlir_ciface_NAME for each function NAME; it takes pointers to these.
#define CI(name) _mlir_ciface_##name
#define DESC1(T, N) \
    typedef struct { T *allocated, *aligned; int64_t offset, size[1], stride[1]; } N
#define DESC2(T, N) \
    typedef struct { T *allocated, *aligned; int64_t offset, size[2], stride[2]; } N
typedef struct { float *allocated, *aligned; int64_t offset, size[3], stride[3]; } f32_3d;
DESC1(float, f32_1d);
DESC1(int32_t, i32_1d);
DESC1(int8_t, i8_1d);
DESC2(float, f32_2d);
DESC2(int8_t, i8_2d);
#define M1(N, p, n) (&(N){(p), (p), 0, {(n)}, {1}})
#define M2(N, p, r, c) (&(N){(p), (p), 0, {(r), (c)}, {(c), 1}})
#define M3(N, p, b, r, c) (&(N){(p), (p), 0, {(b), (r), (c)}, {(r)*(c), (c), 1}})

// ---------------------------------------------------------------- allocator
// memref.alloc and memref.dealloc end up here, so leaks can be counted.
// New memory is filled with junk: alloc does not zero it.
static int live = 0, total = 0;
void* _mlir_memref_to_llvm_alloc(uint64_t size) {
    void* p = malloc(size ? size : 1);
    memset(p, 0xCD, size);
    live++;
    total++;
    return p;
}
void _mlir_memref_to_llvm_free(void* p) {
    live--;
    free(p);
}

// ---------------------------------------------------------------- checks
static int fails = 0;

static inline void checkf(const char* what, double got, double exp, double tol) {
    double lim = tol * fmax(1.0, fabs(exp));
    if (!(fabs(got - exp) <= lim)) {
        printf("FAIL %-32s got %.9g  expected %.9g\n", what, got, exp);
        fails++;
    }
}
static inline void checki(const char* what, long long got, long long exp) {
    if (got != exp) {
        printf("FAIL %-32s got %lld  expected %lld\n", what, got, exp);
        fails++;
    }
}
static inline void check_arrf(const char* what, const float* got, const float* exp, int n) {
    for (int i = 0; i < n; i++)
        if (!(fabsf(got[i] - exp[i]) <= 1e-5f * fmaxf(1, fabsf(exp[i])))) {
            printf("FAIL %s: element %d\n  got     ", what, i);
            for (int k = 0; k < n; k++) printf(" %g", got[k]);
            printf("\n  expected");
            for (int k = 0; k < n; k++) printf(" %g", exp[k]);
            printf("\n");
            fails++;
            return;
        }
}
static inline void check_arri(const char* what, const int32_t* got, const int32_t* exp, int n) {
    for (int i = 0; i < n; i++)
        if (got[i] != exp[i]) {
            printf("FAIL %s: element %d\n  got     ", what, i);
            for (int k = 0; k < n; k++) printf(" %d", got[k]);
            printf("\n  expected");
            for (int k = 0; k < n; k++) printf(" %d", exp[k]);
            printf("\n");
            fails++;
            return;
        }
}

// Stops a loop that never ends.
static void on_alarm(int sig) {
    (void)sig;
    static const char msg[] = "FAIL still running after 5 s: does the loop end?\n";
    (void)!write(1, msg, sizeof msg - 1);
    _exit(1);
}

// ---------------------------------------------------------------- Part A: 1-D
#if EX == 1
float CI(get)(f32_1d* a, size_t i);
void CI(swap)(f32_1d* a, size_t i, size_t j);
static void run(void) {
    float a[4] = {10, 20, 30, 40};
    checkf("get(a, 0)", CI(get)(M1(f32_1d, a, 4), 0), 10, 0);
    checkf("get(a, 3)", CI(get)(M1(f32_1d, a, 4), 3), 40, 0);
    CI(swap)(M1(f32_1d, a, 4), 0, 2);
    check_arrf("swap(a, 0, 2)", a, (float[]){30, 20, 10, 40}, 4);
    CI(swap)(M1(f32_1d, a, 4), 1, 1);
    check_arrf("swap(a, 1, 1)", a, (float[]){30, 20, 10, 40}, 4);
}
#elif EX == 2
void CI(fill)(f32_1d* a, float v);
void CI(iota)(i32_1d* a);
static void run(void) {
    float a[6] = {1, 2, 3, 4, 5, 99};
    CI(fill)(M1(f32_1d, a, 5), 7);
    check_arrf("fill(a, 7), then a guard value", a, (float[]){7, 7, 7, 7, 7, 99}, 6);
    int32_t b[5] = {-1, -1, -1, -1, 99};
    CI(iota)(M1(i32_1d, b, 4));
    check_arri("iota(b), then a guard value", b, (int32_t[]){0, 1, 2, 3, 99}, 5);
}
#elif EX == 3
float CI(sum_f32)(f32_1d* a);
float CI(sum_memory)(f32_1d* a);
float CI(sum_vectorized_addf)(f32_1d* a);
static void run(void) {
    float a[5] = {1, 2.5f, -4, 8, 1000};
    checkf("sum_f32 n=0", CI(sum_f32)(M1(f32_1d, a, 0)), 0, 0);
    checkf("sum_f32 n=1", CI(sum_f32)(M1(f32_1d, a, 1)), 1, 0);
    checkf("sum_f32 n=4", CI(sum_f32)(M1(f32_1d, a, 4)), 7.5, 0);
    checkf("sum_memory n=0", CI(sum_memory)(M1(f32_1d, a, 0)), 0, 0);
    checkf("sum_memory n=1", CI(sum_memory)(M1(f32_1d, a, 1)), 1, 0);
    checkf("sum_memory n=4", CI(sum_memory)(M1(f32_1d, a, 4)), 7.5, 0);
    checkf("sum_vectorized_addf n=0", CI(sum_vectorized_addf)(M1(f32_1d, a, 0)), 0, 0);
    checkf("sum_vectorized_addf n=1", CI(sum_vectorized_addf)(M1(f32_1d, a, 1)), 1, 0);
    checkf("sum_vectorized_addf n=4", CI(sum_vectorized_addf)(M1(f32_1d, a, 4)), 7.5, 0);

    // n = 37 reaches the vector code at -O2 (OPT=-O2 ./run.sh 3): two 16-float
    // iterations, one 4-float iteration, then one scalar element. Small integers
    // sum exactly in any order, so a reassoc result must match exactly.
    float b[37];
    for (int i = 0; i < 37; i++) b[i] = (float)(i + 1);
    checkf("sum_f32 n=37", CI(sum_f32)(M1(f32_1d, b, 37)), 703, 0);
    checkf("sum_memory n=37", CI(sum_memory)(M1(f32_1d, b, 37)), 703, 0);
    checkf("sum_vectorized_addf n=37", CI(sum_vectorized_addf)(M1(f32_1d, b, 37)), 703, 0);
}
#elif EX == 4
void CI(saxpy)(f32_1d* y, f32_1d* x, float a);
void CI(saxpy_fused)(f32_1d* y, f32_1d* x, float a);
static void run(void) {
    float x[5] = {1, 2, 3, 4, 5}, y[6] = {10, 20, 30, 40, 50, 99};
    CI(saxpy)(M1(f32_1d, y, 5), M1(f32_1d, x, 5), 2);
    check_arrf("saxpy, then a guard value", y, (float[]){12, 24, 36, 48, 60, 99}, 6);
    check_arrf("saxpy changed x", x, (float[]){1, 2, 3, 4, 5}, 5);
    float yy[6] = {10, 20, 30, 40, 50, 99};
    CI(saxpy_fused)(M1(f32_1d, yy, 5), M1(f32_1d, x, 5), 2);
    check_arrf("saxpy_fused, then a guard value", yy, (float[]){12, 24, 36, 48, 60, 99}, 6);
    check_arrf("saxpy_fused changed x", x, (float[]){1, 2, 3, 4, 5}, 5);

    // n = 37 reaches the vector code at -O2 (OPT=-O2 ./run.sh 4): two 16-float
    // iterations, one 4-float iteration, then one scalar element. With small
    // integers, a*x + y is exact whether or not it is fused into fmla.
    float bx[37], by[38], byf[38], want[38];
    for (int i = 0; i < 37; i++) {
        bx[i] = (float)(i + 1);
        by[i] = byf[i] = (float)(10 * (i + 1));
        want[i] = (float)(12 * (i + 1));
    }
    by[37] = byf[37] = want[37] = 99;   // guard value
    CI(saxpy)(M1(f32_1d, by, 37), M1(f32_1d, bx, 37), 2);
    check_arrf("saxpy n=37, then a guard value", by, want, 38);
    CI(saxpy_fused)(M1(f32_1d, byf, 37), M1(f32_1d, bx, 37), 2);
    check_arrf("saxpy_fused n=37, then a guard value", byf, want, 38);
}
#elif EX == 5
size_t CI(argmax)(f32_1d* a);
static void run(void) {
    checki("argmax {3}", CI(argmax)(M1(f32_1d, ((float[]){3}), 1)), 0);
    checki("argmax {1, 9, 4}", CI(argmax)(M1(f32_1d, ((float[]){1, 9, 4}), 3)), 1);
    checki("argmax {-5, -2, -7, -1}", CI(argmax)(M1(f32_1d, ((float[]){-5, -2, -7, -1}), 4)), 3);
    checki("argmax tie -> first", CI(argmax)(M1(f32_1d, ((float[]){2, 6, 6}), 3)), 1);
}
#elif EX == 6
void CI(insertion_sort)(i32_1d* a);
static void run(void) {
    int32_t g[9] = {-99, 5, 2, 9, 2, -7, 0, 1, 99};    // guard values at both ends
    CI(insertion_sort)(M1(i32_1d, g + 1, 7));
    check_arri("insertion_sort, with guards", g, (int32_t[]){-99, -7, 0, 1, 2, 2, 5, 9, 99}, 9);
    int32_t h[5] = {99, 4, 3, 2, 1};                   // a larger value just before a[0]
    CI(insertion_sort)(M1(i32_1d, h + 1, 4));
    check_arri("insertion_sort reversed", h, (int32_t[]){99, 1, 2, 3, 4}, 5);
    CI(insertion_sort)(M1(i32_1d, h, 0));
    CI(insertion_sort)(M1(i32_1d, h, 1));
}

// ---------------------------------------------------------------- Part B: 2-D
#elif EX == 7
float CI(trace3)(f32_2d* m);
void CI(row_sums)(f32_1d* out, f32_2d* m);
static void run(void) {
    float m[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9}, out[4] = {-1, -1, -1, 99};
    checkf("trace3", CI(trace3)(M2(f32_2d, m, 3, 3)), 15, 0);
    CI(row_sums)(M1(f32_1d, out, 3), M2(f32_2d, m, 3, 3));
    check_arrf("row_sums 3x3", out, (float[]){6, 15, 24, 99}, 4);
    CI(row_sums)(M1(f32_1d, out, 2), M2(f32_2d, m, 2, 4));
    check_arrf("row_sums 2x4", out, (float[]){10, 26, 24, 99}, 4);
}
#elif EX == 8
void CI(transpose)(f32_2d* out, f32_2d* in);
static void run(void) {
    float in[6] = {1, 2, 3, 4, 5, 6}, out[7] = {0, 0, 0, 0, 0, 0, 99};
    CI(transpose)(M2(f32_2d, out, 3, 2), M2(f32_2d, in, 2, 3));
    check_arrf("transpose 2x3", out, (float[]){1, 4, 2, 5, 3, 6, 99}, 7);
}
#elif EX == 9
void CI(matmul)(f32_2d* c, f32_2d* a, f32_2d* b);
void CI(matmul_outer)(f32_2d* c, f32_2d* a, f32_2d* b);
static void run(void) {
    float a[6] = {1, 2, 3, 4, 5, 6}, b[6] = {7, 8, 9, 10, 11, 12};
    float c[5] = {-1, -1, -1, -1, 99};
    CI(matmul)(M2(f32_2d, c, 2, 2), M2(f32_2d, a, 2, 3), M2(f32_2d, b, 3, 2));
    check_arrf("matmul 2x3 * 3x2", c, (float[]){58, 64, 139, 154, 99}, 5);
    float cc[5] = {-1, -1, -1, -1, 99};
    CI(matmul_outer)(M2(f32_2d, cc, 2, 2), M2(f32_2d, a, 2, 3), M2(f32_2d, b, 3, 2));
    check_arrf("matmul_outer 2x3 * 3x2", cc, (float[]){58, 64, 139, 154, 99}, 5);
    float d[3];
    CI(matmul)(M2(f32_2d, d, 1, 3), M2(f32_2d, a, 1, 2), M2(f32_2d, b, 2, 3));
    check_arrf("matmul 1x2 * 2x3", d, (float[]){27, 30, 33}, 3);
    float dd[3];
    CI(matmul_outer)(M2(f32_2d, dd, 1, 3), M2(f32_2d, a, 1, 2), M2(f32_2d, b, 2, 3));
    check_arrf("matmul_outer 1x2 * 2x3", dd, (float[]){27, 30, 33}, 3);
}

// ---------------------------------------------------------------- Part C: allocation
#elif EX == 10
void CI(rotate_left)(i32_1d* a, size_t k);
static void run(void) {
    int32_t a[6] = {1, 2, 3, 4, 5, 99};
    CI(rotate_left)(M1(i32_1d, a, 5), 2);
    check_arri("rotate_left(a, 2)", a, (int32_t[]){3, 4, 5, 1, 2, 99}, 6);
    CI(rotate_left)(M1(i32_1d, a, 5), 0);
    check_arri("rotate_left(a, 0)", a, (int32_t[]){3, 4, 5, 1, 2, 99}, 6);
    checki("used memref.alloc", total > 0, 1);
}
#elif EX == 11
void CI(squares)(i32_1d* result, size_t n);   // a returned memref becomes the first argument
static void run(void) {
    i32_1d r;
    CI(squares)(&r, 5);
    checki("squares(5) size", r.size[0], 5);
    checki("squares(5) allocations", live, 1);
    if (r.size[0] == 5 && live == 1) {
        check_arri("squares(5)", r.aligned + r.offset, (int32_t[]){0, 1, 4, 9, 16}, 5);
        _mlir_memref_to_llvm_free(r.allocated);    // the caller owns the result
    }
}
#elif EX == 12
int32_t CI(count_distinct)(i8_1d* a);
static void run(void) {
    int8_t a[7] = {3, 7, 3, 3, 0, 7, 100};
    checki("count_distinct 7 values", CI(count_distinct)(M1(i8_1d, a, 7)), 4);
    checki("count_distinct again", CI(count_distinct)(M1(i8_1d, a, 4)), 2);
    checki("count_distinct n=0", CI(count_distinct)(M1(i8_1d, a, 0)), 0);
    int8_t b[4] = {-1, -128, 127, -1};
    checki("count_distinct negative bytes", CI(count_distinct)(M1(i8_1d, b, 4)), 3);
    checki("heap allocations (use alloca)", total, 0);
}
#elif EX == 13
int32_t CI(days_in_month)(size_t month);
static void run(void) {
    static const int exp[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    for (int m = 1; m <= 12; m++) checki("days_in_month", CI(days_in_month)(m), exp[m - 1]);
}

// ---------------------------------------------------------------- Part D: views, capstone
#elif EX == 14
float CI(sum_row)(f32_2d* m, size_t i);
float CI(sum_col)(f32_2d* m, size_t j);
static void run(void) {
    float m[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    checkf("sum_row(m, 0)", CI(sum_row)(M2(f32_2d, m, 3, 4), 0), 10, 0);
    checkf("sum_row(m, 2)", CI(sum_row)(M2(f32_2d, m, 3, 4), 2), 42, 0);
    checkf("sum_col(m, 0)", CI(sum_col)(M2(f32_2d, m, 3, 4), 0), 15, 0);
    checkf("sum_col(m, 3)", CI(sum_col)(M2(f32_2d, m, 3, 4), 3), 24, 0);
    checki("heap allocations (use subview)", total, 0);
}
#elif EX == 15
float CI(sum_all)(f32_2d* m);
void CI(zero_block)(f32_2d* m, size_t r, size_t c);
float CI(collapse2d)(f32_3d* t, size_t r, size_t c);
float CI(expand3d)(f32_1d* t, size_t b, size_t r, size_t c);
static void run(void) {
    float m[20];
    for (int i = 0; i < 20; i++) m[i] = i + 1;
    checkf("sum_all 4x5", CI(sum_all)(M2(f32_2d, m, 4, 5)), 210, 0);
    checkf("collapse2d 2x2x5 [1,1]", CI(collapse2d)(M3(f32_3d, m, 2, 2, 5), 1, 1), 7, 0);
    checkf("collapse2d 2x2x5 [2,3]", CI(collapse2d)(M3(f32_3d, m, 2, 2, 5), 2, 3), 14, 0);
    checkf("expand3d 20 [0,1,1]", CI(expand3d)(M1(f32_1d, m, 20), 0, 1, 1), 7, 0);
    checkf("expand3d 20 [1,0,3]", CI(expand3d)(M1(f32_1d, m, 20), 1, 0, 3), 14, 0);
    CI(zero_block)(M2(f32_2d, m, 4, 5), 1, 2);
    check_arrf("zero_block(m, 1, 2)", m,
               (float[]){1, 2, 3, 4, 5, 6, 7, 0, 0, 10, 11, 12, 0, 0, 15, 16, 17, 18, 19, 20}, 20);
    checki("heap allocations (use views)", total, 0);
}
#elif EX == 16
void CI(life)(i8_2d* grid, size_t steps);
enum { R = 8, C = 10 };
static void ref_step(int8_t* g) {
    int8_t next[R * C];
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) {
            int n = 0;
            for (int dr = -1; dr <= 1; dr++)
                for (int dc = -1; dc <= 1; dc++)
                    if (dr || dc) n += g[(r + dr + R) % R * C + (c + dc + C) % C];
            next[r * C + c] = n == 3 || (n == 2 && g[r * C + c]);
        }
    memcpy(g, next, sizeof next);
}
static void draw(const char* title, const int8_t* g) {
    printf("%s\n", title);
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) printf("%s", g[r * C + c] ? "# " : ". ");
        printf("\n");
    }
}
static void run(void) {
    int8_t start[R * C] = {0};
    start[0 * C + 1] = start[1 * C + 2] = 1;                             // a glider
    start[2 * C + 0] = start[2 * C + 1] = start[2 * C + 2] = 1;
    static const int steps[] = {0, 1, 2, 3, 24, 41};
    for (int k = 0; k < 6; k++) {
        int8_t got[R * C], exp[R * C];
        memcpy(got, start, sizeof got);
        memcpy(exp, start, sizeof exp);
        CI(life)(M2(i8_2d, got, R, C), steps[k]);
        for (int s = 0; s < steps[k]; s++) ref_step(exp);
        char what[32];
        snprintf(what, sizeof what, "life, %d steps", steps[k]);
        int bad = 0;
        for (int i = 0; i < R * C; i++) bad += got[i] != exp[i];
        checki(what, bad, 0);
        if (steps[k] == 0) draw("start", got);
        if (steps[k] == 24) draw("after 24 steps", got);
        if (bad) break;
    }
    checki("allocations per call (max 1)", total <= 6, 1);
}
#else
#error "no such exercise"
#endif

int main(void) {
    signal(SIGALRM, on_alarm);
    alarm(5);
    run();
    checki("buffers not freed", live, 0);
    if (fails == 0) printf("ex%02d PASS\n", EX);
    else printf("ex%02d: %d failure(s)\n", EX, fails);
    return fails != 0;
}
