// Test harness for the tensor exercises. Build one exercise at a time:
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

// ---------------------------------------------------------------- descriptors
// A tensor has no run-time form of its own. Bufferization turns it into a memref,
// so these are the structs from the memref tutorial.
#define CI(name) _mlir_ciface_##name
#define DESC(T, D, N) \
    typedef struct { T *allocated, *aligned; int64_t offset, size[D], stride[D]; } N
DESC(float, 1, f32_1d);
DESC(float, 2, f32_2d);
DESC(int32_t, 1, i32_1d);
#define M1(N, p, n) (&(N){(p), (p), 0, {(n)}, {1}})
#define M2(N, p, r, c) (&(N){(p), (p), 0, {(r), (c)}, {(c), 1}})

// ---------------------------------------------------------------- allocator
// The buffers that bufferization adds end up here, so they can be counted.
// New memory is filled with junk.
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

// Check a returned tensor, then free it: the caller owns every result.
static inline void result1(const char* what, f32_1d r, const float* exp, int n) {
    checki(what, r.size[0], n);
    if (r.size[0] == n) {
        float* got = calloc(n + 1, sizeof *got);
        for (int i = 0; i < n; i++) got[i] = r.aligned[r.offset + i * r.stride[0]];
        check_arrf(what, got, exp, n);
        free(got);
    }
    _mlir_memref_to_llvm_free(r.allocated);
}
static inline void result2(const char* what, f32_2d r, const float* exp, int rows, int cols) {
    checki(what, r.size[0], rows);
    checki(what, r.size[1], cols);
    if (r.size[0] == rows && r.size[1] == cols) {
        float* got = calloc(rows * cols + 1, sizeof *got);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                got[i * cols + j] = r.aligned[r.offset + i * r.stride[0] + j * r.stride[1]];
        check_arrf(what, got, exp, rows * cols);
        free(got);
    }
    _mlir_memref_to_llvm_free(r.allocated);
}
static inline void result1i(const char* what, i32_1d r, const int32_t* exp, int n) {
    checki(what, r.size[0], n);
    if (r.size[0] == n)
        for (int i = 0; i < n; i++) {
            char elt[64];
            snprintf(elt, sizeof elt, "%s [%d]", what, i);
            checki(elt, r.aligned[r.offset + i * r.stride[0]], exp[i]);
        }
    _mlir_memref_to_llvm_free(r.allocated);
}

// Stops a loop that never ends.
static void on_alarm(int sig) {
    (void)sig;
    static const char msg[] = "FAIL still running after 5 s: does the loop end?\n";
    (void)!write(1, msg, sizeof msg - 1);
    _exit(1);
}

// A returned tensor becomes a struct that the C wrapper fills in through its first argument.

// ---------------------------------------------------------------- Part A: values
#if EX == 1
float CI(get)(f32_1d* a, size_t i);
void CI(set)(f32_1d* result, f32_1d* a, size_t i, float v);
static void run(void) {
    float a[4] = {10, 20, 30, 40};
    f32_1d r;
    checkf("get(a, 0)", CI(get)(M1(f32_1d, a, 4), 0), 10, 0);
    checkf("get(a, 3)", CI(get)(M1(f32_1d, a, 4), 3), 40, 0);
    CI(set)(&r, M1(f32_1d, a, 4), 2, 7);
    result1("set(a, 2, 7)", r, (float[]){10, 20, 7, 40}, 4);
}
#elif EX == 2
void CI(swap)(f32_1d* result, f32_1d* a, size_t i, size_t j);
void CI(swap_late)(f32_1d* result, f32_1d* a, size_t i, size_t j);
static void run(void) {
    f32_1d r;
    CI(swap)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40}), 4), 0, 2);
    result1("swap(a, 0, 2)", r, (float[]){30, 20, 10, 40}, 4);
    CI(swap)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40}), 4), 3, 1);
    result1("swap(a, 3, 1)", r, (float[]){10, 40, 30, 20}, 4);
    CI(swap)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40}), 4), 1, 1);
    result1("swap(a, 1, 1)", r, (float[]){10, 20, 30, 40}, 4);
    CI(swap_late)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40}), 4), 0, 2);
    result1("swap_late(a, 0, 2)", r, (float[]){30, 20, 10, 40}, 4);
    CI(swap_late)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40}), 4), 3, 1);
    result1("swap_late(a, 3, 1)", r, (float[]){10, 40, 30, 20}, 4);
    CI(swap_late)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40}), 4), 1, 1);
    result1("swap_late(a, 1, 1)", r, (float[]){10, 20, 30, 40}, 4);
}
#elif EX == 3
void CI(iota)(i32_1d* result, size_t n);
static void run(void) {
    i32_1d r;
    CI(iota)(&r, 5);
    result1i("iota(5)", r, (int32_t[]){0, 1, 2, 3, 4}, 5);
    CI(iota)(&r, 0);
    result1i("iota(0)", r, NULL, 0);
}
#elif EX == 4
void CI(saxpy)(f32_1d* result, f32_1d* y, f32_1d* x, float a);
void CI(saxpy_whole)(f32_1d* result, f32_1d* y, f32_1d* x, float a);
void CI(saxpy_whole_fused)(f32_1d* result, f32_1d* y, f32_1d* x, float a);
static void run(void) {
    float x[5] = {1, 2, 3, 4, 5}, want[5] = {12, 24, 36, 48, 60};
    f32_1d r;
    CI(saxpy)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40, 50}), 5), M1(f32_1d, x, 5), 2);
    result1("saxpy", r, want, 5);
    CI(saxpy_whole)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40, 50}), 5), M1(f32_1d, x, 5), 2);
    result1("saxpy_whole", r, want, 5);
    CI(saxpy_whole_fused)(&r, M1(f32_1d, ((float[]){10, 20, 30, 40, 50}), 5), M1(f32_1d, x, 5), 2);
    result1("saxpy_whole_fused", r, want, 5);
    check_arrf("x was changed", x, (float[]){1, 2, 3, 4, 5}, 5);
}

// ---------------------------------------------------------------- Part B: building tensors
#elif EX == 5
void CI(cross)(f32_1d* result, f32_1d* a, f32_1d* b);
static void run(void) {
    f32_1d r;
    CI(cross)(&r, M1(f32_1d, ((float[]){1, 0, 0}), 3), M1(f32_1d, ((float[]){0, 1, 0}), 3));
    result1("cross(x, y)", r, (float[]){0, 0, 1}, 3);
    CI(cross)(&r, M1(f32_1d, ((float[]){1, 2, 3}), 3), M1(f32_1d, ((float[]){4, 5, 7}), 3));
    result1("cross({1,2,3}, {4,5,7})", r, (float[]){-1, 5, -3}, 3);
}
#elif EX == 6
int32_t CI(weekday)(int32_t y, int32_t m, int32_t d);
static void run(void) {
    checki("weekday(2000, 1, 1) Saturday", CI(weekday)(2000, 1, 1), 6);
    checki("weekday(2024, 2, 29) Thursday", CI(weekday)(2024, 2, 29), 4);
    checki("weekday(1969, 7, 20) Sunday", CI(weekday)(1969, 7, 20), 0);
    checki("weekday(1900, 3, 1) Thursday", CI(weekday)(1900, 3, 1), 4);
    checki("weekday(2023, 12, 31) Sunday", CI(weekday)(2023, 12, 31), 0);
    checki("buffers allocated (use a constant)", total, 0);
}
#elif EX == 7
void CI(squares)(i32_1d* result, size_t n);
void CI(transpose)(f32_2d* result, f32_2d* m);
static void run(void) {
    i32_1d s;
    f32_2d r;
    CI(squares)(&s, 5);
    result1i("squares(5)", s, (int32_t[]){0, 1, 4, 9, 16}, 5);
    CI(transpose)(&r, M2(f32_2d, ((float[]){1, 2, 3, 4, 5, 6}), 2, 3));
    result2("transpose 2x3", r, (float[]){1, 4, 2, 5, 3, 6}, 3, 2);
}
#elif EX == 8
void CI(matmul)(f32_2d* result, f32_2d* a, f32_2d* b);
static void run(void) {
    float a[6] = {1, 2, 3, 4, 5, 6}, b[6] = {7, 8, 9, 10, 11, 12};
    f32_2d r;
    CI(matmul)(&r, M2(f32_2d, a, 2, 3), M2(f32_2d, b, 3, 2));
    result2("matmul 2x3 * 3x2", r, (float[]){58, 64, 139, 154}, 2, 2);
    CI(matmul)(&r, M2(f32_2d, a, 1, 2), M2(f32_2d, b, 2, 3));
    result2("matmul 1x2 * 2x3", r, (float[]){27, 30, 33}, 1, 3);
    checki("buffers allocated for 2 calls", total, 2);
}

// ---------------------------------------------------------------- Part C: slices and shapes
#elif EX == 9
float CI(sum_row)(f32_2d* m, size_t i);
float CI(sum_col)(f32_2d* m, size_t j);
static void run(void) {
    float m[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    checkf("sum_row(m, 0)", CI(sum_row)(M2(f32_2d, m, 3, 4), 0), 10, 0);
    checkf("sum_row(m, 2)", CI(sum_row)(M2(f32_2d, m, 3, 4), 2), 42, 0);
    checkf("sum_col(m, 0)", CI(sum_col)(M2(f32_2d, m, 3, 4), 0), 15, 0);
    checkf("sum_col(m, 3)", CI(sum_col)(M2(f32_2d, m, 3, 4), 3), 24, 0);
}
#elif EX == 10
void CI(paste)(f32_2d* result, f32_2d* m, f32_2d* block, size_t r, size_t c);
void CI(concat)(f32_1d* result, f32_1d* a, f32_1d* b);
static void run(void) {
    float m[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    f32_2d r;
    f32_1d s;
    CI(paste)(&r, M2(f32_2d, m, 3, 4), M2(f32_2d, ((float[]){-1, -2, -3, -4}), 2, 2), 1, 2);
    result2("paste(m, block, 1, 2)", r, (float[]){1, 2, 3, 4, 5, 6, -1, -2, 9, 10, -3, -4}, 3, 4);
    CI(concat)(&s, M1(f32_1d, ((float[]){1, 2, 3}), 3), M1(f32_1d, ((float[]){4, 5}), 2));
    result1("concat({1,2,3}, {4,5})", s, (float[]){1, 2, 3, 4, 5}, 5);
    CI(concat)(&s, M1(f32_1d, ((float[]){0}), 0), M1(f32_1d, ((float[]){4, 5}), 2));
    result1("concat({}, {4,5})", s, (float[]){4, 5}, 2);
}
#elif EX == 11
void CI(pad1)(f32_2d* result, f32_2d* m, float v);
static void run(void) {
    f32_2d r;
    CI(pad1)(&r, M2(f32_2d, ((float[]){1, 2, 3, 4, 5, 6}), 2, 3), 9);
    result2("pad1 2x3", r, (float[]){9, 9, 9, 9, 9, 9, 1, 2, 3, 9, 9, 4, 5, 6, 9, 9, 9, 9, 9, 9}, 4, 5);
}
#elif EX == 12
void CI(flatten)(f32_1d* result, f32_2d* m);
void CI(pairs)(f32_2d* result, f32_1d* v);
void CI(flat_block)(f32_1d* result, f32_2d* m, size_t r, size_t c);
static void run(void) {
    float m[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    f32_1d s;
    f32_2d r;
    CI(flatten)(&s, M2(f32_2d, m, 3, 4));
    result1("flatten 3x4", s, m, 12);
    CI(pairs)(&r, M1(f32_1d, m, 6));
    result2("pairs of 6 values", r, m, 3, 2);
    CI(flat_block)(&s, M2(f32_2d, m, 3, 4), 1, 2);
    result1("flat_block(m, 1, 2)", s, (float[]){7, 8, 11, 12}, 4);
}

// ---------------------------------------------------------------- Part D: bufferization
#elif EX == 13
typedef struct { f32_1d a; float old; } exchanged;   // two results come back in one struct
void CI(exchange_late)(exchanged* result, f32_1d* a, size_t i, float v);
void CI(exchange_early)(exchanged* result, f32_1d* a, size_t i, float v);
void CI(exchange_kept)(exchanged* result, f32_1d* a, size_t i, float v);
static void run(void) {
    float before[3] = {10, 20, 30}, after[3] = {10, 7, 30};
    exchanged r;
    float a[3] = {10, 20, 30};
    CI(exchange_late)(&r, M1(f32_1d, a, 3), 1, 7);
    checkf("exchange_late old value", r.old, 20, 0);
    result1("exchange_late", r.a, after, 3);
    check_arrf("exchange_late: caller's array (should be unchanged)", a, before, 3);
    float b[3] = {10, 20, 30};
    CI(exchange_early)(&r, M1(f32_1d, b, 3), 1, 7);
    checkf("exchange_early old value", r.old, 20, 0);
    result1("exchange_early", r.a, after, 3);
    check_arrf("exchange_early: caller's array (should be overwritten)", b, after, 3);
    float c[3] = {10, 20, 30};
    CI(exchange_kept)(&r, M1(f32_1d, c, 3), 1, 7);
    checkf("exchange_kept old value", r.old, 20, 0);
    result1("exchange_kept", r.a, after, 3);
    check_arrf("exchange_kept: caller's array (should be unchanged)", c, before, 3);
}
#elif EX == 14
void CI(add_into)(f32_1d* out, f32_1d* a, f32_1d* b);
static void run(void) {
    float a[3] = {1, 2, 3}, b[3] = {10, 20, 30}, out[4] = {-1, -1, -1, 99};
    CI(add_into)(M1(f32_1d, out, 3), M1(f32_1d, a, 3), M1(f32_1d, b, 3));
    check_arrf("add_into, then a guard value", out, (float[]){11, 22, 33, 99}, 4);
    check_arrf("a was changed", a, (float[]){1, 2, 3}, 3);
    check_arrf("b was changed", b, (float[]){10, 20, 30}, 3);
    checki("buffers allocated", total, 0);
}
#elif EX == 15
void CI(add_tiled)(f32_1d* result, f32_1d* a, f32_1d* b);
static void run(void) {
    static const int sizes[] = {8, 10, 3, 0};
    for (int k = 0; k < 4; k++) {
        float a[16], b[16], want[16], start[16];   // longer than any size tested
        for (int i = 0; i < 16; i++) a[i] = start[i] = i, b[i] = 100 * i, want[i] = 101 * i;
        f32_1d r;
        int before = total;
        CI(add_tiled)(&r, M1(f32_1d, a, sizes[k]), M1(f32_1d, b, sizes[k]));
        char what[32];
        snprintf(what, sizeof what, "add_tiled, n = %d", sizes[k]);
        result1(what, r, want, sizes[k]);
        checki("buffers allocated per call", total - before, 1);
        check_arrf("a past the end was changed", a + sizes[k], start + sizes[k], 16 - sizes[k]);
    }
}
#elif EX == 16
void CI(heat)(f32_2d* result, f32_2d* grid, size_t steps);
enum { R = 9, C = 13 };
static void ref_step(float* g) {
    float next[R * C];
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) {
            float up = r > 0 ? g[(r - 1) * C + c] : 0, down = r < R - 1 ? g[(r + 1) * C + c] : 0;
            float left = c > 0 ? g[r * C + c - 1] : 0, right = c < C - 1 ? g[r * C + c + 1] : 0;
            next[r * C + c] = 0.25f * (up + down + left + right);
        }
    memcpy(g, next, sizeof next);
}
static void draw(const char* title, const float* g) {
    printf("%s\n", title);
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) {
            int k = (int)ceilf(g[r * C + c] * 0.3f);
            printf("%c ", " .:-=+*#%@"[k > 9 ? 9 : k]);
        }
        printf("\n");
    }
}
static void run(void) {
    static const int steps[] = {0, 1, 2, 3, 20};
    for (int k = 0; k < 5; k++) {
        float grid[R * C] = {0}, want[R * C];
        for (int c = 3; c < 10; c++) grid[4 * C + c] = 100;   // a hot bar
        memcpy(want, grid, sizeof want);
        for (int s = 0; s < steps[k]; s++) ref_step(want);
        f32_2d r;
        CI(heat)(&r, M2(f32_2d, grid, R, C), steps[k]);
        char what[32];
        snprintf(what, sizeof what, "heat, %d steps", steps[k]);
        int ok = fails;
        result2(what, r, want, R, C);
        if (fails != ok) break;
        if (steps[k] == 0) draw("start", want);
        if (steps[k] == 20) draw("after 20 steps", want);
    }
}
#else
#error "no such exercise"
#endif

int main(void) {
    signal(SIGALRM, on_alarm);
    alarm(5);
    run();
    checki("buffers not freed", live, 0);
    if (fails == 0) printf("ex%02d PASS (%d buffer%s allocated)\n", EX, total, total == 1 ? "" : "s");
    else printf("ex%02d: %d failure(s)\n", EX, fails);
    return fails != 0;
}
