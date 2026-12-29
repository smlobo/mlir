// Test harness for the func/arith exercises. Build one exercise at a time:
//   ./run.sh 7
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifndef EX
#error "build with -DEX=<exercise number>"
#endif

static int fails = 0;

static void checkf(const char* what, double got, double exp, double tol) {
    double err = fabs(got - exp);
    double lim = tol * fmax(1.0, fabs(exp));
    if (!(err <= lim)) {
        printf("FAIL %-32s got %.9g  expected %.9g\n", what, got, exp);
        fails++;
    }
}

static void checki(const char* what, long long got, long long exp) {
    if (got != exp) {
        printf("FAIL %-32s got %lld  expected %lld\n", what, got, exp);
        fails++;
    }
}

// ---------------------------------------------------------------- Part A: func
#if EX == 1
int32_t add_i32(int32_t a, int32_t b);
double add_f64(double a, double b);
static void run(void) {
    checki("add_i32(2, 3)", add_i32(2, 3), 5);
    checki("add_i32(-7, 3)", add_i32(-7, 3), -4);
    checkf("add_f64(0.1, 0.2)", add_f64(0.1, 0.2), 0.1 + 0.2, 0);
}
#elif EX == 2
float c_to_f(float c);
static void run(void) {
    checkf("c_to_f(0)", c_to_f(0), 32, 1e-6);
    checkf("c_to_f(100)", c_to_f(100), 212, 1e-6);
    checkf("c_to_f(-40)", c_to_f(-40), -40, 1e-6);
}
#elif EX == 3
int32_t sum_of_squares(int32_t a, int32_t b);
static void run(void) {
    checki("sum_of_squares(3, 4)", sum_of_squares(3, 4), 25);
    checki("sum_of_squares(-5, 2)", sum_of_squares(-5, 2), 29);
}
#elif EX == 4
typedef struct { int64_t quot, rem; } divrem_t;
divrem_t divrem(int64_t a, int64_t b);
int64_t rebuild(int64_t a, int64_t b);
static void run(void) {
    divrem_t r = divrem(17, 5);
    checki("divrem(17, 5).quot", r.quot, 3);
    checki("divrem(17, 5).rem", r.rem, 2);
    r = divrem(-17, 5);
    checki("divrem(-17, 5).quot", r.quot, -3);
    checki("divrem(-17, 5).rem", r.rem, -2);
    checki("rebuild(17, 5)", rebuild(17, 5), 17);
    checki("rebuild(-17, 5)", rebuild(-17, 5), -17);
}
#elif EX == 5
int32_t apply_twice(int32_t (*f)(int32_t), int32_t x);
int32_t quadruple(int32_t x);
static int32_t inc(int32_t x) { return x + 1; }
static int32_t negate(int32_t x) { return -x; }
static void run(void) {
    checki("apply_twice(inc, 40)", apply_twice(inc, 40), 42);
    checki("apply_twice(negate, 7)", apply_twice(negate, 7), 7);
    checki("quadruple(5)", quadruple(5), 20);
    checki("quadruple(-3)", quadruple(-3), -12);
}

// ---------------------------------------------------------------- Part B: arith
#elif EX == 6
int32_t div_trunc(int32_t a, int32_t b);
int32_t div_floor(int32_t a, int32_t b);
int32_t div_ceil(int32_t a, int32_t b);
uint32_t div_unsigned(uint32_t a, uint32_t b);
static void run(void) {
    checki("div_trunc(-7, 2)", div_trunc(-7, 2), -3);
    checki("div_floor(-7, 2)", div_floor(-7, 2), -4);
    checki("div_ceil(-7, 2)", div_ceil(-7, 2), -3);
    checki("div_trunc(7, 2)", div_trunc(7, 2), 3);
    checki("div_floor(7, 2)", div_floor(7, 2), 3);
    checki("div_ceil(7, 2)", div_ceil(7, 2), 4);
    checki("div_floor(-8, 2)", div_floor(-8, 2), -4);
    checki("div_unsigned(0xFFFFFFFE, 2)", div_unsigned(0xFFFFFFFEu, 2), 0x7FFFFFFF);
}
#elif EX == 7
int32_t max_signed(int32_t a, int32_t b);
int32_t max_signed_inbuilt(int32_t a, int32_t b);
uint32_t max_unsigned(uint32_t a, uint32_t b);
uint32_t max_unsigned_inbuilt(uint32_t a, uint32_t b);
float relu(float x);
float relu_inbuilt(float x);
float clamp(float x, float lo, float hi);
float clamp_inbuilt(float x, float lo, float hi);
static void run(void) {
    checki("max_signed(-1, 1)", max_signed(-1, 1), 1);
    checki("max_signed(9, 4)", max_signed(9, 4), 9);
    checki("max_signed_inbuilt(-1, 1)", max_signed_inbuilt(-1, 1), 1);
    checki("max_signed_inbuilt(9, 4)", max_signed_inbuilt(9, 4), 9);
    checki("max_unsigned(0xFFFFFFFF, 1)", max_unsigned(0xFFFFFFFFu, 1), 0xFFFFFFFFLL);
    checki("max_unsigned(3, 8)", max_unsigned(3, 8), 8);
    checki("max_unsigned_inbuilt(0xFFFFFFFF, 1)", max_unsigned_inbuilt(0xFFFFFFFFu, 1), 0xFFFFFFFFLL);
    checki("max_unsigned_inbuilt(3, 8)", max_unsigned_inbuilt(3, 8), 8);
    checkf("relu(-3)", relu(-3), 0, 0);
    checkf("relu(2.5)", relu(2.5f), 2.5, 0);
    checkf("relu_inbuilt(-3)", relu_inbuilt(-3), 0, 0);
    checkf("relu_inbuilt(2.5)", relu_inbuilt(2.5f), 2.5, 0);
    checkf("clamp(5, 0, 1)", clamp(5, 0, 1), 1, 0);
    checkf("clamp(-5, 0, 1)", clamp(-5, 0, 1), 0, 0);
    checkf("clamp(0.3, 0, 1)", clamp(0.3f, 0, 1), 0.3f, 0);
    checkf("clamp(NaN, 0, 1) -> lo", clamp(NAN, 0, 1), 0, 0);
    checkf("clamp_inbuilt(5, 0, 1)", clamp_inbuilt(5, 0, 1), 1, 0);
    checkf("clamp_inbuilt(-5, 0, 1)", clamp_inbuilt(-5, 0, 1), 0, 0);
    checkf("clamp_inbuilt(0.3, 0, 1)", clamp_inbuilt(0.3f, 0, 1), 0.3f, 0);
    checkf("clamp_inbuilt(NaN, 0, 1) -> lo", clamp_inbuilt(NAN, 0, 1), 0, 0);
}
#elif EX == 8
float average(int32_t a, int32_t b);
int32_t trunc_to_int(float x);
int64_t mul_wide(int32_t a, int32_t b);
int32_t low_byte_unsigned(int32_t x);
int32_t low_byte_signed(int32_t x);
static void run(void) {
    checkf("average(3, 4)", average(3, 4), 3.5, 0);
    checkf("average(-3, 0)", average(-3, 0), -1.5, 0);
    checki("trunc_to_int(1.7)", trunc_to_int(1.7f), 1);
    checki("trunc_to_int(-1.7)", trunc_to_int(-1.7f), -1);
    checki("mul_wide(100000, 100000)", mul_wide(100000, 100000), 10000000000LL);
    checki("mul_wide(-100000, 100000)", mul_wide(-100000, 100000), -10000000000LL);
    checki("low_byte_unsigned(0x12F0)", low_byte_unsigned(0x12F0), 0xF0);
    checki("low_byte_signed(0x12F0)", low_byte_signed(0x12F0), -16);
    checki("low_byte_signed(0x127F)", low_byte_signed(0x127F), 127);
}
#elif EX == 9
int32_t is_pow2(int32_t x);
int32_t is_pow2_cmpi(int32_t x);
int32_t align_up(int32_t x, int32_t align);
static void run(void) {
    checki("is_pow2(1)", is_pow2(1), 1);
    checki("is_pow2(64)", is_pow2(64), 1);
    checki("is_pow2(48)", is_pow2(48), 0);
    checki("is_pow2(0)", is_pow2(0), 0);
    checki("is_pow2_cmpi(1)", is_pow2_cmpi(1), 1);
    checki("is_pow2_cmpi(64)", is_pow2_cmpi(64), 1);
    checki("is_pow2_cmpi(48)", is_pow2_cmpi(48), 0);
    checki("is_pow2_cmpi(0)", is_pow2_cmpi(0), 0);
    checki("align_up(13, 8)", align_up(13, 8), 16);
    checki("align_up(16, 8)", align_up(16, 8), 16);
    checki("align_up(0, 64)", align_up(0, 64), 0);
}
#elif EX == 10
size_t offset2d(size_t i, size_t j, size_t ncols);
int32_t offset2d_i32(int32_t i, int32_t j, int32_t ncols);
static void run(void) {
    checki("offset2d(0, 0, 3)", offset2d(0, 0, 3), 0);
    checki("offset2d(1, 2, 3)", offset2d(1, 2, 3), 5);
    checki("offset2d(100000, 7, 100000)", offset2d(100000, 7, 100000), 10000000007LL);
    checki("offset2d_i32(4, 1, 10)", offset2d_i32(4, 1, 10), 41);
}
#elif EX == 11
float poly(float x);
float poly_fused(float x);
static void run(void) {
    float xs[] = {0, 1, -1, 2, 0.5f};
    for (int i = 0; i < 5; i++) {
        double x = xs[i], ref = 1 + x * (2 + x * (3 + x * 4));
        checkf("poly", poly(xs[i]), ref, 1e-6);
        checkf("poly_fused", poly_fused(xs[i]), ref, 1e-6);
    }
}

// ---------------------------------------------------------------- Part C: vectors, capstone
#elif EX == 12
typedef float v4f __attribute__((vector_size(16)));
v4f add4(v4f a, v4f b);
v4f where_gt0(v4f cond, v4f a, v4f b);
static void run(void) {
    v4f a = {1, 2, 3, 4}, b = {10, 20, 30, 40}, cond = {1, -1, 0, 0.5f};
    float sel[4] = {1, 20, 30, 4};
    v4f s = add4(a, b), w = where_gt0(cond, a, b);
    for (int i = 0; i < 4; i++) {
        checkf("add4", s[i], a[i] + b[i], 0);
        checkf("where_gt0", w[i], sel[i], 0);
    }
}
#elif EX == 13
int32_t requantize(int32_t acc, int32_t mult, int32_t shift, int32_t zero_point);
static void run(void) {
    checki("requantize(100, 1, 1, 0)", requantize(100, 1, 1, 0), 50);
    checki("requantize(5, 1, 1, 0) rounds", requantize(5, 1, 1, 0), 3);       // 2.5 -> 3
    checki("requantize(-5, 1, 1, 0) rounds", requantize(-5, 1, 1, 0), -2);    // -2.5 -> -2
    checki("requantize(100, 1, 1, 10)", requantize(100, 1, 1, 10), 60);
    checki("requantize saturates high", requantize(1000, 1, 1, 0), 127);
    checki("requantize saturates low", requantize(-1000, 1, 1, 0), -128);
    // 20000 * 2^30 needs 64 bits: 20000 * 0.5 / 2^7 = 78.125
    checki("requantize 64-bit product", requantize(20000, 1 << 30, 38, 0), 78);
}
#else
#error "no such exercise"
#endif

int main(void) {
    run();
    if (fails == 0) printf("ex%02d PASS\n", EX);
    else printf("ex%02d: %d failure(s)\n", EX, fails);
    return fails != 0;
}
