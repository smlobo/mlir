// Test harness for the scf exercises. Build one exercise at a time:
//   ./run.sh 7
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#ifndef EX
#error "build with -DEX=<exercise number>"
#endif

static int fails = 0;

static void checki(const char* what, long long got, long long exp) {
    if (got != exp) {
        printf("FAIL %-32s got %lld  expected %lld\n", what, got, exp);
        fails++;
    }
}

// Stops a loop that never ends.
static void on_alarm(int sig) {
    (void)sig;
    static const char msg[] = "FAIL still running after 5 s: does the loop end?\n";
    (void)!write(1, msg, sizeof msg - 1);
    _exit(1);
}

// Your code calls some C functions in exercises 3, 8 and 9. They record each
// call here, and check_log compares the record with what was expected.
#define LOG_MAX 64
static int32_t log_buf[LOG_MAX];
static int log_len = 0;
static inline void log_add(int32_t x) {
    if (log_len < LOG_MAX) log_buf[log_len] = x;
    log_len++;
}
static inline void check_log(const char* what, const int32_t* exp, int n) {
    int bad = log_len != n;
    for (int i = 0; !bad && i < n; i++) bad = log_buf[i] != exp[i];
    if (bad) {
        printf("FAIL %s\n  got     ", what);
        for (int i = 0; i < log_len && i < LOG_MAX; i++) printf(" %d", log_buf[i]);
        printf("\n  expected");
        for (int i = 0; i < n; i++) printf(" %d", exp[i]);
        printf("\n");
        fails++;
    }
    log_len = 0;
}

// ---------------------------------------------------------------- Part A: conditionals
#if EX == 1
int32_t abs_diff(int32_t a, int32_t b);
int32_t sign(int32_t x);
static void run(void) {
    checki("abs_diff(3, 10)", abs_diff(3, 10), 7);
    checki("abs_diff(10, 3)", abs_diff(10, 3), 7);
    checki("abs_diff(-4, 4)", abs_diff(-4, 4), 8);
    checki("sign(-9)", sign(-9), -1);
    checki("sign(0)", sign(0), 0);
    checki("sign(42)", sign(42), 1);
}
#elif EX == 2
typedef struct { int64_t ok, quot; } checked_t;
checked_t checked_div(int64_t a, int64_t b);
static void run(void) {
    checked_t r = checked_div(17, 5);
    checki("checked_div(17, 5).ok", r.ok, 1);
    checki("checked_div(17, 5).quot", r.quot, 3);
    r = checked_div(17, 0);
    checki("checked_div(17, 0).ok", r.ok, 0);
    checki("checked_div(17, 0).quot", r.quot, 0);
}
#elif EX == 3
void report(int32_t x) { log_add(x); }
void report_if_negative(int32_t x);
static void run(void) {
    report_if_negative(5);
    report_if_negative(-3);
    report_if_negative(0);
    report_if_negative(-8);
    check_log("report_if_negative(5, -3, 0, -8)", (int32_t[]){-3, -8}, 2);
}
#elif EX == 4
int32_t calc(size_t op, int32_t a, int32_t b);
static void run(void) {
    checki("calc(0, 7, 3) add", calc(0, 7, 3), 10);
    checki("calc(1, 7, 3) sub", calc(1, 7, 3), 4);
    checki("calc(2, 7, 3) mul", calc(2, 7, 3), 21);
    checki("calc(9, 7, 3) default", calc(9, 7, 3), 0);
}

// ---------------------------------------------------------------- Part B: scf.for
#elif EX == 5
int64_t sum_to(size_t n);
static void run(void) {
    checki("sum_to(0)", sum_to(0), 0);
    checki("sum_to(1)", sum_to(1), 1);
    checki("sum_to(10)", sum_to(10), 55);
    checki("sum_to(100000)", sum_to(100000), 5000050000LL);
}
#elif EX == 6
int64_t factorial(int32_t n);
static void run(void) {
    checki("factorial(0)", factorial(0), 1);
    checki("factorial(1)", factorial(1), 1);
    checki("factorial(5)", factorial(5), 120);
    checki("factorial(20)", factorial(20), 2432902008176640000LL);
}
#elif EX == 7
int64_t fib(size_t n);
static void run(void) {
    checki("fib(0)", fib(0), 0);
    checki("fib(1)", fib(1), 1);
    checki("fib(2)", fib(2), 1);
    checki("fib(10)", fib(10), 55);
    checki("fib(90)", fib(90), 2880067194370816120LL);
}
#elif EX == 8
void emit(int32_t x) { log_add(x); }
void emit_range(int32_t lo, int32_t hi, int32_t step);
void emit_triangle(int32_t n);
static void run(void) {
    emit_range(2, 11, 3);
    check_log("emit_range(2, 11, 3)", (int32_t[]){2, 5, 8}, 3);
    emit_range(5, 5, 1);
    check_log("emit_range(5, 5, 1)", (int32_t[]){0}, 0);
    emit_triangle(3);
    check_log("emit_triangle(3)", (int32_t[]){0, 10, 11, 20, 21, 22}, 6);
}
#elif EX == 9
void number(int32_t x) { log_add(x); }
void fizz(void) { log_add(-3); }
void buzz(void) { log_add(-5); }
void fizzbuzz(void) { log_add(-15); }
void play(int32_t n);
static void run(void) {
    play(16);
    check_log("play(16)  (fizz=-3 buzz=-5 fizzbuzz=-15)",
              (int32_t[]){1, 2, -3, 4, -5, -3, 7, 8, -3, -5, 11, -3, 13, 14, -15, 16}, 16);
}
#elif EX == 10
int32_t count_primes(int32_t n);
int32_t count_primes_no_outer_if(int32_t n);
static void run(void) {
    checki("count_primes(2)", count_primes(2), 0);
    checki("count_primes(3)", count_primes(3), 1);
    checki("count_primes(10)", count_primes(10), 4);
    checki("count_primes(1000)", count_primes(1000), 168);
    checki("count_primes_no_outer_if(2)", count_primes_no_outer_if(2), 0);
    checki("count_primes_no_outer_if(3)", count_primes_no_outer_if(3), 1);
    checki("count_primes_no_outer_if(10)", count_primes_no_outer_if(10), 4);
    checki("count_primes_no_outer_if(1000)", count_primes_no_outer_if(1000), 168);
}

// ---------------------------------------------------------------- Part C: scf.while
#elif EX == 11
int32_t gcd(int32_t a, int32_t b);
static void run(void) {
    checki("gcd(48, 36)", gcd(48, 36), 12);
    checki("gcd(17, 5)", gcd(17, 5), 1);
    checki("gcd(9, 0)", gcd(9, 0), 9);
    checki("gcd(0, 9)", gcd(0, 9), 9);
}
#elif EX == 12
int32_t collatz(int64_t n);
static void run(void) {
    checki("collatz(1)", collatz(1), 0);
    checki("collatz(6)", collatz(6), 8);
    checki("collatz(27)", collatz(27), 111);
    checki("collatz(837799)", collatz(837799), 524);   // goes above 2^31
}
#elif EX == 13
int32_t num_digits(int32_t n);
static void run(void) {
    checki("num_digits(0)", num_digits(0), 1);
    checki("num_digits(7)", num_digits(7), 1);
    checki("num_digits(10)", num_digits(10), 2);
    checki("num_digits(2147483647)", num_digits(INT32_MAX), 10);
}
#elif EX == 14
int32_t smallest_factor(int32_t n);
static void run(void) {
    checki("smallest_factor(2)", smallest_factor(2), 2);
    checki("smallest_factor(15)", smallest_factor(15), 3);
    checki("smallest_factor(49)", smallest_factor(49), 7);
    checki("smallest_factor(97)", smallest_factor(97), 97);
    checki("smallest_factor(1000003)", smallest_factor(1000003), 1000003);
}

// ---------------------------------------------------------------- Part D: capstone
#elif EX == 15
int32_t mandel(double cx, double cy, int32_t max_iter);
static int32_t ref_mandel(double cx, double cy, int32_t max_iter) {
    double x = 0, y = 0;
    int32_t i = 0;
    while (i < max_iter && x * x + y * y <= 4.0) {
        double nx = x * x - y * y + cx;
        y = 2 * x * y + cy;
        x = nx;
        i++;
    }
    return i;
}
static void run(void) {
    checki("mandel(0, 0, 50) never escapes", mandel(0, 0, 50), 50);
    checki("mandel(3, 0, 50)", mandel(3, 0, 50), 1);
    checki("mandel(1, 0, 50)", mandel(1, 0, 50), 3);
    checki("mandel(3, 0, 0)", mandel(3, 0, 0), 0);
    int bad = 0;
    for (int r = 0; r < 21; r++) {
        for (int c = 0; c < 64; c++) {
            double cx = -2.2 + c * 0.05, cy = -1.25 + r * 0.125;
            int32_t it = mandel(cx, cy, 50);
            bad += it != ref_mandel(cx, cy, 50);
            putchar(it >= 50 ? '#' : it > 10 ? '+' : it > 4 ? '.' : ' ');
        }
        putchar('\n');
    }
    checki("points that differ from C", bad, 0);
}
#else
#error "no such exercise"
#endif

int main(void) {
    signal(SIGALRM, on_alarm);
    alarm(5);
    run();
    if (fails == 0) printf("ex%02d PASS\n", EX);
    else printf("ex%02d: %d failure(s)\n", EX, fails);
    return fails != 0;
}
