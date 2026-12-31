# `scf` exercises

Fifteen exercises on structured control flow: conditionals, `for` loops and `while` loops. You write the functions in MLIR, and `mlir-test.c` calls and checks them. Everything is a scalar; arrays come with `memref`.

## Workflow

```
cp template.mlir ex07-fib.mlir   # name must start with exNN-
# write the functions
./run.sh 7                       # lowers, builds with -DEX=7, runs the tests, prints PASS/FAIL
```

There is one new lowering stage: `scf` becomes `cf` (basic blocks and branches), and `cf` becomes `llvm`. To see the blocks:

```
mlir-opt --convert-scf-to-cf ex07-fib.mlir
```

A test that runs for more than 5 seconds is stopped, in case a loop never ends.

## Cheat sheet

```
Value from an if:                        If with no value:
  %r = scf.if %cond -> (i32) {             scf.if %cond {
    scf.yield %a : i32                       ...
  } else {                                 }
    scf.yield %b : i32
  }

For loop with a carried value (%hi is excluded):
  %r = scf.for %i = %lo to %hi step %st iter_args(%acc = %init) -> (i64) {
    ...
    scf.yield %next : i64                  becomes %acc in the next iteration
  }
The bounds are index by default. For i32, add the type before the brace: -> (i64) : i32 {

While loop:
  %r = scf.while (%x = %init) : (i32) -> i32 {
    ...                                    "before" region: runs first, every time
    scf.condition(%cond) %x : i32          true: pass %x to "do"; false: %x is the result
  } do {
  ^bb0(%x: i32):
    ...                                    "after" region: the loop body
    scf.yield %next : i32                  back to "before"
  }
```

The main idea: SSA values never change, so a loop cannot update a variable. Each iteration receives the current values as arguments and yields the next ones.

---

## Part A: Conditionals

### 1. If with a value (`ex01-if.mlir`)
```c
int32_t abs_diff(int32_t a, int32_t b);   // |a - b|
int32_t sign(int32_t x);                  // -1, 0 or 1
```
**Learn:** `scf.if ... -> (i32)`, `scf.yield`, and nesting one `scf.if` in another for `sign`.
**Notice:** values defined inside a region are not visible outside it. `scf.yield` is the only way out.
**Try:** `mlir-opt --canonicalize ex01-if.mlir`. Does every `scf.if` survive?
**Answer:** For `abs_diff()`, the `scf.if` survived. For `sign()`, the outer `scf.if` survived, but
the inner was canonicalized into a `%r = arith.select %x_gt_0, %one, %minus_one : i32`.

### 2. Checked division (`ex02-checked-div.mlir`)
```c
typedef struct { int64_t ok, quot; } checked_t;
checked_t checked_div(int64_t a, int64_t b);   // b == 0 ? {0, 0} : {1, a / b}
```
**Learn:** an `scf.if` with two results: `%r:2 = scf.if ... -> (i64, i64)`.
**Say it:** why not `arith.select`? It needs both values computed first, and dividing by zero is undefined behavior. `scf.if` runs only one side.

### 3. If with an effect (`ex03-report.mlir`)
```c
void report(int32_t x);               // written in C: declare it and call it
void report_if_negative(int32_t x);   // you write this: if (x < 0) report(x);
```
**Learn:** `func.func private @report(i32)` with no body declares an external function. A call with no result has type `(i32) -> ()`. This `scf.if` has no result, no `else` and no yield.

### 4. Switch (`ex04-switch.mlir`)
```c
int32_t calc(size_t op, int32_t a, int32_t b);   // op 0: a+b, 1: a-b, 2: a*b, otherwise 0
```
**Learn:** `scf.index_switch %op -> i32`, followed by `case 0 { ... }` and `default { ... }`. Each case yields a value.
**Notice:** cases do not fall through as they do in C. What does the switch become after `--convert-scf-to-cf`?
**Answer:** It becomes a `cf.switch` where each "case" value points to a target basic block. The target basic blocks
end with an unconditional branch, so the cases don't fall thru'.

---

## Part B: `scf.for`

### 5. Sum (`ex05-sum.mlir`)
```c
int64_t sum_to(size_t n);   // 1 + 2 + ... + n;  sum_to(0) = 0
```
**Learn:** `scf.for` with `iter_args`, and `arith.index_cast` from the loop counter to `i64`.
**Careful:** the upper bound is excluded.
**Compare:** run `clang -O1 -S -o - ex05-sum.ll`. Where did the loop go?
**Answer:** It was replaced by a formula, a closed form = `n*(n+1)/2`. `mul + umulh` form the full
128-bit product, so the product can't overflow before the divide, and `extr #1` does the 128-bit
shift right that divides by 2.

### 6. Factorial (`ex06-factorial.mlir`)
```c
int64_t factorial(int32_t n);   // factorial(0) = 1
```
**Learn:** a loop over `i32` instead of `index`, while the carried value is `i64`.
**Notice:** when the loop runs zero times, the result is the initial value. That covers `n = 0` with no special case.

### 7. Fibonacci (`ex07-fib.mlir`)
```c
int64_t fib(size_t n);   // 0, 1, 1, 2, 3, 5, ...
```
**Learn:** two carried values: `iter_args(%a = ..., %b = ...) -> (i64, i64)`.
**Notice:** C needs a temporary variable for `a, b = b, a + b`. Why don't you?
**Answer:** scf.yield assigns all the iter_args at once, and every yielded value is computed
from the previous iteration's values, so nothing is overwritten before it's read.
**Try:** `mlir-opt --scf-for-to-while ex07-fib.mlir`. This previews Part C.

### 8. Nested loops (`ex08-nested.mlir`)
```c
void emit(int32_t x);                                        // written in C
void emit_range(int32_t lo, int32_t hi, int32_t step);       // emit lo, lo+step, ... while < hi
void emit_triangle(int32_t n);   // for i in 0..n-1, for j in 0..i: emit(i*10 + j)
```
**Learn:** loops with no carried value, and an inner bound that depends on the outer counter.
**Try:** `mlir-opt --loop-invariant-code-motion ex08-nested.mlir`. Compute `i*10` inside the inner loop first, and see where it ends up.
**Answer:** The invariant `i*10` in the inner loop is moved to the outer loop.

### 9. FizzBuzz (`ex09-fizzbuzz.mlir`)
```c
void number(int32_t x);  void fizz(void);  void buzz(void);  void fizzbuzz(void);   // written in C
void play(int32_t n);    // for i in 1..n, call exactly one of them
```
**Learn:** conditionals inside a loop.
**Careful:** `scf` has no `else if`. Nest another `scf.if` inside the `else`.

### 10. Count primes (`ex10-count-primes.mlir`)
```c
int32_t count_primes(int32_t n);   // primes less than n; n >= 2
```
Use trial division: an outer loop carries the count, and an inner loop carries an `i1` that says "still prime".
**Learn:** using an inner loop's result in the outer loop. `arith.constant true` is an `i1`.
**Notice:** `scf.for` has no `break`, so the inner loop keeps going after it finds a divisor. Exercise 14 fixes that.

---

## Part C: `scf.while`

### 11. GCD (`ex11-gcd.mlir`)
```c
int32_t gcd(int32_t a, int32_t b);   // while (b != 0) { a, b = b, a % b }   a, b >= 0
```
**Learn:** the two regions of `scf.while`: test in the first, work in the second.
**Notice:** the results are the values given to `scf.condition` when the test is false.

### 12. Collatz (`ex12-collatz.mlir`)
```c
int32_t collatz(int64_t n);   // steps to reach 1: n even -> n/2, n odd -> 3n+1
```
**Learn:** an `scf.if` that yields the next value inside a while loop, and carried values of different types.
**Say it:** why can't this be an `scf.for`?
**Answer:** `scf.for`'s bounds and step are evaluated once, before the loop, so the trip
count is fixed up front. Collatz stops when n reaches 1, which is only known inside
the loop, so it needs `scf.while`.

### 13. Do-while (`ex13-digits.mlir`)
```c
int32_t num_digits(int32_t n);   // decimal digits; num_digits(0) = 1; n >= 0
```
**Learn:** put the work in the first region, before `scf.condition`, and it always runs at least once. The second region then only passes its arguments along.

### 14. Early exit (`ex14-smallest-factor.mlir`)
```c
int32_t smallest_factor(int32_t n);   // smallest d >= 2 that divides n; n >= 2
```
**Learn:** moving a `break` condition into `scf.condition`.
**Then:** stop when `d*d > n` and return `n`. How many iterations does 1000003 take before and after?
**Answer:** Before breaking out of the loop for `d*d > n`, 1000003 would have taken
`1000003-2` iterations. After the early break, it takes `~sqrt(1000003)` iterations,
which is `1001-2` iterations.

---

## Part D: Capstone

### 15. Mandelbrot (`ex15-mandelbrot.mlir`)
```c
int32_t mandel(double cx, double cy, int32_t max_iter);
// x = y = 0, i = 0
// while (i < max_iter && x*x + y*y <= 4.0) {
//     x, y = x*x - y*y + cx, 2*x*y + cy
//     i++
// }
// return i
```
The test draws the set using your function.
**Learn:** three carried values of mixed types, and a test made of two conditions.
**Careful:** the new `y` uses the old `x`. Keep the operations in the order shown so rounding matches the C version.
**Notice:** you need `x*x` and `y*y` in both regions. `scf.condition` can pass extra values, and its types don't have to match the loop's inputs. Use that to compute them once.
**Say it:** why can `&&` be a plain `arith.andi` here? When would you need an `scf.if` instead?

---

## Op index

| Op | Use |
|---|---|
| `scf.if` | run one of two regions, with or without results |
| `scf.index_switch` | choose a region by an `index` constant |
| `scf.for` | counted loop with carried values |
| `scf.while` | loop on a condition; also do-while |
| `scf.yield` | end a region and pass its values on |
| `scf.condition` | end the first region of `scf.while` |

Not covered here: `scf.parallel` and `scf.forall`, which are more useful once you have arrays.

Reference: https://mlir.llvm.org/docs/Dialects/SCFDialect/
