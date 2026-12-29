# `func` and `arith` exercises

Thirteen small exercises. You write the functions in MLIR, and C code in `mlir-test.c` calls and checks them. There are no loops and no branches here.

## Workflow

```
cp template.mlir ex07-select.mlir   # name must start with exNN-
# write the functions
./run.sh 7                          # lowers, builds with -DEX=7, runs the tests, prints PASS/FAIL
```

`run.sh` leaves each stage on disk so you can read it:

| File | Stage | Made by |
|---|---|---|
| `ex07-select.mlir` | `func` + `arith` | you |
| `ex07-select-lowered.mlir` | `llvm` dialect | `mlir-opt --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts` |
| `ex07-select.ll` | LLVM IR | `mlir-translate --mlir-to-llvmir` |

To check syntax only, run `mlir-opt ex07-select.mlir`.

## Cheat sheet

```
%r = dialect.op %a, %b : type          one type when operands and result agree
%r = arith.cmpi slt, %a, %b : i32      operand type; the i1 result is implied
%r = arith.extsi %a : i32 to i64       casts name both types
%r = arith.constant 1.5 : f32          float constants need the decimal point
@name = a symbol (function)            %name = an SSA value, assigned once

The type after ':' is whatever each op can't infer: the operand type, the
result type, or both. mlir-opt --mlir-print-op-generic shows every type:
  "arith.cmpi"(%a, %b) <{predicate = 2 : i64}> : (i32, i32) -> i1

C type            MLIR type
int32_t           i32       (uint32_t too: signedness is in the op, not the type)
int64_t           i64
size_t            index
float / double    f32 / f64
```

Op suffixes: `i` integer, `f` float, `si` signed, `ui` unsigned.

---

## Part A: `func`

### 1. Add (`ex01-add.mlir`)
```c
int32_t add_i32(int32_t a, int32_t b);
double  add_f64(double a, double b);
```
**Learn:** `func.func`, `func.return`, `arith.addi`, `arith.addf`. One module can hold several functions.
**Notice:** `mlir-opt` prints `return`, not `func.return`. The prefix is optional inside `func.func`.

### 2. Constants (`ex02-c-to-f.mlir`)
```c
float c_to_f(float c);   // c * 1.8 + 32
```
**Learn:** `arith.constant`, `arith.mulf`. Constants are ops too, so each one needs its own SSA value.

### 3. Call a helper (`ex03-call.mlir`)
```c
int32_t sum_of_squares(int32_t a, int32_t b);   // a*a + b*b
```
Write a `func.func private @square` and call it twice.
**Learn:** `func.call @square(%a) : (i32) -> i32`, `arith.muli`.
**Try:** `mlir-opt --inline --symbol-dce ex03-call.mlir`. Where did `@square` go? Now remove `private` and run it again.

### 4. Two results (`ex04-divrem.mlir`)
```c
typedef struct { int64_t quot, rem; } divrem_t;
divrem_t divrem(int64_t a, int64_t b);   // return two i64 results, not a struct
int64_t  rebuild(int64_t a, int64_t b);  // call divrem, then compute quot*b + rem
```
**Learn:** `-> (i64, i64)`, `%r:2 = func.call ...`, then `%r#0` and `%r#1`; `arith.divsi`, `arith.remsi`.
**Notice:** in the lowered file, how do two results become one? Look for `llvm.insertvalue`.
**Careful:** keep these `i64`. Two `i32` results are returned in two registers, but C packs a struct of two `int32_t` into one on AArch64.

### 5. Functions as values (`ex05-indirect.mlir`)
```c
int32_t apply_twice(int32_t (*f)(int32_t), int32_t x);   // f(f(x))
int32_t quadruple(int32_t x);   // apply_twice with a private @double
```
**Learn:** the function type `(i32) -> i32` as an argument type, `func.call_indirect`, `func.constant @double : (i32) -> i32`.
**Try:** `mlir-opt --inline --canonicalize ex05-indirect.mlir`. Does `@quadruple` still make an indirect call?

---

## Part B: `arith`

### 6. Four divisions (`ex06-divide.mlir`)
```c
int32_t  div_trunc(int32_t a, int32_t b);        // toward zero: -7/2 = -3
int32_t  div_floor(int32_t a, int32_t b);        // down:        -7/2 = -4
int32_t  div_ceil(int32_t a, int32_t b);         // up:           7/2 = 4
uint32_t div_unsigned(uint32_t a, uint32_t b);
```
**Learn:** `arith.divsi`, `arith.floordivsi`, `arith.ceildivsi`, `arith.divui`.
**Notice:** LLVM has no floor or ceiling division. Compare how many ops each one becomes in the lowered file.

### 7. Compare and select (`ex07-select.mlir`)
```c
int32_t  max_signed(int32_t a, int32_t b);
uint32_t max_unsigned(uint32_t a, uint32_t b);
float    relu(float x);                          // x > 0 ? x : 0
float    clamp(float x, float lo, float hi);     // clamp(NaN, lo, hi) must return lo
```
**Learn:** `arith.cmpi sgt` / `ugt`, `arith.cmpf ogt`, `arith.select %cond, %a, %b : i32`. Comparisons give an `i1`.
**Notice:** the float predicates come in ordered (`ogt`) and unordered (`ugt`) forms. An ordered comparison with NaN is always false.
**Then:** rewrite them with `arith.maxsi`, `arith.maxui`, `arith.maxnumf` and `arith.minnumf`. Why would `arith.maximumf` fail the NaN test?
**Compare:** this is your NEON exercise 5. Look for `fcsel` in `clang -O1 -S -o - ex07-select.ll`.

### 8. Casts (`ex08-casts.mlir`)
```c
float   average(int32_t a, int32_t b);     // (a + b) / 2 as a float: average(3, 4) = 3.5
int32_t trunc_to_int(float x);             // C cast: -1.7 -> -1
int64_t mul_wide(int32_t a, int32_t b);    // full 64-bit product
int32_t low_byte_unsigned(int32_t x);      // 0x12F0 -> 240
int32_t low_byte_signed(int32_t x);        // 0x12F0 -> -16
```
**Learn:** `arith.sitofp`, `arith.fptosi`, `arith.extsi`, `arith.extui`, `arith.trunci`.
**Notice:** `mul_wide` must widen before it multiplies. Out-of-range `fptosi` is poison in LLVM; it isn't defined to saturate the way `fcvtzs` does.

### 9. Bit tricks (`ex09-bits.mlir`)
```c
int32_t is_pow2(int32_t x);                   // 1 or 0; is_pow2(0) = 0; x >= 0
int32_t align_up(int32_t x, int32_t align);   // next multiple of align, a power of two
```
**Learn:** `arith.andi`, `arith.xori`, `arith.subi`. An `i1` must be widened with `extui` before you return it as `i32`.
**Notice:** there is no `not` or `neg` for integers. Build `~x` from `xori` and a constant.

### 10. `index` (`ex10-index.mlir`)
```c
size_t  offset2d(size_t i, size_t j, size_t ncols);          // i*ncols + j, using index
int32_t offset2d_i32(int32_t i, int32_t j, int32_t ncols);   // cast, call offset2d, cast back
```
**Learn:** the `index` type and `arith.index_cast`. `memref` subscripts and loop counters use `index`.
**Try:** `mlir-opt --convert-arith-to-llvm ex10-index.mlir`, then add `--convert-func-to-llvm`, then
`--reconcile-unrealized-casts`. Where do the `unrealized_conversion_cast` ops appear, and when do they go away?
**Answer:** arith-to-llvm adds casts (index ↔ i64) because the function signatures still use index.
func-to-llvm changes the signatures to i64 and adds more casts, leaving matching pairs.
reconcile-unrealized-casts removes the pairs.

### 11. Fast-math flags (`ex11-poly.mlir`)
```c
float poly(float x);         // 1 + 2x + 3x^2 + 4x^3, by Horner's rule
float poly_fused(float x);   // same ops, each with fastmath<contract>
```
**Learn:** `arith.mulf %a, %b fastmath<contract> : f32`.
**Compare:** run `clang -O1 -S -o - ex11-poly.ll`. Which version uses `fmadd`? This is the `-ffp-contract` question from NEON exercise 2, as a flag on each op.
**Careful:** put `fastmath<contract>` on the `addf` ops as well as the `mulf` ops. LLVM fuses at the add: it checks whether an `fadd` can absorb the `fmul` that feeds it, so `contract` on the multiplies alone gives no `fmadd`. (With clang 23, the flag on the add alone is enough.) Mark both anyway: contraction removes the multiply's rounding too, and `-ffp-contract=fast` puts `contract` on every `fmul` and `fadd`.

---

## Part C: Vectors and capstone

### 12. `arith` on vectors (`ex12-vector.mlir`)
```c
typedef float v4f __attribute__((vector_size(16)));   // vector<4xf32>
v4f add4(v4f a, v4f b);
v4f where_gt0(v4f cond, v4f a, v4f b);   // per lane: cond > 0 ? a : b
```
**Learn:** `arith` ops work elementwise on `vector<4xf32>`. Use `arith.constant dense<0.0> : vector<4xf32>`. A vector `cmpf` gives a `vector<4xi1>`, and `arith.select` then needs both types: `: vector<4xi1>, vector<4xf32>`.
**Compare:** NEON exercises 7 and 14. Does the assembly use `fcmgt` and `bsl`?

### 13. Requantize (`ex13-requantize.mlir`)
```c
int32_t requantize(int32_t acc, int32_t mult, int32_t shift, int32_t zero_point);
// p = (int64_t)acc * mult
// r = (p + (1 << (shift - 1))) >> shift       rounds halves up; 1 <= shift <= 62
// return clamp(r + zero_point, -128, 127)
```
This step follows an int8 dot product (NEON exercise 17): it scales the int32 sum back to int8 with integer math only.
**Learn:** `arith.shli` and `arith.shrsi`, and combining everything so far. Split it into private helpers, such as `@rounding_shift` and `@clamp_i8`.
**Careful:** do all of the math in `i64` and narrow only after the clamp.
**Try:** `mlir-opt --inline --canonicalize --cse --symbol-dce ex13-requantize.mlir`, and compare it with what you wrote.

---

## Op index

| Group | Ops |
|---|---|
| functions | `func.func func.return func.call func.call_indirect func.constant` |
| integer math | `addi subi muli divsi divui remsi remui floordivsi ceildivsi` |
| float math | `addf subf mulf divf negf` |
| min / max | `maxsi maxui minsi minui maxnumf minnumf maximumf minimumf` |
| compare / select | `cmpi cmpf select` |
| bits | `andi ori xori shli shrsi shrui` |
| casts | `extsi extui trunci extf truncf sitofp uitofp fptosi fptoui index_cast bitcast` |

Reference: https://mlir.llvm.org/docs/Dialects/ArithOps/ and https://mlir.llvm.org/docs/Dialects/Func/
