# `memref` exercises

Sixteen exercises on arrays in memory: loads and stores, 2-D indexing, allocation, and views. You write the functions in MLIR, and `mlir-test.c` calls and checks them. The loops are the `scf` ones you already know.

## Workflow

```
cp template.mlir ex03-sum.mlir   # name must start with exNN-
# write the functions
./run.sh 3                       # lowers, builds with -DEX=3, runs the tests, prints PASS/FAIL
CHECK=1 ./run.sh 3               # same, but stops at the first out-of-bounds access
OPT=-O2 ./run.sh 3               # same, but -O2, which runs the loop vectorizer
```

`memref.load` does not check bounds, just like C. If a test gives a strange answer or crashes, run it with `CHECK=1`: it prints the op and its line number.

The tests also supply the allocator. They fill new memory with junk and report buffers you did not free.

## Cheat sheet

```
Types
  memref<4xf32>        4 floats, size known at compile time
  memref<?xf32>        any number of floats, size known at run time
  memref<?x?xf32>      2-D, row-major
  memref<f32>          a single float in memory; its index list is empty: []

Ops
  %v = memref.load %a[%i, %j] : memref<?x?xf32>          indices have type index
  memref.store %v, %a[%i, %j] : memref<?x?xf32>          value first; no result
  %n = memref.dim %a, %c0 : memref<?xf32>                size of dimension 0 (%c0 is an index)
  %t = memref.alloc(%n) : memref<?xf32>                  one size for each ?
  memref.dealloc %t : memref<?xf32>
  memref.copy %from, %to : memref<?xf32> to memref<?xf32>
```

The main idea: a memref is a pointer plus its shape. At run time it is this struct (see `mlir-test.c`):

```c
struct { T *allocated, *aligned; int64_t offset, size[N], stride[N]; }
```

`a[i][j]` is `aligned[offset + i*stride[0] + j*stride[1]]`. Views change the offset, sizes and strides, and never move the data.

**Calling from C:** in the signatures below, `memref1d` and `memref2d` stand for a pointer to that struct. `run.sh` passes `--llvm-request-c-wrappers`, which adds a `_mlir_ciface_NAME` function for each of yours, and the tests call those. You write ordinary functions with `memref` arguments.

---

## Part A: One dimension

### 1. Load and store (`ex01-load-store.mlir`)
```c
float get(memref1d<float> a, size_t i);              // a[i]
void  swap(memref1d<float> a, size_t i, size_t j);   // swap a[i] and a[j]
```
**Learn:** `memref.load`, `memref.store`, and `memref<?xf32>` as an argument type.

**Notice:** `store` is the first op here that changes something. The order of loads and stores matters, which was never true of `arith` ops.

**Look:** find `@get` in the lowered file. How many arguments does one memref become?

**Answer:** A 1d memref becomes 5 args (*allocated, *aligned, offset, size[1], stride[1]). A 2d memref
becomes 7 args (size and stride arrays are each 2 long).

### 2. Fill (`ex02-fill.mlir`)
```c
void fill(memref1d<float> a, float v);   // a[i] = v
void iota(memref1d<int32_t> a);          // a[i] = i
```
**Learn:** `memref.dim` for the loop bound. The loop needs no `iter_args`, because memory holds the result.

### 3. Sum (`ex03-sum.mlir`)
```c
float sum_f32(memref1d<float> a);   // size may be 0
```
**Learn:** load inside a loop, and carry the total in `iter_args`.

**Try:** write a second version, `@sum_var`, that keeps the total in memory as you would in C:
`%total = memref.alloca() : memref<f32>`, then load and store `%total[]`. Run `mlir-opt --mem2reg ex03-sum.mlir`
and compare the two functions.

**Answer:** The 2 functions are identical. `--mem2reg` converts the memory based addition to SSA form.

**Compare:** NEON exercise 10. Does `clang -O2 -S -o - ex03-sum.ll` vectorize this? Why not?

**Answer:** Only the loads are vectorized (via `ldp`): the `fadds` stay scalar and in order (a strict
reduction), because reordering float adds changes the rounding. `-ffast-math` only affects
C source, not a .ll file; added `fastmath<reassoc>` to the arith.addf to get fadd.4s (in `sum_vectorized_addf`).

### 4. SAXPY (`ex04-saxpy.mlir`)
```c
void saxpy(memref1d<float> y, memref1d<float> x, float a);   // y[i] += a * x[i]
```
**Learn:** read, compute and write back.

**Compare:** NEON exercises 8 and 9. `clang -O2 -S -o - ex04-saxpy.ll` does vectorize this one. It compares
some addresses before the vector loop: what is it afraid of?

**Answer:** It's afraid of aliasing: `x` and `y` could overlap (e.g. y = &a[1], x = &a[0]),
so storing `y[i]` would change a later `x[i+1]`. The vector loop loads 16 x values before
storing any y, which would read stale data. cmp + ccmp test x_start < y_end &&
y_start < x_end; if the ranges overlap it falls back to the scalar loop. A `memref` has
no restrict/noalias, so the check happens at run time.

### 5. Argmax (`ex05-argmax.mlir`)
```c
size_t argmax(memref1d<float> a);   // index of the largest value; first one on a tie; size >= 1
```
**Learn:** carrying an `index` and an `f32` together, and starting from `a[0]`.

### 6. Insertion sort (`ex06-insertion-sort.mlir`)
```c
void insertion_sort(memref1d<int32_t> a);   // ascending, in place
// for i in 1..n-1:
//     key = a[i];  j = i
//     while (j > 0 && a[j-1] > key) { a[j] = a[j-1];  j-- }
//     a[j] = key
```
**Learn:** an `scf.while` that reads memory in its condition.

**Careful:** `&&` can't be `arith.andi` this time. When `j` is 0, `a[j-1]` must not be loaded at all. (Mandelbrot asked when this would matter.)

---

## Part B: Two dimensions

### 7. Static and dynamic shapes (`ex07-shapes.mlir`)
```c
float trace3(memref2d<float> m);                          // sum of the diagonal; memref<3x3xf32>
void  row_sums(memref1d<float> out, memref2d<float> m);   // out[i] = sum of row i; memref<?x?xf32>
```
**Learn:** two indices, `memref.dim` for dimensions 0 and 1, and a carried inner loop whose result is stored by the outer loop.

**Try:** use `memref.dim` in `trace3` too, then run `mlir-opt --canonicalize ex07-shapes.mlir`. What does it become?

**Answer:** For a static shape, the `memref.dim` operation is converted to an `arith.constant`.

### 8. Transpose (`ex08-transpose.mlir`)
```c
void transpose(memref2d<float> out, memref2d<float> in);   // out[j][i] = in[i][j]
```
**Compare:** `vector-transpose.mlir`, where one op did this for a fixed shape. This version takes any shape.

### 9. Matrix multiply (`ex09-matmul.mlir`)
```c
void matmul(memref2d<float> c, memref2d<float> a, memref2d<float> b);   // c = a * b
```
**Learn:** a three-deep loop nest. Carry the sum over `k` in `iter_args` and store it once.

**Careful:** `c` starts out holding junk.

**Keep this one:** the `affine` tutorial starts from it, and tiles and reorders it with passes.

---

## Part C: Allocation

### 10. A temporary buffer (`ex10-rotate.mlir`)
```c
void rotate_left(memref1d<int32_t> a, size_t k);   // {1,2,3,4,5}, k=2 -> {3,4,5,1,2};  k < size
```
Copy `a` to a temporary buffer, then write back from it.

**Learn:** `memref.alloc(%n)`, `memref.copy`, `memref.dealloc`. `arith.remui` handles the wraparound.

**Try:** leave out the `dealloc` and run the test.

**Answer:** The memory allocation tracker reports `2` buffers not freed since `rotate_left`
was called twice.

### 11. Return a buffer (`ex11-squares.mlir`)
```c
memref1d<int32_t> squares(size_t n);   // a new buffer holding 0, 1, 4, 9, ...
```
**Learn:** a function whose result type is `memref<?xi32>`. The caller frees it, so you must not.

**Look:** what does `@squares` return in the lowered file?

**Answer:** It returns a memref1d struct:
`struct { int32_t *allocated, *aligned; int64_t offset, size[1], stride[1]; }`. The C wrapper
`_mlir_ciface_squares` returns the struct through a pointer in the first argument.

### 12. Stack memory (`ex12-distinct.mlir`)
```c
int32_t count_distinct(memref1d<int8_t> a);   // how many different byte values appear
```
Use a 256-entry "seen" table on the stack.

**Learn:** `memref.alloca() : memref<256xi1>`. It is freed when the function returns.

**Careful:** the table starts out holding junk. Bytes are signed in C, so use `arith.index_castui` to turn an `i8` into an index from 0 to 255.

**Say it:** why must you not put an `alloca` inside a long loop, or return one?

**Answer:** `alloca` is stack memory. Putting it in a long loop will increase the stack size for
each iteration, potentially causing an overflow. Its lifetime ends when the function
returns. Returning one would give the caller a pointer to a stack frame that no longer exists.

### 13. Constant tables (`ex13-days.mlir`)
```c
int32_t days_in_month(size_t month);   // 1 = January; February has 28
```
**Learn:** a table defined at module level, and an op that gets it:
```
memref.global "private" constant @days : memref<12xi32> = dense<[31, 28, ...]>
%t = memref.get_global @days : memref<12xi32>
```
**Look:** compare `@days` in the lowered file with the `llvm.mlir.global` strings in `hello-world.mlir`.

**Answer:** Both are `!llvm.array<n x T>` globals. The strings in `hello-world.mlir` are initialized
with a `string` attribute, and `@days` with a `dense<...> : tensor<12xi32>` attribute. The tensor
type only describes the constant data; the global itself is an array.

---

## Part D: Views and capstone

### 14. Rows and columns (`ex14-subview.mlir`)
```c
float sum_row(memref2d<float> m, size_t i);
float sum_col(memref2d<float> m, size_t j);
```
Write one private `@sum` that works on any strided 1-D view, and call it from both. Don't copy anything.
**Learn:** `memref.subview %m[offsets] [sizes] [strides]`. A size of 1 lets you drop that dimension:
```
%col = memref.subview %m[0, %j] [%rows, 1] [1, 1]
     : memref<?x?xf32> to memref<?xf32, strided<[?], offset: ?>>
```
**Learn:** a row's elements are next to each other, so its type is `strided<[1], offset: ?>`. Convert it to the general type with `memref.cast %a : A to B`.

**Tip:** name the long type with an alias on a line above `module {`: `!view = memref<?xf32, strided<[?], offset: ?>>`.

**Try:** `mlir-opt --inline --fold-memref-alias-ops --canonicalize ex14-subview.mlir`. What happened to the views?

**Answer:** The subview goes away, and the summing loops index straight into the 2d matrix. 

### 15. Flatten and blocks (`ex15-views.mlir`)
```c
float sum_all(memref2d<float> m);                          // flatten to 1-D, then use one loop
void  zero_block(memref2d<float> m, size_t r, size_t c);   // zero the 2x2 block whose corner is m[r][c]
float collapse2d(memref3d<float> m, size_t r, size_t c);   // collapse to 2-D, return [r,c]
float expand3d(memref1d<float> m, size_t b, size_t r, size_t c); // expand to 3-D, return [b,r,c]
```
**Learn:** `memref.collapse_shape %m [[0, 1]] : memref<?x?xf32> into memref<?xf32>`, and a 2-D subview with static sizes.

**Say it:** you can flatten a whole matrix without copying. Why can't you flatten that 2x2 block to one with stride 1?

**Answer:** There is a gap between the subview row 0 & 1 - the remaining columns before the corner, as well as after
"corner + 2". Also, the subview cannot be cast to `memref<?x?xf32>` since the default offset is 0, and the subview
offset at runtime is `r*ncols+c`.

**Later:** a view of a small block is what tiling works on.

### 16. Game of Life (`ex16-life.mlir`)
```c
void life(memref2d<int8_t> grid, size_t steps);   // cells are 0 or 1; the edges wrap around
// next cell = 1 if it has 3 live neighbors, or if it has 2 and is alive now; otherwise 0
```
The test prints a glider before and after 24 steps.
Use two buffers: read from one, write to the other, then swap them for the next step. Allocate only once per call.
**Learn:** a memref is an SSA value like any other, so `iter_args(%cur = ..., %next = ...)` can carry buffers, and yielding them in the opposite order swaps them without copying.
**Careful:** after an odd number of steps, which buffer has the answer? The caller only sees `grid`. Free the buffer you allocated, not whichever one ended up second.
**Careful:** `index` arithmetic for the left neighbor of column 0: add the width before taking the remainder.

---

## Op index

| Group | Ops |
|---|---|
| access | `load store dim` |
| lifetime | `alloc dealloc alloca global get_global` |
| data movement | `copy` |
| views | `subview cast collapse_shape expand_shape reinterpret_cast` |

Reference: https://mlir.llvm.org/docs/Dialects/MemRef/
