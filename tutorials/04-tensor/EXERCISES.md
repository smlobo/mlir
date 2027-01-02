# `tensor` exercises

Sixteen exercises on arrays as values: element access, building tensors, slices, and what happens when tensors become buffers. You write the functions in MLIR, and `mlir-test.c` calls and checks them. Several repeat a `memref` exercise, so you can compare the two.

## Workflow

```
cp template.mlir ex03-iota.mlir   # name must start with exNN-
# write the functions
./run.sh 3                        # bufferizes, lowers, builds with -DEX=3, runs the tests, prints PASS/FAIL
CHECK=1 ./run.sh 3                # same, but stops at the first out-of-bounds access
LAYOUT=infer-layout-map ./run.sh 9   # same, but functions accept views (exercise 9)
FUSE=1 ./run.sh 4                 # same, but fuses elementwise linalg ops first (exercise 4)
```

**Read `exNN-name-bufferized.mlir` after every exercise.** `run.sh` writes it, and it shows your function after `--one-shot-bufferize` turned each tensor into a memref. Most of the learning in this set is there. Deallocations are added in a later step, so you won't see them in that file.

PASS also prints how many buffers were allocated, over all the calls the test makes. This can be higher than the bufferized file suggests: if a function returns its own argument's buffer, the deallocation step adds a copy, so that the caller always gets a buffer it can free.

## Cheat sheet

```
Types
  tensor<4xf32>        4 floats, size known at compile time
  tensor<?x?xf32>      2-D, sizes known at run time

Elements
  %v = tensor.extract %a[%i] : tensor<?xf32>             indices have type index
  %b = tensor.insert %v into %a[%i] : tensor<?xf32>      a new tensor; %a still has its old value
  %n = tensor.dim %a, %c0 : tensor<?xf32>

Building
  %e = tensor.empty(%n) : tensor<?xf32>                  a shape with unspecified contents
  %s = tensor.splat %v[%n] : tensor<?xf32>               every element is %v
  %t = tensor.from_elements %x, %y : tensor<2xf32>
  %g = tensor.generate %n {                              compute each element from its index
  ^bb0(%i: index):
      tensor.yield %v : f32
  } : tensor<?xf32>

Loops
  %r = scf.for %i = %lo to %hi step %one iter_args(%t = %e) -> (tensor<?xf32>) { ... }

Whole tensors
  %c = arith.addf %a, %b : tensor<?xf32>                 arith ops work element by element
```

The main idea: **a tensor is a value, like an `i32`.** It has no address, and nothing can change it. An op that "writes" returns a new tensor, and you must use that result: if you drop it, the write is gone. Bufferization later decides which of those new tensors can reuse an existing buffer and which need a copy.

**Calling from C:** a tensor argument becomes a memref argument, and a returned tensor becomes a buffer that the caller frees. The script handles all of that, and you never write a `dealloc`.

---

## Part A: Values

### 1. Extract and insert (`ex01-extract-insert.mlir`)
```c
float           get(tensor1d<float> a, size_t i);            // a[i]
tensor1d<float> set(tensor1d<float> a, size_t i, float v);   // a, but with a[i] = v
```
**Learn:** `tensor.extract` and `tensor.insert`.

**Compare:** `memref.store` has no result. Why must `tensor.insert` have one?

**Answer:** `memref.store` modifies the existing `memref` while `tensor.insert` always creates a
new `tensor`, with the old one still being valid.

**Look:** what did `tensor.insert` become in the bufferized file? Was anything copied?

**Answer:** In place: a `memref.store` into the argument's buffer, which is then returned. The final
lowering copies it once so the caller gets a buffer it can free, but the caller's `a` has already
been changed.

### 2. Swap (`ex02-swap.mlir`)
```c
tensor1d<float> swap(tensor1d<float> a, size_t i, size_t j);
```
**Learn:** a chain of two inserts, where the second one starts from the result of the first.

**Try:** add `@swap_late`. Insert `a[j]` at `i` first, and only then extract the old `a[i]` from
`%a`. With a memref this order is a bug. Is it one here? What does the bufferized file do to keep
it correct?

**Answer:** A `tensor.insert` creates a new tensor. Extracting from the original tensor makes this
ordering not a bug. The bufferized file does a `memref.alloc` & `memref.copy`, and returns this
buffer to the caller. Bufferization sees that `%a` is read again after the first insert, so that
insert can't write into `%a's` buffer in place. One-Shot Bufferize finds that read, allocates a new 
buffer for `%a2`, copies `%a` into it, and keeps reading the old value from `%arg0`. That's how it
keeps the `memref` "bug" order correct.

### 3. Iota (`ex03-iota.mlir`)
```c
tensor1d<int32_t> iota(size_t n);   // {0, 1, 2, ...};  n may be 0
```
**Learn:** `tensor.empty` as the starting value, and a loop that carries a tensor in `iter_args`. In the memref version the loop carried nothing, because memory held the result. Here the tensor has to be passed along.

**Look:** the source has a new tensor on every iteration. How many buffers are there?

**Answer:** `tensor.empty` creates a single buffer. Bufferization sees that every new loop carried
tensor only has a `tensor.insert` and no read, so every iteration reuses the same buffer, and the
loop stops carrying a value at all

### 4. SAXPY (`ex04-saxpy.mlir`)
```c
tensor1d<float> saxpy(tensor1d<float> y, tensor1d<float> x, float a);         // with a loop
tensor1d<float> saxpy_whole(tensor1d<float> y, tensor1d<float> x, float a);   // without a loop
// both return y + a * x
```
**Learn:** `arith` ops on whole tensors. Both operands must be tensors, so `a` needs `tensor.splat`.

**Compare:** the bufferized `@saxpy` with your `memref` exercise 4.

**Look:** how many loops and extra buffers does `@saxpy_whole` have?

**Answer:** `@saxpy_whole` has the same number of buffers as `@saxpy`, but it has 3 loops. For
`tensor.splat` of `%a`, for the `mulf`, and for the `addf`.

**Try:** `mlir-opt --convert-elementwise-to-linalg --linalg-fuse-elementwise-ops --canonicalize
 ex04-saxpy.mlir`. What happened to the multiply and the add? Why is this easier to do on tensors
than on memref loops?

**Answer:** To get fusion into a single loop we need to `--canonicalize` and fuse again - the
pipeline is: `--convert-elementwise-to-linalg --linalg-fuse-elementwise-ops --canonicalize
--linalg-fuse-elementwise-ops --canonicalize`. With this: one `linalg.generic` whose body does
`mulf` then `addf`, so after bufferization there's one loop. (The `tensor.splat` still gets its own
loop.) This is easier with tensors because these are values. The fusion only needs to follow `%ax`
to its one use, and no store can change `%ax` in between. Fusing memref loops means proving that
the two loops' loads and stores don't conflict, which is dependence and aliasing analysis.

---

## Part B: Building tensors

### 5. Cross product (`ex05-cross.mlir`)
```c
tensor1d<float> cross(tensor1d<float> a, tensor1d<float> b);   // all tensor<3xf32>
// { a1*b2 - a2*b1,  a2*b0 - a0*b2,  a0*b1 - a1*b0 }
```
**Learn:** `tensor.from_elements`, and static shapes.

### 6. Day of the week (`ex06-weekday.mlir`)
```c
int32_t weekday(int32_t y, int32_t m, int32_t d);   // 0 = Sunday;  m = 1 for January
// if (m < 3) y -= 1;
// return (y + y/4 - y/100 + y/400 + t[m-1] + d) % 7;
// t = {0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4}
```
**Learn:** a constant table as an ordinary value: `arith.constant dense<[...]> : tensor<12xi32>`.

**Compare:** `memref` exercise 13. What did you have to write by hand there that bufferization adds here?

**Answer:** Bufferization turns the constant into a private `memref.global`, the use into
`memref.get_global`, and `tensor.extract` into `memref.load`. In memref ex13 I wrote all three by
hand. 

### 7. Generate (`ex07-generate.mlir`)
```c
tensor1d<int32_t> squares(size_t n);               // {0, 1, 4, 9, ...}
tensor2d<float>   transpose(tensor2d<float> m);
```
**Learn:** `tensor.generate`. It takes one size for each `?`, and one block argument for each dimension. No loop and no `tensor.empty`.

**Say it:** `tensor.generate` says what each element is, but not the order to compute them in. An `scf.for` does fix an order. What could a compiler do with that freedom?

**Answer:** The freedom means  that every element is independent by construction, so the compiler
can:
- compute the elements in parallel, on threads or a GPU
- choose the loop order and tiling, for example tiling transpose so that both the reads and the writes stay in cache
- fuse the generate into the op that uses it

With an `scf.for`, it would first have to prove that reordering is safe. The bufferized file shows
bufferization choosing an order itself.

### 8. Matrix multiply (`ex08-matmul.mlir`)
```c
tensor2d<float> matmul(tensor2d<float> a, tensor2d<float> b);
```
**Learn:** a tensor carried through two nested loops. Each level needs its own `iter_args` and its own `scf.yield`.

**Careful:** the inner loop starts from the outer loop's block argument, not from the `tensor.empty`.

**Compare:** the bufferized file with your `memref` exercise 9. Who allocates the result now?

**Answer:** Now `matmul()` allocates the result which is returned to the caller. The caller will
need to free this buffer. The `memref.alloc` comes from the `tensor.generate`.

---

## Part C: Slices and shapes

### 9. Rows and columns (`ex09-slices.mlir`)
```c
float sum_row(tensor2d<float> m, size_t i);
float sum_col(tensor2d<float> m, size_t j);
```
Write one private `@sum` that takes a `tensor<?xf32>`, and call it from both.

**Learn:** `tensor.extract_slice`. It has the same offsets, sizes and strides as `memref.subview`:
```
%row = tensor.extract_slice %m[%i, 0] [1, %cols] [1, 1] : tensor<?x?xf32> to tensor<?xf32>
```
**Compare:** `memref` exercise 14 needed `strided<[?], offset: ?>` and a cast. Why is there none of that here?

**Look:** PASS reports some buffers. Where do they come from? Then run `LAYOUT=infer-layout-map ./run.sh 9`, and compare the count and the type of `@sum`'s argument.

### 10. Insert a slice (`ex10-insert-slice.mlir`)
```c
tensor2d<float> paste(tensor2d<float> m, tensor2d<float> block, size_t r, size_t c);   // block is 2x2
tensor1d<float> concat(tensor1d<float> a, tensor1d<float> b);
```
**Learn:** `tensor.insert_slice`. The types are joined by `into` here, and by `to` in `extract_slice`:
```
%r = tensor.insert_slice %small into %big[offsets] [sizes] [strides] : tensor<2x2xf32> into tensor<?x?xf32>
```
**Look:** which memref op does it become?

### 11. Pad (`ex11-pad.mlir`)
```c
tensor2d<float> pad1(tensor2d<float> m, float v);   // m with a border of v, one element wide
```
**Learn:** `tensor.pad`. Its block gives the value for each new element:
```
%p = tensor.pad %m low[1, 1] high[1, 1] {
^bb0(%i: index, %j: index):
    tensor.yield %v : f32
} : tensor<?x?xf32> to tensor<?x?xf32>
```
**Keep this one in mind:** the capstone uses it.

### 12. Reshape (`ex12-reshape.mlir`)
```c
tensor1d<float> flatten(tensor2d<float> m);
tensor2d<float> pairs(tensor1d<float> v);   // {a, b, c, d} -> {{a, b}, {c, d}};  tensor<?x2xf32>;  even size
tensor1d<float> flat_block(tensor2d<float> m, size_t r, size_t c);   // the 2x2 block at m[r][c], as tensor<4xf32>
```
**Learn:** `tensor.collapse_shape` and `tensor.expand_shape`, with the same brackets as the memref ops.

**Look:** in `memref` exercise 15 you explained why a 2x2 block can't be flattened. Here it can. What did bufferization add to make it work?

---

## Part D: Bufferization and capstone

### 13. Copy or overwrite (`ex13-exchange.mlir`)
Three functions with the same results. Each one puts `v` in `a[i]`, and returns the new tensor and the old element:
```c
struct { tensor1d<float> a; float old; } exchange_late(tensor1d<float> a, size_t i, float v);
struct { tensor1d<float> a; float old; } exchange_early(tensor1d<float> a, size_t i, float v);
struct { tensor1d<float> a; float old; } exchange_kept(tensor1d<float> a, size_t i, float v);
```
- `exchange_late`: insert first, then extract the old element from `%a`.
- `exchange_early`: extract first, then insert.
- `exchange_kept`: the same body as `exchange_early`, but mark the argument `%a: tensor<?xf32> {bufferization.writable = false}`.

**Before you run it:** which of the three will overwrite the caller's array? The test checks that too.

**Learn:** bufferization may write into a function's argument unless you tell it not to. It copies only when somebody still needs the old contents.

**Look:** ask the analysis for its decisions. `"false"` marks an operand that needs a copy:
```
mlir-opt "--one-shot-bufferize=bufferize-function-boundaries test-analysis-only" ex13-exchange.mlir
```

### 14. Tensors inside, memrefs outside (`ex14-bridge.mlir`)
```c
void add_into(memref1d<float> out, memref1d<float> a, memref1d<float> b);   // out = a + b
```
The arguments are memrefs, and the computation is on tensors. Nothing may be allocated.

**Learn:** the two ops that cross the border:
```
%t = bufferization.to_tensor %m restrict : memref<?xf32> to tensor<?xf32>
bufferization.materialize_in_destination %t in writable %out : (tensor<?xf32>, memref<?xf32>) -> ()
```
`restrict` is a promise that no other tensor in the function comes from the same memory. To let bufferization write into the buffer too, use `restrict writable`.

**Careful:** if the test reports a buffer, look at what your loop starts from.

**Say it:** what could go wrong if a caller passed the same buffer for `out` and `a`, and you had written `restrict` on both?

### 15. Tiles (`ex15-tiled.mlir`)
```c
tensor1d<float> add_tiled(tensor1d<float> a, tensor1d<float> b);   // a + b, 4 elements at a time
```
Step by 4. For each tile, take a slice of both inputs, add the two slices with a single `arith.addf`, and insert the result back.

**Learn:** the pattern that `linalg` tiling produces: a loop around `extract_slice`, compute, `insert_slice`.

**Careful:** the size might not be a multiple of 4. The last tile has `min(4, n - i)` elements.

**Look:** the slices cost nothing. What did `extract_slice` and `insert_slice` turn into? (A `memref.copy` from a view to itself is a harmless leftover.)

### 16. Heat (`ex16-heat.mlir`)
```c
tensor2d<float> heat(tensor2d<float> grid, size_t steps);
// one step: each cell becomes the average of its 4 neighbors; outside the grid is 0
```
The test prints a hot bar before and after 20 steps.

Pad the grid with zeros, so that every cell has 4 neighbors. Then generate the next grid from the padded one, and carry it through an `scf.for` over the steps.

**Careful:** padding moves everything by one: cell `(i, j)` is at `(i + 1, j + 1)` in the padded tensor.

**Say it:** count the buffers per step. The `memref` Game of Life needs two buffers in total, which you swap by hand. What did you gain here, and what did it cost?

---

## Op index

| Group | Ops |
|---|---|
| access | `extract insert dim` |
| building | `empty splat from_elements generate` (and `arith.constant dense<...>`) |
| slices | `extract_slice insert_slice pad concat` |
| shapes | `collapse_shape expand_shape reshape cast` |
| to and from memrefs | `bufferization.to_tensor bufferization.materialize_in_destination` |

References: https://mlir.llvm.org/docs/Dialects/TensorOps/ and https://mlir.llvm.org/docs/Bufferization/
