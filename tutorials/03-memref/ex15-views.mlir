// ex15-views - Flatten & blocks
// C signature:
//   float sum_all(memref2d<float> m);                          // flatten to 1-D, then use one loop
//   void  zero_block(memref2d<float> m, size_t r, size_t c);   // zero the 2x2 block whose corner is m[r][c]
//   float collapse2d(memref3d<float> m, size_t r, size_t c);   // collapse to 2-D, return [r,c]
//   float expand3d(memref1d<float> m, size_t b, size_t r, size_t c);
//     // expand to 3-D, return [b,r,c]

module {
    func.func @sum_all(%m: memref<?x?xf32>) -> f32 {
        %v = memref.collapse_shape %m [[0, 1]] : memref<?x?xf32> into memref<?xf32>
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %v, %zero : memref<?xf32>
        %zero_f32 = arith.constant 0.0 : f32
        %sum = scf.for %i = %zero to %n step %one iter_args(%sum_header = %zero_f32) -> (f32) {
            %val = memref.load %v[%i] : memref<?xf32>
            %sum_body = arith.addf %sum_header, %val : f32
            scf.yield %sum_body : f32
        }
        func.return %sum : f32
    }

    func.func @zero_block(%m: memref<?x?xf32>, %r: index, %c: index) {
        %sub_m = memref.subview %m[%r, %c] [2, 2] [1, 1] : memref<?x?xf32> to
            memref<2x2xf32, strided<[?, 1], offset: ?>>

        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %two = arith.constant 2 : index
        %zero_f32 = arith.constant 0.0 : f32

        scf.for %i = %zero to %two step %one {
            scf.for %j = %zero to %two step %one {
                memref.store %zero_f32, %sub_m[%i, %j] : memref<2x2xf32, strided<[?, 1], offset: ?>>
            }
        }
        func.return
    }

    func.func @collapse2d(%t: memref<?x?x?xf32>, %r: index, %c: index) -> f32 {
        %m = memref.collapse_shape %t [[0, 1], [2]] : memref<?x?x?xf32> into memref<?x?xf32>
        %val = memref.load %m[%r, %c] : memref<?x?xf32>
        func.return %val : f32
    }

    func.func @expand3d(%v: memref<?xf32>, %b: index, %r: index, %c: index) -> f32 {
        %zero = arith.constant 0 : index
        %ten = arith.constant 10 : index

        %n = memref.dim %v, %zero : memref<?xf32>
        %d0 = arith.divui %n, %ten : index
        %t = memref.expand_shape %v [[0, 1, 2]] output_shape [%d0, 2, 5]
            : memref<?xf32> into memref<?x2x5xf32>
        %val = memref.load %t[%b, %r, %c] : memref<?x2x5xf32>
        func.return %val : f32
    }
}
