// ex14-subview - Rows & columns
// C signature:
//   float sum_row(memref2d<float> m, size_t i);
//   float sum_col(memref2d<float> m, size_t j);

!view = memref<?xf32, strided<[?], offset: ?>>

module {
    func.func private @sum(%v: !view) -> f32 {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %v, %zero : !view
        %zero_f32 = arith.constant 0.0 : f32
        %sum = scf.for %i = %zero to %n step %one iter_args(%sum_header = %zero_f32) -> (f32) {
            %val = memref.load %v[%i] : !view
            %sum_body = arith.addf %sum_header, %val : f32
            scf.yield %sum_body : f32
        }
        func.return %sum : f32
    }

    func.func @sum_row(%m: memref<?x?xf32>, %i: index) -> f32 {
        %one = arith.constant 1 : index
        %ncols = memref.dim %m, %one : memref<?x?xf32>
        %row = memref.subview %m[%i, 0] [1, %ncols] [1, 1] : memref<?x?xf32> to memref<?xf32, strided<[1], offset: ?>>
        %rrow = memref.cast %row : memref<?xf32, strided<[1], offset: ?>> to !view
        %r = func.call @sum(%rrow) : (!view) -> f32
        func.return %r : f32
    }

    func.func @sum_col(%m: memref<?x?xf32>, %j: index) -> f32 {
        %zero = arith.constant 0 : index
        %nrows = memref.dim %m, %zero : memref<?x?xf32>
        %col = memref.subview %m[0, %j] [%nrows, 1] [1, 1] : memref<?x?xf32> to !view
        %r = func.call @sum(%col) : (!view) -> f32
        func.return %r : f32
    }
}
