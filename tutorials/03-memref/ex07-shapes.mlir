// ex07-shapes - Static & Dynamic shapes
// C signature:
//   float trace3(memref2d<float> m);                          // sum of the diagonal; memref<3x3xf32>
//   void  row_sums(memref1d<float> out, memref2d<float> m);   // out[i] = sum of row i; memref<?x?xf32>

module {
    func.func @trace3(%m: memref<3x3xf32>) -> f32 {
        %zero_f32 = arith.constant 0.0 : f32
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %m, %zero : memref<3x3xf32>
        %diag_sum = scf.for %i = %zero to %n step %one iter_args(%dsum_hdr = %zero_f32) -> (f32) {
            %v = memref.load %m[%i, %i] : memref<3x3xf32>
            %dsum_bdy = arith.addf %dsum_hdr, %v : f32
            scf.yield %dsum_bdy : f32
        }
        func.return %diag_sum : f32
    }

    func.func @row_sums(%out: memref<?xf32>, %m: memref<?x?xf32>) {
        %zero_f32 = arith.constant 0.0 : f32
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n_rows = memref.dim %m, %zero : memref<?x?xf32>
        %n_cols = memref.dim %m, %one : memref<?x?xf32>
        scf.for %i = %zero to %n_rows step %one {
            %r_sum = scf.for %j = %zero to %n_cols step %one iter_args(%rs_hdr = %zero_f32) -> (f32) {
                %v = memref.load %m[%i, %j] : memref<?x?xf32>
                %rs_bdy = arith.addf %rs_hdr, %v : f32
                scf.yield %rs_bdy : f32
            }
            memref.store %r_sum, %out[%i] : memref<?xf32>
        }
        func.return
    }
}
