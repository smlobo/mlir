// ex09-matmul - Matrix multiply
// C signature:
//   void matmul(memref2d<float> c, memref2d<float> a, memref2d<float> b);   // c = a * b

module {
    func.func @matmul(%c: memref<?x?xf32>, %a: memref<?x?xf32>, %b: memref<?x?xf32>) {
        %zero_f32 = arith.constant 0.0 : f32
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %c_rows = memref.dim %c, %zero : memref<?x?xf32>
        %c_cols = memref.dim %c, %one : memref<?x?xf32>
        %cols = memref.dim %a, %one : memref<?x?xf32>
        scf.for %i = %zero to %c_rows step %one {
            scf.for %j = %zero to %c_cols step %one {
                %ma = scf.for %k = %zero to %cols step %one iter_args(%ma_hdr = %zero_f32)
                        -> (f32) {
                    %a_val = memref.load %a[%i, %k] : memref<?x?xf32>
                    %b_val = memref.load %b[%k, %j] : memref<?x?xf32>
                    %ab_mul = arith.mulf %a_val, %b_val : f32
                    %ma_bdy = arith.addf %ma_hdr, %ab_mul : f32
                    scf.yield %ma_bdy : f32
                }
                memref.store %ma, %c[%i, %j] : memref<?x?xf32>
            }
        }
        func.return
    }

    func.func @matmul_outer(%c: memref<?x?xf32>, %a: memref<?x?xf32>, %b: memref<?x?xf32>) {
        %zero_f32 = arith.constant 0.0 : f32
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %c_rows = memref.dim %c, %zero : memref<?x?xf32>
        %c_cols = memref.dim %c, %one : memref<?x?xf32>
        %com_dim = memref.dim %a, %one : memref<?x?xf32>
        scf.for %k = %zero to %com_dim step %one {
            scf.for %i = %zero to %c_rows step %one {
                scf.for %j = %zero to %c_cols step %one {
                    %a_val = memref.load %a[%i, %k] : memref<?x?xf32>
                    %b_val = memref.load %b[%k, %j] : memref<?x?xf32>
                    %ab_mul = arith.mulf %a_val, %b_val : f32
                    %c_val = memref.load %c[%i, %j] : memref<?x?xf32>
                    %first_time = arith.cmpi eq, %k, %zero : index
                    %c_prev = arith.select %first_time, %zero_f32, %c_val : f32
                    %sum = arith.addf %c_prev, %ab_mul : f32
                    memref.store %sum, %c[%i, %j] : memref<?x?xf32>
                }
            }
        }
        func.return
    }
}
