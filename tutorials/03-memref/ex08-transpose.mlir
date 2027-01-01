// ex08-transpose - Transpose
// C signature:
//   void transpose(memref2d<float> out, memref2d<float> in);   // out[j][i] = in[i][j]

module {
    func.func @transpose(%out: memref<?x?xf32>, %in: memref<?x?xf32>) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n_rows = memref.dim %in, %zero : memref<?x?xf32>
        %n_cols = memref.dim %in, %one : memref<?x?xf32>
        scf.for %i = %zero to %n_rows step %one {
            scf.for %j = %zero to %n_cols step %one {
                %v = memref.load %in[%i, %j] : memref<?x?xf32>
                memref.store %v, %out[%j, %i] : memref<?x?xf32>
            }
        }
        func.return
    }
}
