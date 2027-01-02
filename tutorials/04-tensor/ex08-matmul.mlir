// ex08-matmul - Matrix multiply
// C signature:
//   tensor2d<float> matmul(tensor2d<float> a, tensor2d<float> b);

module {
    func.func @matmul(%a: tensor<?x?xf32>, %b: tensor<?x?xf32>) -> tensor<?x?xf32> {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %zero_f32 = arith.constant 0.0 : f32

        %nrows = tensor.dim %a, %zero : tensor<?x?xf32>
        %ncols = tensor.dim %b, %one : tensor<?x?xf32>
        %n = tensor.dim %a, %one : tensor<?x?xf32>

        %m = tensor.generate %nrows, %ncols {
        ^bb0(%i: index, %j: index):
            %v = scf.for %k = %zero to %n step %one iter_args(%v_hdr = %zero_f32) -> (f32) {
                %av = tensor.extract %a[%i, %k] : tensor<?x?xf32>
                %bv = tensor.extract %b[%k, %j] : tensor<?x?xf32>
                %mul = arith.mulf %av, %bv : f32
                %v_bdy = arith.addf %v_hdr, %mul : f32
                scf.yield %v_bdy : f32
            }
            tensor.yield %v : f32
        } : tensor<?x?xf32>

        func.return %m : tensor<?x?xf32>
    }
}
