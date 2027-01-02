// ex04-saxpy - Single precision a.x + y
// C signature:
//   tensor1d<float> saxpy(tensor1d<float> y, tensor1d<float> x, float a);         // with a loop
//   tensor1d<float> saxpy_whole(tensor1d<float> y, tensor1d<float> x, float a);   // without a loop
//   // both return y + a * x

module {
    func.func @saxpy(%y: tensor<?xf32>, %x: tensor<?xf32>, %a: f32) -> tensor<?xf32> {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = tensor.dim %y, %zero : tensor<?xf32>
        %r_ini = tensor.empty(%n) : tensor<?xf32>
        %r = scf.for %i = %zero to %n step %one iter_args(%r_hdr = %r_ini) -> tensor<?xf32> {
            %y_val = tensor.extract %y[%i] : tensor<?xf32>
            %x_val = tensor.extract %x[%i] : tensor<?xf32>
            %ax = arith.mulf %x_val, %a : f32
            %axpy = arith.addf %ax, %y_val : f32
            %r_bdy = tensor.insert %axpy into %r_hdr[%i] : tensor<?xf32>
            scf.yield %r_bdy : tensor<?xf32>
        }
        func.return %r: tensor<?xf32>
    }

    func.func @saxpy_whole(%y: tensor<?xf32>, %x: tensor<?xf32>, %a: f32) -> tensor<?xf32> {
        %zero = arith.constant 0 : index
            %n = tensor.dim %y, %zero : tensor<?xf32>
        %at = tensor.splat %a[%n] : tensor<?xf32>
        %ax = arith.mulf %at, %x : tensor<?xf32>
        %axpy = arith.addf %ax, %y : tensor<?xf32>
        func.return %axpy: tensor<?xf32>
    }

    func.func @saxpy_whole_fused(%y: tensor<?xf32>, %x: tensor<?xf32>, %a: f32) -> tensor<?xf32> {
        %zero = arith.constant 0 : index
            %n = tensor.dim %y, %zero : tensor<?xf32>
        %at = tensor.splat %a[%n] : tensor<?xf32>
        %ax = arith.mulf %at, %x fastmath<contract> : tensor<?xf32>
        %axpy = arith.addf %ax, %y fastmath<contract> : tensor<?xf32>
        func.return %axpy: tensor<?xf32>
    }
}
