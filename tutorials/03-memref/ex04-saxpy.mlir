// ex04-saxpy - SAXPY
// C signature:
//   void saxpy(memref1d<float> y, memref1d<float> x, float a);   // y[i] += a * x[i]

module {
    func.func @saxpy(%y: memref<?xf32>, %x: memref<?xf32>, %a: f32) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %y, %zero : memref<?xf32>
        scf.for %i = %zero to %n step %one {
            %y_v = memref.load %y[%i] : memref<?xf32>
            %x_v = memref.load %x[%i] : memref<?xf32>
            %ax = arith.mulf %x_v, %a : f32
            %axpy = arith.addf %y_v, %ax : f32
            memref.store %axpy, %y[%i] : memref<?xf32>
        }
        func.return
    }

    func.func @saxpy_fused(%y: memref<?xf32>, %x: memref<?xf32>, %a: f32) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %y, %zero : memref<?xf32>
        scf.for %i = %zero to %n step %one {
            %y_v = memref.load %y[%i] : memref<?xf32>
            %x_v = memref.load %x[%i] : memref<?xf32>
            %ax = arith.mulf %x_v, %a fastmath<contract> : f32
            %axpy = arith.addf %y_v, %ax fastmath<contract> : f32
            memref.store %axpy, %y[%i] : memref<?xf32>
        }
        func.return
    }
}
