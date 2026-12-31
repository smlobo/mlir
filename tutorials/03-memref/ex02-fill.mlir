// ex02-fill - fill
// C signature:
//   void fill(memref1d<float> a, float v);   // a[i] = v
//   void iota(memref1d<int32_t> a);          // a[i] = i

module {
    func.func @fill(%a: memref<?xf32>, %v: f32) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xf32>
        scf.for %i = %zero to %n step %one {
            memref.store %v, %a[%i] : memref<?xf32>
        }
        func.return
    }

    func.func @iota(%a: memref<?xi32>) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xi32>
        scf.for %i = %zero to %n step %one {
            %i_i32 = arith.index_cast %i : index to i32
            memref.store %i_i32, %a[%i] : memref<?xi32>
        }
        func.return
    }
}
