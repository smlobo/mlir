// ex03-sum - sum
// C signature:
//   float sum_f32(memref1d<float> a);   // size may be 0

module {
    func.func @sum_f32(%a: memref<?xf32>) -> f32 {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xf32>
        %zero_f32 = arith.constant 0.0 : f32
        %sum = scf.for %i = %zero to %n step %one iter_args(%sum_header = %zero_f32) -> (f32) {
            %v = memref.load %a[%i] : memref<?xf32>
            %sum_body = arith.addf %sum_header, %v : f32
            scf.yield %sum_body : f32
        }
        func.return %sum : f32
    }

    func.func @sum_memory(%a: memref<?xf32>) -> f32 {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xf32>
        %zero_f32 = arith.constant 0.0 : f32
        %total = memref.alloca() : memref<f32>
        memref.store %zero_f32, %total[] : memref<f32>
        scf.for %i = %zero to %n step %one {
            %v = memref.load %a[%i] : memref<?xf32>
            %prev_total = memref.load %total[] : memref<f32>
            %new_total = arith.addf %prev_total, %v : f32
            memref.store %new_total, %total[] : memref<f32>
        }
        %final_total = memref.load %total[] : memref<f32>
        func.return %final_total : f32
    }

    func.func @sum_vectorized_addf(%a: memref<?xf32>) -> f32 {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xf32>
        %zero_f32 = arith.constant 0.0 : f32
        %sum = scf.for %i = %zero to %n step %one iter_args(%sum_header = %zero_f32) -> (f32) {
            %v = memref.load %a[%i] : memref<?xf32>
            %sum_body = arith.addf %sum_header, %v fastmath<reassoc> : f32
            scf.yield %sum_body : f32
        }
        func.return %sum : f32
    }
}
