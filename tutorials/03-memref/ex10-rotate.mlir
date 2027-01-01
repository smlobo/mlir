// ex10-rotate - a temp buffer
// C signature:
//   void rotate_left(memref1d<int32_t> a, size_t k);   // {1,2,3,4,5}, k=2 -> {3,4,5,1,2};  k < size

module {
    func.func @rotate_left(%a: memref<?xi32>, %k: index) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xi32>
        %b = memref.alloc(%n) : memref<?xi32>
        memref.copy %a, %b : memref<?xi32> to memref<?xi32>
        scf.for %i = %zero to %n step %one {
            %k_i = arith.addi %i, %k : index
            %k_rot = arith.remui %k_i, %n : index
            %v = memref.load %b[%k_rot] : memref<?xi32>
            memref.store %v, %a[%i] : memref<?xi32>
        }
        memref.dealloc %b : memref<?xi32>
        func.return
    }
}
