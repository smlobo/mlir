// ex12-distinct - Stack memory
// C signature:
//   int32_t count_distinct(memref1d<int8_t> a);   // how many different byte values appear

module {
    func.func @count_distinct(%a: memref<?xi8>) -> i32 {
        // constants
        %false = arith.constant false
        %true = arith.constant true
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %256 = arith.constant 256 : index
        %zero_i32 = arith.constant 0 : i32
        %one_i32 = arith.constant 1 : i32

        // Initialize map
        %map = memref.alloca() : memref<256xi1>
        scf.for %i = %zero to %256 step %one {
            memref.store %false, %map[%i] : memref<256xi1>
        }
        // Iterate counting distinct chars
        %n = memref.dim %a, %zero : memref<?xi8>
        %count = scf.for %i = %zero to %n step %one iter_args(%c_hdr = %zero_i32) -> (i32) {
            %v = memref.load %a[%i] : memref<?xi8>
            %v_index = arith.index_castui %v : i8 to index
            %not_distinct = memref.load %map[%v_index] : memref<256xi1>
            %increment = arith.select %not_distinct, %zero_i32, %one_i32 : i32
            %c_bdy = arith.addi %c_hdr, %increment : i32
            memref.store %true, %map[%v_index] : memref<256xi1>
            scf.yield %c_bdy : i32
        }
        func.return %count : i32
    }
}
