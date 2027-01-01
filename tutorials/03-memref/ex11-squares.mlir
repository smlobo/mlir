// ex11-squares - Return a buffer
// C signature:
//   memref1d<int32_t> squares(size_t n);   // a new buffer holding 0, 1, 4, 9, ...

module {
    func.func @squares(%n: index) -> memref<?xi32> {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %a = memref.alloc(%n) : memref<?xi32>
        scf.for %i = %zero to %n step %one {
            %i_i32 = arith.index_cast %i : index to i32
            %i_sq = arith.muli %i_i32, %i_i32 : i32
            memref.store %i_sq, %a[%i] : memref<?xi32>
        }
        func.return %a : memref<?xi32>
    }
}
