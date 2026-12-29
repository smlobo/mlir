// ex10-index.mlir
// C signature:
//   size_t  offset2d(size_t i, size_t j, size_t ncols);          // i*ncols + j, using index
//   int32_t offset2d_i32(int32_t i, int32_t j, int32_t ncols);   // cast, call offset2d, cast back

module {
    func.func @offset2d(%i: index, %j: index, %ncols: index) -> index {
        %row_offset = arith.muli %i, %ncols : index
        %offset = arith.addi %row_offset, %j : index
        func.return %offset : index
    }

    func.func @offset2d_i32(%i: i32, %j: i32, %ncols: i32) -> i32 {
        %i_index = arith.index_cast %i : i32 to index
        %j_index = arith.index_cast %j : i32 to index
        %ncols_index = arith.index_cast %ncols : i32 to index
        %offset_index = func.call @offset2d(%i_index, %j_index, %ncols_index) : (index, index, index) -> index
        %offset = arith.index_cast %offset_index : index to i32
        func.return %offset : i32
    }
}
