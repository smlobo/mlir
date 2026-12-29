// ex09-bits.mlir
// C signature:
//   int32_t is_pow2(int32_t x);                   // 1 or 0; is_pow2(0) = 0; x >= 0
//   int32_t align_up(int32_t x, int32_t align);   // next multiple of align, a power of two

module {
    // (x != 0) && !(x & (x-1))
    func.func @is_pow2(%x: i32) -> i32 {
        %one = arith.constant 1 : i32
        %x_minus_1 = arith.subi %x, %one : i32
        %not_pow_2 = arith.andi %x, %x_minus_1 : i32
        %not_pow_2_reduce = arith.minui %not_pow_2, %one : i32
        %pow_2 = arith.xori %not_pow_2_reduce, %one : i32
        %not_zero = arith.minui %x, %one : i32
        %zero_case = arith.andi %not_zero, %pow_2 : i32
        func.return %zero_case : i32
    }

    // (x != 0) && !(x & (x-1))
    func.func @is_pow2_cmpi(%x: i32) -> i32 {
        %one = arith.constant 1 : i32
        %x_minus_1 = arith.subi %x, %one : i32
        %not_pow_2 = arith.andi %x, %x_minus_1 : i32
        %zero = arith.constant 0 : i32
        %is_pow_2 = arith.cmpi eq, %not_pow_2, %zero : i32
        %is_nonzero = arith.cmpi ne, %x, %zero : i32
        %result_i1 = arith.andi %is_nonzero, %is_pow_2 : i1
        %result = arith.extui %result_i1 : i1 to i32
        func.return %result : i32
    }

    // (x + a - 1) & ~(a - 1)
    func.func @align_up(%x: i32, %align: i32) -> i32 {
        %one = arith.constant 1 : i32
        %align_minus_1 = arith.subi %align, %one : i32
        %all_ones = arith.constant -1 : i32
        %align_mask = arith.xori %align_minus_1, %all_ones : i32
        %up = arith.addi %x, %align_minus_1 : i32
        %result = arith.andi %up, %align_mask : i32
        func.return %result : i32
    }
}
