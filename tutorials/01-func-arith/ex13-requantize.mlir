// ex13-requantize.mlir
// C signature:
//   int32_t requantize(int32_t acc, int32_t mult, int32_t shift, int32_t zero_point);
//      // p = (int64_t)acc * mult
//      // r = (p + (1 << (shift - 1))) >> shift       rounds halves up; 1 <= shift <= 62
//      // return clamp(r + zero_point, -128, 127)

module {
    func.func private @rounding_shift(%p: i64, %s: i64) -> i64 {
        %one = arith.constant 1 : i64
        %s_minus_1 = arith.subi %s, %one : i64
        %pow_s_minus_1 = arith.shli %one, %s_minus_1 : i64
        %sum = arith.addi %p, %pow_s_minus_1 : i64
        %round = arith.shrsi %sum, %s : i64
        func.return %round : i64
    }

    func.func private @clamp_i8(%x: i64) -> i64 {
        %lo = arith.constant -128 : i64
        %hi = arith.constant 127 : i64
        %clamp_lo = arith.maxsi %x, %lo : i64
        %clamp = arith.minsi %clamp_lo, %hi : i64
        func.return %clamp : i64
    }

    func.func @requantize(%acc: i32, %mult: i32, %shift: i32, %zero_point: i32) -> i32 {
        %acc64 = arith.extsi %acc : i32 to i64
        %mult64 = arith.extsi %mult : i32 to i64
        %p = arith.muli %acc64, %mult64 : i64
        %shift64 = arith.extsi %shift : i32 to i64
        %r = func.call @rounding_shift(%p, %shift64) : (i64, i64) -> i64
        %zero_point64 = arith.extsi %zero_point : i32 to i64
        %r_offset = arith.addi %r, %zero_point64 : i64
        %clamp = func.call @clamp_i8(%r_offset) : (i64) -> i64
        %clamp32 = arith.trunci %clamp : i64 to i32
        func.return %clamp32 : i32
    }
}
