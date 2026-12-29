// ex08-casts.mlir
// C signature:
//   float   average(int32_t a, int32_t b);     // (a + b) / 2 as a float: average(3, 4) = 3.5
//   int32_t trunc_to_int(float x);             // C cast: -1.7 -> -1
//   int64_t mul_wide(int32_t a, int32_t b);    // full 64-bit product
//   int32_t low_byte_unsigned(int32_t x);      // 0x12F0 -> 240
//   int32_t low_byte_signed(int32_t x);        // 0x12F0 -> -16

module {
    func.func @average(%a: i32, %b: i32) -> f32 {
        %a_float = arith.sitofp %a : i32 to f32
        %b_float = arith.sitofp %b : i32 to f32
        %sum = arith.addf %a_float, %b_float : f32
        %n = arith.constant 2.0 : f32
        %result = arith.divf %sum, %n : f32
        func.return %result : f32
    }

    func.func @trunc_to_int(%x: f32) -> i32 {
        %result = arith.fptosi %x : f32 to i32
        func.return %result : i32
    }

    func.func @mul_wide(%a: i32, %b: i32) -> i64 {
        %a64 = arith.extsi %a : i32 to i64
        %b64 = arith.extsi %b : i32 to i64
        %result = arith.muli %a64, %b64 : i64
        func.return %result : i64
    }

    func.func @low_byte_unsigned(%x: i32) -> i32 {
        %x8 = arith.trunci %x : i32 to i8
        %u32 = arith.extui %x8 : i8 to i32
        func.return %u32 : i32
    }

    func.func @low_byte_signed(%x: i32) -> i32 {
        %x8 = arith.trunci %x : i32 to i8
        %s32 = arith.extsi %x8 : i8 to i32
        func.return %s32 : i32
    }
}
