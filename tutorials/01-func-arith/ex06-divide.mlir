// ex06-divide.mlir
// C signature:
//   int32_t  div_trunc(int32_t a, int32_t b);        // toward zero: -7/2 = -3
//   int32_t  div_floor(int32_t a, int32_t b);        // down:        -7/2 = -4
//   int32_t  div_ceil(int32_t a, int32_t b);         // up:           7/2 = 4
//   uint32_t div_unsigned(uint32_t a, uint32_t b);

module {
    func.func @div_trunc(%a: i32, %b: i32) -> i32 {
        %result = arith.divsi %a, %b : i32
        func.return %result : i32
    }

    func.func @div_floor(%a: i32, %b: i32) -> i32 {
        %result = arith.floordivsi %a, %b : i32
        func.return %result : i32
    }

    func.func @div_ceil(%a: i32, %b: i32) -> i32 {
        %result = arith.ceildivsi %a, %b : i32
        func.return %result : i32
    }

    func.func @div_unsigned(%a: i32, %b: i32) -> i32 {
        %result = arith.divui %a, %b : i32
        func.return %result : i32
    }
}
