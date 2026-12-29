// ex03-call.mlir
// C signature:
//   int32_t sum_of_squares(int32_t a, int32_t b);   // a*a + b*b

module {
    func.func private @square(%a: i32) -> i32 {
        %squared = arith.muli %a, %a : i32
        func.return %squared : i32
    }

    func.func @sum_of_squares(%a: i32, %b: i32) -> i32 {
        %a_squared = func.call @square(%a) : (i32) -> i32
        %b_squared = func.call @square(%b) : (i32) -> i32
        %sum = arith.addi %a_squared, %b_squared : i32
        func.return %sum : i32
    }
}
