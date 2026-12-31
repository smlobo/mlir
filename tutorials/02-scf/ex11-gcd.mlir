// ex11-gcd - GCD
// C signature:
//   int32_t gcd(int32_t a, int32_t b);   // while (b != 0) { a, b = b, a % b }   a, b >= 0

module {
    func.func @gcd(%a: i32, %b: i32) -> i32 {
        %zero = arith.constant 0 : i32
        %gcd:2 = scf.while (%x = %a, %y = %b) : (i32, i32) -> (i32, i32) {
            %b_not_zero = arith.cmpi ne, %y, %zero : i32
            scf.condition(%b_not_zero) %x, %y : i32, i32
        } do {
        ^bb0(%x: i32, %y: i32):
            %x_next = arith.addi %y, %zero : i32
            %y_next = arith.remsi %x, %y : i32
            scf.yield %x_next, %y_next : i32, i32
        }
        func.return %gcd#0 : i32
    }
}
