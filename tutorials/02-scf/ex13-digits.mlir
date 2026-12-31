// ex13-digits - do while
// C signature:
//   int32_t num_digits(int32_t n);   // decimal digits; num_digits(0) = 1; n >= 0

module {
    func.func @num_digits(%n: i32) -> i32 {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %ten = arith.constant 10 : i32
        %n_count:2 = scf.while (%n_start = %n, %count_start = %zero) : (i32, i32) -> (i32, i32) {
            %n_next = arith.divsi %n_start, %ten : i32
            %count_next = arith.addi %count_start, %one : i32
            %n_not_zero = arith.cmpi ne, %n_next, %zero : i32
            scf.condition(%n_not_zero) %n_next, %count_next : i32, i32
        } do {
        ^bb0(%n_next: i32, %count_next: i32):
            scf.yield %n_next, %count_next : i32, i32
        }
        func.return %n_count#1 : i32
    }
}
