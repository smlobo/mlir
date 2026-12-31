// ex12-collatz - collatz
// C signature:
//   int32_t collatz(int64_t n);   // steps to reach 1: n even -> n/2, n odd -> 3n+1

module {
    func.func @collatz(%n: i64) -> i32 {
        %one_i32 = arith.constant 1 : i32
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i64
        %two = arith.constant 2 : i64
        %three = arith.constant 3 : i64
        %n_count:2 = scf.while (%n_start = %n, %count_start = %zero) : (i64, i32) -> (i64, i32) {
            %n_not_one = arith.cmpi ne, %n_start, %one : i64
            scf.condition(%n_not_one) %n_start, %count_start : i64, i32
        } do {
        ^bb0(%n_start: i64, %count_start: i32):
            %n_mod_2 = arith.remsi %n_start, %two : i64
            %n_even = arith.cmpi ne, %n_mod_2, %one : i64
            %n_next = scf.if %n_even -> (i64) {
                %n_half = arith.divsi %n_start, %two : i64
                scf.yield %n_half : i64
            } else {
                %n_3 = arith.muli %n_start, %three : i64
                %n_3_plus_1 = arith.addi %n_3, %one : i64
                scf.yield %n_3_plus_1 : i64
            }
            %count_next = arith.addi %count_start, %one_i32 : i32
            scf.yield %n_next, %count_next : i64, i32
        }
        func.return %n_count#1 : i32
    }
}
