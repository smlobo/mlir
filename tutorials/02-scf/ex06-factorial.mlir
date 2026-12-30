// ex06-factorial - factorial
// C signature:
//   int64_t factorial(int32_t n);   // factorial(0) = 1

module {
    func.func @factorial(%n: i32) -> i64 {
        %n_i64 = arith.extsi %n : i32 to i64
        %one = arith.constant 1 : i64
        %n_plus_1 = arith.addi %n_i64, %one : i64
        %r = scf.for %i = %one to %n_plus_1 step %one iter_args(%acc = %one) -> (i64) : i64 {
            %next = arith.muli %acc, %i : i64
            scf.yield %next : i64
        }
        func.return %r : i64
    }
}
