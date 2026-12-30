// ex07-fib - Fibonacci
// C signature:
//   int64_t fib(size_t n);   // 0, 1, 1, 2, 3, 5, ...

module {
    func.func @fib(%n: index) -> i64 {
        %n_i64 = arith.index_cast %n : index to i64
        %zero = arith.constant 0 : i64
        %one = arith.constant 1 : i64
        %r:2 = scf.for %i = %zero to %n_i64 step %one iter_args(%prev = %one, %prev_prev = %zero) -> (i64, i64) : i64 {
            %next = arith.addi %prev, %prev_prev : i64
            scf.yield %next, %prev : i64, i64
        }
        func.return %r#1 : i64
    }
}
