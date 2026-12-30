// ex05-sum - sum
// C signature:
//   int64_t sum_to(size_t n);   // 1 + 2 + ... + n;  sum_to(0) = 0

module {
    func.func @sum_to(%n: index) -> i64 {
        %zero = arith.constant 0 : i64
        %one = arith.constant 1 : index
        %n_plus_1 = arith.addi %n, %one : index
        %r = scf.for %i = %one to %n_plus_1 step %one iter_args(%acc = %zero) -> (i64) {
            %i_i64 = arith.index_cast %i : index to i64
            %next = arith.addi %acc, %i_i64 : i64
            scf.yield %next : i64
        }
        func.return %r : i64
    }
}
