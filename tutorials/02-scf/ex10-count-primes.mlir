// ex10-count-primes - count primes
// C signature:
//   int32_t count_primes(int32_t n);   // primes less than n; n >= 2

module {
    func.func @count_primes(%n: i32) -> i32 {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %two = arith.constant 2 : i32
        %true = arith.constant true
        %count = scf.for %i = %two to %n step %one iter_args(%acc = %zero) -> (i32) : i32 {
            %is_prime = scf.for %j = %two to %i step %one iter_args(%still_prime = %true) -> (i1) : i32 {
                %curr_prime = scf.if %still_prime -> (i1) {
                    %rem_j = arith.remsi %i, %j : i32
                    %not_dvsbl_j = arith.cmpi ne, %rem_j, %zero : i32
                    scf.yield %not_dvsbl_j : i1
                } else {
                    scf.yield %still_prime : i1
                }
                scf.yield %curr_prime : i1
            }
            %curr_count = scf.if %is_prime -> (i32) {
                %increment = arith.addi %acc, %one : i32
                scf.yield %increment : i32
            } else {
                scf.yield %acc : i32
            }
            scf.yield %curr_count : i32
        }
        func.return %count : i32
    }

    func.func @count_primes_no_outer_if(%n: i32) -> i32 {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %two = arith.constant 2 : i32
        %true = arith.constant true
        %count = scf.for %i = %two to %n step %one iter_args(%acc = %zero) -> (i32) : i32 {
            %is_prime = scf.for %j = %two to %i step %one iter_args(%still_prime = %true) -> (i1) : i32 {
                %curr_prime = scf.if %still_prime -> (i1) {
                    %rem_j = arith.remsi %i, %j : i32
                    %not_dvsbl_j = arith.cmpi ne, %rem_j, %zero : i32
                    scf.yield %not_dvsbl_j : i1
                } else {
                    scf.yield %still_prime : i1
                }
                scf.yield %curr_prime : i1
            }
            %increment_by = arith.select %is_prime, %one, %zero : i32
            %curr_count = arith.addi %acc, %increment_by : i32
            scf.yield %curr_count : i32
        }
        func.return %count : i32
    }
}
