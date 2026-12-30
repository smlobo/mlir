// ex02-checked-div - checked division
// C signature:
//   typedef struct { int64_t ok, quot; } checked_t;
//   checked_t checked_div(int64_t a, int64_t b);   // b == 0 ? {0, 0} : {1, a / b}

module {
    func.func @checked_div(%a: i64, %b: i64) -> (i64, i64) {
        %zero = arith.constant 0 : i64
        %b_zero = arith.cmpi eq, %b, %zero : i64
        %ok_quotient:2 = scf.if %b_zero -> (i64, i64) {
            scf.yield %zero, %zero : i64, i64
        } else {
            %one = arith.constant 1 : i64
            %quotient = arith.divsi %a, %b : i64
            scf.yield %one, %quotient : i64, i64
        }
        func.return %ok_quotient#0, %ok_quotient#1 : i64, i64
    }
}
