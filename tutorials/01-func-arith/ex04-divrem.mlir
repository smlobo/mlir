// ex04-divrem.mlir
// C signature:
//   typedef struct { int64_t quot, rem; } divrem_t;
//   divrem_t divrem(int64_t a, int64_t b);   // return two i64 results, not a struct
//   int64_t  rebuild(int64_t a, int64_t b);  // call divrem, then compute quot*b + rem

module {
    func.func @divrem(%a: i64, %b: i64) -> (i64, i64) {
        %quotient = arith.divsi %a, %b : i64
        %remainder = arith.remsi %a, %b : i64
        func.return %quotient, %remainder : i64, i64
    }

    func.func @rebuild(%a: i64, %b: i64) -> i64 {
        %div_result:2 = func.call @divrem(%a, %b) : (i64, i64) -> (i64, i64)
        %multiple = arith.muli %div_result#0, %b : i64
        %original_a = arith.addi %multiple, %div_result#1 : i64
        func.return %original_a : i64
    }
}
