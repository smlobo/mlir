// ex14-smallest-factor - early exit
// C signature:
//   int32_t smallest_factor(int32_t n);   // smallest d >= 2 that divides n; n >= 2

module {
    func.func @smallest_factor(%n: i32) -> i32 {
        %one_i1 = arith.constant 1 : i1
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %two = arith.constant 2 : i32
        %false = arith.constant false
        %d_dvsbl:2 = scf.while (%d_start = %two, %dvsbl_start = %false) : (i32, i1) -> (i32, i1) {
            %n_mod_d = arith.remsi %n, %d_start : i32
            %dvsbl_d = arith.cmpi eq, %n_mod_d, %zero : i32
            %d_sqrd = arith.muli %d_start, %d_start : i32
            %highest_d = arith.cmpi sgt, %d_sqrd, %n : i32
            %either = arith.ori %dvsbl_d, %highest_d : i1
            %inverse = arith.xori %either, %one_i1 : i1
            scf.condition(%inverse) %d_start, %dvsbl_d : i32, i1
        } do {
        ^bb0(%d_prev: i32, %dvsbl_d: i1):
            %d_next = arith.addi %d_prev, %one : i32
            scf.yield %d_next, %false : i32, i1
        }
        %sf = arith.select %d_dvsbl#1, %d_dvsbl#0, %n : i32
        func.return %sf : i32
    }
}
