// ex01-if - If with a value
// C signature:
//   int32_t abs_diff(int32_t a, int32_t b);   // |a - b|
//   int32_t sign(int32_t x);                  // -1, 0 or 1

module {
    func.func @abs_diff(%a: i32, %b: i32) -> i32 {
        %a_gt_b = arith.cmpi sgt, %a, %b : i32
        %r = scf.if %a_gt_b -> (i32) {
            %a_minus_b = arith.subi %a, %b : i32
            scf.yield %a_minus_b : i32
        } else {
            %b_minus_a = arith.subi %b, %a : i32
            scf.yield %b_minus_a : i32
        }
        func.return %r : i32
    }

    func.func @sign(%x: i32) -> i32 {
        %zero = arith.constant 0 : i32
        %x_zero = arith.cmpi eq, %x, %zero : i32
        %r = scf.if %x_zero -> (i32) {
            scf.yield %zero : i32
        } else {
            %x_gt_0 = arith.cmpi sgt, %x, %zero : i32
            %inner_r = scf.if %x_gt_0 -> (i32) {
                %one = arith.constant 1 : i32
                scf.yield %one : i32
            } else {
                %minus_one = arith.constant -1 : i32
                scf.yield %minus_one : i32
            }
            scf.yield %inner_r : i32
        }
        func.return %r : i32
    }
}
