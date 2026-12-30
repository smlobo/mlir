// ex04-switch - switch
// C signature:
//   int32_t calc(size_t op, int32_t a, int32_t b);   // op 0: a+b, 1: a-b, 2: a*b, otherwise 0

module {
    func.func @calc(%op: index, %a: i32, %b: i32) -> i32 {
        %r = scf.index_switch %op -> i32
            case 0 {
                %a_plus_b = arith.addi %a, %b : i32
                scf.yield %a_plus_b : i32
            }
            case 1 {
                %a_minus_b = arith.subi %a, %b : i32
                scf.yield %a_minus_b : i32
            }
            case 2 {
                %a_into_b = arith.muli %a, %b : i32
                scf.yield %a_into_b : i32
            }
            default {
                %zero = arith.constant 0 : i32
                scf.yield %zero : i32
            }
        func.return %r : i32
    }
}
