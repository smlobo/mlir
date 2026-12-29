// ex05-indirect.mlir
// C signature:
//   int32_t apply_twice(int32_t (*f)(int32_t), int32_t x);   // f(f(x))
//   int32_t quadruple(int32_t x);   // apply_twice with a private @double

module {
    func.func @apply_twice(%f: (i32) -> i32, %x: i32) -> i32 {
        %first = func.call_indirect %f(%x) : (i32) -> i32
        %second = func.call_indirect %f(%first) : (i32) -> i32
        func.return %second : i32
    }

    func.func private @double(%x: i32) -> i32 {
        %double = arith.addi %x, %x : i32
        func.return %double : i32
    }

    func.func @quadruple(%x: i32) -> i32 {
        %double_fp = func.constant @double : (i32) -> i32
        %quadruple = func.call @apply_twice(%double_fp, %x) : ((i32) -> i32, i32) -> i32
        func.return %quadruple : i32
    }
}
