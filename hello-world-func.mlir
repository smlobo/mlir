// Hello world in the func + arith dialects

module {
    func.func private @puts(!llvm.ptr) -> i32

    llvm.mlir.global internal constant @hw("Hello, world!\00") : !llvm.array<14 x i8>

    func.func @main() -> i32 {
        %message = llvm.mlir.addressof @hw : !llvm.ptr
        %unused = func.call @puts(%message) : (!llvm.ptr) -> i32
        %zero = arith.constant 0 : i32
        func.return %zero : i32
    }
}
