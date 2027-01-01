// ex13-days - Constant tables
// C signature:
//   int32_t days_in_month(size_t month);   // 1 = January; February has 28

module {
    memref.global "private" constant @days : memref<12xi32> =
        dense<[31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]>

    func.func @days_in_month(%month: index) -> i32 {
        %one = arith.constant 1 : index
        %month_offset = arith.subi %month, %one : index
        %table = memref.get_global @days : memref<12xi32>
        %days = memref.load %table[%month_offset] : memref<12xi32>
        func.return %days : i32
    }
}
