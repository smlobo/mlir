// ex03-report - if with an effect
// C signature:
//   void report(int32_t x);               // written in C: declare it and call it
//   void report_if_negative(int32_t x);   // you write this: if (x < 0) report(x);

module {
    func.func private @report(%x: i32)

    func.func @report_if_negative(%x: i32) {
        %zero = arith.constant 0 : i32
        %x_slt_0 = arith.cmpi slt, %x, %zero : i32
        scf.if %x_slt_0 {
            func.call @report(%x) : (i32) -> ()
        }
        func.return
    }
}
