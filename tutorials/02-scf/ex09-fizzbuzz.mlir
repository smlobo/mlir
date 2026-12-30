// ex09-fizzbuzz - FizzBuzz
// C signature:
//   void number(int32_t x);  void fizz(void);  void buzz(void);  void fizzbuzz(void);   // written in C
//   void play(int32_t n);    // for i in 1..n, call exactly one of them

module {
    func.func private @number(i32)
    func.func private @fizz()
    func.func private @buzz()
    func.func private @fizzbuzz()

    func.func @play(%n: i32) {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %three = arith.constant 3 : i32
        %five = arith.constant 5 : i32
        %fifteen = arith.constant 15 : i32
        %n_plus_1 = arith.addi %n, %one : i32
        scf.for %i = %one to %n_plus_1 step %one : i32 {
            %rem_15 = arith.remsi %i, %fifteen : i32
            %dvsbl_15 = arith.cmpi eq, %rem_15, %zero : i32
            scf.if %dvsbl_15 {
                func.call @fizzbuzz() : () -> ()
            } else {
                %rem_3 = arith.remsi %i, %three : i32
                %dvsbl_3 = arith.cmpi eq, %rem_3, %zero : i32
                scf.if %dvsbl_3 {
                    func.call @fizz() : () -> ()
                } else {
                    %rem_5 = arith.remsi %i, %five : i32
                    %dvsbl_5 = arith.cmpi eq, %rem_5, %zero : i32
                    scf.if %dvsbl_5 {
                        func.call @buzz() : () -> ()
                    } else {
                        func.call @number(%i) : (i32) -> ()
                    }
                }
            }
        }
        func.return
    }
}
