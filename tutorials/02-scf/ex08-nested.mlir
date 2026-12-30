// ex08-nested - nested loops
// C signature:
//   void emit(int32_t x);                                        // written in C
//   void emit_range(int32_t lo, int32_t hi, int32_t step);       // emit lo, lo+step, ... while < hi
//   void emit_triangle(int32_t n);   // for i in 0..n-1, for j in 0..i: emit(i*10 + j)

module {
    func.func private @emit(i32)

    func.func @emit_range(%lo: i32, %hi: i32, %step: i32) {
        scf.for %i = %lo to %hi step %step : i32 {
            func.call @emit(%i) : (i32) -> ()
        }
        func.return
    }

    func.func @emit_triangle(%n: i32) {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        scf.for %i = %zero to %n step %one : i32 {
            %i_plus_1 = arith.addi %i, %one : i32
            scf.for %j = %zero to %i_plus_1 step %one iter_args() -> () : i32 {
                %ten = arith.constant 10 : i32
                %part = arith.muli %i, %ten : i32
                %full = arith.addi %part, %j : i32
                func.call @emit(%full) : (i32) -> ()
            }
        }
        func.return
    }
}
