// ex06-weekday - Day of the week
// C signature:
//   int32_t weekday(int32_t y, int32_t m, int32_t d);   // 0 = Sunday;  m = 1 for January
//   // if (m < 3) y -= 1;
//   // return (y + y/4 - y/100 + y/400 + t[m-1] + d) % 7;
//   // t = {0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4}

module {
    func.func @weekday(%y: i32, %m: i32, %d: i32) -> i32 {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %three = arith.constant 3 : i32
        %four = arith.constant 4 : i32
        %seven = arith.constant 7 : i32
        %100 = arith.constant 100 : i32
        %400 = arith.constant 400 : i32
        %t = arith.constant dense<[-1, 0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4]> : tensor<13xi32>

        %m_lt_3 = arith.cmpi slt, %m, %three : i32
        %y_off = arith.select %m_lt_3, %one, %zero : i32
        %y_mod = arith.subi %y, %y_off : i32

        %y4 = arith.divsi %y_mod, %four : i32
        %y100 = arith.divsi %y_mod, %100 : i32
        %y400 = arith.divsi %y_mod, %400 : i32

        %m_index = arith.index_cast %m : i32 to index
        %tm = tensor.extract %t[%m_index] : tensor<13xi32>

        %sum1 = arith.addi %y_mod, %y4 : i32
        %sum2 = arith.subi %sum1, %y100 : i32
        %sum3 = arith.addi %sum2, %y400 : i32
        %sum4 = arith.addi %sum3, %tm : i32
        %sum5 = arith.addi %sum4, %d : i32

        %r = arith.remsi %sum5, %seven : i32
        func.return %r : i32
    }
}
