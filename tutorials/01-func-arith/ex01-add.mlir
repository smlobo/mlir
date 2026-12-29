// ex01-add.mlir
// C signature:
//   int32_t add_i32(int32_t a, int32_t b);
//   double  add_f64(double a, double b);

module {
  func.func @add_i32(%a: i32, %b: i32) -> i32 {
    %c = arith.addi %a, %b : i32
    func.return %c : i32
  }

  func.func @add_f64(%a: f64, %b: f64) -> f64 {
    %c = arith.addf %a, %b : f64
    func.return %c : f64
  }
}
