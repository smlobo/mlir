// ex02-c-to-f.mlir (Celsius to Fahrenheit)
// C signature:
//   float c_to_f(float c);   // c * 1.8 + 32

module {
  func.func @c_to_f(%c: f32) -> f32 {
    %scale = arith.constant 1.8 : f32
    %offset = arith.constant 32.0 : f32
    %mul_result = arith.mulf %c, %scale : f32
    %f = arith.addf %mul_result, %offset : f32
    func.return %f : f32
  }
}
