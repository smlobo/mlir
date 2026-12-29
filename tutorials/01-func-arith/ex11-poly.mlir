// ex11-poly.mlir
// C signature:
//   float poly(float x);         // 1 + 2x + 3x^2 + 4x^3, by Horner's rule
//   float poly_fused(float x);   // same ops, each with fastmath<contract>

// Horner's rule:
// a0 + a1·x + a2·x² + a3·x³
//  = a0 + x·(a1 + x·(a2 + x·a3))
module {
    func.func @poly(%x: f32) -> f32 {
        %a3 = arith.constant 4.0 : f32
        %mul_r3 = arith.mulf %x, %a3 : f32
        %a2 = arith.constant 3.0 : f32
        %add_r2 = arith.addf %a2, %mul_r3 : f32
        %mul_r2 = arith.mulf %x, %add_r2 : f32
        %a1 = arith.constant 2.0 : f32
        %add_r1 = arith.addf %a1, %mul_r2 : f32
        %mul_r1 = arith.mulf %x, %add_r1 : f32
        %a0 = arith.constant 1.0 : f32
        %add_r0 = arith.addf %a0, %mul_r1 : f32
        func.return %add_r0 : f32
    }

    func.func @poly_fused(%x: f32) -> f32 {
        %a3 = arith.constant 4.0 : f32
        %mul_r3 = arith.mulf %x, %a3 fastmath<contract> : f32
        %a2 = arith.constant 3.0 : f32
        %add_r2 = arith.addf %a2, %mul_r3 fastmath<contract> : f32
        %mul_r2 = arith.mulf %x, %add_r2 fastmath<contract> : f32
        %a1 = arith.constant 2.0 : f32
        %add_r1 = arith.addf %a1, %mul_r2 fastmath<contract> : f32
        %mul_r1 = arith.mulf %x, %add_r1 fastmath<contract> : f32
        %a0 = arith.constant 1.0 : f32
        %add_r0 = arith.addf %a0, %mul_r1 fastmath<contract> : f32
        func.return %add_r0 : f32
    }
}
