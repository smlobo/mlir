// ex07-select.mlir
// C signature:
//   int32_t  max_signed(int32_t a, int32_t b);
//   uint32_t max_unsigned(uint32_t a, uint32_t b);
//   float    relu(float x);                          // x > 0 ? x : 0
//   float    clamp(float x, float lo, float hi);     // clamp(NaN, lo, hi) must return lo

module {
    func.func @max_signed(%a: i32, %b: i32) -> i32 {
        %signed_gt = arith.cmpi sgt, %a, %b : i32
        %result = arith.select %signed_gt, %a, %b : i32
        func.return %result : i32
    }

    func.func @max_signed_inbuilt(%a: i32, %b: i32) -> i32 {
        %result = arith.maxsi %a, %b : i32
        func.return %result : i32
    }

    func.func @max_unsigned(%a: i32, %b: i32) -> i32 {
        %unsigned_gt = arith.cmpi ugt, %a, %b : i32
        %result = arith.select %unsigned_gt, %a, %b : i32
        func.return %result : i32
    }

    func.func @max_unsigned_inbuilt(%a: i32, %b: i32) -> i32 {
        %result = arith.maxui %a, %b : i32
        func.return %result : i32
    }

    func.func @relu(%x: f32) -> f32 {
        %zero = arith.constant 0.0 : f32
        %ordered_gt = arith.cmpf ogt, %x, %zero : f32
        %result = arith.select %ordered_gt, %x, %zero : f32
        func.return %result : f32
    }

    func.func @relu_inbuilt(%x: f32) -> f32 {
        %zero = arith.constant 0.0 : f32
        %result = arith.maxnumf %x, %zero : f32
        func.return %result : f32
    }

    func.func @clamp(%x: f32, %lo: f32, %hi: f32) -> f32 {
        %gt_lo = arith.cmpf ogt, %x, %lo : f32
        %clamp_lo = arith.select %gt_lo, %x, %lo : f32
        %gt_hi = arith.cmpf ogt, %clamp_lo, %hi : f32
        %result = arith.select %gt_hi, %hi, %clamp_lo : f32
        func.return %result : f32
    }

    func.func @clamp_inbuilt(%x: f32, %lo: f32, %hi: f32) -> f32 {
        %clamp_lo = arith.maxnumf %x, %lo : f32
        %result = arith.minnumf %hi, %clamp_lo : f32
        func.return %result : f32
    }
}
