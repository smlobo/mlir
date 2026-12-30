// ex12-vector.mlir
// C signature:
//   typedef float v4f __attribute__((vector_size(16)));   // vector<4xf32>
//   v4f add4(v4f a, v4f b);
//   v4f where_gt0(v4f cond, v4f a, v4f b);   // per lane: cond > 0 ? a : b

module {
    func.func @add4(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
        %r = arith.addf %a, %b : vector<4xf32>
        func.return %r : vector<4xf32>
    }

    func.func @where_gt0(%cond: vector<4xf32>, %a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
        %zero = arith.constant dense<0.0> : vector<4xf32>
        %cmp_r = arith.cmpf ogt, %cond, %zero : vector<4xf32>
        %r = arith.select %cmp_r, %a, %b : vector<4xi1>, vector<4xf32>
        func.return %r : vector<4xf32>
    }
}
