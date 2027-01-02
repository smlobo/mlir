// ex07-generate - Generate
// C signature:
//   tensor1d<int32_t> squares(size_t n);               // {0, 1, 4, 9, ...}
//   tensor2d<float>   transpose(tensor2d<float> m);

module {
    func.func @squares(%n: index) -> tensor<?xi32> {
        %r = tensor.generate %n {
        ^bb0(%i: index):
            %i_i32 = arith.index_cast %i : index to i32
            %sq = arith.muli %i_i32, %i_i32 : i32
            tensor.yield %sq : i32
        } : tensor<?xi32>
        func.return %r : tensor<?xi32>
    }

    func.func @transpose(%m: tensor<?x?xf32>) -> tensor<?x?xf32> {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %r = tensor.dim %m, %zero : tensor<?x?xf32>
        %c = tensor.dim %m, %one : tensor<?x?xf32>
        %tm = tensor.generate %c, %r {
        ^bb0(%i: index, %j: index):
            %v = tensor.extract %m[%j, %i] : tensor<?x?xf32>
            tensor.yield %v : f32
        } : tensor<?x?xf32>
        func.return %tm : tensor<?x?xf32>
    }
}
