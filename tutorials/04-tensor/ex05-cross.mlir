// ex05-cross - Cross product
// C signature:
//   tensor1d<float> cross(tensor1d<float> a, tensor1d<float> b);   // all tensor<3xf32>
//   // { a1*b2 - a2*b1,  a2*b0 - a0*b2,  a0*b1 - a1*b0 }

module {
    func.func @cross(%a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %two = arith.constant 2 : index

        %a0 = tensor.extract %a[%zero] : tensor<?xf32>
        %a1 = tensor.extract %a[%one] : tensor<?xf32>
        %a2 = tensor.extract %a[%two] : tensor<?xf32>

        %b0 = tensor.extract %b[%zero] : tensor<?xf32>
        %b1 = tensor.extract %b[%one] : tensor<?xf32>
        %b2 = tensor.extract %b[%two] : tensor<?xf32>

        %c0x = arith.mulf %a1, %b2 : f32
        %c0y = arith.mulf %a2, %b1 : f32

        %c1x = arith.mulf %a2, %b0 : f32
        %c1y = arith.mulf %a0, %b2 : f32

        %c2x = arith.mulf %a0, %b1 : f32
        %c2y = arith.mulf %a1, %b0 : f32

        %c0 = arith.subf %c0x, %c0y : f32
        %c1 = arith.subf %c1x, %c1y : f32
        %c2 = arith.subf %c2x, %c2y : f32

        %c = tensor.from_elements %c0, %c1, %c2 : tensor<3xf32>
        %c_dyn = tensor.cast %c : tensor<3xf32> to tensor<?xf32>
        func.return %c_dyn : tensor<?xf32>
    }
}
