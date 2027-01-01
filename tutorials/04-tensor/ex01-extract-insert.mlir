// ex01-extract-insert - Extract & Insert
// C signature:
//   float           get(tensor1d<float> a, size_t i);            // a[i]
//   tensor1d<float> set(tensor1d<float> a, size_t i, float v);   // a, but with a[i] = v

module {
    func.func @get(%a: tensor<?xf32>, %i: index) -> f32 {
        %val = tensor.extract %a[%i] : tensor<?xf32>
        func.return %val : f32
    }

    func.func @set(%a: tensor<?xf32>, %i: index, %v: f32) -> tensor<?xf32> {
        %new_a = tensor.insert %v into %a[%i] : tensor<?xf32>
        func.return %new_a : tensor<?xf32>
    }
}
