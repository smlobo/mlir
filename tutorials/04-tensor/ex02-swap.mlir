// ex02-swap - Swap
// C signature:
//   tensor1d<float> swap(tensor1d<float> a, size_t i, size_t j);

module {
    func.func @swap(%a: tensor<?xf32>, %i: index, %j: index) -> tensor<?xf32> {
        %i_val = tensor.extract %a[%i] : tensor<?xf32>
        %j_val = tensor.extract %a[%j] : tensor<?xf32>
        %a2 = tensor.insert %i_val into %a[%j] : tensor<?xf32>
        %a3 = tensor.insert %j_val into %a2[%i] : tensor<?xf32>
        func.return %a3 : tensor<?xf32>
    }

    func.func @swap_late(%a: tensor<?xf32>, %i: index, %j: index) -> tensor<?xf32> {
        %j_val = tensor.extract %a[%j] : tensor<?xf32>
        %a2 = tensor.insert %j_val into %a[%i] : tensor<?xf32>
        %i_val = tensor.extract %a[%i] : tensor<?xf32>
        %a3 = tensor.insert %i_val into %a2[%j] : tensor<?xf32>
        func.return %a3 : tensor<?xf32>
    }
}
