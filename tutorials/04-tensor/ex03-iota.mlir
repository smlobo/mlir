// ex03-iota - Iota
// C signature:
//   tensor1d<int32_t> iota(size_t n);   // {0, 1, 2, ...};  n may be 0

module {
    func.func @iota(%n: index) -> tensor<?xi32> {
        %a = tensor.empty(%n) : tensor<?xi32>
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %r = scf.for %i = %zero to %n step %one iter_args(%r_hdr = %a) -> tensor<?xi32> {
            %i_i32 = arith.index_cast %i : index to i32
            %r_bdy = tensor.insert %i_i32 into %r_hdr[%i] : tensor<?xi32>
            scf.yield %r_bdy : tensor<?xi32>
        }
        func.return %r : tensor<?xi32>
    }
}
