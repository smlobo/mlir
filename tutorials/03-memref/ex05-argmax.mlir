// ex05-argmax - argmax
// C signature:
//   size_t argmax(memref1d<float> a);   // index of the largest value; first one on a tie; size >= 1

module {
    func.func @argmax(%a: memref<?xf32>) -> index {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xf32>
        %lrg_pre = memref.load %a[%zero] : memref<?xf32>
        %idx_lrg:2 = scf.for %i = %one to %n step %one iter_args(%idx_hdr = %zero, %lrg_hdr = %lrg_pre)
                -> (index, f32) {
            %v = memref.load %a[%i] : memref<?xf32>
            %larger = arith.cmpf ogt, %v, %lrg_hdr : f32
            %idx_bdy = arith.select %larger, %i, %idx_hdr : index
            %lrg_bdy = arith.select %larger, %v, %lrg_hdr : f32
            scf.yield %idx_bdy, %lrg_bdy : index, f32
        }
        func.return %idx_lrg#0 : index
    }
}
