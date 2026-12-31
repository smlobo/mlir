// ex06-insertion-sort - Insertion sort
// C signature:
//   void insertion_sort(memref1d<int32_t> a);   // ascending, in place
//   // for i in 1..n-1:
//   //     key = a[i];  j = i
//   //     while (j > 0 && a[j-1] > key) { a[j] = a[j-1];  j-- }
//   //     a[j] = key

module {
    func.func @insertion_sort(%a: memref<?xi32>) {
        %false = arith.constant false
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = memref.dim %a, %zero : memref<?xi32>
        scf.for %i = %one to %n step %one {
            %key = memref.load %a[%i] : memref<?xi32>
            %j = scf.while (%j_hdr = %i) : (index) -> index {
                %j_gt_0 = arith.cmpi sgt, %j_hdr, %zero : index
                %cond = scf.if %j_gt_0 -> i1 {
                    %j_minus_1 = arith.subi %j_hdr, %one : index
                    %a_j_minus_1 = memref.load %a[%j_minus_1] : memref<?xi32>
                    %a_j_m_1_gt = arith.cmpi sgt, %a_j_minus_1, %key : i32
                    scf.yield %a_j_m_1_gt : i1
                } else {
                    scf.yield %false : i1
                }
                scf.condition(%cond) %j_hdr : index
            } do {
            ^bb0(%j_hdr: index):
                %j_minus_1 = arith.subi %j_hdr, %one : index
                %a_j_minus_1 = memref.load %a[%j_minus_1] : memref<?xi32>
                memref.store %a_j_minus_1, %a[%j_hdr] : memref<?xi32>
                scf.yield %j_minus_1 : index
            }
            memref.store %key, %a[%j] : memref<?xi32>
        }
        func.return
    }
}
