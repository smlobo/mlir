// ex01-load-store - load & store
// C signature:
//   float get(memref1d<float> a, size_t i);              // a[i]
//   void  swap(memref1d<float> a, size_t i, size_t j);   // swap a[i] and a[j]

module {
    func.func @get(%a: memref<?xf32>, %i: index) -> f32 {
        %x = memref.load %a[%i] : memref<?xf32>
        func.return %x : f32
    }

    func.func @swap(%a: memref<?xf32>, %i: index, %j: index) {
        %x = memref.load %a[%i] : memref<?xf32>
        %y = memref.load %a[%j] : memref<?xf32>
        memref.store %x, %a[%j] : memref<?xf32>
        memref.store %y, %a[%i] : memref<?xf32>
        func.return
    }
}
