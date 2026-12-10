// Inputs of dynamic_bounds_outcomes.test: two GEMMs whose loops run to M, N and K, arguments
// of the function, over roots whose types fix every extent.

// Every extent is 128. At an 8-bit index an upper bound that is at least 1 as a signed value
// is at most 127, so a level is at most 126 and no subscript leaves its root: the in-bounds
// claim holds with no guard.
func.func @wide(%A: memref<128x128xf32> {llvm.noalias}, %B: memref<128x128xf32> {llvm.noalias},
                %C: memref<128x128xf32> {llvm.noalias}, %M: index, %N: index, %K: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %M step %c1 {
    scf.for %j = %c0 to %N step %c1 {
      scf.for %k = %c0 to %K step %c1 {
        %c = memref.load %C[%i, %j] : memref<128x128xf32>
        %a = memref.load %A[%i, %k] : memref<128x128xf32>
        %b = memref.load %B[%k, %j] : memref<128x128xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        memref.store %s, %C[%i, %j] : memref<128x128xf32>
      }
    }
  }
  return
}

// The columns of A read backwards, A[i][3 - k]: a subscript with a negative coefficient. It
// leaves its root where K is more than 4, and no guard of the form extent >= ... is proposed
// for a subscript that does not grow with its level.
func.func @reversed(%A: memref<4x4xf32> {llvm.noalias}, %B: memref<4x4xf32> {llvm.noalias},
                    %C: memref<4x4xf32> {llvm.noalias}, %M: index, %N: index, %K: index) {
  affine.for %i = 0 to %M {
    affine.for %j = 0 to %N {
      affine.for %k = 0 to %K {
        %c = affine.load %C[%i, %j] : memref<4x4xf32>
        %a = affine.load %A[%i, 3 - %k] : memref<4x4xf32>
        %b = affine.load %B[%k, %j] : memref<4x4xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        affine.store %s, %C[%i, %j] : memref<4x4xf32>
      }
    }
  }
  return
}
