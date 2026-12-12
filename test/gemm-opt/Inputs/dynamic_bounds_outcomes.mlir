// Inputs of dynamic_bounds_outcomes.test: GEMMs whose loops run to M, N and K, arguments of
// the function, over roots whose types fix every extent; and one (@reversed_const) whose
// innermost loop runs to a constant, over a root whose type leaves its extents open.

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
// leaves its root where K is more than 4, below 0, and no guard of the form extent >= ...
// keeps a subscript at 0 or above: its least value, 3 - (K - 1), has no bound.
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

// The same columns read backwards, A[i][3 - k], with k to the constant 4: the subscript's
// least value is 3 - 3 = 0 and its greatest 3, by the nest's own constants. A's type leaves
// its extents open, so the claim needs a guard: 4 columns, the greatest subscript plus one.
func.func @reversed_const(%A: memref<?x?xf32> {llvm.noalias}, %B: memref<4x4xf32> {llvm.noalias},
                          %C: memref<4x4xf32> {llvm.noalias}, %M: index, %N: index) {
  affine.for %i = 0 to %M {
    affine.for %j = 0 to %N {
      affine.for %k = 0 to 4 {
        %c = affine.load %C[%i, %j] : memref<4x4xf32>
        %a = affine.load %A[%i, 3 - %k] : memref<?x?xf32>
        %b = affine.load %B[%k, %j] : memref<4x4xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        affine.store %s, %C[%i, %j] : memref<4x4xf32>
      }
    }
  }
  return
}
