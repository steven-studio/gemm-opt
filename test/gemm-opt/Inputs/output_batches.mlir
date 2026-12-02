func.func @r1_adjacent(%A: memref<7x6xf32> {llvm.noalias}, %B: memref<6x6xf32> {llvm.noalias}, %C: memref<12xf32> {llvm.noalias}) {
  affine.for %ii = 0 to 7 step 4 {
    affine.for %i = affine_map<(d0) -> (d0)>(%ii) to min affine_map<(d0) -> (d0 + 4, 7)>(%ii) {
      affine.for %jj = 0 to 6 step 4 {
        affine.for %j = affine_map<(d0) -> (d0)>(%jj) to min affine_map<(d0) -> (d0 + 4, 6)>(%jj) {
          affine.for %k = 0 to 6 {
            %c = affine.load %C[%i + %j] : memref<12xf32>
            %a = affine.load %A[%i, %k] : memref<7x6xf32>
            %b = affine.load %B[%k, %j] : memref<6x6xf32>
            %p = arith.mulf %a, %b fastmath<reassoc> : f32
            %s = arith.addf %c, %p fastmath<reassoc> : f32
            affine.store %s, %C[%i + %j] : memref<12xf32>
          }
        }
      }
    }
  }
  return
}

func.func @rows(%A: memref<7x6xf32> {llvm.noalias}, %B: memref<6x6xf32> {llvm.noalias}, %C: memref<12xf32> {llvm.noalias}) {
  affine.for %i = 0 to 7 {
    affine.for %j = 0 to 6 {
      affine.for %k = 0 to 6 {
        %c = affine.load %C[%i] : memref<12xf32>
        %a = affine.load %A[%i, %k] : memref<7x6xf32>
        %b = affine.load %B[%k, %j] : memref<6x6xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        affine.store %s, %C[%i] : memref<12xf32>
      }
    }
  }
  return
}

func.func @once_const(%A: memref<2x4xf32> {llvm.noalias}, %B: memref<1x4xf32> {llvm.noalias}, %C: memref<3x4xf32> {llvm.noalias}) {
  affine.for %k = 1 to 2 {
    affine.for %i = 0 to 1 {
      %c = affine.load %C[2, 0] : memref<3x4xf32>
      %a = affine.load %A[1, 0] : memref<2x4xf32>
      %b = affine.load %B[0, 0] : memref<1x4xf32>
      %p = arith.mulf %a, %b fastmath<reassoc> : f32
      %s = arith.addf %c, %p fastmath<reassoc> : f32
      affine.store %s, %C[2, 0] : memref<3x4xf32>
    }
  }
  return
}

func.func @d8(%A: memref<8x8xf32> {llvm.noalias}, %B: memref<8x8xf32> {llvm.noalias}, %C: memref<8x8xf32> {llvm.noalias}) {
  affine.for %r0 = 0 to 2 {
    affine.for %i0 = 0 to 2 {
      affine.for %j0 = 0 to 2 {
        affine.for %r1 = 0 to 2 {
          affine.for %k0 = 0 to 2 {
            affine.for %i1 = 0 to 4 {
              affine.for %j1 = 0 to 4 {
                affine.for %k1 = 0 to 4 {
                  %c = affine.load %C[4 * %i0 + %i1, 4 * %j0 + %j1] : memref<8x8xf32>
                  %a = affine.load %A[4 * %i0 + %i1, 4 * %k0 + %k1] : memref<8x8xf32>
                  %b = affine.load %B[4 * %k0 + %k1, 4 * %j0 + %j1] : memref<8x8xf32>
                  %p = arith.mulf %a, %b fastmath<reassoc> : f32
                  %s = arith.addf %c, %p fastmath<reassoc> : f32
                  affine.store %s, %C[4 * %i0 + %i1, 4 * %j0 + %j1] : memref<8x8xf32>
                }
              }
            }
          }
        }
      }
    }
  }
  return
}
