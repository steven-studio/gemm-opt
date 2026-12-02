// Inputs of tiled_records.test: a tiling of I by 4 whose last tile is partial (systolic-cfront
// translates `for (ii = 0; ii < 10; ii += 4) for (i = ii; i < MIN(ii + 4, 10); ++i)` so),
// windows that also start at 2 at least (a max lower bound), and windows [ii, min(ii + 3, 10))
// that leave rows 3 and 7 out.
func.func @m10_t4(%A: memref<10x6xf32> {llvm.noalias}, %B: memref<6x5xf32> {llvm.noalias}, %C: memref<10x5xf32> {llvm.noalias}) {
  affine.for %ii = 0 to 10 step 4 {
    affine.for %i = affine_map<(d0) -> (d0)>(%ii) to min affine_map<(d0) -> (d0 + 4, 10)>(%ii) {
      affine.for %j = 0 to 5 {
        affine.for %k = 0 to 6 {
          %t0 = affine.load %C[%i, %j] : memref<10x5xf32>
          %t1 = affine.load %A[%i, %k] : memref<10x6xf32>
          %t2 = affine.load %B[%k, %j] : memref<6x5xf32>
          %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
          %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
          affine.store %t4, %C[%i, %j] : memref<10x5xf32>
        }
      }
    }
  }
  func.return
}
func.func @from2(%A: memref<10x6xf32> {llvm.noalias}, %B: memref<6x5xf32> {llvm.noalias}, %C: memref<10x5xf32> {llvm.noalias}) {
  affine.for %ii = 0 to 10 step 4 {
    affine.for %i = max affine_map<(d0) -> (d0, 2)>(%ii) to min affine_map<(d0) -> (d0 + 4, 10)>(%ii) {
      affine.for %j = 0 to 5 {
        affine.for %k = 0 to 6 {
          %t0 = affine.load %C[%i, %j] : memref<10x5xf32>
          %t1 = affine.load %A[%i, %k] : memref<10x6xf32>
          %t2 = affine.load %B[%k, %j] : memref<6x5xf32>
          %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
          %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
          affine.store %t4, %C[%i, %j] : memref<10x5xf32>
        }
      }
    }
  }
  func.return
}
func.func @gap(%A: memref<10x6xf32> {llvm.noalias}, %B: memref<6x5xf32> {llvm.noalias}, %C: memref<10x5xf32> {llvm.noalias}) {
  affine.for %ii = 0 to 10 step 4 {
    affine.for %i = affine_map<(d0) -> (d0)>(%ii) to min affine_map<(d0) -> (d0 + 3, 10)>(%ii) {
      affine.for %j = 0 to 5 {
        affine.for %k = 0 to 6 {
          %t0 = affine.load %C[%i, %j] : memref<10x5xf32>
          %t1 = affine.load %A[%i, %k] : memref<10x6xf32>
          %t2 = affine.load %B[%k, %j] : memref<6x5xf32>
          %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
          %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
          affine.store %t4, %C[%i, %j] : memref<10x5xf32>
        }
      }
    }
  }
  func.return
}

// @m17_t8: a tiling by 8, two tiles of 8 rows and one of 1: the tile level's stride is 8
func.func @m17_t8(%A: memref<17x6xf32> {llvm.noalias}, %B: memref<6x5xf32> {llvm.noalias}, %C: memref<17x5xf32> {llvm.noalias}) {
  affine.for %ii = 0 to 17 step 8 {
    affine.for %i = affine_map<(d0) -> (d0)>(%ii) to min affine_map<(d0) -> (d0 + 8, 17)>(%ii) {
      affine.for %j = 0 to 5 {
        affine.for %k = 0 to 6 {
          %t0 = affine.load %C[%i, %j] : memref<17x5xf32>
          %t1 = affine.load %A[%i, %k] : memref<17x6xf32>
          %t2 = affine.load %B[%k, %j] : memref<6x5xf32>
          %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
          %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
          affine.store %t4, %C[%i, %j] : memref<17x5xf32>
        }
      }
    }
  }
  func.return
}
