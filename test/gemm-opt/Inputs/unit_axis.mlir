// Inputs of unit_axis_records.test: nests one of whose coordinates has one value and no loop,
// as systolic-cfront translates them, and a batch loop that is not the nest's outermost.

// @k1_const: C[i][j] += A[i][0] * B[0][j]: a reduction of one term, and no loop of K
func.func @k1_const(%A: memref<4x4xf32> {llvm.noalias}, %B: memref<1x4xf32> {llvm.noalias}, %C: memref<4x4xf32> {llvm.noalias}) {
  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 4 {
      %t0 = affine.load %C[%i, %j] : memref<4x4xf32>
      %t1 = affine.load %A[%i, 0] : memref<4x4xf32>
      %t2 = affine.load %B[0, %j] : memref<1x4xf32>
      %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
      %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
      affine.store %t4, %C[%i, %j] : memref<4x4xf32>
    }
  }
  func.return
}

// @k1_loop: for (k = 2; k < 3): a loop of K that runs once; its counter is no level, and the
// views read it as its one value
func.func @k1_loop(%A: memref<4x4xf32> {llvm.noalias}, %B: memref<3x4xf32> {llvm.noalias}, %C: memref<4x4xf32> {llvm.noalias}) {
  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 4 {
      affine.for %k = 2 to 3 {
        %t0 = affine.load %C[%i, %j] : memref<4x4xf32>
        %t1 = affine.load %A[%i, %k] : memref<4x4xf32>
        %t2 = affine.load %B[%k, %j] : memref<3x4xf32>
        %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
        %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
        affine.store %t4, %C[%i, %j] : memref<4x4xf32>
      }
    }
  }
  func.return
}

// @gemv_mid: C[i + j][j] += A[i + j][k] * B[k][j]: per j a matrix-vector product (J has one
// value), j the batch loop, between the loops of I and K; C reads j alone in its dimension 1
func.func @gemv_mid(%A: memref<15x8xf32> {llvm.noalias}, %B: memref<8x8xf32> {llvm.noalias}, %C: memref<15x8xf32> {llvm.noalias}) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 8 {
      affine.for %k = 0 to 8 {
        %t0 = affine.load %C[%i + %j, %j] : memref<15x8xf32>
        %t1 = affine.load %A[%i + %j, %k] : memref<15x8xf32>
        %t2 = affine.load %B[%k, %j] : memref<8x8xf32>
        %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
        %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
        affine.store %t4, %C[%i + %j, %j] : memref<15x8xf32>
      }
    }
  }
  func.return
}

// @rank1_shared: C[i + k][j] += A[i][k] * B[k][j]: per k a rank-1 update (K has one value), k
// the batch loop, innermost; C reads k together with i, so two iterations of k write one cell
func.func @rank1_shared(%A: memref<8x8xf32> {llvm.noalias}, %B: memref<8x8xf32> {llvm.noalias}, %C: memref<15x8xf32> {llvm.noalias}) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 8 {
      affine.for %k = 0 to 8 {
        %t0 = affine.load %C[%i + %k, %j] : memref<15x8xf32>
        %t1 = affine.load %A[%i, %k] : memref<8x8xf32>
        %t2 = affine.load %B[%k, %j] : memref<8x8xf32>
        %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
        %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
        affine.store %t4, %C[%i + %k, %j] : memref<15x8xf32>
      }
    }
  }
  func.return
}

// @tt_batch: C[b][i][j] += A[k][i + b] * B[j][k + b]: a batch whose views of A and B move with
// it. The family with I = i + b is verified too, but its coordinates only as valid; the one
// with I = i is a box in each batch, with coordinates verified exact
func.func @tt_batch(%A: memref<4x5xf32> {llvm.noalias}, %B: memref<4x5xf32> {llvm.noalias}, %C: memref<2x4x4xf32> {llvm.noalias}) {
  affine.for %b = 0 to 2 {
    affine.for %i = 0 to 4 {
      affine.for %j = 0 to 4 {
        affine.for %k = 0 to 4 {
          %t0 = affine.load %C[%b, %i, %j] : memref<2x4x4xf32>
          %t1 = affine.load %A[%k, %i + %b] : memref<4x5xf32>
          %t2 = affine.load %B[%j, %k + %b] : memref<4x5xf32>
          %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
          %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
          affine.store %t4, %C[%b, %i, %j] : memref<2x4x4xf32>
        }
      }
    }
  }
  func.return
}

// @batch_in_k: C[i + p][j] += A[p][i][kk] * B[p][kk][j]: the batch loop p inside the loop of K,
// and C reads p together with i: a cell gets its contributions in the order (kk, p) in the
// nest, and with p around the GEMM in the order (p, kk), upward or downward
func.func @batch_in_k(%A: memref<3x4x4xf32> {llvm.noalias}, %B: memref<3x4x4xf32> {llvm.noalias}, %C: memref<6x4xf32> {llvm.noalias}) {
  affine.for %kk = 0 to 4 {
    affine.for %p = 0 to 3 {
      affine.for %i = 0 to 4 {
        affine.for %j = 0 to 4 {
          %t0 = affine.load %C[%i + %p, %j] : memref<6x4xf32>
          %t1 = affine.load %A[%p, %i, %kk] : memref<3x4x4xf32>
          %t2 = affine.load %B[%p, %kk, %j] : memref<3x4x4xf32>
          %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
          %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
          affine.store %t4, %C[%i + %p, %j] : memref<6x4xf32>
        }
      }
    }
  }
  func.return
}
