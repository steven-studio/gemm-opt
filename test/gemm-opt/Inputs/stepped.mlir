// Inputs of stride_records.test: a GEMM whose row loop steps by 2 (rows 1, 3 and 5), as
// systolic-cfront translates `for (int i = 1; i < 6; i += 2)`.
func.func @up_i_step2(%A: memref<6x8xf32> {llvm.noalias}, %B: memref<8x8xf32> {llvm.noalias}, %C: memref<6x8xf32> {llvm.noalias}) {
  affine.for %i = 1 to 6 step 2 {
    affine.for %j = 0 to 8 {
      affine.for %k = 0 to 8 {
        %t0 = affine.load %C[%i, %j] : memref<6x8xf32>
        %t1 = affine.load %A[%i, %k] : memref<6x8xf32>
        %t2 = affine.load %B[%k, %j] : memref<8x8xf32>
        %t3 = arith.mulf %t1, %t2 fastmath<reassoc> : f32
        %t4 = arith.addf %t0, %t3 fastmath<reassoc> : f32
        affine.store %t4, %C[%i, %j] : memref<6x8xf32>
      }
    }
  }
  return
}
