// Inputs of refusal_gate_negative.test and refusal_gate_second_layer.test: four nests that the
// task of the negative tests names as ones to refuse. What each layer does with each is in
// those tests, as measured; not every one of them is refused.

// A GEMM of 4096 x 4096 x 4096.
func.func @large(%A: memref<4096x4096xf32> {llvm.noalias}, %B: memref<4096x4096xf32> {llvm.noalias}, %C: memref<4096x4096xf32> {llvm.noalias}) {
  affine.for %i = 0 to 4096 {
    affine.for %j = 0 to 4096 {
      affine.for %k = 0 to 4096 {
        %c = affine.load %C[%i, %j] : memref<4096x4096xf32>
        %a = affine.load %A[%i, %k] : memref<4096x4096xf32>
        %b = affine.load %B[%k, %j] : memref<4096x4096xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        affine.store %s, %C[%i, %j] : memref<4096x4096xf32>
      }
    }
  }
  return
}

// An offset that is a value of the run: A[i + off][k], off an argument of the function.
func.func @dyn_offset(%A: memref<32x8xf32> {llvm.noalias}, %B: memref<8x8xf32> {llvm.noalias}, %C: memref<8x8xf32> {llvm.noalias}, %off: index) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 8 {
      affine.for %k = 0 to 8 {
        %c = affine.load %C[%i, %j] : memref<8x8xf32>
        %a = affine.load %A[%i + symbol(%off), %k] : memref<32x8xf32>
        %b = affine.load %B[%k, %j] : memref<8x8xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        affine.store %s, %C[%i, %j] : memref<8x8xf32>
      }
    }
  }
  return
}

// An element-wise nest: no reduction, one multiply-accumulate per iteration.
func.func @ewise(%A: memref<4x6xf32> {llvm.noalias}, %B: memref<4x6xf32> {llvm.noalias}, %C: memref<4x6xf32> {llvm.noalias}) {
  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 6 {
      %c = affine.load %C[%i, %j] : memref<4x6xf32>
      %a = affine.load %A[%i, %j] : memref<4x6xf32>
      %b = affine.load %B[%i, %j] : memref<4x6xf32>
      %p = arith.mulf %a, %b fastmath<reassoc> : f32
      %s = arith.addf %c, %p fastmath<reassoc> : f32
      affine.store %s, %C[%i, %j] : memref<4x6xf32>
    }
  }
  return
}

// A view without an affine closed form: C[i][j] += A[i][k] * B[k * k][j].
func.func @k_squared(%A: memref<8x4xf32> {llvm.noalias}, %B: memref<16x8xf32> {llvm.noalias}, %C: memref<8x8xf32> {llvm.noalias}) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 8 {
      affine.for %k = 0 to 4 {
        %kk = arith.muli %k, %k : index
        %c = affine.load %C[%i, %j] : memref<8x8xf32>
        %a = affine.load %A[%i, %k] : memref<8x4xf32>
        %b = memref.load %B[%kk, %j] : memref<16x8xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        affine.store %s, %C[%i, %j] : memref<8x8xf32>
      }
    }
  }
  return
}
