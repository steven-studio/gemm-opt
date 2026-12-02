func.func @test2_box(%A: memref<15x16xf32> {llvm.noalias}, %B: memref<16x21xf32> {llvm.noalias}, %C: memref<15x21xf32> {llvm.noalias}) {
  affine.for %i = 2 to 10 {
    affine.for %j = 0 to 6 {
      affine.for %k = 0 to 2 {
        %c = affine.load %C[%i + %j - 2 * %k, %i + 2 * %j + %k] : memref<15x21xf32>
        %a = affine.load %A[%i + %j - 2 * %k, %i + %j + %k] : memref<15x16xf32>
        %b = affine.load %B[%i + %j + %k, %i + 2 * %j + %k] : memref<16x21xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        affine.store %s, %C[%i + %j - 2 * %k, %i + 2 * %j + %k] : memref<15x21xf32>
      }
    }
  }
  return
}

func.func @ewise2(%A: memref<4x6xf32> {llvm.noalias}, %B: memref<4x6xf32> {llvm.noalias}, %C: memref<4x6xf32> {llvm.noalias}) {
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

func.func @ewise4(%A: memref<2x2x2x2xf32> {llvm.noalias}, %B: memref<2x2x2x2xf32> {llvm.noalias}, %C: memref<2x2x2x2xf32> {llvm.noalias}) {
  affine.for %a0 = 0 to 2 {
    affine.for %a1 = 0 to 2 {
      affine.for %a2 = 0 to 2 {
        affine.for %a3 = 0 to 2 {
          %c = affine.load %C[%a0, %a1, %a2, %a3] : memref<2x2x2x2xf32>
          %a = affine.load %A[%a0, %a1, %a2, %a3] : memref<2x2x2x2xf32>
          %b = affine.load %B[%a0, %a1, %a2, %a3] : memref<2x2x2x2xf32>
          %p = arith.mulf %a, %b fastmath<reassoc> : f32
          %s = arith.addf %c, %p fastmath<reassoc> : f32
          affine.store %s, %C[%a0, %a1, %a2, %a3] : memref<2x2x2x2xf32>
        }
      }
    }
  }
  return
}
