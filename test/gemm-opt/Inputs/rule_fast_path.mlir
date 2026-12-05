// Inputs of rule_fast_path.test: nests that are, and nests that just fail to be, instances of
// a rule of the rule table (GemmOpt/RewriteRuleSpec.h).

// The non-affine gather: the row of B is read through an index table. Every feature of the
// pattern of gather.pull: three counted loops, C[i][j] = C[i][j] + A[i][k] * B[ids[k]][j],
// i32 with arith.muli and arith.addi and no overflow flag.
func.func @gather_rows(%A: memref<?x?xi32>, %B: memref<?x?xi32>, %C: memref<?x?xi32>, %ids: memref<?xindex>,
                       %M: index, %N: index, %K: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %M step %c1 {
    scf.for %j = %c0 to %N step %c1 {
      scf.for %k = %c0 to %K step %c1 {
        %r = memref.load %ids[%k] : memref<?xindex>
        %c = memref.load %C[%i, %j] : memref<?x?xi32>
        %a = memref.load %A[%i, %k] : memref<?x?xi32>
        %b = memref.load %B[%r, %j] : memref<?x?xi32>
        %p = arith.muli %a, %b : i32
        %s = arith.addi %c, %p : i32
        memref.store %s, %C[%i, %j] : memref<?x?xi32>
      }
    }
  }
  return
}

// The same nest over f32: the rule is stated, and was verified, for a wrapping i32.
func.func @gather_f32(%A: memref<?x?xf32>, %B: memref<?x?xf32>, %C: memref<?x?xf32>, %ids: memref<?xindex>,
                      %M: index, %N: index, %K: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %M step %c1 {
    scf.for %j = %c0 to %N step %c1 {
      scf.for %k = %c0 to %K step %c1 {
        %r = memref.load %ids[%k] : memref<?xindex>
        %c = memref.load %C[%i, %j] : memref<?x?xf32>
        %a = memref.load %A[%i, %k] : memref<?x?xf32>
        %b = memref.load %B[%r, %j] : memref<?x?xf32>
        %p = arith.mulf %a, %b : f32
        %s = arith.addf %c, %p : f32
        memref.store %s, %C[%i, %j] : memref<?x?xf32>
      }
    }
  }
  return
}

// The same nest with an addition that does not wrap: an overflow of it is poison (nsw), which
// the rule's addition does not model.
func.func @gather_nsw(%A: memref<?x?xi32>, %B: memref<?x?xi32>, %C: memref<?x?xi32>, %ids: memref<?xindex>,
                      %M: index, %N: index, %K: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %M step %c1 {
    scf.for %j = %c0 to %N step %c1 {
      scf.for %k = %c0 to %K step %c1 {
        %r = memref.load %ids[%k] : memref<?xindex>
        %c = memref.load %C[%i, %j] : memref<?x?xi32>
        %a = memref.load %A[%i, %k] : memref<?x?xi32>
        %b = memref.load %B[%r, %j] : memref<?x?xi32>
        %p = arith.muli %a, %b : i32
        %s = arith.addi %c, %p overflow<nsw> : i32
        memref.store %s, %C[%i, %j] : memref<?x?xi32>
      }
    }
  }
  return
}

// The same nest with the table read at k + 1: the row is not table[k].
func.func @gather_shifted(%A: memref<?x?xi32>, %B: memref<?x?xi32>, %C: memref<?x?xi32>, %ids: memref<?xindex>,
                          %M: index, %N: index, %K: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %M step %c1 {
    scf.for %j = %c0 to %N step %c1 {
      scf.for %k = %c0 to %K step %c1 {
        %k1 = arith.addi %k, %c1 : index
        %r = memref.load %ids[%k1] : memref<?xindex>
        %c = memref.load %C[%i, %j] : memref<?x?xi32>
        %a = memref.load %A[%i, %k] : memref<?x?xi32>
        %b = memref.load %B[%r, %j] : memref<?x?xi32>
        %p = arith.muli %a, %b : i32
        %s = arith.addi %c, %p : i32
        memref.store %s, %C[%i, %j] : memref<?x?xi32>
      }
    }
  }
  return
}

// A GEMM with M and N values of the run and K the constant 5, over roots whose types fix
// every extent at 4. The in-bounds claim applies to it, and the rule dynamic-bounds does not
// hold of the column of A and the row of B: its guard E >=u U is 4 >= 5 there.
func.func @past_extent(%A: memref<4x4xf32> {llvm.noalias}, %B: memref<4x4xf32> {llvm.noalias},
                       %C: memref<4x4xf32> {llvm.noalias}, %M: index, %N: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c5 = arith.constant 5 : index
  scf.for %i = %c0 to %M step %c1 {
    scf.for %j = %c0 to %N step %c1 {
      scf.for %k = %c0 to %c5 step %c1 {
        %c = memref.load %C[%i, %j] : memref<4x4xf32>
        %a = memref.load %A[%i, %k] : memref<4x4xf32>
        %b = memref.load %B[%k, %j] : memref<4x4xf32>
        %p = arith.mulf %a, %b fastmath<reassoc> : f32
        %s = arith.addf %c, %p fastmath<reassoc> : f32
        memref.store %s, %C[%i, %j] : memref<4x4xf32>
      }
    }
  }
  return
}
