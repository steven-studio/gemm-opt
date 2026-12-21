// A memory that was allocated, as an argument (convert.py --allocas=arguments): any
// contents, separate from every other memory (llvm.noalias), of the extent the caller
// gives it; a pointer into it is an offset; a store that a load is sure to come after
// is forwarded to it. The functions are convert.py's output (--nondet=call
// --pure-input=__VERIFIER_nondet_* --signed-overflow=stop --calls=inline --cells=typed
// --allocas=arguments, then mlir-opt --mem2reg) for two programs written for this test.
//
//   walk_to_the_end:  n = nondet; if (n < 1) n = 1; char *s = alloca(n); s[n-1] = 0;
//                     char *p = s; while (*p != 0) p++;
//                     The store is forwarded: where the offset is n-1 the value is 0, so
//                     the walk ends in range. That n-1 is below the extent is an invariant
//                     over a state (n comes from a phi) and the extent, a parameter:
//                     the candidates "a state is below an extent" (TerminationProposers.cpp).
//   walk_with_no_end: the same without the store. No run is infinite, because an access
//                     out of range ends it; but that is where every run ends that meets
//                     no 0, and the proof stays one under a condition.
//
// RUN: %termreport %s --function=wdk_walk_to_the_end --index-bit-width=64 | FileCheck %s --check-prefix=END
// RUN: %termreport %s --function=wdk_walk_with_no_end --index-bit-width=64 | FileCheck %s --check-prefix=NOEND
//
// END: "function": "wdk_walk_to_the_end"
// END: "reason": "O0-O7 discharged"
// END: "verdict": "PROVEN_TERMINATING"
//
// NOEND: "function": "wdk_walk_with_no_end"
// NOEND: "reason": "O0-O6 discharged; a stop was not shown unreachable"
// NOEND: "detail": "memory access out of bounds
// NOEND: "status": "REACHABLE"
// NOEND: "verdict": "PROVEN_TERMINATING_IF_DEFINED"

func.func @wdk_walk_to_the_end(%arg0: i32, %arg1: memref<?xi8> {llvm.noalias}) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0_i64 = arith.constant 0 : i64
  %c1_i64 = arith.constant 1 : i64
  %c0_i8 = arith.constant 0 : i8
  %c0 = arith.constant 0 : index
  %0 = arith.cmpi slt, %arg0, %c1_i32 : i32
  cf.cond_br %0, ^bb1, ^bb2(%arg0 : i32)
^bb1:  // pred: ^bb0
  cf.br ^bb2(%c1_i32 : i32)
^bb2(%1: i32):  // 2 preds: ^bb0, ^bb1
  %2 = arith.extsi %1 : i32 to i64
  %dim = memref.dim %arg1, %c0 : memref<?xi8>
  %3 = arith.index_cast %2 : i64 to index
  %4 = arith.cmpi eq, %3, %dim : index
  cf.cond_br %4, ^bb3, ^bb9
^bb3:  // pred: ^bb2
  %5 = arith.subi %1, %c1_i32 : i32
  %6 = arith.xori %1, %c1_i32 : i32
  %7 = arith.xori %1, %5 : i32
  %8 = arith.andi %6, %7 : i32
  %9 = arith.cmpi slt, %8, %c0_i32 : i32
  cf.cond_br %9, ^bb8, ^bb4
^bb4:  // pred: ^bb3
  %10 = arith.extsi %5 : i32 to i64
  %11 = arith.addi %c0_i64, %10 : i64
  %12 = arith.index_cast %11 : i64 to index
  memref.store %c0_i8, %arg1[%12] : memref<?xi8>
  cf.br ^bb5(%c0_i64 : i64)
^bb5(%13: i64):  // 2 preds: ^bb4, ^bb6
  %14 = arith.index_cast %13 : i64 to index
  %15 = memref.load %arg1[%14] : memref<?xi8>
  %16 = arith.cmpi eq, %13, %11 : i64
  %17 = arith.select %16, %c0_i8, %15 : i8
  %18 = arith.extsi %17 : i8 to i32
  %19 = arith.cmpi ne, %18, %c0_i32 : i32
  cf.cond_br %19, ^bb6, ^bb7
^bb6:  // pred: ^bb5
  %20 = arith.addi %13, %c1_i64 : i64
  cf.br ^bb5(%20 : i64)
^bb7:  // pred: ^bb5
  return
^bb8:  // pred: ^bb3
  return
^bb9:  // pred: ^bb2
  return
}

func.func @wdk_walk_with_no_end(%arg0: i32, %arg1: memref<?xi8> {llvm.noalias}) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0_i64 = arith.constant 0 : i64
  %c1_i64 = arith.constant 1 : i64
  %c0 = arith.constant 0 : index
  %0 = arith.cmpi slt, %arg0, %c1_i32 : i32
  cf.cond_br %0, ^bb1, ^bb2(%arg0 : i32)
^bb1:  // pred: ^bb0
  cf.br ^bb2(%c1_i32 : i32)
^bb2(%1: i32):  // 2 preds: ^bb0, ^bb1
  %2 = arith.extsi %1 : i32 to i64
  %dim = memref.dim %arg1, %c0 : memref<?xi8>
  %3 = arith.index_cast %2 : i64 to index
  %4 = arith.cmpi eq, %3, %dim : index
  cf.cond_br %4, ^bb3, ^bb7
^bb3:  // pred: ^bb2
  cf.br ^bb4(%c0_i64 : i64)
^bb4(%5: i64):  // 2 preds: ^bb3, ^bb5
  %6 = arith.index_cast %5 : i64 to index
  %7 = memref.load %arg1[%6] : memref<?xi8>
  %8 = arith.extsi %7 : i8 to i32
  %9 = arith.cmpi ne, %8, %c0_i32 : i32
  cf.cond_br %9, ^bb5, ^bb6
^bb5:  // pred: ^bb4
  %10 = arith.addi %5, %c1_i64 : i64
  cf.br ^bb4(%10 : i64)
^bb6:  // pred: ^bb4
  return
^bb7:  // pred: ^bb2
  return
}
