// An offset into a memory of the caller's extent and the count of what is left of it, the
// count narrower than the offset (an int beside a 64-bit offset): the invariant that keeps
// the offset in range is a sum with the extent, and relation 6 makes sums only of variables
// of one width. The candidates "x + y == d", "x + 1 == y" and "y <= d" for an extent d
// (TerminationProposers.cpp, at the end of invariantCandidates) are what proves these; with
// the driver from before them each function is only proven under a condition (an access out
// of range is not excluded). The functions are convert.py's output (--nondet=call
// --pure-input=__VERIFIER_nondet_* --signed-overflow=stop --calls=inline --cells=typed
// --allocas=arguments, then mlir-opt --mem2reg) for two programs written for this test.
//
//   fill_up:    n = nondet; if (n < 1) n = 1; char *s = alloca(n);
//               char *p = s; while (n > 0) { n--; *p++ = 0; }
//               offset + n == extent.
//   fill_down:  the same from the last element: char *p = s + n - 1; ... *p-- = 0;
//               offset + 1 == n, and n <= extent.
//
// RUN: %termreport %s --function=wdk_fill_up --index-bit-width=64 | FileCheck %s --check-prefix=UP
// RUN: %termreport %s --function=wdk_fill_down --index-bit-width=64 | FileCheck %s --check-prefix=DOWN
//
// UP: "function": "wdk_fill_up"
// UP: "reason": "O0-O7 discharged"
// UP: "verdict": "PROVEN_TERMINATING"
//
// DOWN: "function": "wdk_fill_down"
// DOWN: "reason": "O0-O7 discharged"
// DOWN: "verdict": "PROVEN_TERMINATING"

func.func @wdk_fill_up(%arg0: i32, %arg1: memref<?xi8> {llvm.noalias}) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c-1_i32 = arith.constant -1 : i32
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
  %3 = arith.muli %2, %c1_i64 : i64
  %dim = memref.dim %arg1, %c0 : memref<?xi8>
  %4 = arith.index_cast %3 : i64 to index
  %5 = arith.cmpi eq, %4, %dim : index
  cf.cond_br %5, ^bb3, ^bb9
^bb3:  // pred: ^bb2
  cf.br ^bb4(%1, %c0_i64 : i32, i64)
^bb4(%6: i32, %7: i64):  // 2 preds: ^bb3, ^bb6
  %8 = arith.cmpi sgt, %6, %c0_i32 : i32
  cf.cond_br %8, ^bb5, ^bb7
^bb5:  // pred: ^bb4
  %9 = arith.addi %6, %c-1_i32 : i32
  %10 = arith.xori %6, %9 : i32
  %11 = arith.xori %c-1_i32, %9 : i32
  %12 = arith.andi %10, %11 : i32
  %13 = arith.cmpi slt, %12, %c0_i32 : i32
  cf.cond_br %13, ^bb8, ^bb6
^bb6:  // pred: ^bb5
  %14 = arith.addi %7, %c1_i64 : i64
  %15 = arith.index_cast %7 : i64 to index
  memref.store %c0_i8, %arg1[%15] : memref<?xi8>
  cf.br ^bb4(%9, %14 : i32, i64)
^bb7:  // pred: ^bb4
  return
^bb8:  // pred: ^bb5
  return
^bb9:  // pred: ^bb2
  return
}


func.func @wdk_fill_down(%arg0: i32, %arg1: memref<?xi8> {llvm.noalias}) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c-1_i32 = arith.constant -1 : i32
  %c0_i64 = arith.constant 0 : i64
  %c1_i64 = arith.constant 1 : i64
  %c-1_i64 = arith.constant -1 : i64
  %c0_i8 = arith.constant 0 : i8
  %c0 = arith.constant 0 : index
  %0 = arith.cmpi slt, %arg0, %c1_i32 : i32
  cf.cond_br %0, ^bb1, ^bb2(%arg0 : i32)
^bb1:  // pred: ^bb0
  cf.br ^bb2(%c1_i32 : i32)
^bb2(%1: i32):  // 2 preds: ^bb0, ^bb1
  %2 = arith.extsi %1 : i32 to i64
  %3 = arith.muli %2, %c1_i64 : i64
  %dim = memref.dim %arg1, %c0 : memref<?xi8>
  %4 = arith.index_cast %3 : i64 to index
  %5 = arith.cmpi eq, %4, %dim : index
  cf.cond_br %5, ^bb3, ^bb9
^bb3:  // pred: ^bb2
  %6 = arith.extsi %1 : i32 to i64
  %7 = arith.addi %c0_i64, %6 : i64
  %8 = arith.addi %7, %c-1_i64 : i64
  cf.br ^bb4(%1, %8 : i32, i64)
^bb4(%9: i32, %10: i64):  // 2 preds: ^bb3, ^bb6
  %11 = arith.cmpi sgt, %9, %c0_i32 : i32
  cf.cond_br %11, ^bb5, ^bb7
^bb5:  // pred: ^bb4
  %12 = arith.addi %9, %c-1_i32 : i32
  %13 = arith.xori %9, %12 : i32
  %14 = arith.xori %c-1_i32, %12 : i32
  %15 = arith.andi %13, %14 : i32
  %16 = arith.cmpi slt, %15, %c0_i32 : i32
  cf.cond_br %16, ^bb8, ^bb6
^bb6:  // pred: ^bb5
  %17 = arith.addi %10, %c-1_i64 : i64
  %18 = arith.index_cast %10 : i64 to index
  memref.store %c0_i8, %arg1[%18] : memref<?xi8>
  cf.br ^bb4(%12, %17 : i32, i64)
^bb7:  // pred: ^bb4
  return
^bb8:  // pred: ^bb5
  return
^bb9:  // pred: ^bb2
  return
}


