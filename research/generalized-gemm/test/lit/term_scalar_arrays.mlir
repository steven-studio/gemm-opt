// Small arrays as locals (benchmarks/cook_wdk/convert.py --arrays=scalars): an array of
// 16 integers at most that main only reads and writes by index is that many locals; a[i]
// is a test of i's range and then a select over them. The functions below are convert.py's
// output (--nondet=call --arrays=scalars, then mlir-opt --mem2reg) for three programs
// written for this test:
//
//   walk_to_zero:  int a[3]; int i = 0; a[0] = 1; a[1] = 2; a[2] = 0;
//                  while (a[i] != 0) { i++; }
//   global_flip:   int g[2] = {1, 0};          (refused without --arrays=scalars)
//                  int k = nondet(); while (g[k & 1]) { k++; }
//   swap_for_ever: int a[2]; int i = 0; a[0] = 1; a[1] = 1;
//                  while (a[i] != 0) { i = 1 - i; }
//
// _access is the program as written: where the test of the range fails the access is
// still there, out of range (the load at the end of the function), and the checker is
// asked that it is not reached. It does not show that here, and the answer is the
// conditional one, as it is for the array in memory. _stop is --out-of-range=stop, which
// is another program: the run ends where the test fails. The checker is the same in all.
// RUN: %termreport %s --function=wdk_walk_to_zero_access --index-bit-width=64 | FileCheck %s --check-prefix=ACCESS
// RUN: %termreport %s --function=wdk_walk_to_zero_stop | FileCheck %s --check-prefix=STOP
// RUN: %termreport %s --function=wdk_global_flip_stop | FileCheck %s --check-prefix=GLOBAL
// RUN: %termreport %s --function=wdk_swap_for_ever_access --index-bit-width=64 | FileCheck %s --check-prefix=SWAP

// ACCESS: "function": "wdk_walk_to_zero_access"
// ACCESS: "reason": "O0-O6 discharged; a stop was not shown unreachable"
// ACCESS: "verdict": "PROVEN_TERMINATING_IF_DEFINED"

// STOP: "function": "wdk_walk_to_zero_stop"
// STOP: "reason": "O0-O7 discharged"
// STOP: "verdict": "PROVEN_TERMINATING"

// GLOBAL: "function": "wdk_global_flip_stop"
// GLOBAL: "reason": "O0-O7 discharged"
// GLOBAL: "verdict": "PROVEN_TERMINATING"

// SWAP: "function": "wdk_swap_for_ever_access"
// SWAP: "reason": "exact replay repeats a complete configuration
// SWAP: "verdict": "REFUTED_NONTERMINATING"

module {
  func.func @wdk_walk_to_zero_access() {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %alloca = memref.alloca() : memref<3xi32>
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb3
    %1 = arith.cmpi ult, %0, %c3_i32 : i32
    cf.cond_br %1, ^bb2, ^bb5
  ^bb2:  // pred: ^bb1
    %2 = arith.cmpi eq, %0, %c1_i32 : i32
    %3 = arith.select %2, %c2_i32, %c1_i32 : i32
    %4 = arith.cmpi eq, %0, %c2_i32 : i32
    %5 = arith.select %4, %c0_i32, %3 : i32
    %6 = arith.cmpi ne, %5, %c0_i32 : i32
    cf.cond_br %6, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    %7 = arith.addi %0, %c1_i32 : i32
    cf.br ^bb1(%7 : i32)
  ^bb4:  // pred: ^bb2
    return
  ^bb5:  // pred: ^bb1
    %8 = arith.index_cast %0 : i32 to index
    %9 = memref.load %alloca[%8] : memref<3xi32>
    return
  }
  func.func @wdk_walk_to_zero_stop() {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb3
    %1 = arith.cmpi ult, %0, %c3_i32 : i32
    cf.cond_br %1, ^bb2, ^bb5
  ^bb2:  // pred: ^bb1
    %2 = arith.cmpi eq, %0, %c1_i32 : i32
    %3 = arith.select %2, %c2_i32, %c1_i32 : i32
    %4 = arith.cmpi eq, %0, %c2_i32 : i32
    %5 = arith.select %4, %c0_i32, %3 : i32
    %6 = arith.cmpi ne, %5, %c0_i32 : i32
    cf.cond_br %6, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    %7 = arith.addi %0, %c1_i32 : i32
    cf.br ^bb1(%7 : i32)
  ^bb4:  // pred: ^bb2
    return
  ^bb5:  // pred: ^bb1
    return
  }
  func.func @wdk_global_flip_stop(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    cf.br ^bb1(%arg0 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb3
    %1 = arith.andi %0, %c1_i32 : i32
    %2 = arith.cmpi ult, %1, %c2_i32 : i32
    cf.cond_br %2, ^bb2, ^bb5
  ^bb2:  // pred: ^bb1
    %3 = arith.cmpi eq, %1, %c1_i32 : i32
    %4 = arith.select %3, %c0_i32, %c1_i32 : i32
    %5 = arith.cmpi ne, %4, %c0_i32 : i32
    cf.cond_br %5, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    %6 = arith.addi %0, %c1_i32 : i32
    cf.br ^bb1(%6 : i32)
  ^bb4:  // pred: ^bb2
    return
  ^bb5:  // pred: ^bb1
    return
  }
  func.func @wdk_swap_for_ever_access() {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %alloca = memref.alloca() : memref<2xi32>
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb3
    %1 = arith.cmpi ult, %0, %c2_i32 : i32
    cf.cond_br %1, ^bb2, ^bb5
  ^bb2:  // pred: ^bb1
    %2 = arith.cmpi eq, %0, %c1_i32 : i32
    %3 = arith.select %2, %c1_i32, %c1_i32 : i32
    %4 = arith.cmpi ne, %3, %c0_i32 : i32
    cf.cond_br %4, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    %5 = arith.subi %c1_i32, %0 : i32
    cf.br ^bb1(%5 : i32)
  ^bb4:  // pred: ^bb2
    return
  ^bb5:  // pred: ^bb1
    %6 = arith.index_cast %0 : i32 to index
    %7 = memref.load %alloca[%6] : memref<2xi32>
    return
  }
}
