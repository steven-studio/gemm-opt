// A function that calls itself, made a loop (benchmarks/cook_wdk/convert.py --calls=inline
// --recursion=loop): LLVM's tail call elimination, on that function only, and then the
// inliner. The functions below are convert.py's output (--nondet=call --calls=inline
// --recursion=loop, then mlir-opt --mem2reg) for three programs written for this test;
// without --recursion=loop each is refused.
//
//   down_rec:       int down(int n) { if (n <= 0) return 0; return down(n - 1); }
//                   main: down(nondet())
//   sum_rec:        int sum(int n) { if (n <= 0) return 0; return n + sum(n - 1); }
//                   main: sum(nondet())        (the sum is carried in an accumulator)
//   same_again_rec: void again(int n) { if (n == 0) return; again(n); }
//                   main: again(nondet())
//
// A function with work left after its call (a loop over the result, two calls) is not
// made a loop, and its call is refused as before: nothing of that is in this file.
// The checker is the same as ever: it is given the loop.
// RUN: %termreport %s --function=wdk_down_rec | FileCheck %s --check-prefix=DOWN
// RUN: %termreport %s --function=wdk_sum_rec | FileCheck %s --check-prefix=SUM
// RUN: %termreport %s --function=wdk_same_again_rec | FileCheck %s --check-prefix=AGAIN

// DOWN: "function": "wdk_down_rec"
// DOWN: "reason": "O0-O7 discharged"
// DOWN: "verdict": "PROVEN_TERMINATING"

// SUM: "function": "wdk_sum_rec"
// SUM: "reason": "O0-O7 discharged"
// SUM: "verdict": "PROVEN_TERMINATING"

// AGAIN: "function": "wdk_same_again_rec"
// AGAIN: "reason": "exact replay repeats a complete configuration
// AGAIN: "verdict": "REFUTED_NONTERMINATING"

module {
  func.func @wdk_down_rec(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%arg0 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb2
    %1 = arith.cmpi sle, %0, %c0_i32 : i32
    cf.cond_br %1, ^bb3, ^bb2
  ^bb2:  // pred: ^bb1
    %2 = arith.subi %0, %c1_i32 : i32
    cf.br ^bb1(%2 : i32)
  ^bb3:  // pred: ^bb1
    return
  }
  func.func @wdk_sum_rec(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%c0_i32, %arg0 : i32, i32)
  ^bb1(%0: i32, %1: i32):  // 2 preds: ^bb0, ^bb2
    %2 = arith.cmpi sle, %1, %c0_i32 : i32
    cf.cond_br %2, ^bb3, ^bb2
  ^bb2:  // pred: ^bb1
    %3 = arith.subi %1, %c1_i32 : i32
    %4 = arith.addi %1, %0 : i32
    cf.br ^bb1(%4, %3 : i32, i32)
  ^bb3:  // pred: ^bb1
    return
  }
  func.func @wdk_same_again_rec(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    cf.br ^bb1
  ^bb1:  // 2 preds: ^bb0, ^bb2
    %0 = arith.cmpi eq, %arg0, %c0_i32 : i32
    cf.cond_br %0, ^bb3, ^bb2
  ^bb2:  // pred: ^bb1
    cf.br ^bb1
  ^bb3:  // pred: ^bb1
    return
  }
}
