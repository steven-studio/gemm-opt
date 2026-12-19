// Six loops written by hand after the causes of failure found on the 61 Windows-driver
// termination benchmarks of Cook, Kroening, Rümmer and Wintersteiger (benchmarks/cook_wdk),
// as the analysis answers them today. None is a conversion of a benchmark file: each keeps
// only the one property that decides the verdict, and names the benchmark that showed it.
// Two are what the analysis cannot do yet, one per cause; a verdict that changes here is a
// capability gained or lost, and this file is then to be changed with it. (The loop after
// cvsndrcv.c was another, until the rank per cut of term_per_cut_rank.mlir, and the loop
// after filter.cpp.c, until the recurrent set of term_recurrent_set.mlir.) The last is
// the loop after voice.cpp.c with its external function declared a pure input, as the
// benchmark's converter declares nondet() (test/lit/term_pure_input.mlir has the rule).
// RUN: %termreport %s --index-bit-width=64 | FileCheck %s
// RUN: %mlir_opt --mem2reg %s | %termreport - --index-bit-width=64 | FileCheck %s --check-prefix=M2R

// As in testapp.c: a counter stepped by one until it is a multiple of 4, kept in a memory
// cell and not in a block argument. It ends; no rank is proposed over a value that is only
// ever in memory.
// CHECK: "function": "wdk_testapp"
// CHECK: "verdict": "UNKNOWN"
// After mlir-opt --mem2reg the cell is a block argument, and the loop is proven: what the
// benchmark's converter does with --mlir-opt. The others are as without it.
// M2R: "function": "wdk_testapp"
// M2R: "verdict": "PROVEN_TERMINATING"{{$}}
// M2R: "function": "wdk_testapp_ssa"
// M2R: "verdict": "PROVEN_TERMINATING"{{$}}
// M2R: "function": "wdk_cvsndrcv_reduced"
// M2R: "verdict": "PROVEN_TERMINATING"{{$}}
// M2R: "function": "wdk_filter_cpp"
// M2R: "verdict": "REFUTED_NONTERMINATING"
// M2R: "function": "wdk_voice_cpp"
// M2R: "verdict": "UNKNOWN"
// M2R: "function": "wdk_voice_cpp_input"
// M2R: "verdict": "REFUTED_NONTERMINATING"
func.func @wdk_testapp(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %i0 = arith.constant 0 : index
  %cell = memref.alloca() : memref<1xi32>
  memref.store %n, %cell[%i0] : memref<1xi32>
  cf.br ^h
^h:
  %g = memref.load %cell[%i0] : memref<1xi32>
  %r = arith.remui %g, %c4 : i32
  %t = arith.cmpi ne, %r, %c0 : i32
  cf.cond_br %t, ^b, ^x
^b:
  %u = arith.addi %g, %c1 : i32
  memref.store %u, %cell[%i0] : memref<1xi32>
  cf.br ^h
^x:
  return
}

// The same loop with the counter in a block argument: proven.
// CHECK: "function": "wdk_testapp_ssa"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @wdk_testapp_ssa(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  cf.br ^h(%n : i32)
^h(%g: i32):
  %r = arith.remui %g, %c4 : i32
  %t = arith.cmpi ne, %r, %c0 : i32
  cf.cond_br %t, ^b, ^x
^b:
  %u = arith.addi %g, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

// cvsndrcv.c without its two nondet() breaks: the inner loop runs at least once on every
// pass of the outer one, and no single rank over both loop heads says so. It ends, and a
// rank of its own at each loop head proves it (T5, term_per_cut_rank.mlir); UNKNOWN before.
// CHECK: "function": "wdk_cvsndrcv_reduced"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @wdk_cvsndrcv_reduced(%len0: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %c16 = arith.constant 16 : i32
  cf.br ^outer(%len0 : i32)
^outer(%len: i32):
  %g = arith.cmpi slt, %len, %c16 : i32
  cf.cond_br %g, ^inner(%len, %c0 : i32, i32), ^x
^inner(%l: i32, %fl: i32):
  %a = arith.cmpi slt, %fl, %c4 : i32
  cf.cond_br %a, ^and, ^outer(%l : i32)
^and:
  %s = arith.addi %l, %fl : i32
  %b = arith.cmpi slt, %s, %c16 : i32
  cf.cond_br %b, ^body, ^outer(%l : i32)
^body:
  %l1 = arith.addi %l, %c1 : i32
  %f1 = arith.addi %fl, %c1 : i32
  cf.br ^inner(%l1, %f1 : i32, i32)
^x:
  return
}

// As in filter.cpp.c: a count stepped down by 4 until it is 0. It does not end where the
// count is not a multiple of 4, and comes back to its first state only after 2^30 steps:
// more than is replayed. Refuted by a recurrent set: the low two bits of the count stay.
// CHECK: "function": "wdk_filter_cpp"
// CHECK: "verdict": "REFUTED_NONTERMINATING"
func.func @wdk_filter_cpp(%count: i32) {
  %c0 = arith.constant 0 : i32
  %c4 = arith.constant 4 : i32
  cf.br ^h(%count : i32)
^h(%n: i32):
  %t = arith.cmpi ne, %n, %c0 : i32
  cf.cond_br %t, ^b, ^x
^b:
  %m = arith.subi %n, %c4 : i32
  cf.br ^h(%m : i32)
^x:
  return
}

// As in voice.cpp.c: a length reduced on every pass by a value returned from a function
// with no body, until that value is at least the length. It does not end where the value
// is 0 for ever. A call to a function with no body that is declared nothing is not modelled.
// CHECK: "function": "wdk_voice_cpp"
// CHECK: "reason": "unsupported: ExternalCall: external_nondet_i32"
// CHECK: "verdict": "UNKNOWN"
func.func private @external_nondet_i32() -> i32
func.func @wdk_voice_cpp(%len0: i32) {
  cf.br ^h(%len0 : i32)
^h(%len: i32):
  %s = call @external_nondet_i32() : () -> i32
  %d = arith.cmpi uge, %s, %len : i32
  cf.cond_br %d, ^x, ^b
^b:
  %m = arith.subi %len, %s : i32
  cf.br ^h(%m : i32)
^x:
  return
}

// The same loop, the function declared a pure input: any value at each call and nothing
// else. The run on which it returns 0 at every call is replayed and repeats.
// CHECK: "function": "wdk_voice_cpp_input"
// CHECK: "verdict": "REFUTED_NONTERMINATING"
func.func private @input_nondet_i32() -> i32 attributes {gg.pure_input}
func.func @wdk_voice_cpp_input(%len0: i32) {
  cf.br ^h(%len0 : i32)
^h(%len: i32):
  %s = call @input_nondet_i32() : () -> i32
  %d = arith.cmpi uge, %s, %len : i32
  cf.cond_br %d, ^x, ^b
^b:
  %m = arith.subi %len, %s : i32
  cf.br ^h(%m : i32)
^x:
  return
}
