// A recurrent set: the second way to REFUTED_NONTERMINATING (TerminationCertificate.h, N0 to
// N4; the search is TerminationRecurrence.cpp). The loops are written by hand after
// filter.cpp.c, settings.c and ecdisp.c of benchmarks/cook_wdk, which do not end and whose
// runs repeat a configuration only after more steps than are replayed, or have a memory no
// replayed entry can hold. One entry is named (parameters, and one value for every cell of
// an argument's memory); at it, sets of states at the loop heads that the run enters and
// that no state of them leaves.
// RUN: %termreport %s --index-bit-width=64 | FileCheck %s
// Without the search, as before it.
// RUN: %termreport %s --index-bit-width=64 --recurrent-sets=false | FileCheck %s --check-prefix=OFF
// The obligations of the check, each answered as it must be.
// RUN: %termreport %s --index-bit-width=64 --function=step_by_four --log=- | FileCheck %s --check-prefix=LOG

// LOG: stage="N1 {{.*}}answer=UNSAT
// LOG: stage="N2 {{.*}}answer=UNSAT
// LOG: stage="N3 {{.*}}answer=UNSAT
// LOG: stage="N4 {{.*}}answer=SAT
// LOG: "verdict": "REFUTED_NONTERMINATING"

// As filter.cpp.c: down by 4 until 0. From a start that is no multiple of 4 the low two
// bits never change, so 0 is never met; the first state comes back after 2^30 passes.
// CHECK: "function": "step_by_four"
// CHECK: "reason": "N0-N4 discharged: a recurrent set at L1, entry: parameters
// CHECK: "verdict": "REFUTED_NONTERMINATING"
// OFF: "function": "step_by_four"
// OFF: "verdict": "UNKNOWN"
func.func @step_by_four(%count: i32) {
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

// As settings.c: up by 8 while the next value is at most the length, unsigned. Where the
// length is at least the last multiple of 8, the next value wraps to 0 and the loop goes on.
// CHECK: "function": "step_by_eight"
// CHECK: "reason": "N0-N4 discharged: a recurrent set at L1, entry: parameters
// CHECK: "verdict": "REFUTED_NONTERMINATING"
// OFF: "function": "step_by_eight"
// OFF: "verdict": "UNKNOWN"
func.func @step_by_eight(%len: i32) {
  %c0 = arith.constant 0 : i32
  %c8 = arith.constant 8 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %j = arith.addi %i, %c8 : i32
  %t = arith.cmpi ule, %j, %len : i32
  cf.cond_br %t, ^b, ^x
^b:
  %i1 = arith.addi %i, %c8 : i32
  cf.br ^h(%i1 : i32)
^x:
  return
}

// As ecdisp.c with its call read from an array of 2^32 values at a counter that only grows
// (the benchmark's oracle mode): the inner loop takes what it reads off the bits left, and
// where every value is 0 it does not end. No entry with that memory is replayed. Two loop
// heads: the set at the outer one is the one state the run arrives with, and the set at
// the inner one does not speak of the counter.
// CHECK: "function": "read_and_subtract"
// CHECK: "reason": "N0-N4 discharged: a recurrent set at L1 L2, entry: parameters {{.*}}, fill 0"
// CHECK: "verdict": "REFUTED_NONTERMINATING"
// OFF: "function": "read_and_subtract"
// OFF: "verdict": "UNKNOWN"
func.func @read_and_subtract(%bits: i16, %n: i32, %values: memref<4294967296xi32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %z = arith.constant 0 : i16
  cf.br ^outer(%c0, %c0 : i32, i32)
^outer(%i: i32, %k: i32):
  %g = arith.cmpi ult, %i, %n : i32
  cf.cond_br %g, ^inner(%bits, %k : i16, i32), ^x
^inner(%b: i16, %kk: i32):
  %t = arith.cmpi ugt, %b, %z : i16
  cf.cond_br %t, ^body, ^latch
^body:
  %at = arith.index_castui %kk : i32 to index
  %v = memref.load %values[%at] : memref<4294967296xi32>
  %v16 = arith.trunci %v : i32 to i16
  %b1 = arith.subi %b, %v16 : i16
  %k1 = arith.addi %kk, %c1 : i32
  cf.br ^inner(%b1, %k1 : i16, i32)
^latch:
  %i1 = arith.addi %i, %c1 : i32
  cf.br ^outer(%i1, %kk : i32, i32)
^x:
  return
}

// Down by 1 until 0 ends from every start: proven, and nothing is searched.
// CHECK: "function": "step_by_one"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
// OFF: "function": "step_by_one"
// OFF: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @step_by_one(%count: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%count : i32)
^h(%n: i32):
  %t = arith.cmpi ne, %n, %c0 : i32
  cf.cond_br %t, ^b, ^x
^b:
  %m = arith.subi %n, %c1 : i32
  cf.br ^h(%m : i32)
^x:
  return
}
