// T5: a linear rank of its own at each cut of an SCC, by Farkas' lemma, and the relations
// between the variables of the cuts that it needs (TerminationProposers.cpp, perCutFarkas
// and relateCuts). The loops are cvsndrcv.c of benchmarks/cook_wdk: the inner loop runs at
// least once on every pass of the outer one, and that is why the outer one ends. One rank
// for both loop heads does not say it; the rank of the inner head reads the inner loop's
// own variables, and that they stand to the outer loop's as they do is an invariant between
// two cuts.
// RUN: %termreport %s --index-bit-width=64 | FileCheck %s
// RUN: %mlir_opt --mem2reg %s | %termreport - --index-bit-width=64 | FileCheck %s
// Without the search, as before it: no rank (the other searches give up, the affine one
// after all its rounds, so only the small function is asked).
// RUN: %termreport %s --index-bit-width=64 --per-cut-ranks=false --function=nest_once_small | FileCheck %s --check-prefix=OFF
// Which paths are strict is asked two ways. Where a path looks, to the linear reading, as
// if it could go round and change nothing, the first (every path strict) has no answer and
// the second (some path strict) has one.
// RUN: %termreport %s --index-bit-width=64 --function=nest_idle_path --log=- | FileCheck %s --check-prefix=LOG

// OFF: "function": "nest_once_small"
// OFF: "verdict": "UNKNOWN"
// LOG: stage="T5{{.*}}answer=UNSAT
// LOG: stage="T5{{.*}}answer=SAT
// LOG: "verdict": "PROVEN_TERMINATING"{{$}}
func.func private @in32() -> i32 attributes {gg.pure_input}

// In the report the certificate, with the origin of its rank, comes before the name.
// CHECK: "origin": "T5 linear per cut, Farkas"
// CHECK: "function": "nest_once"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @nest_once(%len0: i32) {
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

// The same in eight bits, for the run without the search.
// CHECK: "origin": "T5 linear per cut, Farkas"
// CHECK: "function": "nest_once_small"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @nest_once_small(%len0: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c4 = arith.constant 4 : i8
  %c16 = arith.constant 16 : i8
  cf.br ^outer(%len0 : i8)
^outer(%len: i8):
  %g = arith.cmpi slt, %len, %c16 : i8
  cf.cond_br %g, ^inner(%len, %c0 : i8, i8), ^x
^inner(%l: i8, %fl: i8):
  %a = arith.cmpi slt, %fl, %c4 : i8
  cf.cond_br %a, ^and, ^outer(%l : i8)
^and:
  %s = arith.addi %l, %fl : i8
  %b = arith.cmpi slt, %s, %c16 : i8
  cf.cond_br %b, ^body, ^outer(%l : i8)
^body:
  %l1 = arith.addi %l, %c1 : i8
  %f1 = arith.addi %fl, %c1 : i8
  cf.br ^inner(%l1, %f1 : i8, i8)
^x:
  return
}

// As cvsndrcv.c is: both loops can also be left early, on a value that nothing bounds.
// CHECK: "origin": "T5 linear per cut, Farkas"
// CHECK: "function": "nest_once_input"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @nest_once_input(%len0: i32) {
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
  cf.cond_br %a, ^and, ^after(%l : i32)
^and:
  %s = arith.addi %l, %fl : i32
  %b = arith.cmpi slt, %s, %c16 : i32
  cf.cond_br %b, ^body, ^after(%l : i32)
^body:
  %l1 = arith.addi %l, %c1 : i32
  %f1 = arith.addi %fl, %c1 : i32
  %v = call @in32() : () -> i32
  %stop = arith.cmpi ne, %v, %c0 : i32
  cf.cond_br %stop, ^after(%l1 : i32), ^inner(%l1, %f1 : i32, i32)
^after(%m: i32):
  %w = call @in32() : () -> i32
  %leave = arith.cmpi ne, %w, %c0 : i32
  cf.cond_br %leave, ^x, ^outer(%m : i32)
^x:
  return
}

// The inner loop starts at its bound and never runs, so the outer one does not move: no
// rank, per cut or not, and the run that repeats is found. (Eight bits: the searches that
// fail first are quick there.)
// CHECK: "function": "nest_never"
// CHECK: "verdict": "REFUTED_NONTERMINATING"
func.func @nest_never(%len0: i8) {
  %c1 = arith.constant 1 : i8
  %c4 = arith.constant 4 : i8
  %c16 = arith.constant 16 : i8
  cf.br ^outer(%len0 : i8)
^outer(%len: i8):
  %g = arith.cmpi slt, %len, %c16 : i8
  cf.cond_br %g, ^inner(%len, %c4 : i8, i8), ^x
^inner(%l: i8, %fl: i8):
  %a = arith.cmpi slt, %fl, %c4 : i8
  cf.cond_br %a, ^and, ^outer(%l : i8)
^and:
  %s = arith.addi %l, %fl : i8
  %b = arith.cmpi slt, %s, %c16 : i8
  cf.cond_br %b, ^body, ^outer(%l : i8)
^body:
  %l1 = arith.addi %l, %c1 : i8
  %f1 = arith.addi %fl, %c1 : i8
  cf.br ^inner(%l1, %f1 : i8, i8)
^x:
  return
}

// One more way round the inner loop that changes nothing, under a guard that no value
// passes (the low bit of a value is not above 1). The linear reading of the paths does not
// see that, so there the path can go round for ever and no rank falls on it: it is weak in
// what the search asks for, and the obligations then find it is never taken.
// CHECK: "origin": "T5 linear per cut, Farkas"
// CHECK: "function": "nest_idle_path"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @nest_idle_path(%len0: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %c16 = arith.constant 16 : i32
  cf.br ^outer(%len0 : i32)
^outer(%len: i32):
  %g = arith.cmpi slt, %len, %c16 : i32
  cf.cond_br %g, ^inner(%len, %c0 : i32, i32), ^x
^inner(%l: i32, %fl: i32):
  %low = arith.andi %l, %c1 : i32
  %never = arith.cmpi ugt, %low, %c1 : i32
  cf.cond_br %never, ^inner(%l, %fl : i32, i32), ^test
^test:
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
