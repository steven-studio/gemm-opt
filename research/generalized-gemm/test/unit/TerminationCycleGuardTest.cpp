//===- TerminationCycleGuardTest.cpp - a replayed cycle ends the last step ---===//
//
// analyzeTermination, last step (GG_TERM_BIT_INVARIANTS): the invariants under a one-bit
// state are looked for only where nothing above left an answer, and not after an exact cycle
// that replay met and verifyNonterminationWitness did not accept (`!cycleSeen`). Such a cycle
// is met in two places, each of which sets the flag: the short replay before the search and
// the replay after it. One test for each, on a program on which the last step does run, and
// asks the solver, where no cycle is met.
//
// What is compared is the number of solver queries: the last step adds its own to it, so
// "as many as without the variable" is "the step did not run".
//
//===----------------------------------------------------------------------===//
#include "TestSupport.h"

#include "GeneralizedGemm/TerminationAnalysis.h"
#include "GeneralizedGemm/Z3Backend.h"

#include <cstdlib>

using namespace gg;
using V = TerminationVerdict;

static Z3Backend z3Backend;

// The loops of cell_then_count (TerminationTest.cpp), on which the last step finds a proof,
// behind an scf.for whose step is the argument. With a step of 0 the lowered loop comes back
// to its configuration at once; scf.for does not allow such a step, so that cycle is one of
// the lowered CFG and no witness ("which may break a source precondition").
static const char *programs = R"(
func.func private @in() -> i12 attributes {gg.pure_input}
func.func @zero_step_then_flag(%st: index) {
  %false = arith.constant false
  %true = arith.constant true
  %c0 = arith.constant 0 : i12
  %c1 = arith.constant 1 : i12
  %c10 = arith.constant 10 : i12
  %c1000 = arith.constant 1000 : i12
  %i0 = arith.constant 0 : index
  %i3 = arith.constant 3 : index
  scf.for %i = %i0 to %i3 step %st {
  }
  cf.br ^head(%false, %c0 : i1, i12)
^head(%w: i1, %x: i12):
  %u = call @in() : () -> i12
  %v = arith.select %w, %x, %u : i12
  %g = arith.cmpi sle, %v, %c10 : i12
  cf.cond_br %g, ^inner(%c1000 : i12), ^exit
^inner(%j: i12):
  %h = arith.cmpi sgt, %j, %c1 : i12
  cf.cond_br %h, ^dec, ^after
^dec:
  %j1 = arith.subi %j, %c1 : i12
  cf.br ^inner(%j1 : i12)
^after:
  %u2 = call @in() : () -> i12
  %v2 = arith.select %w, %x, %u2 : i12
  %n = arith.addi %v2, %c1 : i12
  %o1 = arith.xori %v2, %n : i12
  %o2 = arith.xori %c1, %n : i12
  %o3 = arith.andi %o1, %o2 : i12
  %o = arith.cmpi slt, %o3, %c0 : i12
  cf.cond_br %o, ^stop, ^next
^next:
  cf.br ^head(%true, %n : i1, i12)
^stop:
  return
^exit:
  return
}
)";

static TerminationResult analyze(const SemanticProgram &p, bool bits, bool replayFirst,
                                 int step = -1) {
  if (bits)
    setenv("GG_TERM_BIT_INVARIANTS", "1", 1);
  else
    unsetenv("GG_TERM_BIT_INVARIANTS");
  TerminationOptions options;
  options.limits.replayFuel = 1u << 14;
  options.limits.replayFirst = replayFirst;
  if (step >= 0) { // the step, parameter 0, is this value and no other
    options.scope.allParameters = false;
    options.scope.ranges.push_back({0, llvm::APInt(8, step), llvm::APInt(8, step)});
  }
  TerminationResult r = analyzeTermination(p, z3Backend, options);
  unsetenv("GG_TERM_BIT_INVARIANTS");
  fprintf(stderr, "  %s, replayFirst %d, step %s: %s (%s), %u queries\n",
          bits ? "bit invariants" : "no variable   ", replayFirst,
          step < 0 ? "any" : std::to_string(step).c_str(),
          stringifyTerminationVerdict(r.verdict.kind()), r.verdict.reason().c_str(),
          unsigned(r.statistics.queries));
  return r;
}

static bool cycleOfTheLoweredCFG(const TerminationResult &r) {
  return r.verdict.reason().find("precondition") != std::string::npos;
}

// Everything the last step asks for besides `!cycleSeen` (TerminationAnalysis.cpp): no proof,
// no witness, no recurrent set, no conflict, the verdict UNKNOWN.
static bool nothingElseEndsTheLastStep(const TerminationResult &r) {
  return r.verdict.kind() == V::Unknown && !r.witness && !r.recurrence && r.conflict.empty() &&
         !r.certificate;
}

// The cycle is there, and it is no witness.
static void testTheCycle(const SemanticProgram &p) {
  EntryState entry;
  for (const Parameter &parameter : p.parameters)
    entry.parameters.push_back(llvm::APInt(parameter.sort.width, 0)); // the step is 0
  ReplayReport found = replayEntry(p, entry, 1u << 12, 64);
  CHECK(found.end == ReplayEnd::Cycle);
  if (found.end != ReplayEnd::Cycle)
    return;
  CheckedVerdict verdict = verifyNonterminationWitness(p, ParameterScope{}, *found.witness, 64);
  CHECK(verdict.kind() == V::Unknown);
  CHECK(verdict.reason().find("precondition") != std::string::npos);
}

// The short replay before the search meets the cycle (the step 0 is its second entry); the
// replay after the search, which starts at the models of the failed obligations and has a
// budget of its own, does not reach it again.
static void testShortReplay(const SemanticProgram &p) {
  fprintf(stderr, "short replay\n");
  // Without the short replay: no cycle is met, and the last step runs.
  TerminationResult plain = analyze(p, /*bits=*/false, /*replayFirst=*/false);
  TerminationResult late = analyze(p, /*bits=*/true, /*replayFirst=*/false);
  CHECK(nothingElseEndsTheLastStep(plain) && !cycleOfTheLoweredCFG(plain));
  CHECK(!cycleOfTheLoweredCFG(late));
  CHECK(late.statistics.queries > plain.statistics.queries);
  // With it: the cycle is met there and only there, and the last step does not run.
  TerminationResult without = analyze(p, /*bits=*/false, /*replayFirst=*/true);
  TerminationResult with = analyze(p, /*bits=*/true, /*replayFirst=*/true);
  CHECK(nothingElseEndsTheLastStep(without) && nothingElseEndsTheLastStep(with));
  CHECK(!cycleOfTheLoweredCFG(with)); // the replay after the search did not meet it
  CHECK(with.statistics.queries == without.statistics.queries);
  CHECK(with.verdict.reason() == without.verdict.reason());
  // The short replay asks the solver nothing: but for the last step, as without it.
  CHECK(without.statistics.queries == plain.statistics.queries);
}

// No short replay. The replay after the search meets the cycle where the step is 0.
static void testLongReplay(const SemanticProgram &p) {
  fprintf(stderr, "replay after the search\n");
  // A step of 1: no cycle, and the last step runs and finds its proof.
  TerminationResult plain = analyze(p, /*bits=*/false, /*replayFirst=*/false, /*step=*/1);
  TerminationResult late = analyze(p, /*bits=*/true, /*replayFirst=*/false, /*step=*/1);
  CHECK(nothingElseEndsTheLastStep(plain) && !cycleOfTheLoweredCFG(plain));
  CHECK(late.verdict.kind() == V::ProvenTerminating);
  CHECK(late.statistics.queries > plain.statistics.queries);
  // A step of 0: the cycle is met, it is no witness, and the last step does not run.
  TerminationResult without = analyze(p, /*bits=*/false, /*replayFirst=*/false, /*step=*/0);
  TerminationResult with = analyze(p, /*bits=*/true, /*replayFirst=*/false, /*step=*/0);
  CHECK(nothingElseEndsTheLastStep(without) && nothingElseEndsTheLastStep(with));
  CHECK(cycleOfTheLoweredCFG(without) && cycleOfTheLoweredCFG(with));
  CHECK(with.statistics.queries == without.statistics.queries);
}

int main() {
  mlir::MLIRContext ctx;
  configure(ctx);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(programs, &ctx);
  if (!module) {
    fprintf(stderr, "cannot parse the programs\n");
    return 2;
  }
  ImportOptions options;
  options.indexBitWidth = 8;
  options.lowerStructured = true;
  options.pureInputCalls = true;
  SemanticProgram p = importFunction(
      module->lookupSymbol<mlir::func::FuncOp>("zero_step_then_flag"), options);
  CHECK(p.isSupported() && p.structuredLoweringApplied);
  if (!p.isSupported())
    return 1;
  CHECK(p.parameters[0].sort.width == 8); // the step
  testTheCycle(p);
  testShortReplay(p);
  testLongReplay(p);
  fprintf(stderr, "%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
