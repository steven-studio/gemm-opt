//===- TerminationTest.cpp - G2a checker, proposers and interface ---------===//
//
// argv[1], argv[2]: the loop catalogue at i4 and i8, from gen_loops.py.
//
// checkProofOnRuns evaluates each obligation formula with G1's evaluator on
// every configuration of real runs. It uses no solver, so an error in a formula
// or in the path composition cannot hide behind Z3's answer.
//
//===----------------------------------------------------------------------===//
#include "TestSupport.h"

#include "GeneralizedGemm/ControlStructure.h"
#include "GeneralizedGemm/CutPaths.h"
#include "GeneralizedGemm/RelationalEncoding.h"
#include "GeneralizedGemm/TerminationAnalysis.h"
#include "GeneralizedGemm/TerminationObligations.h"
#include "GeneralizedGemm/Z3Backend.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"

#include <functional>
#include <map>

using namespace gg;
using V = TerminationVerdict;

static mlir::MLIRContext *context;

struct Module {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  explicit Module(const std::string &text)
      : module(mlir::parseSourceString<mlir::ModuleOp>(text, context)) {
    if (!module) {
      fprintf(stderr, "cannot parse:\n%s\n", text.c_str());
      exit(2);
    }
  }
  SemanticProgram import(const std::string &name, ImportOptions options = {}) {
    auto function = module->lookupSymbol<mlir::func::FuncOp>(name);
    if (!function) {
      fprintf(stderr, "no function %s\n", name.c_str());
      exit(2);
    }
    return importFunction(function, options);
  }
};

static std::string readFile(const char *path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) {
    fprintf(stderr, "cannot read %s\n", path);
    exit(2);
  }
  return (*buffer)->getBuffer().str();
}

static Z3Backend z3Backend;

static TerminationOptions fastOptions() {
  TerminationOptions options;
  options.limits.replayFuel = 1u << 14;
  return options;
}

static TerminationResult analyze(const SemanticProgram &p,
                                 TerminationOptions options = fastOptions(),
                                 SmtBackend *backend = nullptr) {
  return analyzeTermination(p, backend ? *backend : z3Backend, options);
}

static ParameterScope upTo(const SemanticProgram &p, int64_t upper) {
  ParameterScope scope;
  scope.allParameters = false;
  unsigned w = p.parameters[0].sort.width;
  scope.ranges.push_back({0, APInt::getSignedMinValue(w),
                          APInt(w, upper, /*isSigned=*/true)});
  return scope;
}

/// Every parameter assignment, last parameter fastest.
static void forEachPoint(const SemanticProgram &p,
                         const std::function<void(std::vector<APInt>)> &visit) {
  std::vector<APInt> point;
  std::function<void(unsigned)> go = [&](unsigned k) {
    if (k == p.parameters.size()) {
      visit(point);
      return;
    }
    unsigned w = p.parameters[k].sort.width;
    for (uint64_t v = 0; v < (uint64_t(1) << w); ++v) {
      point.push_back(APInt(w, v));
      go(k + 1);
      point.pop_back();
    }
  };
  go(0);
}

static EntryState entryOf(const SemanticProgram &p, std::vector<APInt> point) {
  EntryState entry;
  entry.parameters = std::move(point);
  for (const MemoryRoot &root : p.roots) {
    RootData data;
    uint64_t cells = 1;
    for (int64_t extent : root.extents) {
      data.shape.push_back(extent);
      cells *= extent;
    }
    for (uint64_t c = 0; c < cells; ++c)
      data.cells.emplace_back(APInt(root.sort.width, c % 2));
    entry.memory.push_back(std::move(data));
  }
  return entry;
}

static bool evaluatesFalse(const SemanticProgram &p, const EntryState &entry,
                           const Configuration &config, Term formula) {
  auto value = evaluateTerm(p, entry, config, formula);
  return !value || value->isZero(); // Undefined state is universally quantified.
}

/// All paths of a proof node, and of its children, keyed by node.
static void forEachLevel(const std::vector<RankLevel> &levels,
                         const std::function<void(const RankLevel &)> &visit) {
  for (const RankLevel &level : levels) {
    visit(level);
    forEachLevel(level.children, visit);
  }
}

/// The G1/G2a interface and every formula of a proof, on one real run.
static unsigned checkProofOnRun(const SemanticProgram &p, const PathSet &set,
                                const TerminationCertificate *certificate,
                                const EntryState &entry, unsigned fuel) {
  TermContext &terms = *p.terms;
  unsigned segments = 0;
  std::string error;
  auto config = initialConfiguration(p, entry, RunLimits{}, error);
  CHECK(config.has_value());
  std::set<unsigned> cuts;
  for (const CutPath &path : set.paths)
    if (!path.fromEntry)
      cuts.insert(path.from);
  std::map<unsigned, Term> invariants;
  if (certificate)
    for (const auto &[cut, term] : certificate->invariants)
      invariants[cut] = term;
  Term scope = terms.boolean(true);

  Configuration source = *config;
  llvm::SmallVector<unsigned> taken;
  std::vector<Configuration> seen;
  for (unsigned step = 0; step < fuel; ++step) {
    if (config->location == p.exitLocation())
      break;
    bool repeated = false;
    for (const Configuration &old : seen)
      repeated = repeated || sameConfiguration(old, *config);
    if (repeated)
      break;
    seen.push_back(*config);
    StepOutcome outcome = stepConfiguration(p, entry, *config);
    if (outcome.stopped)
      break;
    taken.push_back(outcome.transition);
    if (config->location != p.exitLocation() && !cuts.count(config->location))
      continue;
    // A segment ended. Its path must exist, be enabled, and compute the state.
    const CutPath *path = nullptr;
    for (const CutPath &candidate : set.paths)
      if (candidate.transitions == taken)
        path = &candidate;
    CHECK(path != nullptr);
    if (!path)
      return segments;
    ++segments;
    auto holds = evaluateTerm(p, entry, source, path->condition);
    CHECK(holds && holds->isOne());
    CHECK(path->to == config->location);
    for (const StateVar &s : p.state) {
      if (config->state[s.id]) {
        auto value = evaluateTerm(p, entry, source,
                                  postTerm(p, *path, terms.state(s.id, s.sort)));
        CHECK(value && *value == *config->state[s.id]);
      }
      auto shadow = evaluateTerm(p, entry, source,
                                 postTerm(p, *path, terms.shadow(s.id)));
      CHECK(!shadow || shadow->isOne() == config->shadow[s.id]);
    }
    if (certificate) {
      Term start = path->fromEntry
                       ? terms.boolean(true)
                       : (invariants.count(path->from) ? invariants[path->from]
                                                       : terms.boolean(true));
      if (path->to != p.exitLocation() && invariants.count(path->to))
        CHECK(evaluatesFalse(p, entry, source,
                             invariantViolation(p, scope, *path, start,
                                                invariants[path->to])));
      forEachLevel(certificate->levels, [&](const RankLevel &level) {
        std::vector<unsigned> inside;
        std::set<unsigned> strict;
        for (const CutPath &candidate : set.paths) {
          if (llvm::is_contained(level.paths, candidate.transitions))
            inside.push_back(candidate.id);
          if (llvm::is_contained(level.strict, candidate.transitions))
            strict.insert(candidate.id);
        }
        if (!llvm::is_contained(inside, path->id))
          return;
        std::map<unsigned, Term> rank(level.rank.begin(), level.rank.end());
        CHECK(evaluatesFalse(
            p, entry, source,
            descentViolation(p, set, scope, *path, start, inside,
                             rank.at(path->from), rank.at(path->to),
                             strict.count(path->id) != 0)));
      });
    }
    source = *config;
    taken.clear();
  }
  return segments;
}

//===----------------------------------------------------------------------===//
// Graphs
//===----------------------------------------------------------------------===//

static const char *graphs = R"(
func.func @acyclic(%c: i1) {
  cf.cond_br %c, ^a, ^b
^a:
  cf.br ^b
^b:
  return
}
func.func @self(%c: i1) {
  cf.br ^h
^h:
  cf.cond_br %c, ^h, ^x
^x:
  return
}
func.func @latches(%c: i1, %d: i1) {
  cf.br ^h
^h:
  cf.cond_br %c, ^a, ^x
^a:
  cf.cond_br %d, ^h, ^b
^b:
  cf.br ^h
^x:
  return
}
func.func @irreducible(%c: i1, %d: i1) {
  cf.cond_br %c, ^a, ^b
^a:
  cf.cond_br %d, ^b, ^x
^b:
  cf.br ^a
^x:
  return
}
func.func @parallel(%c: i1, %n: i8) -> i8 {
  %z = arith.constant 0 : i8
  %o = arith.constant 1 : i8
  cf.cond_br %c, ^j(%z : i8), ^j(%o : i8)
^j(%v: i8):
  return %v : i8
}
func.func @switcher(%n: i8) -> i8 {
  %o = arith.constant 1 : i8
  cf.br ^h(%n : i8)
^h(%x: i8):
  cf.switch %x : i8, [default: ^d, 0: ^a(%o : i8), 5: ^h(%o : i8)]
^d:
  %y = arith.subi %x, %o : i8
  cf.br ^h(%y : i8)
^a(%v: i8):
  return %v : i8
}
)";

static void testGraphs() {
  // Components: self edges count, a chain does not, sorted output.
  CHECK(cyclicComponents(3, {{0, 1}, {1, 2}}).empty());
  auto self = cyclicComponents(3, {{0, 1}, {1, 1}});
  CHECK(self.size() == 1 && self[0].size() == 1 && self[0][0] == 1);
  auto two = cyclicComponents(5, {{3, 4}, {4, 3}, {0, 1}, {1, 0}, {1, 3}});
  CHECK(two.size() == 2 && two[0][0] == 0 && two[1][0] == 3);

  Module m(graphs);
  std::string why;
  for (const char *name : {"acyclic", "self", "latches", "irreducible", "parallel",
                           "switcher"}) {
    SemanticProgram p = m.import(name);
    CHECK(p.isSupported());
    auto cuts = computeCutSet(p);
    CHECK(cutSetBreaksCycles(p, cuts, why));
    PathSet set = enumerateCutPaths(p, cuts);
    CHECK(set.complete);
    // Paths of the same source have distinct transition lists.
    std::set<llvm::SmallVector<unsigned>> distinct;
    for (const CutPath &path : set.paths)
      CHECK(distinct.insert(path.transitions).second);
  }
  SemanticProgram acyclic = m.import("acyclic");
  CHECK(computeCutSet(acyclic).empty());
  CHECK(enumerateCutPaths(acyclic, {}).paths.size() == 2);

  // Parallel edges with different operands are separate paths.
  SemanticProgram parallel = m.import("parallel");
  CHECK(enumerateCutPaths(parallel, {}).paths.size() == 2);

  // The checker rejects cut sets that are wrong in every listed way.
  SemanticProgram latches = m.import("latches");
  CHECK(!cutSetBreaksCycles(latches, {}, why));
  auto good = computeCutSet(latches);
  CHECK(good.size() == 1);
  CHECK(!cutSetBreaksCycles(latches, {latches.entryLocation}, why));
  // The same refusal when the rest of the set would break every cycle.
  llvm::SmallVector<unsigned> withEntry{latches.entryLocation, good[0]};
  llvm::sort(withEntry);
  CHECK(!cutSetBreaksCycles(latches, withEntry, why));
  CHECK(why.find("entry") != std::string::npos);
  CHECK(!cutSetBreaksCycles(latches, {good[0], good[0]}, why));
  CHECK(!cutSetBreaksCycles(latches, {latches.locationCount}, why));
  SemanticProgram irreducible = m.import("irreducible");
  auto twoEntry = computeCutSet(irreducible);
  CHECK(!twoEntry.empty());
  CHECK(cutSetBreaksCycles(irreducible, twoEntry, why));
  // Each single location of the 2-cycle breaks it; removing all does not.
  CHECK(!cutSetBreaksCycles(irreducible, {}, why));

  // Limits give nothing at all, never a partial list.
  SemanticProgram sw = m.import("switcher");
  PathLimits tight;
  tight.maxPaths = 1;
  PathSet cut = enumerateCutPaths(sw, computeCutSet(sw), tight);
  CHECK(!cut.complete && cut.paths.empty() && cut.sites.empty());
}

//===----------------------------------------------------------------------===//
// Solver boundary
//===----------------------------------------------------------------------===//

static void testScripts() {
  std::string why;
  CHECK(isPlainScript("(assert true)\n(check-sat)\n", why));
  CHECK(isPlainScript("; note (with parens\n(declare-const a (_ BitVec 2))\n(define-fun b () (_ BitVec 2) a)\n(check-sat)", why));
  CHECK(!isPlainScript("(assert true)", why));
  CHECK(!isPlainScript("(check-sat)(check-sat)", why));
  CHECK(!isPlainScript("(check-sat)(assert false)", why));
  CHECK(!isPlainScript("(assert true", why));
  CHECK(!isPlainScript("(push)(check-sat)", why));
  CHECK(!isPlainScript("(set-option :timeout 1)(check-sat)", why));
  CHECK(!isPlainScript("(get-model)(check-sat)", why));
  CHECK(!isPlainScript("assert (check-sat)", why));
  CHECK(!isPlainScript("(assert |odd name|)(check-sat)", why));
  CHECK(!isPlainScript("(assert true ; hidden )\n)(check-sat)", why));
  CHECK(!isPlainScript("", why));
}

static void testBackend() {
  SmtLimits limits;
  auto answer = [&](const std::string &script, SmtLimits l) {
    return z3Backend.check(script, l, true).answer;
  };
  CHECK(answer("(assert true)(check-sat)", limits) == SmtAnswer::Sat);
  CHECK(answer("(assert false)(check-sat)", limits) == SmtAnswer::Unsat);

  // Errors come back as Unknown and the process survives. The `false` first
  // would give unsat if a bad command were skipped.
  CHECK(answer("(assert false)(assert undefined_name)(check-sat)", limits) == SmtAnswer::Unknown);
  CHECK(answer("(assert (bvadd 1))(check-sat)", limits) == SmtAnswer::Unknown);
  CHECK(answer("(declare-const a (_ BitVec 0))(check-sat)", limits) == SmtAnswer::Unknown);
  CHECK(answer("(declare-const a Int)(declare-const a Int)(assert false)(check-sat)", limits) == SmtAnswer::Unknown);
  CHECK(answer("(assert false)(push)(check-sat)", limits) == SmtAnswer::Unknown);
  CHECK(answer("(assert false)", limits) == SmtAnswer::Unknown);

  // A hard query under real limits. i*i overflow at 64 bits does not finish.
  std::string hard =
      "(declare-const a (_ BitVec 64))(declare-const b (_ BitVec 64))"
      "(assert (= (bvmul a b) (_ bv1000000007000000063 64)))"
      "(assert (bvugt a (_ bv1 64)))(assert (bvugt b (_ bv1 64)))"
      "(assert (bvult a (_ bv4294967296 64)))(assert (bvult b (_ bv4294967296 64)))"
      "(assert (= (bvurem a (_ bv7 64)) (_ bv3 64)))(check-sat)";
  SmtLimits tiny;
  tiny.resourceLimit = 1;
  CHECK(answer(hard, tiny) == SmtAnswer::Unknown);
  SmtLimits instant;
  instant.timeoutMilliseconds = 1;
  CHECK(answer(hard, instant) != SmtAnswer::Unsat);

  SmtResponse model = z3Backend.check(
      "(declare-const a (_ BitVec 8))(assert (= a (_ bv200 8)))(declare-const b Int)"
      "(assert (= b (- 3)))(check-sat)", limits, true);
  CHECK(model.answer == SmtAnswer::Sat && model.model["a"] == "200" && model.model["b"] == "-3");
  CHECK(z3Backend.version().rfind("z3 ", 0) == 0);
}

/// Answers from a function of the script and the query number.
struct ScriptedBackend : SmtBackend {
  std::function<std::optional<SmtAnswer>(const std::string &, unsigned)> rule;
  unsigned count = 0;
  SmtResponse check(const std::string &script, const SmtLimits &limits,
                    bool wantModel) override {
    auto forced = rule(script, count++);
    if (!forced)
      return z3Backend.check(script, limits, wantModel);
    SmtResponse response;
    response.answer = *forced;
    response.detail = "forced";
    return response;
  }
  std::string version() const override { return "scripted"; }
};

//===----------------------------------------------------------------------===//
// Verdicts on the catalogue
//===----------------------------------------------------------------------===//

struct Expected {
  const char *name;
  V verdict;
};

static void testCatalogue(const std::string &text) {
  Module m(text);
  const V PT = V::ProvenTerminating, PD = V::ProvenTerminatingIfDefined,
          RN = V::RefutedNonterminating, UK = V::Unknown;
  // i8. This is the required coverage: a change here must be deliberate. Every
  // entry was first compared with exhaustive exploration.
  const Expected table[] = {
      {"a_wrap", PT}, {"a_nsw", PT}, {"a_le_wrap", RN}, {"a_le_nsw", PD},
      {"b3_wrap", PT}, {"b3_nsw", PD}, {"b2_wrap", RN}, {"b2_nsw", PD},
      {"c_wrap", PT}, {"c_nsw", PD}, {"c4_wrap", PT}, {"c_le_wrap", RN},
      {"c13_wrap", RN}, {"c17_wrap", RN}, {"c36_wrap", PT}, {"c5111_wrap", PT},
      {"c_pos_odd", RN}, {"d_dec", PT}, {"d_dec_ge", PT},
      {"d_dec3", PT}, {"d_dec3_nsw", PT}, {"g_u3", PT}, {"g_u2", RN},
      {"g_ule", RN}, {"g_uge0", RN}, {"g_dec3", PT}, {"g_ne2", RN},
      {"g_ne1", PT}, {"g_nuw", PD}, {"h_even", RN}, {"h_true", RN},
      {"h_dbl_wrap", RN}, {"j_dbl_nsw", PD}, {"j_sq_nsw", PD}, {"j_halve", PT},
      {"j_step_wrap", UK}, {"j_step_nsw", PD}, {"j_collatz", RN}, {"e_rect", PT},
      {"e_tri", PT}, {"e_lex", PT}, {"t3_swap", PT}, {"t3_two_step", PT},
      {"t3_low", PT}, {"f_div", PD},
      {"f_dead_poison", PT}, {"i_external", UK}, {"i_inlined", PT},
      {"i_recursive", UK}, {"m_two_exits", PT}, {"m_switch", PT},
      {"s_step", RN}, {"s_bounds", PT}, {"m_irreducible", PT},
  };
  for (const Expected &row : table) {
    SemanticProgram p = m.import(row.name);
    TerminationResult result = analyze(p);
    if (result.verdict.kind() != row.verdict)
      fprintf(stderr, "%s: got %s: %s\n", row.name,
              stringifyTerminationVerdict(result.verdict.kind()),
              result.verdict.reason().c_str());
    CHECK(result.verdict.kind() == row.verdict);
    CHECK(result.conflict.empty());
    // A proof has a certificate, a refutation a witness, and nothing else.
    bool proven = row.verdict == PT || row.verdict == PD;
    CHECK(result.certificate.has_value() == proven);
    CHECK(result.witness.has_value() == (row.verdict == RN));
    if (row.verdict == UK)
      CHECK(!result.verdict.reason().empty());
    if (proven) {
      CHECK(!result.records.empty());
      for (const ObligationRecord &record : result.records) {
        CHECK(!record.id.empty() && !record.location.empty() && !record.result.empty());
        if (record.id != "O0")
          CHECK(!record.script.empty());
        if (record.id != "O7")
          CHECK(record.discharged);
      }
    }
  }

  // Which family gave the rank. With T1 taken out, T2 proves most of T1's rows, and the
  // last of the chain proved the two it does not (b2_nsw and e_tri, which were UNKNOWN
  // without T1 before it, with Z3 4.13.3; that was measured with the least coefficients,
  // which the Farkas search has replaced, and not again since): the table above is
  // passed all the same. So the verdicts do not show that T1 is tried, and the origin of
  // the ranks does. T1 comes first and its candidates are fixed terms that the checker
  // judges: no model of the solver decides any of this.
  for (const char *name : {"a_nsw", "b2_nsw", "e_tri", "g_ne1", "j_halve"}) {
    SemanticProgram p = m.import(name);
    TerminationResult result = analyze(p);
    CHECK(result.certificate.has_value());
    if (!result.certificate)
      continue;
    CHECK(!result.certificate->levels.empty());
    forEachLevel(result.certificate->levels, [&](const RankLevel &level) {
      if (level.origin != "T1 guard distance")
        fprintf(stderr, "%s: a rank from %s\n", name, level.origin.c_str());
      CHECK(level.origin == "T1 guard distance");
    });
  }

  // The same source means different things under wrap and nsw.
  CHECK(analyze(m.import("b3_wrap")).verdict.kind() !=
        analyze(m.import("b3_nsw")).verdict.kind());

  // Reachable UB is reported with a replayed entry at the exact boundary.
  TerminationResult b3 = analyze(m.import("b3_nsw"));
  const StopReport &ub = b3.stops[(unsigned)SideKind::UndefinedBehavior];
  CHECK(ub.status == StopStatus::Reachable);
  CHECK(ub.witness && ub.witness->parameters[0] == APInt(8, 127));

  // Scope: exact boundaries of the two loops.
  {
    SemanticProgram p = m.import("b3_nsw");
    auto options = fastOptions();
    options.scope = upTo(p, 126);
    CHECK(analyze(p, options).verdict.kind() == PT);
    SemanticProgram q = m.import("c_wrap");
    options.scope = upTo(q, 121);
    CHECK(analyze(q, options).verdict.kind() == PT);
    // One further and the guard distance can wrap (i = 121, which no run reaches, steps to
    // -128): that rank must not survive, and without T2p there is no other. The loop
    // terminates for every n all the same, and T2p's rank says so: testPeriodic.
    options.scope = upTo(q, 122);
    CHECK(analyze(q, options).verdict.kind() == PT);
    options.limits.periodicRanks = false;
    CHECK(analyze(q, options).verdict.kind() == UK);
    options.limits.periodicRanks = true;
    // A scope that hides the failing entry changes a refutation into a proof,
    // and it is the scope, not the proof, that says so.
    SemanticProgram r = m.import("a_le_wrap");
    options.scope = upTo(r, 126);
    CHECK(analyze(r, options).verdict.kind() == PT);
  }
  // A symbolic step: zero spins, and a positive scope removes exactly that.
  {
    SemanticProgram p = m.import("s_step");
    auto options = fastOptions();
    options.scope.allParameters = false;
    options.scope.ranges.push_back({1, APInt(8, 1), APInt(8, 127)});
    CHECK(analyze(p, options).verdict.kind() == PD);
  }
  // An empty domain proves nothing.
  {
    SemanticProgram p = m.import("a_wrap");
    auto options = fastOptions();
    options.scope.allParameters = false;
    options.scope.ranges.push_back({0, APInt(8, 5), APInt(8, 1)});
    CHECK(analyze(p, options).verdict.kind() == UK);
    // Malformed scopes are refused.
    options.scope.ranges = {{0, APInt(16, 0), APInt(16, 1)}};
    CHECK(analyze(p, options).verdict.kind() == UK);
    options.scope.ranges = {{9, APInt(8, 0), APInt(8, 1)}};
    CHECK(analyze(p, options).verdict.kind() == UK);
    options.scope.allParameters = true;
    options.scope.ranges = {{0, APInt(8, 0), APInt(8, 1)}};
    CHECK(analyze(p, options).verdict.kind() == UK);
  }
}

/// Exhaustive at i4 with G1's own runs: the verdict against every entry, and
/// each formula of each proof on each run.
static void testExhaustive(const std::string &text) {
  Module m(text);
  unsigned proofs = 0, entries = 0, segments = 0;
  for (auto function : m.module->getOps<mlir::func::FuncOp>()) {
    if (function.isExternal())
      continue;
    SemanticProgram p = importFunction(function, ImportOptions{});
    if (!p.isSupported())
      continue;
    TerminationResult result = analyze(p);
    CHECK(result.conflict.empty());
    V verdict = result.verdict.kind();
    PathSet set;
    if (result.certificate) {
      ++proofs;
      set = enumerateCutPaths(p, result.certificate->cuts);
    } else {
      set = enumerateCutPaths(p, computeCutSet(p));
    }
    CHECK(set.complete);
    bool anyDiverges = false;
    forEachPoint(p, [&](std::vector<APInt> point) {
      EntryState entry = entryOf(p, std::move(point));
      RunLimits limits;
      limits.fuel = 200000;
      limits.maxRecordedConfigurations = 200000;
      RunResult run = runConcrete(p, entry, limits);
      ++entries;
      CHECK(run.status != RunStatus::OutOfFuel);
      if (verdict == V::ProvenTerminating)
        CHECK(run.status == RunStatus::Returned);
      if (verdict == V::ProvenTerminatingIfDefined)
        CHECK(run.status != RunStatus::Diverged);
      anyDiverges = anyDiverges || run.status == RunStatus::Diverged;
      for (const StopReport &report : result.stops)
        if (report.status == StopStatus::Unreachable && result.certificate) {
          bool hit =
              (report.kind == SideKind::UndefinedBehavior &&
               run.status == RunStatus::UndefinedBehavior) ||
              (report.kind == SideKind::Underspecified &&
               run.status == RunStatus::Underspecified) ||
              (report.kind == SideKind::ModelLimit &&
               run.status == RunStatus::ModelLimit);
          CHECK(!hit);
        }
      segments += checkProofOnRun(p, set,
                                  result.certificate ? &*result.certificate : nullptr,
                                  entry, 400);
    });
    if (verdict == V::RefutedNonterminating)
      CHECK(anyDiverges);
  }
  CHECK(proofs >= 15);
  fprintf(stderr, "exhaustive: %u proofs, %u entries, %u path segments\n", proofs,
          entries, segments);
}

//===----------------------------------------------------------------------===//
// The checker refuses bad certificates
//===----------------------------------------------------------------------===//

static bool isProven(const CheckOutcome &outcome) {
  return outcome.verdict.kind() == V::ProvenTerminating ||
         outcome.verdict.kind() == V::ProvenTerminatingIfDefined;
}

/// T2p, the modular distance by residue class, on c_wrap: i += 3 where i is even, 7 where
/// it is odd, wrapping. The proposer's rank and ranks written here by hand go to the
/// checker alike; what is expected of each is from docs/GENERALIZED_GEMM_G2B_P1.md.
static void testPeriodic(const std::string &text) {
  Module m(text);
  SemanticProgram p = m.import("c_wrap");
  TerminationResult result = analyze(p);
  CHECK(result.verdict.kind() == V::ProvenTerminating);
  CHECK(result.certificate.has_value());
  if (!result.certificate)
    return;
  const TerminationCertificate good = *result.certificate;
  CHECK(good.levels.size() == 1 && good.levels[0].rank.size() == 1);
  if (good.levels.size() != 1 || good.levels[0].rank.size() != 1)
    return;
  CHECK(good.levels[0].origin == "T2p periodic distance");
  CHECK(isProven(checkCertificate(p, good, CheckOptions{}, z3Backend)));

  // Switched off, nothing else has a rank: at the full domain, and at the first scope where
  // the guard distance fails.
  {
    auto options = fastOptions();
    options.limits.periodicRanks = false;
    CHECK(analyze(p, options).verdict.kind() == V::Unknown);
    options.limits.periodicRanks = true;
    for (int64_t upper : {121, 122, 127}) {
      options.scope = upTo(p, upper);
      CHECK(analyze(p, options).verdict.kind() == V::ProvenTerminating);
    }
  }

  TermContext &terms = *p.terms;
  // The loop variable: the one state the proposer's rank reads.
  Term i = nullptr;
  std::function<void(Term)> find = [&](Term t) {
    if (t->op == TermOp::State) {
      CHECK(!i || i == t);
      i = t;
    }
    for (Term a : t->args)
      find(a);
  };
  find(good.levels[0].rank[0].second);
  CHECK(i != nullptr);
  if (!i)
    return;
  Term n = terms.param(0, p.parameters[0].sort);
  auto bv = [&](uint64_t value) { return terms.bv(APInt(8, value)); };
  // y(v) = v + (v odd ? odd : 0).
  auto y = [&](Term v, uint64_t odd) {
    Term isOdd = terms.icmp(Predicate::Eq, terms.binary(TermOp::And, v, bv(1)), bv(1));
    return terms.binary(TermOp::Add, v, terms.ite(isOdd, bv(odd), bv(0)));
  };
  auto rank = [&](uint64_t inverse, Term target, uint64_t odd) {
    return terms.binary(TermOp::Mul, bv(inverse),
                        terms.binary(TermOp::Sub, target, y(i, odd)));
  };
  auto proven = [&](Term r, const ParameterScope &scope = ParameterScope()) {
    TerminationCertificate c = good;
    c.levels[0].rank[0].second = r;
    CheckOptions options;
    options.scope = scope;
    return isProven(checkCertificate(p, c, options, z3Backend));
  };
  // The two solutions: c = 5 (5 * 205 = 1 mod 256), offsets (0, 2); c = 133, (0, 130).
  CHECK(proven(rank(205, y(n, 2), 2)));
  CHECK(proven(rank(77, y(n, 130), 130)));
  // The target not moved to the coordinate of y: where n is odd, i = n - 2 has rank 0 and
  // stays in the loop when its step wraps. That is at n = 123, 125 and 127 only.
  CHECK(!proven(rank(205, n, 2)));
  CHECK(proven(rank(205, n, 2), upTo(p, 122)));
  CHECK(!proven(rank(205, n, 2), upTo(p, 123)));
  // A target the guard does not keep i from.
  CHECK(!proven(rank(205, bv(0), 2)));
  CHECK(!proven(rank(205, y(bv(0), 2), 2)));
  // The inverse of another c, and an offset that solves nothing.
  CHECK(!proven(rank(77, y(n, 2), 2)));
  CHECK(!proven(rank(205, y(n, 4), 4)));
  CHECK(!proven(rank(205, y(n, 0), 0)));
  // The guard distance n - i, at w + 2: sound up to 121, and at 122 the state i = 121
  // steps to -128. The checker says so of the same term.
  Term distance = terms.binary(TermOp::Sub, terms.sext(n, 10), terms.sext(i, 10));
  CHECK(proven(distance, upTo(p, 121)));
  CHECK(!proven(distance, upTo(p, 122)));

  // The other rows. Proven where the model (test/fuzz/termination_periodic_model.py) has
  // an odd common step and no diverging n, by T2p; with a diverging n never proven.
  {
    SemanticProgram q = m.import("c4_wrap");
    TerminationResult four = analyze(q);
    CHECK(four.verdict.kind() == V::ProvenTerminating);
    CHECK(four.certificate && four.certificate->levels.size() == 1 &&
          four.certificate->levels[0].origin == "T2p periodic distance");
    // x <= n leaves at n + 1, which wraps at n = 127: the run from there never leaves.
    SemanticProgram le = m.import("c_le_wrap");
    CHECK(analyze(le).verdict.kind() == V::RefutedNonterminating);
    auto options = fastOptions();
    options.scope = upTo(le, 126);
    TerminationResult below = analyze(le, options);
    CHECK(below.verdict.kind() == V::ProvenTerminating);
    CHECK(below.certificate && below.certificate->levels.size() == 1 &&
          below.certificate->levels[0].origin == "T2p periodic distance");
  }

  // An even common step (test/fuzz/termination_periodic_even_model.py). c36_wrap: i += 3
  // where i is even, 6 where it is odd; from 0 it is odd after one step, and then steps by
  // 6 = 2 * 3. The rank counts steps of 6 among the odd values, modulo 2^7, and the one
  // step from an even value apart.
  {
    SemanticProgram q = m.import("c36_wrap");
    TerminationResult even = analyze(q);
    CHECK(even.verdict.kind() == V::ProvenTerminating);
    CHECK(even.certificate && even.certificate->levels.size() == 1 &&
          even.certificate->levels[0].rank.size() == 1 &&
          even.certificate->levels[0].origin == "T2p periodic distance");
    auto options = fastOptions();
    options.limits.periodicRanks = false;
    CHECK(analyze(q, options).verdict.kind() == V::Unknown);
    if (even.certificate && even.certificate->levels.size() == 1 &&
        even.certificate->levels[0].rank.size() == 1) {
      const TerminationCertificate base = *even.certificate;
      TermContext &qt = *q.terms;
      Term v = nullptr;
      std::function<void(Term)> state = [&](Term t) {
        if (t->op == TermOp::State)
          v = t;
        for (Term a : t->args)
          state(a);
      };
      state(base.levels[0].rank[0].second);
      CHECK(v != nullptr);
      if (v) {
        Term bound = qt.param(0, q.parameters[0].sort);
        auto c = [&](uint64_t value) { return qt.bv(APInt(8, value)); };
        auto isEven = [&](Term t) {
          return qt.icmp(Predicate::Eq, qt.binary(TermOp::And, t, c(1)), c(0));
        };
        // ((inverse * ((T - y + 1) >> 1)) & 127) + depth; T the first odd value at or
        // above n, y = i + toCycle where i is even, depth 1 there.
        auto rank = [&](uint64_t inverse, uint64_t toCycle, uint64_t depth) {
          Term target = qt.binary(TermOp::Add, bound, qt.ite(isEven(bound), c(1), c(0)));
          Term y = qt.binary(TermOp::Add, v, qt.ite(isEven(v), c(toCycle), c(0)));
          Term quotient = qt.binary(
              TermOp::LShr,
              qt.binary(TermOp::Add, qt.binary(TermOp::Sub, target, y), c(1)), c(1));
          Term steps = qt.binary(TermOp::And, qt.binary(TermOp::Mul, c(inverse), quotient),
                                 c(127));
          return qt.binary(TermOp::Add, steps, qt.ite(isEven(v), c(depth), c(0)));
        };
        auto accepted = [&](Term r) {
          TerminationCertificate changed = base;
          changed.levels[0].rank[0].second = r;
          return isProven(checkCertificate(q, changed, CheckOptions{}, z3Backend));
        };
        CHECK(accepted(rank(171, 3, 1))); // 3 * 171 = 1 mod 256
        CHECK(!accepted(rank(57, 3, 1)));  // not the inverse of 3
        CHECK(!accepted(rank(171, 3, 0))); // the step from an even value not counted
        // The even value as the odd value one step before it (y = i - 3), with no depth:
        // at i = -128 that is 125, at or above n = 124 and 125, and the run goes on.
        CHECK(!accepted(rank(171, 253, 0)));
      }
    }
  }
  // c5111_wrap: i += 5, 1, 1, 1 by i mod 4. From 0 it is at 0, 5, 6, 7 modulo 8 only, and
  // from 4 modulo 8 it never leaves at n = 127: no rank without that invariant, which the
  // first search does not have. The certificate carries it; without its invariants the same
  // levels are refused. Under it the run never wraps, and the rank that is found first is
  // the guard distance: what T2p adds here is the invariant, not the rank.
  {
    SemanticProgram q = m.import("c5111_wrap");
    TerminationResult result = analyze(q);
    CHECK(result.verdict.kind() == V::ProvenTerminating);
    CHECK(result.certificate && result.certificate->levels.size() == 1 &&
          result.certificate->levels[0].origin == "T1 guard distance");
    if (result.certificate) {
      TerminationCertificate bare = *result.certificate;
      CHECK(isProven(checkCertificate(q, bare, CheckOptions{}, z3Backend)));
      bare.invariants.clear();
      CHECK(!isProven(checkCertificate(q, bare, CheckOptions{}, z3Backend)));
    }
    auto options = fastOptions();
    options.limits.periodicRanks = false;
    CHECK(analyze(q, options).verdict.kind() == V::Unknown);
  }
}

static void testCorruption(const std::string &text) {
  Module m(text);
  TermContext foreign;
  auto check = [&](const SemanticProgram &p, const TerminationCertificate &c) {
    return checkCertificate(p, c, CheckOptions{}, z3Backend);
  };
  for (const char *name : {"e_rect", "c_nsw", "b3_wrap", "e_lex", "e_tri"}) {
    SemanticProgram p = m.import(name);
    TerminationResult result = analyze(p);
    CHECK(result.certificate.has_value());
    if (!result.certificate)
      continue;
    const TerminationCertificate good = *result.certificate;
    CHECK(isProven(check(p, good)));
    TermContext &terms = *p.terms;
    Term no = terms.boolean(false), yes = terms.boolean(true);
    auto refused = [&](auto mutate) {
      TerminationCertificate bad = good;
      mutate(bad);
      CheckOutcome outcome = check(p, bad);
      CHECK(!isProven(outcome));
      CHECK(outcome.verdict.kind() == V::Unknown);
    };

    refused([&](auto &c) { c.fingerprint = "other"; });
    refused([&](auto &c) { c.fingerprint.clear(); });
    refused([&](auto &c) { c.cuts.clear(); });
    refused([&](auto &c) { c.cuts.insert(c.cuts.begin(), c.cuts[0]); });
    refused([&](auto &c) { c.cuts.push_back(p.locationCount); });
    refused([&](auto &c) { c.levels.clear(); });
    refused([&](auto &c) { c.levels.push_back(c.levels[0]); });
    refused([&](auto &c) { c.levels[0].cuts.clear(); });
    refused([&](auto &c) { c.levels[0].rank.clear(); });
    refused([&](auto &c) { c.levels[0].strict.clear(); });
    refused([&](auto &c) { c.levels[0].strict.push_back({99999}); });
    refused([&](auto &c) { c.levels[0].strict.push_back(c.levels[0].strict[0]); });
    refused([&](auto &c) { c.levels[0].paths.pop_back(); });
    refused([&](auto &c) { c.levels[0].paths.push_back({99999}); });
    refused([&](auto &c) { c.levels[0].paths.push_back(c.levels[0].paths[0]); });
    refused([&](auto &c) { c.levels[0].rank[0].second = nullptr; });
    // A constant rank cannot decrease.
    refused([&](auto &c) {
      unsigned w = c.levels[0].rank[0].second->sort.width;
      for (auto &rank : c.levels[0].rank)
        rank.second = terms.bv(APInt(w, 7));
    });
    // The reversed rank increases.
    refused([&](auto &c) {
      for (auto &rank : c.levels[0].rank)
        rank.second = terms.logicalNot(rank.second->sort.width == 1
                                           ? rank.second
                                           : terms.icmp(Predicate::Eq, rank.second, rank.second));
    });
    refused([&](auto &c) {
      for (auto &rank : c.levels[0].rank)
        rank.second = terms.binary(
            TermOp::Sub, terms.bv(APInt::getZero(rank.second->sort.width)),
            rank.second);
    });
    refused([&](auto &c) {
      // Mixed widths inside one SCC or a width the other cuts lack.
      c.levels[0].rank[0].second = terms.boolean(true);
      if (c.levels[0].rank.size() == 1)
        c.levels[0].rank[0].second = terms.bv(APInt(3, 1));
    });
    // Terms built in another context are rejected or rebuilt, never mixed.
    refused([&](auto &c) {
      unsigned w = c.levels[0].rank[0].second->sort.width;
      for (auto &rank : c.levels[0].rank)
        rank.second = foreign.bv(APInt(w, 1));
    });
    // Leaves must exist with their sort, and may not read memory or floats.
    refused([&](auto &c) { c.levels[0].rank[0].second = terms.state(9999, Sort::bv(8)); });
    refused([&](auto &c) { c.levels[0].rank[0].second = terms.param(9999, Sort::bv(8)); });
    refused([&](auto &c) { c.levels[0].rank[0].second = terms.shadow(9999); });
    refused([&](auto &c) { c.levels[0].rank[0].second = terms.fconst(APInt(32, 0)); });
    // Invariants: false fails initiation, and a true-looking lie fails too.
    refused([&](auto &c) { c.invariants = {{good.cuts[0], no}}; });
    refused([&](auto &c) { c.invariants.push_back(c.invariants[0]); });
    refused([&](auto &c) { c.invariants = {{p.locationCount, yes}}; });
    refused([&](auto &c) { c.invariants = {{good.cuts[0], nullptr}}; });
    refused([&](auto &c) { c.invariants = {{good.cuts[0], terms.bv(APInt(8, 1))}}; });
    refused([&](auto &c) {
      // True at the entry but not preserved: the loop variable stays zero.
      const StateVar *loop = nullptr;
      for (const StateVar &s : p.state)
        if (s.loopCarried && s.location == good.cuts[0])
          loop = &s;
      c.invariants = {{good.cuts[0],
                       terms.icmp(Predicate::Eq, terms.state(loop->id, loop->sort),
                                  terms.bv(APInt(loop->sort.width, 0)))}};
    });
  }

  // Children: dropping the inner proof of a nest leaves its SCC uncovered.
  {
    SemanticProgram p = m.import("e_rect");
    TerminationResult result = analyze(p);
    TerminationCertificate bad = *result.certificate;
    CHECK(!bad.levels[0].children.empty());
    bad.levels[0].children.clear();
    CHECK(!isProven(check(p, bad)));
    // Claiming strictness on every path of the outer node fails O5, since the
    // inner loop leaves the outer rank unchanged.
    TerminationCertificate all = *result.certificate;
    all.levels[0].strict = all.levels[0].paths;
    all.levels[0].children.clear();
    CHECK(!isProven(check(p, all)));
    // An inner rank at the outer node does not decrease across the outer path.
    TerminationCertificate swapped = *result.certificate;
    auto inner = swapped.levels[0].children[0].rank[0].second;
    for (auto &rank : swapped.levels[0].rank)
      rank.second = inner;
    CHECK(!isProven(check(p, swapped)));
    // The structure is intact and the outer node is true, so only the descent
    // obligations of the child can catch these.
    auto childRank = [&](auto makeRank) {
      TerminationCertificate bad = *result.certificate;
      for (auto &rank : bad.levels[0].children[0].rank)
        rank.second = makeRank(rank.second);
      return check(p, bad);
    };
    CheckOutcome constant = childRank([&](Term rank) {
      return p.terms->bv(APInt(rank->sort.width, 7));
    });
    CHECK(!isProven(constant));
    bool childFailed = false;
    for (const ObligationRecord &record : constant.records)
      childFailed = childFailed || (record.id == "O5" && !record.discharged);
    CHECK(childFailed);
    CHECK(!isProven(childRank([&](Term rank) {
      return p.terms->binary(TermOp::Sub, p.terms->bv(APInt::getZero(rank->sort.width)),
                             rank);
    })));

    // These two are refused later in any case, because the finite list of nodes
    // runs out, or the computed paths are the ones checked. The check at the node
    // at fault is what gives the reason.
    auto refusedFor = [&](auto mutate, const char *reason) {
      TerminationCertificate bad = *result.certificate;
      mutate(bad);
      CheckOutcome outcome = check(p, bad);
      CHECK(!isProven(outcome));
      bool named = false;
      for (const ObligationRecord &record : outcome.records)
        named = named || (record.id == "O0" && !record.discharged &&
                          record.evidence.find(reason) != std::string::npos);
      CHECK(named);
    };
    refusedFor([](auto &c) { c.levels[0].strict.clear(); }, "removes no path");
    // A proof node that leaves out a path it does not claim strict.
    refusedFor(
        [](auto &c) {
          auto &level = c.levels[0];
          for (unsigned i = 0; i < level.paths.size(); ++i)
            if (!llvm::is_contained(level.strict, level.paths[i])) {
              level.paths.erase(level.paths.begin() + i);
              return;
            }
          CHECK(false);
        },
        "does not list exactly");
  }

  // A rank that decreases on one branch proves nothing about the other.
  {
    Module branch(R"(
func.func @one_branch(%n: i8, %c: i1) {
  %z = arith.constant 0 : i8
  %o = arith.constant 1 : i8
  cf.br ^h(%z : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %even = arith.andi %i, %o : i8
  %t = arith.cmpi eq, %even, %z : i8
  cf.cond_br %t, ^up, ^stay
^up:
  %u = arith.addi %i, %o : i8
  cf.br ^h(%u : i8)
^stay:
  cf.br ^h(%i : i8)
^x:
  return
}
)");
    SemanticProgram p = branch.import("one_branch");
    TerminationResult result = analyze(p);
    CHECK(result.verdict.kind() == V::RefutedNonterminating);
    TermContext &terms = *p.terms;
    TerminationCertificate forged;
    forged.fingerprint = p.fingerprint;
    forged.cuts = computeCutSet(p);
    PathSet set = enumerateCutPaths(p, forged.cuts);
    RankLevel level;
    level.cuts = forged.cuts;
    Term i = nullptr, n = terms.param(0, Sort::bv(8));
    for (const StateVar &s : p.state)
      if (s.loopCarried)
        i = terms.state(s.id, s.sort);
    Term rank = terms.binary(TermOp::Sub, terms.sext(n, 10), terms.sext(i, 10));
    level.rank = {{forged.cuts[0], rank}};
    for (const CutPath &path : set.paths)
      if (!path.fromEntry && path.to == forged.cuts[0]) {
        level.paths.push_back(path.transitions);
        // Only the decreasing branch would pass. Both are claimed in turn.
        level.strict.push_back(path.transitions);
      }
    forged.levels = {level};
    CHECK(!isProven(check(p, forged)));
    forged.levels[0].strict.pop_back();
    CHECK(!isProven(check(p, forged)));
    // The structural rule: nothing strict removes no path from the SCC.
    forged.levels[0].strict.clear();
    CHECK(!isProven(check(p, forged)));
  }

  // A hand-written true certificate passes, so the rejections above are real.
  {
    SemanticProgram p = m.import("a_wrap");
    TerminationCertificate c;
    c.fingerprint = p.fingerprint;
    c.cuts = computeCutSet(p);
    PathSet set = enumerateCutPaths(p, c.cuts);
    TermContext &terms = *p.terms;
    Term i = nullptr, n = terms.param(0, Sort::bv(8));
    for (const StateVar &s : p.state)
      if (s.loopCarried)
        i = terms.state(s.id, s.sort);
    RankLevel level;
    level.cuts = c.cuts;
    level.rank = {{c.cuts[0], terms.binary(TermOp::Sub, terms.sext(n, 10), terms.sext(i, 10))}};
    for (const CutPath &path : set.paths)
      if (!path.fromEntry && path.to == c.cuts[0]) {
        level.paths.push_back(path.transitions);
        level.strict.push_back(path.transitions);
      }
    c.levels = {level};
    // The step `i + c1` is opaque without this invariant: c1 is state.
    CHECK(!isProven(check(p, c)));
    Term definitions = terms.boolean(true);
    for (const CutPath &path : set.paths)
      if (path.fromEntry)
        for (const StateVar &s : p.state)
          if (!s.loopCarried && path.state[s.id] &&
              path.state[s.id]->op == TermOp::Const)
            definitions = terms.logicalAnd(
                definitions, terms.icmp(Predicate::Eq, terms.state(s.id, s.sort),
                                        path.state[s.id]));
    c.invariants = {{c.cuts[0], definitions}};
    CHECK(isProven(check(p, c)));
  }
}

//===----------------------------------------------------------------------===//
// Verdict discipline
//===----------------------------------------------------------------------===//

static void testSolverFailures(const std::string &text) {
  Module m(text);
  SemanticProgram p = m.import("a_nsw");
  ScriptedBackend backend;

  // Solver unknown everywhere.
  backend.rule = [](const std::string &, unsigned) { return SmtAnswer::Unknown; };
  TerminationResult result = analyze(p, fastOptions(), &backend);
  CHECK(result.verdict.kind() == V::Unknown && !result.certificate);

  // A solver that says sat to everything proves nothing and refutes nothing.
  backend.rule = [](const std::string &, unsigned) { return SmtAnswer::Sat; };
  result = analyze(p, fastOptions(), &backend);
  CHECK(result.verdict.kind() == V::Unknown);

  // Unknown from one obligation family blocks exactly what it should.
  for (const char *family : {"; O1", "; O2", "; O3", "; O4", "; O5", "; O6"}) {
    ScriptedBackend b;
    std::string id = family;
    b.rule = [id](const std::string &script, unsigned) -> std::optional<SmtAnswer> {
      if (script.rfind(id, 0) == 0)
        return SmtAnswer::Unknown;
      return std::nullopt;
    };
    for (const char *name : {"e_rect", "e_lex"}) {
      SemanticProgram q = m.import(name);
      TerminationResult r = analyze(q, fastOptions(), &b);
      // e_lex and e_rect have weak paths, so O6 is exercised. Each family has
      // at least one obligation in one of the two programs.
      if (id == "; O6" || id == "; O5" || id == "; O4" || id == "; O3" ||
          id == "; O2" || id == "; O1")
        CHECK(r.verdict.kind() == V::Unknown);
      CHECK(!r.certificate);
    }
  }

  // O7 alone unknown: finite runs are proven, normal return is not. This is
  // the promotion that must never happen.
  {
    ScriptedBackend b;
    b.rule = [](const std::string &script, unsigned) -> std::optional<SmtAnswer> {
      if (script.rfind("; O7", 0) == 0)
        return SmtAnswer::Unknown;
      return std::nullopt;
    };
    TerminationResult r = analyze(m.import("c_nsw"), fastOptions(), &b);
    CHECK(r.verdict.kind() == V::ProvenTerminatingIfDefined);
    CHECK(r.stops[0].status != StopStatus::Unreachable);
  }

  // A solver that lies. The proof passes every obligation, and the exact replay
  // contradicts it. That is a defect: neither verdict stands, and it is reported.
  {
    ScriptedBackend liar;
    liar.rule = [](const std::string &script, unsigned) -> std::optional<SmtAnswer> {
      if (script.rfind("; O1", 0) == 0 || script.rfind("; domain", 0) == 0)
        return SmtAnswer::Sat;
      return SmtAnswer::Unsat;
    };
    // The disagreement is seen where the proof is looked for first. With the short
    // replay before the search the cycle is verified and no proof is asked of the liar.
    TerminationOptions searchFirst = fastOptions();
    searchFirst.limits.replayFirst = false;
    TerminationResult cycle = analyze(m.import("a_le_wrap"), searchFirst, &liar);
    CHECK(cycle.verdict.kind() == V::Unknown);
    CHECK(!cycle.conflict.empty() && !cycle.certificate && !cycle.witness);
    TerminationResult early = analyze(m.import("a_le_wrap"), fastOptions(), &liar);
    CHECK(early.verdict.kind() == V::RefutedNonterminating);
    CHECK(early.conflict.empty() && !early.certificate && early.witness);
    TerminationResult stop = analyze(m.import("b3_nsw"), fastOptions(), &liar);
    CHECK(stop.verdict.kind() == V::Unknown);
    CHECK(!stop.conflict.empty() && !stop.certificate);
  }

  // Failing any single query can only lose information. The result is the
  // baseline or UNKNOWN, except an O7 failure, which may only weaken a proof.
  auto rank = [](V v) {
    return v == V::ProvenTerminating ? 2 : v == V::ProvenTerminatingIfDefined ? 1 : 0;
  };
  for (const char *name : {"a_nsw", "e_lex", "b3_wrap", "c_nsw", "a_le_wrap"}) {
    SemanticProgram q = m.import(name);
    V baseline = analyze(q).verdict.kind();
    unsigned total;
    {
      ScriptedBackend counting;
      counting.rule = [](const std::string &, unsigned) -> std::optional<SmtAnswer> {
        return std::nullopt;
      };
      analyze(q, fastOptions(), &counting);
      total = counting.count;
    }
    for (unsigned k = 0; k < total; ++k) {
      SemanticProgram again = m.import(name);
      ScriptedBackend b;
      b.rule = [k](const std::string &, unsigned i) -> std::optional<SmtAnswer> {
        if (i == k)
          return SmtAnswer::Unknown;
        return std::nullopt;
      };
      V got = analyze(again, fastOptions(), &b).verdict.kind();
      CHECK(rank(got) <= rank(baseline));
      if (baseline == V::RefutedNonterminating)
        CHECK(got == baseline || got == V::Unknown);
    }
  }

  // Resource limits end in UNKNOWN, or in a result that still has a proof.
  {
    SemanticProgram q = m.import("a_nsw");
    unsigned needed = 0;
    for (const ObligationRecord &record : analyze(q).records)
      needed += record.id != "O0";
    CHECK(needed > 4);
    for (unsigned limit = 0; limit <= needed + 1; ++limit) {
      auto options = fastOptions();
      options.limits.maxProposerQueries = limit;
      V got = analyze(q, options).verdict.kind();
      CHECK(got == V::Unknown || got == V::ProvenTerminating);
      options = fastOptions();
      options.limits.maxCheckerQueries = limit;
      got = analyze(q, options).verdict.kind();
      // An O7 cut short could at most lose the normal-return half.
      CHECK(limit >= needed ? got == V::ProvenTerminating
                            : got != V::ProvenTerminating);
    }
    auto options = fastOptions();
    options.limits.paths.maxPaths = 0;
    CHECK(analyze(q, options).verdict.kind() == V::Unknown);
    options = fastOptions();
    options.limits.paths.maxNewTerms = 0;
    options.limits.paths.maxPathLength = 1;
    CHECK(analyze(q, options).verdict.kind() == V::Unknown);
    options = fastOptions();
    options.limits.solver.resourceLimit = 1;
    CHECK(analyze(q, options).verdict.kind() == V::Unknown);
    // Fuel never makes a refutation: a long cycle at low fuel is UNKNOWN to replay. The
    // refutation there is now comes from the other check, a recurrent set, and carries its
    // witness and no replayed cycle.
    SemanticProgram cycle = m.import("h_even");
    options = fastOptions();
    options.limits.replayFuel = 10;
    options.limits.recurrentSets = false;
    CHECK(analyze(cycle, options).verdict.kind() == V::Unknown);
    options.limits.recurrentSets = true;
    TerminationResult bySet = analyze(cycle, options);
    CHECK(bySet.verdict.kind() == V::RefutedNonterminating);
    CHECK(bySet.recurrence.has_value() && !bySet.witness.has_value());
  }

  // Term exhaustion is an UNKNOWN, not an exception.
  {
    Module small(text);
    auto function = small.module->lookupSymbol<mlir::func::FuncOp>("a_nsw");
    ImportOptions tight;
    tight.limits.maxTerms = 60;
    SemanticProgram r = importFunction(function, tight);
    V got = analyze(r).verdict.kind();
    CHECK(got == V::Unknown);
  }
}

static const char *memoryPrograms = R"(
func.func @scan(%a: memref<4xi8>) -> index {
  %z = arith.constant 0 : index
  %o = arith.constant 1 : index
  %f = arith.constant 4 : index
  %zero = arith.constant 0 : i8
  cf.br ^h(%z : index)
^h(%i: index):
  %b = arith.cmpi ult, %i, %f : index
  cf.cond_br %b, ^t, ^x
^t:
  %v = memref.load %a[%i] : memref<4xi8>
  %c = arith.cmpi ne, %v, %zero : i8
  cf.cond_br %c, ^n, ^x
^n:
  %u = arith.addi %i, %o : index
  cf.br ^h(%u : index)
^x:
  return %i : index
}
func.func @unchecked(%a: memref<4xi8>) -> index {
  %z = arith.constant 0 : index
  %o = arith.constant 1 : index
  %zero = arith.constant 0 : i8
  cf.br ^h(%z : index)
^h(%i: index):
  %v = memref.load %a[%i] : memref<4xi8>
  %c = arith.cmpi ne, %v, %zero : i8
  cf.cond_br %c, ^n, ^x
^n:
  %u = arith.addi %i, %o : index
  cf.br ^h(%u : index)
^x:
  return %i : index
}
func.func @two_roots(%a: memref<2xi8>, %b: memref<2xi8>) {
  %z = arith.constant 0 : index
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i8
  cf.br ^h
^h:
  %v = memref.load %a[%z] : memref<2xi8>
  %c = arith.cmpi ne, %v, %zero : i8
  cf.cond_br %c, ^n, ^x
^n:
  memref.store %zero, %a[%z] : memref<2xi8>
  memref.store %one, %b[%z] : memref<2xi8>
  cf.br ^h
^x:
  return
}
func.func @two_roots_unused(%a: memref<2xi8>, %b: memref<2xi8>, %n: i8) {
  %z = arith.constant 0 : index
  %i0 = arith.constant 0 : i8
  %one = arith.constant 1 : i8
  cf.br ^h(%i0 : i8)
^h(%i: i8):
  %c = arith.cmpi slt, %i, %n : i8
  cf.cond_br %c, ^n, ^x
^n:
  memref.store %one, %a[%z] : memref<2xi8>
  memref.store %one, %b[%z] : memref<2xi8>
  %u = arith.addi %i, %one : i8
  cf.br ^h(%u : i8)
^x:
  return
}
func.func @fresh_read(%n: i8) {
  %m = memref.alloca() : memref<1xi8>
  %z = arith.constant 0 : index
  %i0 = arith.constant 0 : i8
  %one = arith.constant 1 : i8
  cf.br ^h(%i0 : i8)
^h(%i: i8):
  %c = arith.cmpi slt, %i, %n : i8
  cf.cond_br %c, ^b, ^x
^b:
  %v = memref.load %m[%z] : memref<1xi8>
  %u = arith.addi %i, %one : i8
  cf.br ^h(%u : i8)
^x:
  return
}
func.func @memory_counter(%a: memref<1xi8>) {
  %z = arith.constant 0 : index
  %one = arith.constant 1 : i8
  %zero = arith.constant 0 : i8
  cf.br ^h
^h:
  %v = memref.load %a[%z] : memref<1xi8>
  %u = arith.addi %v, %one : i8
  memref.store %u, %a[%z] : memref<1xi8>
  %c = arith.cmpi eq, %u, %zero : i8
  cf.cond_br %c, ^x, ^h
^x:
  return
}
func.func @memory_spin(%a: memref<1xi8>) {
  %z = arith.constant 0 : index
  %zero = arith.constant 0 : i8
  cf.br ^h
^h:
  %v = memref.load %a[%z] : memref<1xi8>
  memref.store %v, %a[%z] : memref<1xi8>
  %c = arith.cmpi eq, %v, %zero : i8
  cf.cond_br %c, ^h, ^x
^x:
  return
}
func.func @stop_after_loop(%a: memref<2xi8>, %b: memref<2xi8>, %n: i8) {
  %z = arith.constant 0 : index
  %i0 = arith.constant 0 : i8
  %one = arith.constant 1 : i8
  cf.br ^h(%i0 : i8)
^h(%i: i8):
  %c = arith.cmpi slt, %i, %n : i8
  cf.cond_br %c, ^n, ^x
^n:
  memref.store %one, %b[%z] : memref<2xi8>
  %u = arith.addi %i, %one : i8
  cf.br ^h(%u : i8)
^x:
  %v = memref.load %a[%z] : memref<2xi8>
  %w = arith.ori %v, %one : i8
  %q = arith.divui %one, %w : i8
  return
}
func.func @gemm(%a: memref<2x2xf32>, %b: memref<2x2xf32>, %c: memref<2x2xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c2 step %c1 {
      scf.for %k = %c0 to %c2 step %c1 {
        %x = memref.load %a[%i, %k] : memref<2x2xf32>
        %y = memref.load %b[%k, %j] : memref<2x2xf32>
        %z = memref.load %c[%i, %j] : memref<2x2xf32>
        %m = arith.mulf %x, %y : f32
        %s = arith.addf %z, %m : f32
        memref.store %s, %c[%i, %j] : memref<2x2xf32>
      }
    }
  }
  return
}
func.func @structured(%n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    scf.for %j = %c0 to %i step %c1 {
    }
  }
  return
}
)";

static void testMemoryAndStops() {
  Module m(memoryPrograms);
  ImportOptions indexOptions;
  indexOptions.indexBitWidth = 8;

  // A bounds check in the guard: the rank is the bound's distance. Not one
  // state rank mentions memory, but the guard does, so the premise is reported.
  SemanticProgram scan = m.import("scan", indexOptions);
  TerminationResult r = analyze(scan);
  CHECK(r.verdict.kind() == V::ProvenTerminating);

  // No bounds check: every run is finite because the access stops it, and
  // that is UB. A "proof" of return would be wrong.
  SemanticProgram unchecked = m.import("unchecked", indexOptions);
  r = analyze(unchecked);
  CHECK(r.verdict.kind() == V::ProvenTerminatingIfDefined);
  CHECK(r.stops[(unsigned)SideKind::UndefinedBehavior].status == StopStatus::Reachable);

  // Memory in the proof brings in the separation assumption, by name.
  {
    SemanticProgram p = m.import("two_roots", indexOptions);
    CHECK(p.isSupported() && p.assumptions.size() == 1);
    if (p.assumptions.empty())
      return;
    TerminationResult first = analyze(p);
    CHECK(first.verdict.kind() == V::Unknown);
    CHECK(!first.certificate);
    auto options = fastOptions();
    options.authorized.insert(p.assumptions[0].detail());
    TerminationResult second = analyze(p, options);
    CHECK(second.verdict.kind() == V::ProvenTerminating);
    CHECK(second.certificate.has_value());
    CHECK(second.status.kind() == ProofStatus::Kind::Assumed);
    CHECK(second.assumptionsUsed.size() == 1);
    // A proof whose terms do not read memory needs no separation.
    SemanticProgram q = m.import("two_roots_unused", indexOptions);
    CHECK(q.assumptions.size() == 1);
    TerminationResult third = analyze(q);
    CHECK(third.verdict.kind() == V::ProvenTerminating);
    CHECK(third.status.kind() == ProofStatus::Kind::Proven);
    CHECK(third.assumptionsUsed.empty());

    // A stop after the loop reads memory, and the loop's proof does not. Without
    // separation that stop stays open and the theorem stands; with it, the stop
    // is excluded and the assumption is reported.
    SemanticProgram s = m.import("stop_after_loop", indexOptions);
    CHECK(s.assumptions.size() == 1);
    TerminationResult open = analyze(s);
    CHECK(open.verdict.kind() == V::ProvenTerminatingIfDefined);
    CHECK(open.stops[(unsigned)SideKind::UndefinedBehavior].status == StopStatus::Unknown);
    CHECK(open.status.kind() == ProofStatus::Kind::Proven);
    CHECK(open.assumptionsUsed.empty());
    auto separated = fastOptions();
    separated.authorized.insert(s.assumptions[0].detail());
    TerminationResult closed = analyze(s, separated);
    CHECK(closed.verdict.kind() == V::ProvenTerminating);
    CHECK(closed.status.kind() == ProofStatus::Kind::Assumed);
    CHECK(closed.assumptionsUsed.size() == 1);
  }

  // A rank that reads memory is refused even when it is true: this counter's
  // cell rises to its wrap. Ranks speak of state alone.
  {
    SemanticProgram p = m.import("memory_counter", indexOptions);
    TermContext &terms = *p.terms;
    Term cell = terms.load(terms.memVar(p.roots[0].sort),
                           {terms.bv(APInt(8, 0))});
    std::string why;
    CHECK(adoptProofTerm(p, cell, why) == nullptr);
    CHECK(why.find("memory") != std::string::npos);
    TerminationCertificate c;
    c.fingerprint = p.fingerprint;
    c.cuts = computeCutSet(p);
    PathSet set = enumerateCutPaths(p, c.cuts);
    RankLevel level;
    level.cuts = c.cuts;
    level.rank = {{c.cuts[0], terms.binary(TermOp::Sub, terms.bv(APInt(8, 255)), cell)}};
    for (const CutPath &path : set.paths)
      if (!path.fromEntry && path.to == c.cuts[0]) {
        level.paths.push_back(path.transitions);
        level.strict.push_back(path.transitions);
      }
    c.levels = {level};
    Term definitions = terms.boolean(true);
    for (const CutPath &path : set.paths)
      if (path.fromEntry)
        for (const StateVar &s : p.state)
          if (path.state[s.id] && path.state[s.id]->op == TermOp::Const)
            definitions = terms.logicalAnd(
                definitions, terms.icmp(Predicate::Eq, terms.state(s.id, s.sort),
                                        path.state[s.id]));
    c.invariants = {{c.cuts[0], definitions}};
    CHECK(!isProven(checkCertificate(p, c, CheckOptions{}, z3Backend)));
  }

  // An uninitialized read is no side condition, and is still not a return.
  r = analyze(m.import("fresh_read", indexOptions));
  CHECK(r.verdict.kind() == V::ProvenTerminatingIfDefined);
  CHECK(r.stops[(unsigned)SideKind::Underspecified].status != StopStatus::Unreachable);

  // Same location, same scalar state, different memory: not a cycle.
  {
    SemanticProgram p = m.import("memory_counter", indexOptions);
    EntryState entry = entryOf(p, {});
    ReplayReport replay = replayEntry(p, entry, 100000, 64);
    CHECK(replay.end == ReplayEnd::Returned);
  }
  // Memory that really repeats is a cycle, and the verdict shows it.
  {
    SemanticProgram p = m.import("memory_spin", indexOptions);
    TerminationResult spin = analyze(p);
    CHECK(spin.verdict.kind() == V::RefutedNonterminating);
    CHECK(spin.witness.has_value());
  }

  // Float arithmetic never enters a termination query, and every NaN site is
  // still reported. The nest is proven without a claim of normal return.
  {
    ImportOptions options;
    options.indexBitWidth = 16;
    options.lowerStructured = true;
    SemanticProgram p = m.import("gemm", options);
    CHECK(p.isSupported());
    auto limits = fastOptions();
    limits.limits.solver.timeoutMilliseconds = 2000;
    TerminationResult gemm = analyze(p, limits);
    CHECK(gemm.verdict.kind() == V::ProvenTerminatingIfDefined);
    CHECK(gemm.stops[(unsigned)SideKind::UndefinedBehavior].status == StopStatus::Unreachable);
    CHECK(gemm.stops[(unsigned)SideKind::Underspecified].status != StopStatus::Unreachable);
    for (const ObligationRecord &record : gemm.records)
      if (record.id != "O7")
        CHECK(record.script.find("FloatingPoint") == std::string::npos);
    CHECK(gemm.status.kind() == ProofStatus::Kind::Proven);
  }
  {
    ImportOptions options;
    options.indexBitWidth = 32;
    options.lowerStructured = true;
    TerminationResult s = analyze(m.import("structured", options));
    CHECK(s.verdict.kind() == V::ProvenTerminating);
    CHECK(s.conflict.empty());
    // A nested region without lowering refuses, and that is not termination.
    ImportOptions plain;
    plain.indexBitWidth = 32;
    TerminationResult refused = analyze(m.import("structured", plain));
    CHECK(refused.verdict.kind() == V::Unknown);
    CHECK(refused.verdict.reason().find("unsupported") != std::string::npos);
  }
}

/// Findings of the independent review, kept as regressions.
static void testReviewFindings() {
  Module m(R"(
func.func @negative_extent(%a: memref<?xi8>) {
  %z = arith.constant 0 : index
  %v = memref.load %a[%z] : memref<?xi8>
  return
}
func.func @step(%st: index) {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %st {
  }
  return
}
func.func @as_written() {
  %z = arith.constant 0.0 : f32
  %h = arith.constant 1.0e30 : f32
  %a = arith.mulf %z, %h : f32
  %b = arith.mulf %a, %h : f32
  return
}
func.func @reassociable() {
  %z = arith.constant 0.0 : f32
  %h = arith.constant 1.0e30 : f32
  %a = arith.mulf %z, %h fastmath<reassoc> : f32
  %b = arith.mulf %a, %h fastmath<reassoc> : f32
  return
}
func.func @float_parameter(%x: f32) {
  return
}
)");
  ImportOptions options;
  options.indexBitWidth = 4;
  // A negative extent has no valid entry, so that domain is empty.
  SemanticProgram p = m.import("negative_extent", options);
  CHECK(p.isSupported());
  auto scoped = fastOptions();
  scoped.scope.allParameters = false;
  scoped.scope.ranges.push_back({0, APInt(4, -3, true), APInt(4, -1, true)});
  CHECK(analyze(p, scoped).verdict.kind() == V::Unknown);
  // The same program over its real domain still has a result.
  CHECK(analyze(p).verdict.kind() != V::RefutedNonterminating);

  // A zero step cycles in the lowered CFG, and scf.for does not allow it.
  ImportOptions lowered;
  lowered.indexBitWidth = 8;
  lowered.lowerStructured = true;
  SemanticProgram loop = m.import("step", lowered);
  CHECK(loop.isSupported() && loop.structuredLoweringApplied);
  TerminationResult cycle = analyze(loop);
  CHECK(cycle.verdict.kind() == V::Unknown && !cycle.witness);
  CHECK(cycle.verdict.reason().find("precondition") != std::string::npos);
  ReplayReport found = replayEntry(loop, {{APInt(8, 0)}, {}}, 1u << 12, 64);
  CHECK(found.end == ReplayEnd::Cycle);
  CHECK(verifyNonterminationWitness(loop, ParameterScope{}, *found.witness, 64).kind() == V::Unknown);

  // Without flags O7 settles the NaN site. With reassoc it covers one behaviour.
  TerminationResult strict = analyze(m.import("as_written"));
  CHECK(strict.verdict.kind() == V::ProvenTerminating);
  TerminationResult loose = analyze(m.import("reassociable"));
  CHECK(loose.verdict.kind() == V::ProvenTerminatingIfDefined);
  CHECK(loose.stops[(unsigned)SideKind::Underspecified].status == StopStatus::Unknown);

  // A range on a float parameter is refused, not a crash.
  SemanticProgram f = m.import("float_parameter");
  auto bad = fastOptions();
  bad.scope.allParameters = false;
  bad.scope.ranges.push_back({0, APInt(32, 0), APInt(32, 1)});
  TerminationResult refused = analyze(f, bad);
  CHECK(refused.verdict.kind() == V::Unknown);
  CHECK(refused.verdict.reason().find("malformed scope") != std::string::npos);
  CheckOptions check{bad.scope, bad.limits, {}};
  TerminationCertificate certificate;
  certificate.fingerprint = f.fingerprint;
  CHECK(checkCertificate(f, certificate, check, z3Backend).verdict.kind() == V::Unknown);
}

static void testWitnesses(const std::string &text) {
  Module m(text);
  SemanticProgram p = m.import("h_even");
  ParameterScope all;
  ReplayReport replay = replayEntry(p, EntryState{{APInt(8, 0)}, {}}, 1u << 16, 64);
  CHECK(replay.end == ReplayEnd::Cycle && replay.witness.has_value());
  NonterminationWitness good = *replay.witness;
  CHECK(verifyNonterminationWitness(p, all, good, 64).kind() == V::RefutedNonterminating);

  auto forged = [&](auto change) {
    NonterminationWitness bad = good;
    change(bad);
    return verifyNonterminationWitness(p, all, bad, 64).kind();
  };
  CHECK(forged([](auto &w) { w.period = 0; }) == V::Unknown);
  CHECK(forged([&](auto &w) { w.period = good.period - 1; }) == V::Unknown);
  CHECK(forged([&](auto &w) { w.period = good.period + 1; }) == V::Unknown);
  // A multiple of the period is still an exact repetition.
  CHECK(forged([&](auto &w) { w.period = good.period * 2; }) == V::RefutedNonterminating);
  CHECK(forged([](auto &w) { w.entry.parameters.push_back(APInt(8, 0)); }) == V::Unknown);
  CHECK(forged([](auto &w) { w.entry.parameters.clear(); }) == V::Unknown);

  // A witness outside the scope refutes nothing about the scope.
  ParameterScope narrow;
  narrow.allParameters = false;
  narrow.ranges.push_back({0, APInt(8, 1), APInt(8, 2)});
  CHECK(verifyNonterminationWitness(p, narrow, good, 64).kind() == V::Unknown);

  // A run that returns or stops is no witness, whatever the numbers say.
  SemanticProgram returning = m.import("a_wrap");
  CHECK(verifyNonterminationWitness(
            returning, all, NonterminationWitness{{{APInt(8, 3)}, {}}, 0, 2}, 64)
            .kind() == V::Unknown);
  SemanticProgram stopping = m.import("b3_nsw");
  ReplayReport stop = replayEntry(stopping, {{APInt(8, 127)}, {}}, 1u << 12, 64);
  CHECK(stop.end == ReplayEnd::Stopped && stop.stop == RunStatus::UndefinedBehavior);
  // A stopped or finished step leaves the configuration as it was, so a repeat
  // of one configuration is no cycle when the period itself cannot step.
  CHECK(verifyNonterminationWitness(
            stopping, all,
            NonterminationWitness{{{APInt(8, 127)}, {}}, stop.steps - 1, 1}, 64)
            .kind() == V::Unknown);
  ReplayReport finish = replayEntry(returning, {{APInt(8, 3)}, {}}, 1u << 12, 64);
  CHECK(finish.end == ReplayEnd::Returned);
  CHECK(verifyNonterminationWitness(
            returning, all,
            NonterminationWitness{{{APInt(8, 3)}, {}}, finish.steps, 1}, 64)
            .kind() == V::Unknown);

  // Fuel: too little is OutOfFuel, and proves nothing.
  CHECK(replayEntry(p, EntryState{{APInt(8, 0)}, {}}, 8, 64).end == ReplayEnd::OutOfFuel);
  CHECK(replayEntry(p, EntryState{{}, {}}, 8, 64).end == ReplayEnd::Invalid);

  // A repeated partial state is not a repeated configuration. Each field of a
  // configuration must be compared.
  Configuration a, b;
  a.location = b.location = 1;
  // Pushed, and not assigned from a braced list: GCC's -Wfree-nonheap-object takes the
  // list's temporary APInt for one that frees its inline word.
  a.state.clear();
  a.state.emplace_back(APInt(8, 3));
  a.state.emplace_back(std::nullopt);
  b.state = a.state;
  a.shadow = b.shadow = {false, false};
  RootData data;
  data.shape = {1};
  data.cells.clear();
  data.cells.emplace_back(APInt(8, 1));
  a.memory = b.memory = {data};
  CHECK(sameConfiguration(a, b));
  auto differs = [&](auto change) {
    Configuration c = b;
    change(c);
    return !sameConfiguration(a, c);
  };
  CHECK(differs([](auto &c) { c.location = 2; }));
  CHECK(differs([](auto &c) { c.state[0] = APInt(8, 4); }));
  CHECK(differs([](auto &c) { c.state[1] = APInt(8, 4); }));
  CHECK(differs([](auto &c) { c.shadow[1] = true; }));
  CHECK(differs([](auto &c) { c.memory[0].cells[0] = APInt(8, 2); }));
  CHECK(differs([](auto &c) { c.memory[0].cells[0] = std::nullopt; }));
  CHECK(differs([](auto &c) { c.memory.clear(); }));

  // A second counter that never repeats within the first's cycle.
  Module two(R"(
func.func @pair(%n: i8) {
  %z = arith.constant 0 : i8
  %o = arith.constant 1 : i8
  %f = arith.constant 15 : i8
  cf.br ^h(%z, %z : i8, i8)
^h(%i: i8, %k: i8):
  %d = arith.addi %k, %o : i8
  %s = arith.addi %i, %o : i8
  %w = arith.andi %s, %f : i8
  %g = arith.cmpi ne, %d, %z : i8
  cf.cond_br %g, ^h(%w, %d : i8, i8), ^x
^x:
  return
}
)");
  SemanticProgram pair = two.import("pair");
  CHECK(replayEntry(pair, {{APInt(8, 0)}, {}}, 1u << 12, 64).end == ReplayEnd::Returned);
}

//===----------------------------------------------------------------------===//
// G1 is unchanged, and the result is reproducible
//===----------------------------------------------------------------------===//

static void testPreservation(const std::string &text) {
  Module m(text);
  for (const char *name : {"e_rect", "c_nsw", "t3_swap", "h_dbl_wrap"}) {
    SemanticProgram p = m.import(name);
    std::string before = toJSON(p), relation = encodeTransitionRelation(p);
    size_t transitions = p.transitions.size();
    TerminationResult first = analyze(p);
    CHECK(toJSON(p) == before);
    CHECK(encodeTransitionRelation(p) == relation);
    CHECK(p.transitions.size() == transitions);
    // Runs agree before and after: the analysis leaves no trace in the model.
    SemanticProgram fresh = m.import(name);
    CHECK(fresh.fingerprint == p.fingerprint);
    TerminationResult second = analyze(fresh);
    CHECK(toJSON(fresh, second, true) == toJSON(p, first, true));
  }
  // The input IR is untouched.
  std::string before;
  {
    llvm::raw_string_ostream stream(before);
    m.module->print(stream);
  }
  analyze(m.import("e_tri"));
  std::string after;
  {
    llvm::raw_string_ostream stream(after);
    m.module->print(stream);
  }
  CHECK(before == after);

  // The exported encoder prints what the relation prints.
  SemanticProgram p = m.import("c_nsw");
  std::string relation = encodeTransitionRelation(p);
  for (const Transition &t : p.transitions) {
    std::string text = encodeTerms({t.guard});
    size_t start = 0;
    while ((start = text.find("(define-fun", start)) != std::string::npos) {
      size_t end = text.find('\n', start);
      CHECK(relation.find(text.substr(start, end - start)) != std::string::npos);
      start = end;
    }
    CHECK(text.find("(declare-const") == std::string::npos ||
          relation.find(text.substr(0, text.find('\n'))) != std::string::npos);
  }
  // A leaf is declared once, and only a leaf.
  TermContext &terms = *p.terms;
  Term x = terms.state(0, p.state[0].sort);
  std::string two = encodeTerms({terms.binary(TermOp::Add, x, x), x});
  CHECK(two.find("(declare-const s0 ") != std::string::npos);
  CHECK(two.find("(declare-const s0 ", two.find("(declare-const s0 ") + 1) == std::string::npos);
  CHECK(smtTermName(x) == "t" + std::to_string(x->id));

  // The composition export agrees with summarizeAcyclic from every location.
  for (unsigned location = 0; location < p.locationCount; ++location) {
    SymbolicRegion region = summarizeAcyclic(p, location);
    CHECK(region.complete);
    for (const SymbolicPath &path : region.paths) {
      SymbolicPath again = startSymbolicPath(p, location);
      for (unsigned t : path.transitions)
        again = extendSymbolicPath(p, again, t);
      CHECK(again.condition == path.condition);
      CHECK(again.state == path.state && again.shadow == path.shadow);
      CHECK(again.end == path.end);
    }
  }
}

//===----------------------------------------------------------------------===//
// Formulas
//===----------------------------------------------------------------------===//

static void testFormulas() {
  Module m(R"(
func.func @f(%n: i8) {
  %z = arith.constant 0 : i8
  %o = arith.constant 1 : i8
  cf.br ^h(%z : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %o overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}
)");
  SemanticProgram p = m.import("f");
  TermContext &terms = *p.terms;
  std::string why;
  ParameterScope all;
  CHECK(scopeFormula(p, all, why) == terms.boolean(true));
  ParameterScope one;
  one.allParameters = false;
  one.ranges = {{0, APInt(8, 1), APInt(8, 3)}};
  CHECK(parametersInScope(one, {APInt(8, 1)}));
  CHECK(parametersInScope(one, {APInt(8, 3)}));
  CHECK(!parametersInScope(one, {APInt(8, 4)}));
  CHECK(!parametersInScope(one, {APInt(8, 0)}));
  CHECK(parametersInScope(all, {APInt(8, 200)}));

  // A location's guards: exactly one holds.
  for (unsigned location = 0; location < p.locationCount; ++location)
    CHECK(z3Backend.check(obligationScript("g", guardViolation(p, location)), {}, false)
              .answer == SmtAnswer::Unsat);
  CHECK(guardViolation(p, p.locationCount) == nullptr);

  // Two transitions with overlapping or missing guards are caught.
  SemanticProgram overlap = m.import("f");
  for (Transition &t : overlap.transitions)
    if (t.from == 1)
      t.guard = terms.boolean(true);
  CHECK(z3Backend.check(obligationScript("g", guardViolation(overlap, 1)), {}, false)
            .answer == SmtAnswer::Sat);
  SemanticProgram missing = m.import("f");
  for (Transition &t : missing.transitions)
    if (t.from == 1)
      t.guard = terms.boolean(false);
  CHECK(z3Backend.check(obligationScript("g", guardViolation(missing, 1)), {}, false)
            .answer == SmtAnswer::Sat);

  // Paths from the entry start poison free, as initialConfiguration does.
  auto cuts = computeCutSet(p);
  PathSet set = enumerateCutPaths(p, cuts);
  CHECK(set.complete);
  for (const CutPath &path : set.paths)
    if (path.fromEntry)
      CHECK(!containsOp(postTerm(p, path, terms.shadow(0)), TermOp::Shadow));
  // The stuck-on-arrival rule: a condition covers source blocks only. The path
  // that overflows into the header has no branch-on-poison term of the header.
  bool sawStop = false;
  for (const StopSite &site : set.sites)
    sawStop = sawStop || site.reason == "branch on poison";
  CHECK(sawStop);
  for (const CutPath &path : set.paths)
    if (!path.fromEntry && path.to == cuts[0] && path.transitions.size() == 2) {
      Configuration c;
      c.location = path.from;
      c.state.assign(p.state.size(), std::nullopt);
      c.shadow.assign(p.state.size(), false);
      unsigned counter = 0;
      for (const StateVar &s : p.state) {
        if (s.loopCarried)
          counter = s.id;
        c.state[s.id] = APInt(s.sort.width, 1);
      }
      c.state[counter] = APInt(8, 127);
      EntryState entry{{APInt(8, 127)}, {}};
      // 127 < 127 is false: use a larger bound through the wrapped compare.
      c.state[counter] = APInt(8, 126);
      auto holds = evaluateTerm(p, entry, c, path.condition);
      CHECK(holds && holds->isOne());
      // Stepping to the state that overflows next is enabled though the next
      // header would be stuck: the condition did not look ahead.
      c.state[counter] = APInt(8, 127);
      c.shadow[counter] = false;
      entry.parameters[0] = APInt(8, 127);
      auto closed = evaluateTerm(p, entry, c, path.condition);
      CHECK(closed && closed->isZero());
    }

  CHECK(containsFloat(terms.fconst(APInt(32, 0))));
  CHECK(!containsFloat(terms.boolean(true)));
  CHECK(readsMemory(terms.memVar(Sort::mem(0, 1, 8, Sort::bv(8)))));
  CHECK(!readsMemory(terms.boolean(true)));
  TermContext other;
  Term foreign = other.binary(TermOp::Add, other.state(0, p.state[0].sort),
                              other.bv(APInt(p.state[0].sort.width, 1)));
  Term adopted = adoptProofTerm(p, foreign, why);
  CHECK(adopted && adopted != foreign);
  CHECK(terms.size() > 0 && adoptProofTerm(p, adopted, why) == adopted);
  CHECK(!adoptProofTerm(p, terms.state(0, Sort::bv(p.state[0].sort.width + 1)), why));
}

// Calls to a pure input function (ImportOptions::pureInputCalls). `Runs` is what the
// programs do, found without the proof rule: every program is run by G1's evaluator with
// the value of each call chosen anew at every step, over every choice.
static const char *inputPrograms = R"(
func.func private @in() -> i3 attributes {gg.pure_input}
func.func private @out() -> i3

// Counts up to n; the input only chooses when to leave early.
func.func @count(%n: i3) {
  %c0 = arith.constant 0 : i3
  %c1 = arith.constant 1 : i3
  cf.br ^h(%c0 : i3)
^h(%x: i3):
  %go = arith.cmpi ult, %x, %n : i3
  cf.cond_br %go, ^b, ^e
^b:
  %v = call @in() : () -> i3
  %z = arith.cmpi eq, %v, %c0 : i3
  %x1 = arith.addi %x, %c1 : i3
  cf.cond_br %z, ^h(%x1 : i3), ^e
^e:
  return
}

// The input is where an inner countdown starts; the outer loop counts.
func.func @inner_bound(%n: i3) {
  %c0 = arith.constant 0 : i3
  %c1 = arith.constant 1 : i3
  cf.br ^o(%c0 : i3)
^o(%i: i3):
  %go = arith.cmpi ult, %i, %n : i3
  cf.cond_br %go, ^ob, ^e
^ob:
  %v = call @in() : () -> i3
  cf.br ^in(%v : i3)
^in(%k: i3):
  %pos = arith.cmpi ugt, %k, %c0 : i3
  %k1 = arith.subi %k, %c1 : i3
  cf.cond_br %pos, ^in(%k1 : i3), ^oe
^oe:
  %i1 = arith.addi %i, %c1 : i3
  cf.br ^o(%i1 : i3)
^e:
  return
}

// Stays while the input equals the counter: inputs that follow the counter never leave,
// and no single value does that.
func.func @follow() {
  %c0 = arith.constant 0 : i3
  %c1 = arith.constant 1 : i3
  cf.br ^h(%c0 : i3)
^h(%x: i3):
  %v = call @in() : () -> i3
  %same = arith.cmpi eq, %v, %x : i3
  %x1 = arith.addi %x, %c1 : i3
  cf.cond_br %same, ^h(%x1 : i3), ^e
^e:
  return
}

// Stays while two successive inputs are equal: one value for ever never leaves.
func.func @until_change(%a: i3) {
  cf.br ^h(%a : i3)
^h(%last: i3):
  %v = call @in() : () -> i3
  %same = arith.cmpi eq, %v, %last : i3
  cf.cond_br %same, ^h(%v : i3), ^e
^e:
  return
}

// Leaves when two successive inputs are equal: inputs that alternate never leave, and
// one value for ever leaves at the second call.
func.func @until_same(%a: i3) {
  cf.br ^b(%a : i3)
^b(%last: i3):
  %v = call @in() : () -> i3
  %same = arith.cmpi eq, %v, %last : i3
  cf.cond_br %same, ^e, ^h(%v : i3)
^h(%x: i3):
  cf.br ^b(%x : i3)
^e:
  return
}

// Two calls in one block are two inputs: stays while they differ.
func.func @two_calls() {
  cf.br ^h
^h:
  %v = call @in() : () -> i3
  %w = call @in() : () -> i3
  %differ = arith.cmpi ne, %v, %w : i3
  cf.cond_br %differ, ^h, ^e
^e:
  return
}

// The input is read in a later block.
func.func @later(%n: i3) {
  %c1 = arith.constant 1 : i3
  cf.br ^h(%n : i3)
^h(%x: i3):
  %v = call @in() : () -> i3
  cf.br ^t
^t:
  %c0 = arith.constant 0 : i3
  %x1 = arith.subi %x, %c1 : i3
  %bit = arith.andi %v, %c1 : i3
  %odd = arith.cmpi ne, %bit, %c0 : i3
  %stop = arith.cmpi eq, %x, %c0 : i3
  %leave = arith.ori %stop, %odd : i1
  cf.cond_br %leave, ^e, ^h(%x1 : i3)
^e:
  return
}

// Not declared a pure input.
func.func @black_box(%n: i3) {
  %c0 = arith.constant 0 : i3
  %c1 = arith.constant 1 : i3
  cf.br ^h(%c0 : i3)
^h(%x: i3):
  %v = call @out() : () -> i3
  %x1 = arith.addi %x, %c1 : i3
  %go = arith.cmpi ult, %x1, %n : i3
  cf.cond_br %go, ^h(%x1 : i3), ^e
^e:
  return
}
)";

struct Runs {
  bool infinite = false, stops = false;
};

static Runs everyRun(const SemanticProgram &p) {
  Runs runs;
  std::vector<unsigned> inputs, scalars;
  for (const Parameter &x : p.parameters)
    (x.kind == Parameter::Input ? inputs : scalars).push_back(x.id);
  auto key = [&](const Configuration &c) {
    std::string text = std::to_string(c.location);
    for (unsigned id = 0; id < c.state.size(); ++id)
      text += "," + (c.state[id] ? std::to_string(c.state[id]->getZExtValue()) : "-") +
              (c.shadow[id] ? "p" : "");
    return text;
  };
  // Every value of every parameter in `ids`, the others as they are in `point`.
  std::function<void(const std::vector<unsigned> &, unsigned, std::vector<APInt> &,
                     const std::function<void()> &)>
      each = [&](const std::vector<unsigned> &ids, unsigned k, std::vector<APInt> &point,
                 const std::function<void()> &visit) {
        if (k == ids.size())
          return visit();
        unsigned w = p.parameters[ids[k]].sort.width;
        for (uint64_t v = 0; v < (uint64_t(1) << w); ++v) {
          point[ids[k]] = APInt(w, v);
          each(ids, k + 1, point, visit);
        }
      };
  std::vector<APInt> point(p.parameters.size());
  each(scalars, 0, point, [&] {
    // 1: on the path of the search. 2: done, no infinite run from it.
    std::map<std::string, int> color;
    std::function<void(const Configuration &)> search = [&](const Configuration &c) {
      if (runs.infinite || c.location == p.exitLocation())
        return;
      int &mark = color[key(c)];
      if (mark == 1)
        runs.infinite = true;
      if (mark)
        return;
      mark = 1;
      std::vector<APInt> choice = point;
      each(inputs, 0, choice, [&] {
        Configuration next = c;
        StepOutcome step = stepConfiguration(p, EntryState{choice, {}}, next);
        if (step.stopped)
          runs.stops = true;
        else
          search(next);
      });
      color[key(c)] = 2;
    };
    // The first value of each call is any value too.
    std::vector<APInt> first = point;
    each(inputs, 0, first, [&] {
      std::string error;
      auto start = initialConfiguration(p, EntryState{first, {}}, RunLimits{}, error);
      CHECK(start.has_value());
      if (start)
        search(*start);
    });
  });
  return runs;
}

static void testPureInputs() {
  Module m(inputPrograms);
  ImportOptions on;
  on.pureInputCalls = true;

  // Without the option, and without the attribute: no model, so no verdict.
  for (const char *name : {"count", "follow", "black_box"}) {
    SemanticProgram p = m.import(name);
    CHECK(!p.isSupported() && p.unsupported->kind == UnsupportedKind::ExternalCall);
    CHECK(analyze(p).verdict.kind() == V::Unknown);
  }
  SemanticProgram box = m.import("black_box", on);
  CHECK(!box.isSupported() && box.unsupported->kind == UnsupportedKind::ExternalCall &&
        box.unsupported->detail == "out");
  CHECK(analyze(box).verdict.kind() == V::Unknown);

  struct Case {
    const char *name;
    bool infinite; // Some choice of inputs never returns (written here, checked by everyRun).
    V verdict;
  } cases[] = {
      {"count", false, V::ProvenTerminating},
      {"inner_bound", false, V::ProvenTerminating},
      {"later", false, V::ProvenTerminating},
      {"follow", true, V::Unknown},
      {"until_change", true, V::RefutedNonterminating},
      {"until_same", true, V::Unknown},
      {"two_calls", true, V::RefutedNonterminating},
  };
  for (const Case &c : cases) {
    SemanticProgram p = m.import(c.name, on);
    CHECK(p.isSupported());
    if (!p.isSupported())
      continue;
    Runs runs = everyRun(p);
    CHECK(runs.infinite == c.infinite);
    TerminationResult result = analyze(p);
    if (result.verdict.kind() != c.verdict)
      fprintf(stderr, "%s: %s (%s)\n", c.name,
              stringifyTerminationVerdict(result.verdict.kind()), result.verdict.reason().c_str());
    CHECK(result.verdict.kind() == c.verdict);
    // Whatever the proposers find: a proof only where no choice of inputs runs for ever,
    // and a refutation only where one does.
    if (result.verdict.kind() == V::ProvenTerminating ||
        result.verdict.kind() == V::ProvenTerminatingIfDefined)
      CHECK(!runs.infinite);
    if (result.verdict.kind() == V::ProvenTerminating)
      CHECK(!runs.stops);
    if (result.verdict.kind() == V::RefutedNonterminating)
      CHECK(runs.infinite);
    CHECK(result.conflict.empty());
    if (result.certificate) {
      // The certificate as the checker alone reads it, and no part of it names an input.
      CHECK(isProven(checkCertificate(p, *result.certificate, CheckOptions{}, z3Backend)));
      auto inputFree = [&](Term t) {
        std::function<bool(Term)> visit = [&](Term n) {
          if (n->op == TermOp::Param && p.parameters[n->index].kind == Parameter::Input)
            return false;
          return llvm::all_of(n->args, visit);
        };
        return visit(t);
      };
      for (const auto &[cut, invariant] : result.certificate->invariants)
        CHECK(inputFree(invariant));
      forEachLevel(result.certificate->levels, [&](const RankLevel &level) {
        for (const auto &[cut, rank] : level.rank)
          CHECK(inputFree(rank));
      });
    }
    if (result.witness)
      CHECK(verifyNonterminationWitness(p, ParameterScope{}, *result.witness, 64).kind() ==
            V::RefutedNonterminating);
  }

  // A proven certificate with an input written into it is refused, whatever it says.
  {
    SemanticProgram p = m.import("count", on);
    TerminationResult result = analyze(p);
    CHECK(result.certificate.has_value());
    if (result.certificate) {
      TermContext &terms = *p.terms;
      const StateVar *pending = nullptr;
      for (const StateVar &s : p.state)
        if (s.kind == StateVar::PendingInput)
          pending = &s;
      Term input = terms.param(pending->input, pending->sort);
      auto refusedFor = [&](auto mutate) {
        TerminationCertificate bad = *result.certificate;
        mutate(bad);
        CheckOutcome outcome = checkCertificate(p, bad, CheckOptions{}, z3Backend);
        bool named = false;
        for (const ObligationRecord &record : outcome.records)
          named = named || (record.id == "O0" && !record.discharged &&
                            record.evidence == "a proof term may not name a pure input");
        return outcome.verdict.kind() == V::Unknown && named;
      };
      // True of every state, and it names the input.
      CHECK(refusedFor([&](auto &c) {
        Term same = terms.icmp(Predicate::Eq, input, input);
        if (c.invariants.empty())
          c.invariants.push_back({c.cuts[0], same});
        else
          c.invariants[0].second = terms.logicalAnd(c.invariants[0].second, same);
      }));
      CHECK(refusedFor([&](auto &c) {
        if (c.invariants.empty())
          c.invariants.push_back({c.cuts[0], terms.boolean(true)});
        c.invariants[0].second =
            terms.icmp(Predicate::Eq, terms.state(pending->id, pending->sort), input);
      }));
      // The rank, with the input added and taken away again.
      CHECK(refusedFor([&](auto &c) {
        Term &rank = c.levels[0].rank[0].second;
        Term zero = terms.binary(TermOp::Sub, input, input);
        unsigned w = rank->sort.width;
        rank = terms.binary(TermOp::Add, rank,
                            w == 3 ? zero : w > 3 ? terms.zext(zero, w) : terms.trunc(zero, w));
      }));
      // The state that holds the input is no input: a certificate may read it.
      TerminationCertificate reads = *result.certificate;
      Term held = terms.state(pending->id, pending->sort);
      if (reads.invariants.empty())
        reads.invariants.push_back({reads.cuts[0], terms.boolean(true)});
      reads.invariants[0].second = terms.logicalAnd(reads.invariants[0].second,
                                                    terms.icmp(Predicate::Eq, held, held));
      CHECK(isProven(checkCertificate(p, reads, CheckOptions{}, z3Backend)));
    }
    // A scope cannot bound an input either.
    ParameterScope narrow;
    narrow.allParameters = false;
    for (const Parameter &x : p.parameters)
      if (x.kind == Parameter::Input)
        narrow.ranges.push_back({x.id, APInt(3, 0), APInt(3, 0)});
    std::string why;
    CHECK(scopeFormula(p, narrow, why) == nullptr && why == "a range names a pure input");
    ParameterScope apart;
    apart.allParameters = false;
    apart.distinct.push_back({0, 1});
    CHECK(scopeFormula(p, apart, why) == nullptr &&
          why == "a distinct group names a pure input");
    TerminationOptions options = fastOptions();
    options.scope = narrow;
    CHECK(analyze(p, options).verdict.kind() == V::Unknown);
    if (result.certificate) {
      CheckOptions check;
      check.scope = narrow;
      CHECK(checkCertificate(p, *result.certificate, check, z3Backend).verdict.kind() ==
            V::Unknown);
    }
    // The scalar parameter is bounded as before.
    ParameterScope scalar;
    scalar.allParameters = false;
    scalar.ranges.push_back({0, APInt(3, 0), APInt(3, 2)});
    CHECK(scopeFormula(p, scalar, why) != nullptr);
  }

  // Why the refusal is needed, on until_same. With the input q of the call, the state h
  // that holds its next value and the last value x, the rank at ^h
  //     0 where x = q and h = q,  1 where h = q otherwise,  2 elsewhere
  // goes down on every turn: a turn needs h != x, sets x to h and h to q. Every descent
  // formula is unsat. It is no proof: q is one symbol and the calls return many values,
  // and inputs that alternate run for ever (everyRun above). The checker refuses it for
  // naming q, before any formula is asked.
  {
    SemanticProgram p = m.import("until_same", on);
    CHECK(everyRun(p).infinite);
    TermContext &terms = *p.terms;
    const StateVar *pending = nullptr, *last = nullptr;
    for (const StateVar &s : p.state) {
      if (s.kind == StateVar::PendingInput)
        pending = &s;
      if (s.kind == StateVar::BlockArgument && s.location == 2)
        last = &s;
    }
    CHECK(pending && last && p.locationCount == 4);
    if (pending && last) {
      Term q = terms.param(pending->input, pending->sort);
      Term h = terms.state(pending->id, pending->sort), x = terms.state(last->id, last->sort);
      auto number = [&](unsigned v) { return terms.bv(APInt(3, v)); };
      Term hq = terms.icmp(Predicate::Eq, h, q), xq = terms.icmp(Predicate::Eq, x, q);
      Term rank = terms.ite(terms.logicalAnd(xq, hq), number(0),
                            terms.ite(hq, number(1), number(2)));
      llvm::SmallVector<unsigned> cuts{2};
      std::string why;
      CHECK(cutSetBreaksCycles(p, cuts, why));
      PathSet set = enumerateCutPaths(p, cuts);
      CHECK(set.complete);
      std::vector<unsigned> inside;
      for (const CutPath &path : set.paths)
        if (!path.fromEntry && path.to == 2)
          inside.push_back(path.id);
      CHECK(inside.size() == 1);
      TerminationCertificate forged;
      forged.fingerprint = p.fingerprint;
      forged.cuts = cuts;
      RankLevel level;
      level.cuts = cuts;
      level.rank.push_back({2, rank});
      Term scope = scopeFormula(p, ParameterScope{}, why);
      for (unsigned id : inside) {
        const CutPath &path = set.paths[id];
        level.paths.push_back(path.transitions);
        level.strict.push_back(path.transitions);
        Term formula = descentViolation(p, set, scope, path, terms.boolean(true), inside,
                                        rank, rank, /*strict=*/true);
        CHECK(z3Backend.check(obligationScript("forged", formula), {}, false).answer ==
              SmtAnswer::Unsat);
      }
      forged.levels.push_back(level);
      CheckOutcome outcome = checkCertificate(p, forged, CheckOptions{}, z3Backend);
      CHECK(outcome.verdict.kind() == V::Unknown);
      bool named = false, asked = false;
      for (const ObligationRecord &record : outcome.records) {
        named = named || (record.id == "O0" && !record.discharged &&
                          record.evidence == "a proof term may not name a pure input");
        asked = asked || record.id == "O5" || record.id == "O6";
      }
      CHECK(named && !asked);
      // The same node with a rank that names no input is read, and fails on its formula.
      TerminationCertificate plain = forged;
      plain.levels[0].rank[0].second = terms.ite(terms.icmp(Predicate::Eq, x, h), number(0), number(1));
      CheckOutcome read = checkCertificate(p, plain, CheckOptions{}, z3Backend);
      bool descent = false;
      for (const ObligationRecord &record : read.records)
        descent = descent || (record.id == "O5" && !record.discharged && record.result == "sat");
      CHECK(read.verdict.kind() == V::Unknown && descent);
    }
  }
}

// A rank of its own at each cut of an SCC (T5), and the relations between the cuts'
// variables that it needs. The programs are cvsndrcv.c of benchmarks/cook_wdk in five bits:
// the inner loop runs at least once on every pass of the outer one, which is why the outer
// one ends, and no one rank at both loop heads says so.
static const char *perCutPrograms = R"(
func.func private @in() -> i1 attributes {gg.pure_input}

func.func @nest_once(%len0: i5) {
  %c0 = arith.constant 0 : i5
  %c1 = arith.constant 1 : i5
  %c2 = arith.constant 2 : i5
  %c8 = arith.constant 8 : i5
  cf.br ^outer(%len0 : i5)
^outer(%len: i5):
  %g = arith.cmpi slt, %len, %c8 : i5
  cf.cond_br %g, ^inner(%len, %c0 : i5, i5), ^x
^inner(%l: i5, %fl: i5):
  %a = arith.cmpi slt, %fl, %c2 : i5
  cf.cond_br %a, ^and, ^outer(%l : i5)
^and:
  %s = arith.addi %l, %fl : i5
  %b = arith.cmpi slt, %s, %c8 : i5
  cf.cond_br %b, ^body, ^outer(%l : i5)
^body:
  %l1 = arith.addi %l, %c1 : i5
  %f1 = arith.addi %fl, %c1 : i5
  cf.br ^inner(%l1, %f1 : i5, i5)
^x:
  return
}

// With the two early exits of cvsndrcv.c, each on a pure input.
func.func @nest_once_input(%len0: i5) {
  %c0 = arith.constant 0 : i5
  %c1 = arith.constant 1 : i5
  %c2 = arith.constant 2 : i5
  %c8 = arith.constant 8 : i5
  cf.br ^outer(%len0 : i5)
^outer(%len: i5):
  %g = arith.cmpi slt, %len, %c8 : i5
  cf.cond_br %g, ^inner(%len, %c0 : i5, i5), ^x
^inner(%l: i5, %fl: i5):
  %a = arith.cmpi slt, %fl, %c2 : i5
  cf.cond_br %a, ^and, ^after(%l : i5)
^and:
  %s = arith.addi %l, %fl : i5
  %b = arith.cmpi slt, %s, %c8 : i5
  cf.cond_br %b, ^body, ^after(%l : i5)
^body:
  %l1 = arith.addi %l, %c1 : i5
  %f1 = arith.addi %fl, %c1 : i5
  %v = call @in() : () -> i1
  cf.cond_br %v, ^after(%l1 : i5), ^inner(%l1, %f1 : i5, i5)
^after(%m: i5):
  %w = call @in() : () -> i1
  cf.cond_br %w, ^x, ^outer(%m : i5)
^x:
  return
}

// The inner loop starts at its bound and never runs: the outer one does not end.
func.func @nest_never(%len0: i5) {
  %c1 = arith.constant 1 : i5
  %c2 = arith.constant 2 : i5
  %c8 = arith.constant 8 : i5
  cf.br ^outer(%len0 : i5)
^outer(%len: i5):
  %g = arith.cmpi slt, %len, %c8 : i5
  cf.cond_br %g, ^inner(%len, %c2 : i5, i5), ^x
^inner(%l: i5, %fl: i5):
  %a = arith.cmpi slt, %fl, %c2 : i5
  cf.cond_br %a, ^and, ^outer(%l : i5)
^and:
  %s = arith.addi %l, %fl : i5
  %b = arith.cmpi slt, %s, %c8 : i5
  cf.cond_br %b, ^body, ^outer(%l : i5)
^body:
  %l1 = arith.addi %l, %c1 : i5
  %f1 = arith.addi %fl, %c1 : i5
  cf.br ^inner(%l1, %f1 : i5, i5)
^x:
  return
}

// nest_once with one more way round the inner loop that changes nothing, under a guard that
// no value passes (the low bit of a value is not above 1) and that the linear reading of
// the paths does not see: there the path can only be weak.
func.func @nest_idle_path(%len0: i5) {
  %c0 = arith.constant 0 : i5
  %c1 = arith.constant 1 : i5
  %c2 = arith.constant 2 : i5
  %c8 = arith.constant 8 : i5
  cf.br ^outer(%len0 : i5)
^outer(%len: i5):
  %g = arith.cmpi slt, %len, %c8 : i5
  cf.cond_br %g, ^inner(%len, %c0 : i5, i5), ^x
^inner(%l: i5, %fl: i5):
  %low = arith.andi %l, %c1 : i5
  %never = arith.cmpi ugt, %low, %c1 : i5
  cf.cond_br %never, ^inner(%l, %fl : i5, i5), ^test
^test:
  %a = arith.cmpi slt, %fl, %c2 : i5
  cf.cond_br %a, ^and, ^outer(%l : i5)
^and:
  %s = arith.addi %l, %fl : i5
  %b = arith.cmpi slt, %s, %c8 : i5
  cf.cond_br %b, ^body, ^outer(%l : i5)
^body:
  %l1 = arith.addi %l, %c1 : i5
  %f1 = arith.addi %fl, %c1 : i5
  cf.br ^inner(%l1, %f1 : i5, i5)
^x:
  return
}
)";

static void testPerCutRanks() {
  Module m(perCutPrograms);
  ImportOptions on;
  on.pureInputCalls = true;
  TerminationOptions without = fastOptions();
  without.limits.perCutRanks = false;
  struct Case {
    const char *name;
    bool infinite;
    V verdict, verdictWithout;
  } cases[] = {
      {"nest_once", false, V::ProvenTerminating, V::Unknown},
      {"nest_once_input", false, V::ProvenTerminating, V::Unknown},
      {"nest_never", true, V::RefutedNonterminating, V::RefutedNonterminating},
      {"nest_idle_path", false, V::ProvenTerminating, V::Unknown},
  };
  for (const Case &c : cases) {
    SemanticProgram p = m.import(c.name, on);
    CHECK(p.isSupported());
    if (!p.isSupported())
      continue;
    // What the program does, by running it: every entry, every choice of inputs.
    Runs runs = everyRun(p);
    CHECK(runs.infinite == c.infinite);
    TerminationResult result = analyze(p), off = analyze(p, without);
    for (const TerminationResult *r : {&result, &off})
      if (r->verdict.kind() != (r == &result ? c.verdict : c.verdictWithout))
        fprintf(stderr, "%s%s: %s (%s)\n", c.name, r == &off ? ", without T5" : "",
                stringifyTerminationVerdict(r->verdict.kind()), r->verdict.reason().c_str());
    CHECK(result.verdict.kind() == c.verdict);
    CHECK(off.verdict.kind() == c.verdictWithout);
    CHECK(result.conflict.empty() && off.conflict.empty());
    for (const TerminationResult *r : {&result, &off}) {
      if (r->verdict.kind() == V::ProvenTerminating)
        CHECK(!runs.infinite && !runs.stops);
      if (r->verdict.kind() == V::RefutedNonterminating)
        CHECK(runs.infinite);
    }
    if (!result.certificate)
      continue;
    const TerminationCertificate &certificate = *result.certificate;
    CHECK(isProven(checkCertificate(p, certificate, CheckOptions{}, z3Backend)));
    // One SCC of two cuts, a rank at each, and the two are not one term.
    CHECK(certificate.levels.size() == 1);
    if (certificate.levels.size() != 1)
      continue;
    const RankLevel &top = certificate.levels[0];
    CHECK(top.origin == "T5 linear per cut, Farkas");
    CHECK(top.cuts.size() == 2 && top.rank.size() == 2);
    if (top.rank.size() != 2)
      continue;
    CHECK(top.rank[0].second != top.rank[1].second);
    CHECK(top.rank[0].second->sort == top.rank[1].second->sort);
    CHECK(!top.strict.empty() && top.strict.size() <= top.paths.size());
    forEachLevel(certificate.levels, [&](const RankLevel &level) {
      for (const auto &[cut, rank] : level.rank) {
        std::string why;
        CHECK(adoptProofTerm(p, rank, why) != nullptr); // names no input, among the rest
      }
    });

    // The checker reads the rank of each cut where a path starts and where it ends: the
    // same two ranks at the other cut each, or one of them at both, is no proof.
    TerminationCertificate swapped = certificate;
    std::swap(swapped.levels[0].rank[0].second, swapped.levels[0].rank[1].second);
    CHECK(!isProven(checkCertificate(p, swapped, CheckOptions{}, z3Backend)));
    for (unsigned k = 0; k < 2; ++k) {
      TerminationCertificate one = certificate;
      one.levels[0].rank[1 - k].second = one.levels[0].rank[k].second;
      CHECK(!isProven(checkCertificate(p, one, CheckOptions{}, z3Backend)));
    }
    // A path the proof has as weak, and no level below to take it: refused.
    if (top.strict.size() < top.paths.size()) {
      TerminationCertificate childless = certificate;
      childless.levels[0].children.clear();
      CHECK(!isProven(checkCertificate(p, childless, CheckOptions{}, z3Backend)));
    }
    // The relations between the cuts are part of the proof: without the invariants the
    // ranks alone are refused.
    TerminationCertificate bare = certificate;
    for (auto &[cut, invariant] : bare.invariants)
      invariant = p.terms->boolean(true);
    CHECK(!isProven(checkCertificate(p, bare, CheckOptions{}, z3Backend)));
  }
}

// A value that is known only once a flag is set: the cell of convert.py --unwritten=fresh,
// read as any value until its first write. Written here, after no benchmark.
static const char *bitPrograms = R"(
func.func private @in() -> i12 attributes {gg.pure_input}

func.func @cell_then_count() {
  %false = arith.constant false
  %true = arith.constant true
  %c0 = arith.constant 0 : i12
  %c1 = arith.constant 1 : i12
  %c10 = arith.constant 10 : i12
  %c1000 = arith.constant 1000 : i12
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

// The invariants under a one-bit state (bitGuardedInvariants): run last, only with
// GG_TERM_BIT_INVARIANTS set, only where there was no answer, and believed only as far as
// checkCertificate accepts the certificate made of them.
static void testBitGuardedInvariants() {
  Module m(bitPrograms);
  ImportOptions on;
  on.pureInputCalls = true;
  SemanticProgram p = m.import("cell_then_count", on);
  CHECK(p.isSupported());
  if (!p.isSupported())
    return;
  unsetenv("GG_TERM_BIT_INVARIANTS");
  TerminationResult without = analyze(p);
  setenv("GG_TERM_BIT_INVARIANTS", "0", 1);
  TerminationResult zero = analyze(p);
  setenv("GG_TERM_BIT_INVARIANTS", "1", 1);
  TerminationResult with = analyze(p);
  unsetenv("GG_TERM_BIT_INVARIANTS");
  for (const TerminationResult *r : {&without, &zero, &with})
    fprintf(stderr, "cell_then_count%s: %s (%s), %u queries\n",
            r == &with ? ", bit invariants" : "",
            stringifyTerminationVerdict(r->verdict.kind()), r->verdict.reason().c_str(),
            unsigned(r->statistics.queries));
  // Not set, or set to 0: the analysis as it was, query for query.
  CHECK(without.verdict.kind() == V::Unknown && !without.certificate);
  CHECK(zero.verdict.kind() == V::Unknown && zero.statistics.queries == without.statistics.queries);
  CHECK(with.verdict.kind() == V::ProvenTerminating);
  CHECK(without.conflict.empty() && with.conflict.empty());
  // What ran before the new step ran as before; the step only adds queries.
  CHECK(with.statistics.queries > without.statistics.queries);
  CHECK(with.certificate.has_value());
  if (!with.certificate)
    return;
  const TerminationCertificate &certificate = *with.certificate;
  // The verdict is the checker's: the same certificate, checked again, is a proof.
  CHECK(isProven(checkCertificate(p, certificate, CheckOptions{}, z3Backend)));
  // No rank of a new kind: an affine rank for the two loops, a guard distance below it.
  forEachLevel(certificate.levels, [&](const RankLevel &level) {
    CHECK(level.origin == "T3 affine, CEGIS" || level.origin == "T1 guard distance");
    for (const auto &[cut, rank] : level.rank) {
      std::string why;
      CHECK(adoptProofTerm(p, rank, why) != nullptr);
    }
  });
  // The invariants are part of the proof: the ranks alone are refused.
  TerminationCertificate bare = certificate;
  for (auto &[cut, invariant] : bare.invariants)
    invariant = p.terms->boolean(true);
  CHECK(!isProven(checkCertificate(p, bare, CheckOptions{}, z3Backend)));
  // And an invariant that does not hold is refused, whatever the proposer kept.
  TerminationCertificate wrong = certificate;
  for (auto &[cut, invariant] : wrong.invariants)
    invariant = p.terms->boolean(false);
  CHECK(!isProven(checkCertificate(p, wrong, CheckOptions{}, z3Backend)));
}

static const char *recurrencePrograms = R"(
func.func private @in6() -> i6 attributes {gg.pure_input}

// As filter.cpp.c of benchmarks/cook_wdk: down by 4 until 0. It does not end where the
// start is no multiple of 4, and comes round after 16 passes.
func.func @step4(%n: i6) {
  %z = arith.constant 0 : i6
  %c = arith.constant 4 : i6
  cf.br ^h(%n : i6)
^h(%x: i6):
  %g = arith.cmpi ne, %x, %z : i6
  cf.cond_br %g, ^b, ^e
^b:
  %y = arith.subi %x, %c : i6
  cf.br ^h(%y : i6)
^e:
  return
}

// As settings.c: up by 8 while the next value is at most n. It does not end where n is
// at least the last multiple of 8.
func.func @step8(%n: i6) {
  %z = arith.constant 0 : i6
  %c = arith.constant 8 : i6
  cf.br ^h(%z : i6)
^h(%i: i6):
  %j = arith.addi %i, %c : i6
  %g = arith.cmpi ule, %j, %n : i6
  cf.cond_br %g, ^b, ^e
^b:
  %i1 = arith.addi %i, %c : i6
  cf.br ^h(%i1 : i6)
^e:
  return
}

// Ends from every start.
func.func @count_down(%n: i6) {
  %z = arith.constant 0 : i6
  %c = arith.constant 1 : i6
  cf.br ^h(%n : i6)
^h(%x: i6):
  %g = arith.cmpi ne, %x, %z : i6
  cf.cond_br %g, ^b, ^e
^b:
  %y = arith.subi %x, %c : i6
  cf.br ^h(%y : i6)
^e:
  return
}

// The inner loop of ecdisp.c with its call replaced by a read: b goes down by what is read
// at a counter that only grows. Where every cell is 0 it does not end.
func.func @oracle_idle(%a: memref<16xi8>, %b0: i8) {
  %z = arith.constant 0 : i8
  %c0 = arith.constant 0 : i4
  %one = arith.constant 1 : i4
  cf.br ^h(%b0, %c0 : i8, i4)
^h(%b: i8, %c: i4):
  %g = arith.cmpi ne, %b, %z : i8
  cf.cond_br %g, ^body, ^e
^body:
  %i = arith.index_castui %c : i4 to index
  %v = memref.load %a[%i] : memref<16xi8>
  %b1 = arith.subi %b, %v : i8
  %c1 = arith.addi %c, %one : i4
  cf.br ^h(%b1, %c1 : i8, i4)
^e:
  return
}

// The same inside a counting loop, as in ecdisp.c: two cuts, and the run stays at the
// inner one.
func.func @oracle_nest(%a: memref<16xi8>, %n: i8, %b0: i8) {
  %z = arith.constant 0 : i8
  %o8 = arith.constant 1 : i8
  %c0 = arith.constant 0 : i4
  %one = arith.constant 1 : i4
  cf.br ^o(%z, %c0 : i8, i4)
^o(%i: i8, %c: i4):
  %go = arith.cmpi ult, %i, %n : i8
  cf.cond_br %go, ^h(%b0, %c : i8, i4), ^e
^h(%b: i8, %cc: i4):
  %g = arith.cmpi ne, %b, %z : i8
  cf.cond_br %g, ^body, ^latch
^body:
  %k = arith.index_castui %cc : i4 to index
  %v = memref.load %a[%k] : memref<16xi8>
  %b1 = arith.subi %b, %v : i8
  %c1 = arith.addi %cc, %one : i4
  cf.br ^h(%b1, %c1 : i8, i4)
^latch:
  %i1 = arith.addi %i, %o8 : i8
  cf.br ^o(%i1, %cc : i8, i4)
^e:
  return
}

// Down by what a pure input returns: it does not end where every call returns 0.
func.func @input_idle(%n: i6) {
  %z = arith.constant 0 : i6
  cf.br ^h(%n : i6)
^h(%x: i6):
  %g = arith.cmpi ne, %x, %z : i6
  cf.cond_br %g, ^b, ^e
^b:
  %v = call @in6() : () -> i6
  %y = arith.subi %x, %v : i6
  cf.br ^h(%y : i6)
^e:
  return
}

// Round for ever, and a store on the way: a set would have to speak of the memory.
func.func @writer(%a: memref<1xi8>) {
  %z = arith.constant 0 : index
  %zero = arith.constant 0 : i8
  cf.br ^h
^h:
  %v = memref.load %a[%z] : memref<1xi8>
  memref.store %v, %a[%z] : memref<1xi8>
  %c = arith.cmpi eq, %v, %zero : i8
  cf.cond_br %c, ^h, ^x
^x:
  return
}
)";

/// The entry a recurrent set names, as the evaluator takes it.
static EntryState entryOf(const SemanticProgram &p, const RecurrentSetWitness &w) {
  EntryState entry;
  entry.parameters = w.parameters;
  for (const MemoryRoot &root : p.roots) {
    RootData data;
    uint64_t cells = 1;
    for (unsigned d = 0; d < root.extents.size(); ++d) {
      uint64_t extent = root.extents[d] >= 0
                            ? (uint64_t)root.extents[d]
                            : w.parameters[root.dimensionParameter[d]].getZExtValue();
      data.shape.push_back(extent);
      cells *= extent;
    }
    data.cells.assign(cells, w.fill[root.id]);
    entry.memory.push_back(std::move(data));
  }
  return entry;
}

/// With no solver: the run from the witness's entry, `steps` long, never stops and never
/// returns, and at each arrival at a cut with a set the set holds of the configuration.
static bool runStaysInSets(const SemanticProgram &p, const RecurrentSetWitness &w,
                           unsigned steps) {
  EntryState entry = entryOf(p, w);
  std::string error;
  auto config = initialConfiguration(p, entry, RunLimits{}, error);
  if (!config)
    return false;
  std::map<unsigned, Term> sets(w.sets.begin(), w.sets.end());
  bool entered = false;
  for (unsigned i = 0; i < steps; ++i) {
    if (config->location == p.exitLocation())
      return false;
    if (stepConfiguration(p, entry, *config).stopped)
      return false;
    auto set = sets.find(config->location);
    bool isCut = std::binary_search(w.cuts.begin(), w.cuts.end(), config->location);
    if (isCut && set == sets.end())
      return false; // A cut the witness has no set at.
    if (set != sets.end()) {
      auto value = evaluateTerm(p, entry, *config, set->second);
      if (!value || value->isZero())
        return false;
      entered = true;
    }
  }
  return entered;
}

static void testRecurrentSets() {
  Module m(recurrencePrograms);
  ImportOptions on;
  on.pureInputCalls = true;
  on.indexBitWidth = 32;
  // Replay as good as off: four steps, and no entry with a memory of more than four cells.
  TerminationOptions blind = fastOptions();
  blind.limits.replayFuel = 4;
  blind.limits.replayCells = 4;
  TerminationOptions blindWithout = blind;
  blindWithout.limits.recurrentSets = false;
  auto refuted = [&](const SemanticProgram &p, const RecurrentSetWitness &w,
                     const ParameterScope &scope = {}, SmtBackend *backend = nullptr) {
    return verifyNonterminationWitness(p, scope, w, TerminationLimits{},
                                       backend ? *backend : z3Backend)
               .verdict.kind() == V::RefutedNonterminating;
  };

  struct Case {
    const char *name;
    bool infinite;  // By running it, where it can be run: every entry, every input.
    bool exhaustive;
    unsigned cutsWithSets;
  } cases[] = {
      {"step4", true, true, 1},       {"step8", true, true, 1},
      {"oracle_idle", true, false, 1}, {"oracle_nest", true, false, 2},
      {"input_idle", true, true, 1},
  };
  for (const Case &c : cases) {
    SemanticProgram p = m.import(c.name, on);
    CHECK(p.isSupported());
    if (!p.isSupported())
      continue;
    if (c.exhaustive)
      CHECK(everyRun(p).infinite == c.infinite);
    // Replay alone, with its default fuel and cells, sees the cycle of each: the two ways
    // to a refuted verdict agree.
    TerminationResult replayed = analyze(p);
    CHECK(replayed.verdict.kind() == V::RefutedNonterminating);
    CHECK(replayed.witness.has_value() && !replayed.recurrence.has_value());
    // Blind replay: nothing without the search, and with it a recurrent set.
    CHECK(analyze(p, blindWithout).verdict.kind() == V::Unknown);
    TerminationResult result = analyze(p, blind);
    if (result.verdict.kind() != V::RefutedNonterminating)
      fprintf(stderr, "%s: %s (%s)\n", c.name,
              stringifyTerminationVerdict(result.verdict.kind()),
              result.verdict.reason().c_str());
    CHECK(result.verdict.kind() == V::RefutedNonterminating);
    CHECK(result.recurrence.has_value() && !result.witness.has_value());
    CHECK(result.conflict.empty() && !result.certificate);
    if (!result.recurrence)
      continue;
    const RecurrentSetWitness &w = *result.recurrence;
    CHECK(w.sets.size() == c.cutsWithSets);
    // N0 to N4 are in the records, each discharged, and N2 to N4 at least once each.
    std::map<std::string, unsigned> count;
    for (const ObligationRecord &record : result.records)
      if (record.id[0] == 'N') {
        CHECK(record.discharged);
        CHECK(record.id == "N0" || !record.script.empty());
        std::string why;
        CHECK(record.id == "N0" || isPlainScript(record.script, why));
        // In QF_BV: no array is declared.
        CHECK(record.script.find("Array") == std::string::npos);
        ++count[record.id];
      }
    CHECK(count["N0"] == 1 && count["N1"] >= 1 && count["N2"] == 1);
    CHECK(count["N3"] == c.cutsWithSets && count["N4"] == c.cutsWithSets);
    // The check alone, and the run itself with no solver.
    CHECK(refuted(p, w));
    CHECK(runStaysInSets(p, w, 4096));
    std::string why;
    for (const auto &[cut, set] : w.sets)
      CHECK(adoptProofTerm(p, set, why) != nullptr); // no pure input, no memory

    // What is refused. A set of every state: the state that leaves is in it.
    RecurrentSetWitness all = w;
    for (auto &[cut, set] : all.sets)
      set = p.terms->boolean(true);
    CHECK(!refuted(p, all));
    // A set of no state.
    RecurrentSetWitness none = w;
    for (auto &[cut, set] : none.sets)
      set = p.terms->boolean(false);
    CHECK(!refuted(p, none));
    // No set, a cut missing, cuts out of order, an entry path that is none.
    RecurrentSetWitness bare = w;
    bare.sets.clear();
    CHECK(!refuted(p, bare));
    RecurrentSetWitness uncut = w;
    uncut.cuts.clear();
    CHECK(!refuted(p, uncut));
    RecurrentSetWitness path = w;
    path.entryPath.clear();
    CHECK(!refuted(p, path));
    path = w;
    path.entryPath.push_back(path.entryPath.back());
    CHECK(!refuted(p, path));
    // A set at a location that is no cut, and a set twice.
    RecurrentSetWitness stray = w;
    stray.sets.push_back({p.locationCount, p.terms->boolean(true)});
    CHECK(!refuted(p, stray));
    RecurrentSetWitness twice = w;
    twice.sets.push_back(twice.sets.front());
    CHECK(!refuted(p, twice));
    // An entry that is none: a value missing, a width wrong, a fill missing.
    RecurrentSetWitness entry = w;
    entry.parameters.pop_back();
    CHECK(!refuted(p, entry));
    entry = w;
    entry.parameters.back() = entry.parameters.back().zext(
        entry.parameters.back().getBitWidth() + 1);
    CHECK(!refuted(p, entry));
    entry = w;
    entry.fill.push_back(APInt(8, 0));
    CHECK(!refuted(p, entry));
    // An entry outside the scope.
    ParameterScope elsewhere;
    elsewhere.allParameters = false;
    unsigned width = p.parameters.back().sort.width;
    APInt other = w.parameters.back() + 1;
    elsewhere.ranges.push_back({p.parameters.back().id, other, other});
    if (p.parameters.back().kind != Parameter::Input)
      CHECK(!refuted(p, w, elsewhere));
    (void)width;
    // A solver that does not answer, at each query in turn, and one that answers sat.
    unsigned queries = count["N1"] + count["N2"] + count["N3"] + count["N4"];
    for (unsigned k = 0; k < queries; ++k) {
      ScriptedBackend silent;
      silent.rule = [k](const std::string &, unsigned i) -> std::optional<SmtAnswer> {
        if (i == k)
          return SmtAnswer::Unknown;
        return std::nullopt;
      };
      CHECK(!refuted(p, w, {}, &silent));
    }
    ScriptedBackend yes;
    yes.rule = [](const std::string &, unsigned) -> std::optional<SmtAnswer> {
      return SmtAnswer::Sat;
    };
    CHECK(!refuted(p, w, {}, &yes));
    // Every other value of each parameter in turn: where the check still says refuted, the
    // run from that entry stays in the sets (for the small ones, every value is tried).
    for (const Parameter &x : p.parameters) {
      unsigned w0 = x.sort.width;
      for (uint64_t v = 0; v < (uint64_t(1) << std::min(w0, 6u)); ++v) {
        RecurrentSetWitness moved = w;
        moved.parameters[x.id] = APInt(w0, v);
        if (refuted(p, moved))
          CHECK(runStaysInSets(p, moved, 4096));
      }
    }
    // The other fill: every cell 1, and the loop that reads it ends.
    if (!p.roots.empty()) {
      RecurrentSetWitness ones = w;
      for (APInt &value : ones.fill)
        value = APInt(value.getBitWidth(), 1);
      CHECK(!refuted(p, ones));
      CHECK(!runStaysInSets(p, ones, 4096));
    }
  }

  // A set that names the pure input: refused as in a certificate.
  {
    SemanticProgram p = m.import("input_idle", on);
    TerminationResult result = analyze(p, blind);
    CHECK(result.recurrence.has_value());
    if (result.recurrence) {
      RecurrentSetWitness named = *result.recurrence;
      const Parameter *input = nullptr;
      for (const Parameter &x : p.parameters)
        if (x.kind == Parameter::Input)
          input = &x;
      CHECK(input != nullptr);
      if (input) {
        // Every call returns the entry's value: 0 here, and with 1 the loop ends.
        CHECK(named.parameters[input->id].isZero());
        Term names = p.terms->icmp(Predicate::Eq, p.terms->param(input->id, input->sort),
                                   p.terms->bv(APInt(input->sort.width, 0)));
        for (auto &[cut, set] : named.sets)
          set = p.terms->logicalAnd(set, names);
        RecurrenceOutcome checked = verifyNonterminationWitness(
            p, {}, named, TerminationLimits{}, z3Backend);
        CHECK(checked.verdict.kind() == V::Unknown);
        CHECK(checked.verdict.reason().find("pure input") != std::string::npos);
        RecurrentSetWitness one = *result.recurrence;
        one.parameters[input->id] = APInt(input->sort.width, 1);
        CHECK(!refuted(p, one));
      }
    }
  }

  // A loop that ends from every start: proven, nothing searched, and no set by hand.
  {
    SemanticProgram p = m.import("count_down");
    CHECK(!everyRun(p).infinite);
    TerminationResult result = analyze(p, blind);
    CHECK(result.verdict.kind() == V::ProvenTerminating && !result.recurrence);
    RecurrentSetWitness w;
    w.cuts = computeCutSet(p);
    PathSet set = enumerateCutPaths(p, w.cuts);
    for (const CutPath &path : set.paths)
      if (path.fromEntry && path.to != p.exitLocation())
        w.entryPath = path.transitions;
    unsigned x = 0;
    for (const StateVar &s : p.state)
      if (s.kind == StateVar::BlockArgument)
        x = s.id;
    Term state = p.terms->state(x, p.state[x].sort);
    Term zero = p.terms->bv(APInt(6, 0));
    Term candidates[] = {
        p.terms->boolean(true),
        p.terms->icmp(Predicate::Ne, state, zero),
        p.terms->icmp(Predicate::Ugt, state, p.terms->bv(APInt(6, 1))),
        p.terms->icmp(Predicate::Eq, p.terms->trunc(state, 1), p.terms->bv(APInt(1, 1))),
        p.terms->icmp(Predicate::Eq, state, p.terms->bv(APInt(6, 63))),
    };
    for (uint64_t n : {0u, 1u, 63u})
      for (Term candidate : candidates) {
        w.parameters = {APInt(6, n)};
        w.sets = {{w.cuts.front(), candidate}};
        CHECK(!refuted(p, w));
      }
  }

  // A path that writes memory: refused before any query, whatever the set.
  {
    SemanticProgram p = m.import("writer", on);
    CHECK(p.isSupported());
    TerminationResult result = analyze(p, blind);
    CHECK(!result.recurrence);
    RecurrentSetWitness w;
    w.cuts = computeCutSet(p);
    PathSet set = enumerateCutPaths(p, w.cuts);
    for (const CutPath &path : set.paths)
      if (path.fromEntry && path.to != p.exitLocation())
        w.entryPath = path.transitions;
    w.fill = {APInt(8, 0)};
    w.sets = {{w.cuts.front(), p.terms->boolean(true)}};
    RecurrenceOutcome checked =
        verifyNonterminationWitness(p, {}, w, TerminationLimits{}, z3Backend);
    CHECK(checked.verdict.kind() == V::Unknown);
    CHECK(checked.verdict.reason().find("writes memory") != std::string::npos);
    for (const ObligationRecord &record : checked.records)
      CHECK(record.id == "N0" && !record.discharged);
  }

  // A function lowered from structured loops: refused, as its replayed cycle is.
  {
    Module lowered(memoryPrograms);
    ImportOptions options;
    options.indexBitWidth = 32;
    options.lowerStructured = true;
    SemanticProgram p = lowered.import("structured", options);
    if (p.isSupported() && p.structuredLoweringApplied) {
      RecurrentSetWitness w;
      w.cuts = computeCutSet(p);
      for (const Parameter &x : p.parameters)
        w.parameters.push_back(APInt(x.sort.width, 0));
      RecurrenceOutcome checked =
          verifyNonterminationWitness(p, {}, w, TerminationLimits{}, z3Backend);
      CHECK(checked.verdict.kind() == V::Unknown);
      CHECK(checked.verdict.reason().find("lowered") != std::string::npos);
    } else {
      CHECK(false && "the structured function is imported lowered");
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s loops4.mlir loops8.mlir\n", argv[0]);
    return 2;
  }
  mlir::MLIRContext ctx;
  configure(ctx);
  context = &ctx;
  std::string small = readFile(argv[1]), wide = readFile(argv[2]);

  testGraphs();
  testScripts();
  testBackend();
  testFormulas();
  testWitnesses(wide);
  testPreservation(wide);
  testCorruption(wide);
  testSolverFailures(wide);
  testMemoryAndStops();
  testReviewFindings();
  testPureInputs();
  testPerCutRanks();
  testBitGuardedInvariants();
  testRecurrentSets();
  testCatalogue(wide);
  testPeriodic(wide);
  testExhaustive(small);

  fprintf(stderr, "%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
