// gemm-rule-verifier: an offline checker of loop rewrite rules.
//
// A rule is a pair of loop nests (the original and the rewritten one) and a guard. The
// checker asks Z3 for a counterexample to "under the guard, both nests compute the same
// thing", over symbolic dimensions and symbolic inputs. It is a prototype and stands alone:
// it links Z3 and nothing else of this repository.
//
// What an answer means, for every rule here:
//
//   proof obligations   Verification conditions over unbounded symbolic dimensions (loop
//                       invariants: establishment, preservation, memory safety, and the
//                       coupling of the two nests). Each is the negation of a condition, so
//                       UNSAT means the condition holds. That the conditions together imply
//                       the equivalence of the two nests is an induction on the trip count,
//                       written next to each rule; Z3 does not check that last step.
//   search              A query whose models are concrete inputs on which the two nests
//                       differ (or on which the rewritten one leaves its bounds). A SAT
//                       answer of a failed inductive step alone is not a counterexample (the
//                       state may be unreachable), so only this query refutes a rule.
//   replay              Every model of the search is run through both nests by a plain C++
//                       interpreter that knows nothing of Z3. A rule is REFUTED only when
//                       the replay shows the difference.
#ifndef GEMM_RULE_VERIFIER_H
#define GEMM_RULE_VERIFIER_H

#include <z3++.h>

#include <iosfwd>
#include <set>
#include <string>
#include <vector>

namespace rule_verifier {

struct Options {
  std::string rule;
  /// gather: pull | push. reassoc: laws | pipe2 | tree4 | tree8.
  std::string form;
  /// reassoc: int32 | fp32.
  std::string element = "int32";
  /// Guards left out of the hypotheses.
  std::set<std::string> dropped;
  /// Width in bits of the index type (dimensions, loop counters, f).
  unsigned width = 32;
  /// Trip-count bound of the bounded search.
  unsigned bound = 3;
  /// Per-query limit of Z3.
  unsigned timeoutMilliseconds = 60000;
};

enum class Verdict { Verified, Refuted, Inconclusive };
const char *verdictName(Verdict verdict);

struct CheckRow {
  std::string name;
  z3::check_result answer;
  double milliseconds;
};

/// Runs the queries of one rule, times each and prints one line per query.
class Report {
public:
  Report(std::ostream &os, const Options &options) : os(os), options(options) {}

  /// `quantified`: the query has a quantified guard among its hypotheses.
  z3::solver solver(z3::context &context, bool quantified = false) const;
  /// Times `solver.check()` alone. An exception of Z3 is reported as unknown.
  z3::check_result check(const std::string &name, z3::solver &solver);

  std::ostream &os;
  const Options &options;
  std::vector<CheckRow> rows;
  double totalMilliseconds = 0;
};

struct RuleResult {
  Verdict verdict = Verdict::Inconclusive;
  /// One line: what decided the verdict.
  std::string note;
  std::vector<CheckRow> rows;
  double totalMilliseconds = 0;
};

/// The value of a bit-vector term in a model (completed: an unconstrained term is 0).
uint64_t valueOf(const z3::model &model, const z3::expr &term);

/// Rule 1: C[i][j] += A[i][k] * B[f(k)][j]  ==>  contiguous gather + standard GEMM.
RuleResult runGather(const Options &options, std::ostream &os);
/// Rule 2: a loop over a dynamic K  ==>  main blocks of T and a tail, without padding.
RuleResult runTailSplit(const Options &options, std::ostream &os);
/// Rule 3: one accumulator in order  ==>  a pipelined or tree-shaped order of the adds.
RuleResult runReassoc(const Options &options, std::ostream &os);

} // namespace rule_verifier

#endif
