// gemm-rule-verifier: an offline checker of loop rewrite rules.
//
// A rule is a pair of loop nests (the original and the rewritten one) and a guard. The
// checker asks Z3 for a counterexample to "under the guard, both nests compute the same
// thing", over symbolic dimensions and symbolic inputs.
//
// The rules are not written here. They are the table of GemmOpt/RewriteRuleSpec.h
// (lib/GemmOpt/RewriteRuleTable.cpp), the one gemm-opt reads too: every guard and every
// query is an expression tree of that table, and this tool translates them into Z3
// (SpecTranslator.h) and runs them (gemm-rule-verifier.cpp). Besides that table the tool
// links Z3 and nothing else of this repository.
//
// What an answer means, for every rule:
//
//   proof obligations   Verification conditions over unbounded symbolic dimensions (loop
//                       invariants: establishment, preservation, memory safety, and the
//                       coupling of the two nests). Each is the negation of a condition, so
//                       UNSAT means the condition holds. That the conditions together imply
//                       the equivalence of the two nests is an induction on the trip count,
//                       written next to each rule in the table; Z3 does not check that last
//                       step.
//   search              A query whose models are concrete inputs on which the two nests
//                       differ (or on which the rewritten one leaves its bounds). A SAT
//                       answer of a failed inductive step alone is not a counterexample (the
//                       state may be unreachable), so only this query refutes a rule.
//   replay              Every model of the search is run through both nests by a plain C++
//                       interpreter that knows nothing of Z3 (Replay.cpp). A rule is REFUTED
//                       only when the replay shows the difference. The interpreters are the
//                       one part of a rule that is not in the table: they are an independent
//                       oracle of a counterexample, and share no code with the queries.
#ifndef GEMM_RULE_VERIFIER_H
#define GEMM_RULE_VERIFIER_H

#include "GemmOpt/RewriteRuleSpec.h"

#include <z3++.h>

#include <iosfwd>
#include <set>
#include <string>
#include <vector>

namespace rule_verifier {

class Translator;

struct Options {
  std::string rule;
  /// gather: pull | push. reassoc: laws | pipe2 | tree4 | tree8. dynamic-bounds: signed | unsigned.
  std::string form;
  /// int32 | fp32.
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

/// Translates the rule's guards and checks (all but the guards named in options.dropped)
/// into queries, runs them, and replays every model of a search.
RuleResult runRule(const gemm_rules::RewriteRule &rule, const Options &options, std::ostream &os);

/// Replay.cpp: runs the model of `check` through both nests of `rule` with an interpreter
/// that does not use Z3, prints the instance and both runs, and returns whether they differ
/// (or the rewritten one goes wrong). `translate` gives the Z3 terms of the rule's symbols,
/// whose values the interpreter starts from.
bool replayModel(const gemm_rules::RewriteRule &rule, const gemm_rules::Check &check, Translator &translate,
                 const z3::model &model, const Options &options, std::ostream &os);

} // namespace rule_verifier

#endif
