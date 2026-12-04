// gemm-rule-verifier: the driver. See RuleVerifier.h for what an answer means.
//
//   gemm-rule-verifier --rule gather --form pull|push [--drop bounds] [--drop injective]
//   gemm-rule-verifier --rule tail-split [--drop k-nonneg] [--drop t-positive]
//   gemm-rule-verifier --rule reassoc --form laws|pipe2|tree4|tree8 --element int32|fp32
//   gemm-rule-verifier --summary
//
// Exit status: 0 VERIFIED, 1 REFUTED (a counterexample was found and replayed),
// 2 INCONCLUSIVE or a usage error, 3 the time budget of --max-ms was exceeded.

#include "RuleVerifier.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace rule_verifier;

const char *rule_verifier::verdictName(Verdict verdict) {
  switch (verdict) {
  case Verdict::Verified:
    return "VERIFIED";
  case Verdict::Refuted:
    return "REFUTED";
  case Verdict::Inconclusive:
    return "INCONCLUSIVE";
  }
  return "INCONCLUSIVE";
}

static const char *answerName(z3::check_result answer) {
  return answer == z3::unsat ? "UNSAT" : answer == z3::sat ? "SAT" : "UNKNOWN";
}

z3::solver Report::solver(z3::context &context, bool quantified) const {
  // Measured on Z3 4.13.3: with a quantified guard the SMT core alone (E-matching) decides
  // these queries in milliseconds, where the default strategy takes seconds; without
  // quantifiers it is the other way round.
  z3::solver solver = quantified ? z3::solver(context, z3::solver::simple())
                                 : z3::solver(context);
  z3::params parameters(context);
  parameters.set("timeout", options.timeoutMilliseconds);
  solver.set(parameters);
  return solver;
}

z3::check_result Report::check(const std::string &name, z3::solver &solver) {
  std::string detail;
  z3::check_result answer = z3::unknown;
  auto start = std::chrono::steady_clock::now();
  try {
    answer = solver.check();
  } catch (const z3::exception &error) {
    detail = error.msg();
  }
  double milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
          .count();
  if (answer == z3::unknown && detail.empty())
    detail = solver.reason_unknown();
  totalMilliseconds += milliseconds;
  rows.push_back({name, answer, milliseconds});
  os << "  check " << std::left << std::setw(24) << name << " " << std::setw(7)
     << answerName(answer) << " " << std::right << std::fixed << std::setprecision(1)
     << std::setw(8) << milliseconds << " ms";
  if (!detail.empty())
    os << "  (" << detail << ")";
  os << "\n";
  return answer;
}

uint64_t rule_verifier::valueOf(const z3::model &model, const z3::expr &term) {
  return model.eval(term, true).get_numeral_uint64();
}

static RuleResult run(const Options &options, std::ostream &os) {
  RuleResult result;
  if (options.rule == "gather")
    result = runGather(options, os);
  else if (options.rule == "tail-split")
    result = runTailSplit(options, os);
  else if (options.rule == "reassoc")
    result = runReassoc(options, os);
  os << "verdict: " << verdictName(result.verdict) << " (" << result.note << ")\n";
  os << "z3 time: " << std::fixed << std::setprecision(1) << result.totalMilliseconds
     << " ms over " << result.rows.size() << " queries\n";
  return result;
}

static bool known(const Options &options, std::string &why) {
  auto oneOf = [&](const std::string &value, std::initializer_list<const char *> allowed,
                   const char *what) {
    for (const char *candidate : allowed)
      if (value == candidate)
        return true;
    why = std::string("unknown ") + what + " '" + value + "'";
    return false;
  };
  if (!oneOf(options.rule, {"gather", "tail-split", "reassoc"}, "rule"))
    return false;
  if (options.rule == "gather") {
    if (!oneOf(options.form, {"pull", "push"}, "form of gather"))
      return false;
    for (const std::string &guard : options.dropped)
      if (!oneOf(guard, {"bounds", "injective"}, "guard of gather"))
        return false;
  }
  if (options.rule == "tail-split")
    for (const std::string &guard : options.dropped)
      if (!oneOf(guard, {"k-nonneg", "t-positive"}, "guard of tail-split"))
        return false;
  if (options.rule == "reassoc") {
    if (!oneOf(options.form, {"laws", "pipe2", "tree4", "tree8"}, "form of reassoc") ||
        !oneOf(options.element, {"int32", "fp32"}, "element"))
      return false;
    if (!options.dropped.empty()) {
      why = "reassoc has no guard to drop";
      return false;
    }
  }
  if (options.width < 4 || options.width > 64) {
    why = "--width must be within 4..64";
    return false;
  }
  if (options.bound < 1 || options.bound > 8) {
    why = "--bound must be within 1..8";
    return false;
  }
  return true;
}

struct SummaryCase {
  const char *label;
  Options options;
};

static Options make(const char *rule, const char *form,
                    std::initializer_list<const char *> dropped = {},
                    const char *element = "int32") {
  Options options;
  options.element = element;
  options.rule = rule;
  options.form = form;
  for (const char *guard : dropped)
    options.dropped.insert(guard);
  return options;
}

static int summary(const Options &base) {
  std::vector<SummaryCase> cases = {
      {"gather pull, guard bounds+injective", make("gather", "pull")},
      {"gather pull, injective dropped", make("gather", "pull", {"injective"})},
      {"gather pull, bounds dropped", make("gather", "pull", {"bounds"})},
      {"gather push, guard bounds+injective", make("gather", "push")},
      {"gather push, injective dropped", make("gather", "push", {"injective"})},
      {"gather push, bounds dropped", make("gather", "push", {"bounds"})},
      {"tail-split, guard K>=0, T>0", make("tail-split", "")},
      {"tail-split, K>=0 dropped", make("tail-split", "", {"k-nonneg"})},
      {"tail-split, T>0 dropped", make("tail-split", "", {"t-positive"})},
      {"tail-split, both dropped", make("tail-split", "", {"k-nonneg", "t-positive"})},
      {"reassoc laws, int32", make("reassoc", "laws")},
      {"reassoc laws, fp32", make("reassoc", "laws", {}, "fp32")},
      {"reassoc pipe2, int32", make("reassoc", "pipe2")},
      {"reassoc pipe2, fp32", make("reassoc", "pipe2", {}, "fp32")},
      {"reassoc tree4, int32", make("reassoc", "tree4")},
      {"reassoc tree4, fp32", make("reassoc", "tree4", {}, "fp32")},
      {"reassoc tree8, int32", make("reassoc", "tree8")},
      {"reassoc tree8, fp32", make("reassoc", "tree8", {}, "fp32")},
  };
  std::cout << std::left << std::setw(40) << "rule and guard" << std::setw(14) << "verdict"
            << std::setw(8) << "UNSAT" << std::setw(6) << "SAT" << std::setw(9) << "UNKNOWN"
            << std::right << std::setw(12) << "z3 ms" << "\n";
  bool inconclusive = false;
  for (SummaryCase &entry : cases) {
    entry.options.width = base.width;
    entry.options.bound = base.bound;
    entry.options.timeoutMilliseconds = base.timeoutMilliseconds;
    std::ostringstream discard;
    RuleResult result = run(entry.options, discard);
    unsigned unsat = 0, sat = 0, unknown = 0;
    for (const CheckRow &row : result.rows)
      ++(row.answer == z3::unsat ? unsat : row.answer == z3::sat ? sat : unknown);
    inconclusive |= result.verdict == Verdict::Inconclusive;
    std::cout << std::left << std::setw(40) << entry.label << std::setw(14)
              << verdictName(result.verdict) << std::setw(8) << unsat << std::setw(6) << sat
              << std::setw(9) << unknown << std::right << std::fixed << std::setprecision(1)
              << std::setw(12) << result.totalMilliseconds << "\n";
  }
  return inconclusive ? 2 : 0;
}

int main(int argc, char **argv) {
  Options options;
  bool wantSummary = false;
  double maxMilliseconds = -1;
  for (int n = 1; n < argc; ++n) {
    std::string argument = argv[n];
    auto value = [&]() -> std::string {
      if (n + 1 >= argc) {
        std::cerr << "gemm-rule-verifier: " << argument << " needs a value\n";
        std::exit(2);
      }
      return argv[++n];
    };
    if (argument == "--rule")
      options.rule = value();
    else if (argument == "--form")
      options.form = value();
    else if (argument == "--element")
      options.element = value();
    else if (argument == "--drop")
      options.dropped.insert(value());
    else if (argument == "--width")
      options.width = static_cast<unsigned>(std::atoi(value().c_str()));
    else if (argument == "--bound")
      options.bound = static_cast<unsigned>(std::atoi(value().c_str()));
    else if (argument == "--timeout-ms")
      options.timeoutMilliseconds = static_cast<unsigned>(std::atoi(value().c_str()));
    else if (argument == "--max-ms")
      maxMilliseconds = std::atof(value().c_str());
    else if (argument == "--summary")
      wantSummary = true;
    else {
      std::cerr << "gemm-rule-verifier: unknown argument '" << argument << "'\n";
      return 2;
    }
  }
  try {
    if (wantSummary)
      return summary(options);
    std::string why;
    if (!known(options, why)) {
      std::cerr << "gemm-rule-verifier: " << why << "\n";
      return 2;
    }
    RuleResult result = run(options, std::cout);
    if (maxMilliseconds >= 0 && result.totalMilliseconds > maxMilliseconds) {
      std::cout << "time budget exceeded: " << result.totalMilliseconds << " ms > "
                << maxMilliseconds << " ms\n";
      return 3;
    }
    return result.verdict == Verdict::Verified ? 0 : result.verdict == Verdict::Refuted ? 1 : 2;
  } catch (const z3::exception &error) {
    std::cerr << "gemm-rule-verifier: Z3: " << error.msg() << "\n";
    return 2;
  }
}
