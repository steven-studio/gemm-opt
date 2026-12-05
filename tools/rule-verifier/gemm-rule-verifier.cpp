// gemm-rule-verifier: the driver. See RuleVerifier.h for what an answer means.
//
// The rules, their forms and their guards are the ones of the rule table
// (GemmOpt/RewriteRuleSpec.h):
//
//   gemm-rule-verifier --rule gather --form pull|push [--drop bounds] [--drop injective]
//   gemm-rule-verifier --rule tail-split [--drop k-nonneg] [--drop t-positive]
//   gemm-rule-verifier --rule reassoc --form laws|pipe2|tree4|tree8 --element int32|fp32
//   gemm-rule-verifier --rule dynamic-bounds --form signed|unsigned [--drop extent-covers]
//   gemm-rule-verifier --summary
//   gemm-rule-verifier --list-rules
//   gemm-rule-verifier --verify-all-rules [--certificate FILE] [--remove-guard ID:GUARD]
//
// Exit status: 0 VERIFIED, 1 REFUTED (a counterexample was found and replayed),
// 2 INCONCLUSIVE or a usage error, 3 the time budget of --max-ms was exceeded.
//
// --verify-all-rules is the gate of the build: every rule of the table, with the guards its
// checks need (an optional guard is left out, which is the stronger statement), at each
// element and index width the table states it for. It exits 0 only when every one
// is VERIFIED, and only then writes the certificate (the list of what was verified, which
// gemm-opt is compiled with); a certificate of an earlier run is removed first.
// --remove-guard takes a guard out of a copy of the table before the rules are checked: what
// the gate says of a table whose rule lacks a guard it needs. A certificate of such a copy
// carries the copy's digest, which is not the digest of the table gemm-opt is compiled with.

#include "RuleVerifier.h"
#include "SpecTranslator.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace rule_verifier;
using gemm_rules::Check;
using gemm_rules::Element;
using gemm_rules::Guard;
using gemm_rules::RewriteRule;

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

static std::string replaceAll(std::string text, const std::string &from, const std::string &to) {
  for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
    text.replace(at, from.size(), to);
  return text;
}

static Element elementOf(const Options &options) {
  return options.element == "fp32" ? Element::Float32 : Element::Int32;
}

// ---------------------------------------------------------------------------
// One rule of the table, as queries.
// ---------------------------------------------------------------------------
RuleResult rule_verifier::runRule(const RewriteRule &rule, const Options &options, std::ostream &os) {
  const unsigned w = options.width;
  const Element element = elementOf(options);
  std::vector<const Guard *> kept;
  for (const Guard &guard : rule.guards)
    if (!options.dropped.count(guard.name))
      kept.push_back(&guard);

  auto filled = [&](std::string text) {
    text = replaceAll(text, "{width}", std::to_string(w));
    text = replaceAll(text, "{bound}", std::to_string(options.bound));
    return replaceAll(text, "{element}",
                      element == Element::Float32 ? "fp32 (IEEE binary32, round to nearest even)"
                                                  : "int32 (wrapping)");
  };
  os << "rule: " << rule.rule;
  if (!rule.form.empty())
    os << " (" << rule.form << ")";
  os << "\n  original : " << rule.original << "\n  rewritten: "
     << replaceAll(rule.rewritten, "\n", "\n             ") << "\n  guard    :";
  for (const Guard *guard : kept)
    os << " " << guard->label;
  if (kept.empty())
    os << " (none)";
  os << "\n  " << filled(rule.domainNote) << "\n";

  z3::context c;
  c.set_rounding_mode(z3::RNE);
  Translator translate(c, w, element, options.bound);
  Report report(os, options);

  bool proved = true, found = false, confirmed = true;
  bool saidProofs = false, saidSearch = false, skipNext = false;
  for (const Check &check : rule.checks) {
    if (check.maxWidth != 0 && w > check.maxWidth)
      continue;
    if (skipNext) { // The abstraction before it was UNSAT.
      skipNext = false;
      continue;
    }
    if (check.skipAfterCounterexample && found)
      continue;
    if (check.obligation && !saidProofs) {
      os << filled(rule.proofHeading) << "\n";
      saidProofs = true;
    }
    if (!check.obligation && !saidSearch) {
      os << filled(rule.searchHeading) << "\n";
      saidSearch = true;
    }

    // The assertions, in a fixed order: the first hypothesis of the check, the guards in the
    // form the check takes them, the check's other hypotheses, the statement to refute. A
    // check with no hypothesis of its own is one assertion, the guards and the statement in
    // one conjunction. (Either way the query is the same conjunction. The order and the
    // grouping are the ones the rules' timings were measured with, and Z3's time depends on
    // them.)
    auto build = [&](bool small) {
      z3::solver solver = report.solver(c, check.quantified);
      std::vector<z3::expr> guards;
      for (const Guard *guard : kept) {
        const gemm_rules::ExprRef &form = check.guards == Check::Statement  ? guard->statement
                                          : check.guards == Check::Integer ? guard->integer
                                          : check.guards == Check::Bounded ? guard->bounded
                                                                           : gemm_rules::ExprRef();
        if (form)
          guards.push_back(translate(form));
      }
      if (check.assume.empty()) {
        z3::expr all = c.bool_val(true);
        for (const z3::expr &guard : guards)
          all = all && guard;
        solver.add(all && translate(check.refute));
      } else {
        solver.add(translate(check.assume.front()));
        for (const z3::expr &guard : guards)
          solver.add(guard);
        for (size_t n = 1; n < check.assume.size(); ++n)
          solver.add(translate(check.assume[n]));
        solver.add(translate(check.refute));
      }
      if (small)
        solver.add(translate(check.small));
      return solver;
    };
    auto counterexample = [&](z3::solver &solver) {
      found = true;
      confirmed &= replayModel(rule, check, translate, solver.get_model(), options, os);
    };

    if (check.small) { // A small instance first, for a counterexample one can read.
      z3::solver solver = build(true);
      if (report.check(check.name + "(small)", solver) == z3::sat) {
        if (check.obligation)
          proved = false;
        if (!check.replay.empty())
          counterexample(solver);
        continue;
      }
    }
    z3::solver solver = build(false);
    z3::check_result answer = report.check(check.name, solver);
    if (check.obligation)
      proved &= answer == z3::unsat;
    if (check.abstractsNext) {
      skipNext = answer == z3::unsat; // No model with the abstraction: none without it.
      continue;
    }
    if (answer == z3::sat && !check.replay.empty())
      counterexample(solver);
  }

  RuleResult result;
  bool searchClosed = true;
  for (const CheckRow &row : report.rows)
    if (row.name.rfind("search.", 0) == 0 && row.answer == z3::unknown)
      searchClosed = false;
  if (found && confirmed && !proved) {
    result.verdict = Verdict::Refuted;
    result.note = "counterexample found and replayed";
  } else if (found) {
    result.note = proved ? "INTERNAL: obligations hold, yet the search has a model"
                         : "a model of the search did not replay";
  } else if (proved && searchClosed) {
    result.verdict = Verdict::Verified;
    result.note = rule.narrowWidth != 0 && w <= rule.narrowWidth ? rule.verifiedNoteNarrow : rule.verifiedNote;
  } else {
    result.note = "an obligation is not proved and the search found no counterexample";
  }
  result.rows = report.rows;
  result.totalMilliseconds = report.totalMilliseconds;
  return result;
}

static RuleResult run(const RewriteRule &rule, const Options &options, std::ostream &os) {
  RuleResult result = runRule(rule, options, os);
  os << "verdict: " << verdictName(result.verdict) << " (" << result.note << ")\n";
  os << "z3 time: " << std::fixed << std::setprecision(1) << result.totalMilliseconds
     << " ms over " << result.rows.size() << " queries\n";
  return result;
}

// ---------------------------------------------------------------------------
// The command line, against the table.
// ---------------------------------------------------------------------------

/// The rule of --rule and --form, or null with the reason.
static const RewriteRule *selected(const std::vector<RewriteRule> &table, const Options &options,
                                   std::string &why) {
  const RewriteRule *chosen = nullptr;
  bool knownRule = false;
  for (const RewriteRule &rule : table) {
    if (rule.rule != options.rule)
      continue;
    knownRule = true;
    if (rule.form == options.form)
      chosen = &rule;
  }
  if (!knownRule) {
    why = "unknown rule '" + options.rule + "'";
    return nullptr;
  }
  if (!chosen) {
    why = "unknown form of " + options.rule + " '" + options.form + "'";
    return nullptr;
  }
  for (const std::string &dropped : options.dropped) {
    bool has = false;
    for (const Guard &guard : chosen->guards)
      has = has || guard.name == dropped;
    if (!has) {
      why = chosen->guards.empty() ? options.rule + " has no guard to drop"
                                   : "unknown guard of " + options.rule + " '" + dropped + "'";
      return nullptr;
    }
  }
  if (options.element != "int32" && options.element != "fp32") {
    why = "unknown element '" + options.element + "'";
    return nullptr;
  }
  if (options.width < 4 || options.width > 64) {
    why = "--width must be within 4..64";
    return nullptr;
  }
  if (options.bound < 1 || options.bound > 8) {
    why = "--bound must be within 1..8";
    return nullptr;
  }
  return chosen;
}

/// --summary: the rules of the table and the controls of each (a guard left out, an element
/// the rule is not stated for). A list of experiments; what a rule is comes from the table.
struct SummaryCase {
  const char *label;
  const char *id;
  std::initializer_list<const char *> dropped;
  const char *element;
};

static int summary(const Options &base) {
  static const SummaryCase cases[] = {
      {"gather pull, guard bounds+injective", "gather.pull", {}, "int32"},
      {"gather pull, injective dropped", "gather.pull", {"injective"}, "int32"},
      {"gather pull, bounds dropped", "gather.pull", {"bounds"}, "int32"},
      {"gather push, guard bounds+injective", "gather.push", {}, "int32"},
      {"gather push, injective dropped", "gather.push", {"injective"}, "int32"},
      {"gather push, bounds dropped", "gather.push", {"bounds"}, "int32"},
      {"tail-split, guard K>=0, T>0", "tail-split", {}, "int32"},
      {"tail-split, K>=0 dropped", "tail-split", {"k-nonneg"}, "int32"},
      {"tail-split, T>0 dropped", "tail-split", {"t-positive"}, "int32"},
      {"tail-split, both dropped", "tail-split", {"k-nonneg", "t-positive"}, "int32"},
      {"reassoc laws, int32", "reassoc.laws", {}, "int32"},
      {"reassoc laws, fp32", "reassoc.laws", {}, "fp32"},
      {"reassoc pipe2, int32", "reassoc.pipe2", {}, "int32"},
      {"reassoc pipe2, fp32", "reassoc.pipe2", {}, "fp32"},
      {"reassoc tree4, int32", "reassoc.tree4", {}, "int32"},
      {"reassoc tree4, fp32", "reassoc.tree4", {}, "fp32"},
      {"reassoc tree8, int32", "reassoc.tree8", {}, "int32"},
      {"reassoc tree8, fp32", "reassoc.tree8", {}, "fp32"},
      {"dynamic-bounds signed, guard E>=U, U>=1", "dynamic-bounds.signed", {}, "int32"},
      {"dynamic-bounds signed, U>=1 dropped", "dynamic-bounds.signed", {"upper-positive"}, "int32"},
      {"dynamic-bounds signed, E>=U dropped", "dynamic-bounds.signed", {"extent-covers"}, "int32"},
      {"dynamic-bounds unsigned, guard E>=U, U>=1", "dynamic-bounds.unsigned", {}, "int32"},
      {"dynamic-bounds unsigned, E>=U dropped", "dynamic-bounds.unsigned", {"extent-covers"}, "int32"},
  };
  std::cout << std::left << std::setw(44) << "rule and guard" << std::setw(14) << "verdict"
            << std::setw(8) << "UNSAT" << std::setw(6) << "SAT" << std::setw(9) << "UNKNOWN"
            << std::right << std::setw(12) << "z3 ms" << "\n";
  bool inconclusive = false;
  for (const SummaryCase &entry : cases) {
    const RewriteRule *rule = gemm_rules::findRule(entry.id);
    if (!rule) {
      std::cerr << "gemm-rule-verifier: --summary: the table has no rule '" << entry.id << "'\n";
      return 2;
    }
    Options options = base;
    options.rule = rule->rule;
    options.form = rule->form;
    options.element = entry.element;
    options.dropped.clear();
    for (const char *guard : entry.dropped)
      options.dropped.insert(guard);
    std::ostringstream discard;
    RuleResult result = run(*rule, options, discard);
    unsigned unsat = 0, sat = 0, unknown = 0;
    for (const CheckRow &row : result.rows)
      ++(row.answer == z3::unsat ? unsat : row.answer == z3::sat ? sat : unknown);
    inconclusive |= result.verdict == Verdict::Inconclusive;
    std::cout << std::left << std::setw(44) << entry.label << std::setw(14)
              << verdictName(result.verdict) << std::setw(8) << unsat << std::setw(6) << sat
              << std::setw(9) << unknown << std::right << std::fixed << std::setprecision(1)
              << std::setw(12) << result.totalMilliseconds << "\n";
  }
  return inconclusive ? 2 : 0;
}

static int listRules() {
  const std::vector<RewriteRule> &table = gemm_rules::ruleTable();
  std::cout << "rule table " << gemm_rules::tableDigest(table) << ": " << table.size() << " rules\n";
  for (const RewriteRule &rule : table) {
    std::cout << rule.id << "\n  pattern : " << rule.pattern.summary << "\n  features:";
    for (gemm_rules::Feature feature : rule.pattern.features)
      std::cout << " " << gemm_rules::featureName(feature);
    if (rule.pattern.features.empty())
      std::cout << " (none: no nest is matched against this rule)";
    std::cout << "\n  guards  :";
    for (const Guard &guard : rule.guards)
      std::cout << " " << guard.name << (guard.optional ? "(optional)" : "");
    if (rule.guards.empty())
      std::cout << " (none)";
    std::cout << "\n  checks  : " << rule.checks.size() << "\n  action  : " << gemm_rules::actionName(rule.action.kind);
    if (!rule.action.claim.empty())
      std::cout << " -> " << rule.action.claim;
    std::cout << "\n  verified at: element";
    for (Element element : rule.elements)
      std::cout << " " << gemm_rules::elementName(element);
    std::cout << "; index width";
    for (unsigned width : rule.widths)
      std::cout << " " << width;
    std::cout << "\n";
  }
  return 0;
}

/// --verify-all-rules. `removals` are "ID:GUARD" pairs taken out of a copy of the table.
static int verifyAll(const Options &base, const std::string &certificate, const std::vector<std::string> &removals) {
  std::vector<RewriteRule> table = gemm_rules::ruleTable();
  for (const std::string &removal : removals) {
    const size_t colon = removal.rfind(':');
    const std::string id = removal.substr(0, colon), name = colon == std::string::npos ? "" : removal.substr(colon + 1);
    bool removed = false;
    for (RewriteRule &rule : table)
      if (rule.id == id)
        for (size_t n = 0; n < rule.guards.size(); ++n)
          if (rule.guards[n].name == name) {
            rule.guards.erase(rule.guards.begin() + n);
            removed = true;
            break;
          }
    if (!removed) {
      std::cerr << "gemm-rule-verifier: --remove-guard: the table has no guard '" << removal << "'\n";
      return 2;
    }
  }
  // A certificate of an earlier run is not left behind a run that fails.
  if (!certificate.empty())
    std::remove(certificate.c_str());

  const std::string digest = gemm_rules::tableDigest(table);
  std::cout << "rule table " << digest << ": " << table.size() << " rules"
            << (removals.empty() ? "" : " (a copy with a guard removed)") << "\n";
  struct Verified {
    std::string id;
    const char *element;
    unsigned width;
    size_t queries;
  };
  std::vector<Verified> verified;
  unsigned refuted = 0, inconclusive = 0;
  double total = 0;
  for (const RewriteRule &rule : table)
    for (Element element : rule.elements)
      for (unsigned width : rule.widths) {
        Options options = base;
        options.rule = rule.rule;
        options.form = rule.form;
        options.element = gemm_rules::elementName(element);
        options.width = width;
        // The rule as the fast path may state it: without the guards its checks do not need.
        options.dropped.clear();
        for (const Guard &guard : rule.guards)
          if (guard.optional)
            options.dropped.insert(guard.name);
        std::ostringstream detail;
        RuleResult result = run(rule, options, detail);
        total += result.totalMilliseconds;
        std::cout << std::left << std::setw(26) << rule.id << std::setw(7) << options.element << " width "
                  << std::setw(3) << width << " " << std::setw(13) << verdictName(result.verdict) << std::right
                  << std::setw(3) << result.rows.size() << " queries " << std::fixed << std::setprecision(1)
                  << std::setw(9) << result.totalMilliseconds << " ms\n";
        if (result.verdict == Verdict::Verified) {
          verified.push_back({rule.id, gemm_rules::elementName(element), width, result.rows.size()});
          continue;
        }
        ++(result.verdict == Verdict::Refuted ? refuted : inconclusive);
        std::cout << detail.str();
      }
  if (refuted != 0 || inconclusive != 0) {
    std::cout << "rule table " << digest << ": NOT VERIFIED: " << refuted << " refuted, " << inconclusive
              << " inconclusive, " << verified.size() << " verified\n";
    std::cerr << "gemm-rule-verifier: the rule table is not verified (" << refuted << " refuted, " << inconclusive
              << " inconclusive)" << (certificate.empty() ? "" : "; no certificate is written") << "\n";
    return refuted != 0 ? 1 : 2;
  }
  std::cout << "rule table " << digest << ": VERIFIED: " << verified.size() << " instances of " << table.size()
            << " rules, " << std::fixed << std::setprecision(1) << total << " ms of Z3\n";
  if (certificate.empty())
    return 0;
  std::ofstream out(certificate);
  out << "// Written by `gemm-rule-verifier --verify-all-rules --certificate` during the build; not to be\n"
         "// edited. Every line below is a rule of the table of GemmOpt/RewriteRuleSpec.h, with its\n"
         "// guards that are not optional, that this run found VERIFIED at that element and index width:\n"
         "// each of its proof obligations UNSAT and no model of its searches. The digest is of the table\n"
         "// that was checked.\n"
      << "GEMM_RULE_TABLE_DIGEST(\"" << digest << "\")\n"
      << "GEMM_RULE_TABLE_SOLVER(\"Z3 " << Z3_get_full_version() << "\")\n";
  for (const Verified &one : verified)
    out << "GEMM_VERIFIED_RULE(\"" << one.id << "\", \"" << one.element << "\", " << one.width << ", "
        << one.queries << ")\n";
  out.close();
  if (!out) {
    std::cerr << "gemm-rule-verifier: cannot write " << certificate << "\n";
    std::remove(certificate.c_str());
    return 2;
  }
  std::cout << "certificate: " << certificate << "\n";
  return 0;
}

int main(int argc, char **argv) {
  Options options;
  bool wantSummary = false, wantList = false, wantAll = false;
  std::string certificate;
  std::vector<std::string> removals;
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
    else if (argument == "--list-rules")
      wantList = true;
    else if (argument == "--verify-all-rules")
      wantAll = true;
    else if (argument == "--certificate")
      certificate = value();
    else if (argument == "--remove-guard")
      removals.push_back(value());
    else {
      std::cerr << "gemm-rule-verifier: unknown argument '" << argument << "'\n";
      return 2;
    }
  }
  try {
    if (!wantAll && (!certificate.empty() || !removals.empty())) {
      std::cerr << "gemm-rule-verifier: --certificate and --remove-guard go with --verify-all-rules\n";
      return 2;
    }
    if (wantAll)
      return verifyAll(options, certificate, removals);
    if (wantList)
      return listRules();
    if (wantSummary)
      return summary(options);
    std::string why;
    const RewriteRule *rule = selected(gemm_rules::ruleTable(), options, why);
    if (!rule) {
      std::cerr << "gemm-rule-verifier: " << why << "\n";
      return 2;
    }
    RuleResult result = run(*rule, options, std::cout);
    if (maxMilliseconds >= 0 && result.totalMilliseconds > maxMilliseconds) {
      std::cout << "time budget exceeded: " << result.totalMilliseconds << " ms > "
                << maxMilliseconds << " ms\n";
      return 3;
    }
    return result.verdict == Verdict::Verified ? 0 : result.verdict == Verdict::Refuted ? 1 : 2;
  } catch (const z3::exception &error) {
    std::cerr << "gemm-rule-verifier: Z3: " << error.msg() << "\n";
    return 2;
  } catch (const std::logic_error &error) {
    std::cerr << "gemm-rule-verifier: " << error.what() << "\n";
    return 2;
  }
}
