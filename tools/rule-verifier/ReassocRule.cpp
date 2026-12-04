// Rule 3: the order of accumulation.
//
//   original P       acc = 0;  for k < K:  acc = acc + x[k]            (one adder, in order)
//
//   rewritten Q      pipe2   two lanes, as a pipelined adder of latency 2 runs them:
//                              p[k % 2] = p[k % 2] + x[k];   result p[0] + p[1]
//                    tree4   a balanced adder tree over 4 terms: (x0 + x1) + (x2 + x3)
//                    tree8   the same over 8
//                    laws    the two laws every reordering is made of:
//                              (a + b) + c = a + (b + c)   and   a + b = b + a
//
// x[k] stands for the product A[i][k] * B[k][j] of a systolic cell; it is a free symbol, so
// the result holds of any terms.
//
// Elements.  int32   32-bit vectors, + is bvadd (wraps, as arith.addi).
//            fp32    IEEE 754 binary32 in Z3's floating-point theory, + is fp.add with
//                    round-to-nearest-even. Two results differ when they are not fp.eq.
//                    The inputs and both results are required to be finite, so a model is a
//                    difference of rounding and not a NaN or an infinity (NaN is not fp.eq
//                    to itself, which would make every query trivially SAT).
//
// There is no guard: the rule is unconditional over int32, and over fp32 no condition on
// the dimensions repairs it.
//
// Proof (int32).
//   pipe2   Coupling: acc = p[0] + p[1]. It holds at the start (pipe.init) and a step into
//           either lane preserves it (pipe.step(lane0), pipe.step(lane1)); the result of Q
//           is p[0] + p[1]. By induction on K the results are equal for every K, whichever
//           lane each k goes to.
//   tree4, tree8, laws   Closed terms: the query is the whole claim.
// A tree over any other number of terms follows from the two laws by the generalised
// associative law; that step is not checked by Z3.
//
// Over fp32 a failed pipe.step is not by itself a counterexample (the coupling it starts
// from need not be reachable), so, as for the other rules, only the search over whole runs
// refutes, and its models are replayed with the float of the host.

#include "RuleVerifier.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ostream>

using namespace rule_verifier;

namespace {

// ---- The concrete adders, for the replay. Nothing in this part uses Z3. ----
// `volatile` keeps each sum a rounded binary32 (or a wrapped 32-bit) value in memory.

template <typename T> T sum(T a, T b) {
  volatile T result = a + b;
  return result;
}
template <typename T> T chain(const std::vector<T> &x) {
  T acc = 0;
  for (T value : x)
    acc = sum(acc, value);
  return acc;
}
template <typename T> T pipe2(const std::vector<T> &x) {
  T lane[2] = {0, 0};
  for (size_t k = 0; k < x.size(); ++k)
    lane[k % 2] = sum(lane[k % 2], x[k]);
  return sum(lane[0], lane[1]);
}
template <typename T> T tree(std::vector<T> x) {
  while (x.size() > 1) {
    std::vector<T> next;
    for (size_t n = 0; n + 1 < x.size(); n += 2)
      next.push_back(sum(x[n], x[n + 1]));
    x = next;
  }
  return x[0];
}

std::string show(uint32_t value) { return std::to_string(value); }
std::string show(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  char text[64];
  std::snprintf(text, sizeof text, "%.9g (0x%08x)", value, bits);
  return text;
}

/// What a model is replayed as.
enum class Shape { Associate, Commute, Pipe, Tree };

template <typename T> bool replay(Shape shape, const std::vector<T> &x, std::ostream &os) {
  T original{}, rewritten{};
  switch (shape) {
  case Shape::Associate:
    original = sum(sum(x[0], x[1]), x[2]);
    rewritten = sum(x[0], sum(x[1], x[2]));
    break;
  case Shape::Commute:
    original = sum(x[0], x[1]);
    rewritten = sum(x[1], x[0]);
    break;
  case Shape::Pipe:
    original = chain(x);
    rewritten = pipe2(x);
    break;
  case Shape::Tree:
    original = chain(x);
    rewritten = tree(x);
    break;
  }
  os << "  counterexample x = [";
  for (size_t n = 0; n < x.size(); ++n)
    os << (n ? ", " : "") << show(x[n]);
  os << "]\n  replay original : " << show(original) << "\n  replay rewritten: "
     << show(rewritten) << "\n";
  bool differ = original != rewritten;
  os << "  replay: " << (differ ? "CONFIRMED" : "NOT CONFIRMED") << "\n";
  return differ;
}

} // namespace

RuleResult rule_verifier::runReassoc(const Options &options, std::ostream &os) {
  const bool floating = options.element == "fp32";
  const std::string &form = options.form;

  os << "rule: reassoc (" << form << ")\n"
     << "  original : acc = 0; for k < K: acc = acc + x[k]\n"
     << "  rewritten: "
     << (form == "pipe2"   ? "p[k % 2] = p[k % 2] + x[k]; result p[0] + p[1]"
         : form == "tree4" ? "(x0 + x1) + (x2 + x3)"
         : form == "tree8" ? "((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))"
                           : "(a + b) + c -> a + (b + c);  a + b -> b + a")
     << "\n  guard    : (none)\n"
     << "  element " << (floating ? "fp32 (IEEE binary32, round to nearest even)"
                                  : "int32 (wrapping)")
     << "\n";

  z3::context c;
  c.set_rounding_mode(z3::RNE);
  Report report(os, options);
  z3::sort element = floating ? c.fpa_sort(8, 24) : c.bv_sort(32);
  z3::expr zero = floating ? c.fpa_val(0.0f) : c.bv_val(0, 32);
  auto fresh = [&](const std::string &name) { return c.constant(name.c_str(), element); };
  auto finite = [&](const z3::expr &value) {
    return floating ? !value.mk_is_nan() && !value.mk_is_inf() : c.bool_val(true);
  };
  // "The two results differ", and both are results one would compare.
  auto differ = [&](const z3::expr &a, const z3::expr &b) {
    return floating ? finite(a) && finite(b) && !z3::fp_eq(a, b) : a != b;
  };
  auto chainOf = [&](const std::vector<z3::expr> &x) {
    z3::expr acc = zero;
    for (const z3::expr &value : x)
      acc = acc + value;
    return acc;
  };
  auto treeOf = [&](std::vector<z3::expr> x) {
    while (x.size() > 1) {
      std::vector<z3::expr> next;
      for (size_t n = 0; n + 1 < x.size(); n += 2)
        next.push_back(x[n] + x[n + 1]);
      x = next;
    }
    return x[0];
  };
  auto pipeOf = [&](const std::vector<z3::expr> &x) {
    z3::expr lane[2] = {zero, zero};
    for (size_t k = 0; k < x.size(); ++k)
      lane[k % 2] = lane[k % 2] + x[k];
    return lane[0] + lane[1];
  };
  auto terms = [&](unsigned count) {
    std::vector<z3::expr> x;
    for (unsigned n = 0; n < count; ++n)
      x.push_back(fresh("x" + std::to_string(n)));
    return x;
  };

  bool proved = true, found = false, confirmed = true;
  // A query over whole runs: UNSAT is the claim, a model is replayed.
  auto whole = [&](const std::string &name, Shape shape, const std::vector<z3::expr> &x,
                   const z3::expr &original, const z3::expr &rewritten, bool obligation) {
    z3::solver solver = report.solver(c);
    for (const z3::expr &value : x)
      solver.add(finite(value));
    solver.add(differ(original, rewritten));
    z3::check_result answer = report.check(name, solver);
    if (obligation)
      proved &= answer == z3::unsat;
    if (answer != z3::sat)
      return;
    z3::model model = solver.get_model();
    found = true;
    if (floating) {
      std::vector<float> values;
      for (const z3::expr &value : x) {
        uint32_t bits = static_cast<uint32_t>(valueOf(model, value.mk_to_ieee_bv()));
        float number;
        std::memcpy(&number, &bits, sizeof number);
        values.push_back(number);
      }
      confirmed &= replay(shape, values, os);
    } else {
      std::vector<uint32_t> values;
      for (const z3::expr &value : x)
        values.push_back(static_cast<uint32_t>(valueOf(model, value)));
      confirmed &= replay(shape, values, os);
    }
  };

  if (form == "pipe2") {
    os << "proof obligations (UNSAT = holds)\n";
    z3::expr p0 = fresh("p0"), p1 = fresh("p1"), x = fresh("x");
    auto step = [&](const std::string &name, const z3::expr &before, const z3::expr &after) {
      z3::solver solver = report.solver(c);
      solver.add(finite(p0) && finite(p1) && finite(x));
      solver.add(differ(before, after));
      proved &= report.check(name, solver) == z3::unsat;
    };
    step("pipe.init", zero, zero + zero);
    step("pipe.step(lane0)", (p0 + p1) + x, (p0 + x) + p1);
    step("pipe.step(lane1)", (p0 + p1) + x, p0 + (p1 + x));
    unsigned count = options.bound < 3 ? 3 : options.bound;
    os << "search (K = " << count << ", both adders unrolled; SAT = counterexample)\n";
    std::vector<z3::expr> x3 = terms(count);
    whole("search.result-differs", Shape::Pipe, x3, chainOf(x3), pipeOf(x3), false);
  } else if (form == "tree4" || form == "tree8") {
    os << "proof obligations (UNSAT = holds; closed terms, so a model is a counterexample)\n";
    std::vector<z3::expr> x = terms(form == "tree4" ? 4 : 8);
    whole("tree.result-differs", Shape::Tree, x, chainOf(x), treeOf(x), true);
  } else {
    os << "proof obligations (UNSAT = holds; closed terms, so a model is a counterexample)\n";
    std::vector<z3::expr> x = terms(3);
    whole("law.associative", Shape::Associate, x, (x[0] + x[1]) + x[2], x[0] + (x[1] + x[2]),
          true);
    std::vector<z3::expr> pair(x.begin(), x.begin() + 2);
    whole("law.commutative", Shape::Commute, pair, x[0] + x[1], x[1] + x[0], true);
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
                         : "a model did not replay";
  } else if (proved && searchClosed) {
    result.verdict = Verdict::Verified;
    result.note = "every obligation UNSAT";
  } else {
    result.note = "an obligation is not proved and no counterexample was found";
  }
  result.rows = report.rows;
  result.totalMilliseconds = report.totalMilliseconds;
  return result;
}
