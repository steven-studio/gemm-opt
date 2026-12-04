// Rule 2: the padding-free tail split of a loop over a dynamic dimension.
//
//   original P       for (k = 0; k < K; ++k)  body(k)
//
//   rewritten Q      Kmain = K - K % T                     // the aligned part, no padding
//                    for (kb = 0; kb < Kmain; kb += T)     // main blocks of T
//                      for (t = 0; t < T; ++t)  body(kb + t)
//                    for (k = Kmain; k < K; ++k)  body(k)  // the tail, fewer than T
//
// K and T are symbolic signed bit-vectors of the index width; <, % and the overflow
// conditions are the signed ones (% is bvsrem: truncated, the sign of the dividend, as
// arith.remsi). Signed overflow and division by zero are undefined, as in C and as the
// poison/undefined results of arith: a nest that reaches one has no meaning to preserve.
// body is opaque: the two nests are equivalent when they run the same body indices in the
// same order, which is what the obligations establish (so the result holds of any body).
//
// Guards.  k-nonneg     K >= 0
//          t-positive   T > 0
//
// Proof. Q is in one of two places when it runs a body: the main nest at (kb, t), or the
// tail at k. P's counter is coupled to it: kb + t in the main nest, k in the tail.
//   split.defined   Kmain is computed without undefined behaviour.
//   split.entry     Q's first step is P's: either Q enters the main nest and runs body(0)
//                   (so 0 < T and 0 < K), or it starts the tail at 0, or both nests are
//                   empty.
//   main.step       (How it is discharged depends on the width: see the code.)
//                   At (kb, t) with the invariant
//                     0 <= kb < Kmain,  kb % T = 0,  0 <= t < T
//                   body(kb + t) is in P's range (kb + t < K, no overflow), and Q's next
//                   place has the counter kb + t + 1: (kb, t + 1) if t + 1 < T, else
//                   (kb + T, 0) with the invariant again if kb + T < Kmain, else the tail
//                   starting at exactly Kmain = kb + t + 1.
//   tail.step       The tail is P's loop from the coupled counter: the same test, the same
//                   body, and an increment that does not overflow.
// By induction on the number of bodies run, Q runs body(0), body(1), ... as P does, and
// stops when P stops.

#include "RuleVerifier.h"

#include <cstdint>
#include <ostream>

using namespace rule_verifier;

namespace {

// ---- The concrete nests, for the replay. Nothing in this part uses Z3. ----
// Integers of `width` bits are carried in int64_t and every result is range-checked, so
// an overflow is seen and not performed.

struct Outcome {
  bool confirmed = false;
  std::string what;
};

Outcome replay(int64_t K, int64_t T, unsigned width) {
  const int64_t lowest = -(int64_t(1) << (width - 1)), highest = (int64_t(1) << (width - 1)) - 1;
  auto fits = [&](int64_t value) { return value >= lowest && value <= highest; };
  const uint64_t stepLimit = uint64_t(1) << 34;
  const int64_t originalCount = K > 0 ? K : 0; // P runs body(0), ..., body(K - 1)

  Outcome outcome;
  auto differ = [&](const std::string &what) {
    outcome.confirmed = true;
    outcome.what = what;
    return outcome;
  };
  if (T == 0)
    return differ("rewritten: K % T divides by zero; original runs " +
                  std::to_string(originalCount) + " bodies");
  if (K == lowest && T == -1)
    return differ("rewritten: K % T overflows (K is the least integer, T = -1)");
  int64_t Kmain = K - K % T;
  if (!fits(Kmain))
    return differ("rewritten: K - K % T overflows");

  int64_t next = 0; // the body index P runs next
  uint64_t steps = 0;
  auto body = [&](int64_t index) {
    if (index == next && next < originalCount) {
      ++next;
      return true;
    }
    return false;
  };
  for (int64_t kb = 0; kb < Kmain;) {
    for (int64_t t = 0; t < T; ++t)
      if (!body(kb + t))
        return differ("rewritten runs body(" + std::to_string(kb + t) + ") where original " +
                      (next < originalCount ? "runs body(" + std::to_string(next) + ")"
                                            : std::string("has stopped")));
    if (!fits(kb + T))
      return differ("rewritten: kb += T overflows at kb = " + std::to_string(kb) + " after " +
                    std::to_string(next) + " bodies; original runs " +
                    std::to_string(originalCount));
    kb += T;
    if (++steps > stepLimit) {
      outcome.what = "step limit reached";
      return outcome;
    }
  }
  for (int64_t k = Kmain; k < K; ++k)
    if (!body(k))
      return differ("rewritten runs body(" + std::to_string(k) + ") where original " +
                    (next < originalCount ? "runs body(" + std::to_string(next) + ")"
                                          : std::string("has stopped")));
  if (next != originalCount)
    return differ("rewritten stops after " + std::to_string(next) + " bodies; original runs " +
                  std::to_string(originalCount));
  outcome.what = "both run body(0.." + std::to_string(originalCount) + ") in order";
  return outcome;
}

int64_t signedValue(const z3::model &model, const z3::expr &term, unsigned width) {
  uint64_t raw = valueOf(model, term);
  if (width < 64 && (raw >> (width - 1)) & 1)
    raw |= ~uint64_t(0) << width;
  return static_cast<int64_t>(raw);
}

} // namespace

RuleResult rule_verifier::runTailSplit(const Options &options, std::ostream &os) {
  const bool keepNonneg = !options.dropped.count("k-nonneg");
  const bool keepPositive = !options.dropped.count("t-positive");
  const unsigned w = options.width;

  os << "rule: tail-split\n"
     << "  original : for (k = 0; k < K; ++k) body(k)\n"
     << "  rewritten: Kmain = K - K % T;\n"
     << "             for (kb = 0; kb < Kmain; kb += T) for (t = 0; t < T; ++t) body(kb + t);\n"
     << "             for (k = Kmain; k < K; ++k) body(k)\n"
     << "  guard    :" << (keepNonneg ? " K >= 0" : "") << (keepPositive ? " T > 0" : "")
     << (!keepNonneg && !keepPositive ? " (none)" : "") << "\n"
     << "  index width " << w << ", signed; overflow and division by zero are undefined\n";

  z3::context c;
  Report report(os, options);
  z3::expr K = c.bv_const("K", w), T = c.bv_const("T", w);
  z3::expr zero = c.bv_val(0, w), one = c.bv_val(1, w);
  z3::expr lowest = c.bv_val(uint64_t(1) << (w - 1), w);
  auto addFits = [&](const z3::expr &a, const z3::expr &b) {
    return z3::bvadd_no_overflow(a, b, true) && z3::bvadd_no_underflow(a, b);
  };

  z3::expr guard = c.bool_val(true);
  if (keepNonneg)
    guard = guard && K >= zero;
  if (keepPositive)
    guard = guard && T > zero;

  z3::expr dividesByZero = T == zero;
  z3::expr remainderOverflows = K == lowest && T == c.bv_val(-1, w);
  z3::expr remainder = z3::srem(K, T);
  z3::expr Kmain = K - remainder;
  z3::expr subtractionOverflows =
      !(z3::bvsub_no_overflow(K, remainder) && z3::bvsub_no_underflow(K, remainder, true));
  z3::expr defined = !dividesByZero && !remainderOverflows && !subtractionOverflows;

  // Q's first step agrees with P's.
  z3::expr entersMain = zero < Kmain;
  z3::expr entryAgrees = z3::ite(entersMain, zero < T && zero < K,
                                 Kmain == zero || (!(Kmain < K) && !(zero < K)));

  os << "proof obligations (UNSAT = holds)\n";
  bool proved = true;
  auto prove = [&](const std::string &name, const z3::expr &negated) {
    z3::solver solver = report.solver(c);
    solver.add(guard && negated);
    proved &= report.check(name, solver) == z3::unsat;
  };
  prove("split.defined", !defined);
  prove("split.entry", defined && !entryAgrees);
  // main.step is about divisibility (stepping by T from 0 lands exactly on Kmain), which in
  // bit-vectors is a divider and a multiplier for the SAT solver. Measured on Z3 4.13.3:
  // UNSAT in 0.2 s at 8 bits, about 3 s at 12, no answer in 60 s at 16 or 32. So:
  //   up to 12 bits    main.step is a bit-vector query like the others, and so is
  //                    division.model, which says that K % T has the integer
  //                    characterisation used below;
  //   at any width     main.step(int) is the same obligation over the mathematical integers
  //                    confined to the range of the width, where Z3's nonlinear arithmetic
  //                    proves it at once. There K % T is r with K = Q * T + r, |r| < |T| and
  //                    the sign of K: the definition of bvsrem (SMT-LIB, logic QF_BV:
  //                    bvurem of the absolute values, negated when the dividend is
  //                    negative; https://smt-lib.org/logics-all.shtml).
  // Past 12 bits the step therefore rests on that definition and not on a bit-vector query.
  const bool bitVectorStep = w <= 12;
  if (bitVectorStep) {
    z3::expr kb = c.bv_const("kb", w), t = c.bv_const("t", w);
    auto invariant = [&](const z3::expr &block, const z3::expr &offset) {
      return zero <= block && block < Kmain && z3::srem(block, T) == zero && zero <= offset &&
             offset < T;
    };
    z3::expr index = kb + t, nextBlock = kb + T;
    z3::expr bodyInRange = addFits(kb, t) && index < K;
    z3::expr successor =
        z3::ite(t + one < T, invariant(kb, t + one),
                addFits(kb, T) && nextBlock == index + one &&
                    z3::ite(nextBlock < Kmain, invariant(nextBlock, zero), nextBlock == Kmain));
    prove("main.step", defined && invariant(kb, t) && !(bodyInRange && successor));

    z3::expr quotient = K / T; // bvsdiv
    z3::expr product = quotient * T;
    z3::expr exact = z3::bvmul_no_overflow(quotient, T, true) &&
                     z3::bvmul_no_underflow(quotient, T) && addFits(product, remainder) &&
                     K == product + remainder;
    z3::expr below = z3::ite(K >= zero,
                             zero <= remainder && z3::ite(T > zero, remainder < T, T < -remainder),
                             remainder <= zero && z3::ite(T > zero, -T < remainder, T < remainder));
    prove("division.model", defined && !(exact && below));
  }
  { // The same step over the integers of the width's range.
    z3::expr Ki = c.int_const("K"), Ti = c.int_const("T"), kb = c.int_const("kb");
    z3::expr t = c.int_const("t"), q = c.int_const("q"), Q = c.int_const("Q"), r = c.int_const("r");
    z3::expr low = c.int_val(-(int64_t(1) << (w - 1))), high = c.int_val((int64_t(1) << (w - 1)) - 1);
    auto inRange = [&](const z3::expr &value) { return low <= value && value <= high; };
    z3::expr magnitude = z3::ite(Ti >= 0, Ti, -Ti);
    z3::expr KmainInt = Ki - r;
    z3::solver solver = report.solver(c);
    solver.add(inRange(Ki) && inRange(Ti) && inRange(kb) && inRange(t));
    if (keepNonneg)
      solver.add(Ki >= 0);
    if (keepPositive)
      solver.add(Ti > 0);
    solver.add(Ti != 0 && !(Ki == low && Ti == -1) && inRange(KmainInt)); // defined
    solver.add(Ki == Q * Ti + r &&
               z3::ite(Ki >= 0, 0 <= r && r < magnitude, -magnitude < r && r <= 0));
    solver.add(0 <= kb && kb < KmainInt && kb == q * Ti && 0 <= t && t < Ti); // the invariant
    z3::expr nextBlock = kb + Ti;
    z3::expr successor =
        z3::ite(t + 1 < Ti, c.bool_val(true), // (kb, t + 1): the invariant, at sight
                inRange(nextBlock) && nextBlock == kb + t + 1 &&
                    z3::ite(nextBlock < KmainInt, 0 <= nextBlock && nextBlock == (q + 1) * Ti,
                            nextBlock == KmainInt));
    solver.add(!(inRange(kb + t) && kb + t < Ki && successor));
    proved &= report.check("main.step(int)", solver) == z3::unsat;
  }
  {
    z3::expr k = c.bv_const("k", w);
    prove("tail.step", k < K && !addFits(k, one));
  }

  // ---- The search. Its queries are over the inputs (K, T) alone, so a model is a pair on
  // which Q, started from its first statement, goes wrong. ----
  os << "search (over the inputs K, T; SAT = counterexample)\n";
  bool found = false, confirmed = true;
  z3::expr sixteen = c.bv_val(16, w);
  z3::expr small = -sixteen <= K && K <= sixteen && -sixteen <= T && T <= sixteen;
  auto search = [&](const std::string &name, const z3::expr &wrong) {
    // A small pair first, for a readable counterexample; then any pair.
    for (int any = 0; any < 2; ++any) {
      z3::solver solver = report.solver(c);
      solver.add(guard && wrong);
      if (!any)
        solver.add(small);
      if (report.check(name + (any ? "" : "(small)"), solver) != z3::sat)
        continue;
      z3::model model = solver.get_model();
      int64_t k = signedValue(model, K, w), t = signedValue(model, T, w);
      Outcome outcome = replay(k, t, w);
      os << "  counterexample K = " << k << "  T = " << t << "\n"
         << "  replay: " << outcome.what << "\n"
         << "  replay: " << (outcome.confirmed ? "CONFIRMED" : "NOT CONFIRMED") << "\n";
      found = true;
      confirmed &= outcome.confirmed;
      return;
    }
  };
  search("search.divide-by-zero", dividesByZero);
  search("search.signed-overflow", !dividesByZero && (remainderOverflows || subtractionOverflows));
  search("search.wrong-iterations", defined && !entryAgrees);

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
    result.note = bitVectorStep
                      ? "every obligation UNSAT; no input goes wrong at entry"
                      : "every obligation UNSAT, main.step over the integers; no input goes "
                        "wrong at entry";
  } else {
    result.note = "an obligation is not proved and the search found no counterexample";
  }
  result.rows = report.rows;
  result.totalMilliseconds = report.totalMilliseconds;
  return result;
}
