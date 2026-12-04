// Rule 1: the non-affine gather.
//
//   original P       for i < M, j < N, k < K:   C[i][j] += A[i][k] * B[f(k)][j]
//
//   rewritten Q      a gather of the rows f(0), ..., f(K-1) of B into a contiguous Bg,
//                    then a standard GEMM:      C[i][j] += A[i][k] * Bg[k][j]
//
// f is an uninterpreted function, M, N, K and R (the row count of B) are symbolic
// bit-vectors, A and B are uninterpreted. Elements are 32-bit and wrap (arith.addi/muli).
// The output cell (i, j) is symbolic, so one cell stands for all of them; the gather of
// column j touches column j only.
//
// The gather is materialised in one of two ways.
//
//   pull   for k < K:  Bg[k][j] = B[f(k)][j]
//          Each store goes to its own slot k. Nothing is ever overwritten.
//
//   push   The rows of B are read once, in storage order, and each is sent to its slot.
//          That needs the inverse of f, which is built by storing through f:
//            stage 0   for k < K:  valid[f(k)] = true;  slot[f(k)] = k
//            stage 1   for r < R:  if valid[r]:  Bg[slot[r]][j] = B[r][j]
//          Two k with the same f(k) store to the same slot[.] cell: the second overwrites
//          the first (run in parallel over k, they race), and the Bg row of the loser is
//          never written.
//
// Guards.  bounds      forall k < K.                 f(k) < R
//          injective   forall k1 != k2 below K.      f(k1) != f(k2)
//
// Proof (induction on the trip count of each loop; Z3 checks the steps):
//   pull   Ig(t):  forall k < t.  Bg[k] = B[f(k)]
//   push   I0(t):  (a) forall k < t.  valid[f(k)] and slot[f(k)] = k
//                  (b) forall r.      valid[r] -> slot[r] < t and f(slot[r]) = r
//          I1(s):  forall r < s.  valid[r] -> Bg[slot[r]] = B[r]
//          post:   forall k < K.  Bg[k] = B[f(k)]        (from I0(K), I1(R), bounds)
//   gemm   Both accumulators are equal before iteration k, and Bg[k] = B[f(k)], so they are
//          equal after it. The two GEMMs run the same k in the same order: no reordering
//          of the sum is involved, and no property of + and * is used.

#include "RuleVerifier.h"

#include <cstdint>
#include <ostream>
#include <sstream>

using namespace rule_verifier;

namespace {

struct Symbols {
  Symbols(z3::context &c, unsigned width)
      : c(c), index(c.bv_sort(width)), element(c.bv_sort(32)), M(c.bv_const("M", width)),
        N(c.bv_const("N", width)), K(c.bv_const("K", width)), R(c.bv_const("R", width)),
        i(c.bv_const("i", width)), j(c.bv_const("j", width)),
        f(z3::function("f", index, index)), A(z3::function("A", index, index, element)),
        B(z3::function("B", index, index, element)) {}

  /// B[row][j], the column the symbolic output cell reads.
  z3::expr b(const z3::expr &row) const { return B(row, j); }
  z3::expr a(const z3::expr &k) const { return A(i, k); }
  z3::expr cell() const { return z3::ult(i, M) && z3::ult(j, N); }

  z3::expr bounds() const {
    z3::expr k = c.bv_const("gb_k", index.bv_size());
    return z3::forall(k, z3::implies(z3::ult(k, K), z3::ult(f(k), R)));
  }
  z3::expr injective() const {
    z3::expr k1 = c.bv_const("gi_k1", index.bv_size());
    z3::expr k2 = c.bv_const("gi_k2", index.bv_size());
    return z3::forall(k1, k2,
                      z3::implies(z3::ult(k1, K) && z3::ult(k2, K) && k1 != k2,
                                  f(k1) != f(k2)));
  }

  z3::context &c;
  z3::sort index, element;
  z3::expr M, N, K, R, i, j;
  z3::func_decl f, A, B;
};

// ---- The concrete nests, for the replay. Nothing below this line uses Z3. ----

struct Instance {
  uint64_t K = 0, R = 0;
  std::vector<uint64_t> f;      // f(0), ..., f(K-1)
  std::vector<uint32_t> a;      // A[i][0..K)
  std::vector<uint32_t> b;      // B[0..R)[j]
  std::vector<uint64_t> slot0;  // the slot table before stage 0 (uninitialised memory)
  std::vector<uint32_t> bg0;    // Bg[0..K)[j] before the gather (uninitialised memory)
  uint32_t c0 = 0;              // C[i][j] before the nest
};

struct Run {
  bool outOfBounds = false;
  std::string where;
  uint32_t c = 0;
};

Run runOriginal(const Instance &in) {
  Run run;
  run.c = in.c0;
  for (uint64_t k = 0; k < in.K; ++k) {
    if (in.f[k] >= in.R) {
      run.outOfBounds = true;
      run.where = "read B[" + std::to_string(in.f[k]) + "], k = " + std::to_string(k);
      return run;
    }
    run.c += in.a[k] * in.b[in.f[k]];
  }
  return run;
}

Run runRewritten(const Instance &in, bool push) {
  Run run;
  std::vector<uint32_t> bg = in.bg0;
  if (!push) {
    for (uint64_t k = 0; k < in.K; ++k) {
      if (in.f[k] >= in.R) {
        run.outOfBounds = true;
        run.where = "read B[" + std::to_string(in.f[k]) + "], k = " + std::to_string(k);
        return run;
      }
      bg[k] = in.b[in.f[k]];
    }
  } else {
    std::vector<bool> valid(in.R, false);
    std::vector<uint64_t> slot = in.slot0;
    for (uint64_t k = 0; k < in.K; ++k) {
      if (in.f[k] >= in.R) {
        run.outOfBounds = true;
        run.where = "write slot[" + std::to_string(in.f[k]) + "], k = " + std::to_string(k);
        return run;
      }
      valid[in.f[k]] = true;
      slot[in.f[k]] = k;
    }
    for (uint64_t r = 0; r < in.R; ++r) {
      if (!valid[r])
        continue;
      if (slot[r] >= in.K) {
        run.outOfBounds = true;
        run.where = "write Bg[" + std::to_string(slot[r]) + "], r = " + std::to_string(r);
        return run;
      }
      bg[slot[r]] = in.b[r];
    }
  }
  run.c = in.c0;
  for (uint64_t k = 0; k < in.K; ++k)
    run.c += in.a[k] * bg[k];
  return run;
}

template <typename T> std::string list(const std::vector<T> &values) {
  std::ostringstream os;
  os << "[";
  for (size_t n = 0; n < values.size(); ++n)
    os << (n ? ", " : "") << values[n];
  os << "]";
  return os.str();
}

/// Prints the instance and both runs. True if the runs differ (or the rewritten one
/// leaves its bounds).
bool replay(const Instance &in, bool push, std::ostream &os) {
  os << "  counterexample (output cell (i, j) fixed; A is row i, B is column j)\n"
     << "    K = " << in.K << "  R = " << in.R << "  f = " << list(in.f) << "\n"
     << "    A = " << list(in.a) << "  B = " << list(in.b) << "  C0 = " << in.c0 << "\n";
  if (push)
    os << "    uninitialised: slot = " << list(in.slot0) << "  Bg = " << list(in.bg0) << "\n";
  else
    os << "    uninitialised: Bg = " << list(in.bg0) << "\n";
  Run original = runOriginal(in), rewritten = runRewritten(in, push);
  auto show = [&](const char *name, const Run &run) {
    os << "  replay " << name << ": ";
    if (run.outOfBounds)
      os << "OUT OF BOUNDS (" << run.where << ")\n";
    else
      os << "C = " << run.c << "\n";
  };
  show("original ", original);
  show("rewritten", rewritten);
  bool differ = rewritten.outOfBounds || original.outOfBounds || original.c != rewritten.c;
  os << "  replay: " << (differ ? "CONFIRMED" : "NOT CONFIRMED") << "\n";
  return differ;
}

} // namespace

RuleResult rule_verifier::runGather(const Options &options, std::ostream &os) {
  const bool push = options.form == "push";
  const bool keepBounds = !options.dropped.count("bounds");
  const bool keepInjective = !options.dropped.count("injective");
  const unsigned w = options.width;

  os << "rule: gather (" << (push ? "push" : "pull") << ")\n"
     << "  original : C[i][j] += A[i][k] * B[f(k)][j]\n"
     << "  rewritten: "
     << (push ? "slot[f(k)] = k;  Bg[slot[r]][j] = B[r][j];" : "Bg[k][j] = B[f(k)][j];")
     << "  C[i][j] += A[i][k] * Bg[k][j]\n"
     << "  guard    :" << (keepBounds ? " bounds" : "") << (keepInjective ? " injective" : "")
     << (!keepBounds && !keepInjective ? " (none)" : "") << "\n"
     << "  index width " << w << ", element i32 (wrapping), f uninterpreted\n";

  z3::context c;
  Symbols s(c, w);
  Report report(os, options);
  auto one = [&] { return c.bv_val(1, w); };
  auto guarded = [&](z3::solver &solver) {
    solver.add(s.cell());
    if (keepBounds)
      solver.add(s.bounds());
    if (keepInjective)
      solver.add(s.injective());
  };
  z3::sort bgSort = c.array_sort(s.index, s.element);
  z3::expr Bg = c.constant("Bg", bgSort);
  // The product of the obligations is uninterpreted: they hold of any multiplication, and
  // Z3 need not reason about a 32-bit multiplier to see that equal operands give equal
  // products.
  z3::func_decl product = z3::function("product", s.element, s.element, s.element);

  // The guards are quantified formulas of Z3, and are hypotheses of the obligations that
  // need one (the others are proved without any guard). The invariants are not quantified: an obligation takes
  // the bound variable of its goal as a fresh constant (`x`) and its hypotheses at the
  // terms named below. An instance of a hypothesis follows from the hypothesis, so UNSAT
  // with the instances is UNSAT with the quantified invariant. (Quantified, I0(a) and
  // I0(b) feed each other new terms f(slot[f(...)]) without end.)
  z3::expr x = c.bv_const("x", w);
  // Ig at q:  q < upTo  ->  Bg[q] = B[f(q)]
  auto gathered = [&](const z3::expr &bg, const z3::expr &upTo, const z3::expr &q) {
    return z3::implies(z3::ult(q, upTo), z3::select(bg, q) == s.b(s.f(q)));
  };

  os << "proof obligations (UNSAT = holds)\n";
  bool proved = true;
  auto prove = [&](const std::string &name, z3::solver &solver) {
    proved &= report.check(name, solver) == z3::unsat;
  };

  z3::expr t = c.bv_const("t", w);
  z3::expr zero = c.bv_val(0, w);
  if (!push) {
    { // Ig(0) holds of uninitialised memory.
      z3::solver solver = report.solver(c);
      solver.add(s.cell());
      solver.add(!gathered(Bg, zero, x));
      prove("gather.init", solver);
    }
    { // Ig(t), t < K  =>  Ig(t + 1) after Bg[t] = B[f(t)].
      z3::solver solver = report.solver(c);
      solver.add(s.cell());
      solver.add(z3::ult(t, s.K) && gathered(Bg, t, x));
      solver.add(!gathered(z3::store(Bg, t, s.b(s.f(t))), t + one(), x));
      prove("gather.step", solver);
    }
    { // The read of B[f(t)] is in bounds.
      z3::solver solver = report.solver(c, /*quantified=*/true);
      guarded(solver);
      solver.add(z3::ult(t, s.K) && !z3::ult(s.f(t), s.R));
      prove("gather.in-bounds", solver);
    }
  } else {
    z3::expr valid = c.constant("valid", c.array_sort(s.index, c.bool_sort()));
    z3::expr slot = c.constant("slot", c.array_sort(s.index, s.index));
    // I0(a) at q:  q < upTo  ->  valid[f(q)] and slot[f(q)] = q
    auto inverseA = [&](const z3::expr &v, const z3::expr &g, const z3::expr &upTo,
                        const z3::expr &q) {
      return z3::implies(z3::ult(q, upTo),
                         z3::select(v, s.f(q)) && z3::select(g, s.f(q)) == q);
    };
    // I0(b) at r:  valid[r]  ->  slot[r] < upTo and f(slot[r]) = r
    auto inverseB = [&](const z3::expr &v, const z3::expr &g, const z3::expr &upTo,
                        const z3::expr &r) {
      return z3::implies(z3::select(v, r), z3::ult(z3::select(g, r), upTo) &&
                                               s.f(z3::select(g, r)) == r);
    };
    // I1 at r:  r < upTo and valid[r]  ->  Bg[slot[r]] = B[r]
    auto sent = [&](const z3::expr &bg, const z3::expr &upTo, const z3::expr &r) {
      return z3::implies(z3::ult(r, upTo) && z3::select(valid, r),
                         z3::select(bg, z3::select(slot, r)) == s.b(r));
    };
    z3::expr noneValid = z3::const_array(s.index, c.bool_val(false));
    { // I0(0): no row is valid yet.
      z3::solver solver = report.solver(c);
      solver.add(s.cell());
      solver.add(!(inverseA(noneValid, slot, zero, x) && inverseB(noneValid, slot, zero, x)));
      prove("stage0.init", solver);
    }
    z3::expr valid1 = z3::store(valid, s.f(t), c.bool_val(true));
    z3::expr slot1 = z3::store(slot, s.f(t), t);
    { // I0(a)(t), t < K  =>  I0(a)(t + 1). The one obligation that needs injectivity.
      z3::solver solver = report.solver(c, /*quantified=*/true);
      guarded(solver);
      solver.add(z3::ult(t, s.K) && inverseA(valid, slot, t, x));
      solver.add(!inverseA(valid1, slot1, t + one(), x));
      prove("stage0.step(a)", solver);
    }
    { // I0(b)(t), t < K  =>  I0(b)(t + 1)
      z3::solver solver = report.solver(c);
      solver.add(s.cell());
      solver.add(z3::ult(t, s.K) && inverseB(valid, slot, t, x));
      solver.add(!inverseB(valid1, slot1, t + one(), x));
      prove("stage0.step(b)", solver);
    }
    { // The stores to valid[f(t)] and slot[f(t)] are in bounds.
      z3::solver solver = report.solver(c, /*quantified=*/true);
      guarded(solver);
      solver.add(z3::ult(t, s.K) && !z3::ult(s.f(t), s.R));
      prove("stage0.in-bounds", solver);
    }
    { // I1(0).
      z3::solver solver = report.solver(c);
      solver.add(s.cell());
      solver.add(!sent(Bg, zero, x));
      prove("stage1.init", solver);
    }
    z3::expr Bg1 = z3::ite(z3::select(valid, t), z3::store(Bg, z3::select(slot, t), s.b(t)), Bg);
    { // I0(b)(K), I1(t), t < R  =>  I1(t + 1): two valid rows have two slots.
      z3::solver solver = report.solver(c);
      solver.add(s.cell());
      solver.add(inverseB(valid, slot, s.K, x) && inverseB(valid, slot, s.K, t));
      solver.add(z3::ult(t, s.R) && sent(Bg, t, x));
      solver.add(!sent(Bg1, t + one(), x));
      prove("stage1.step", solver);
    }
    { // The store to Bg[slot[t]] is in bounds.
      z3::solver solver = report.solver(c);
      solver.add(s.cell());
      solver.add(inverseB(valid, slot, s.K, t));
      solver.add(z3::ult(t, s.R) && z3::select(valid, t) &&
                 !z3::ult(z3::select(slot, t), s.K));
      prove("stage1.in-bounds", solver);
    }
    { // I0(a)(K), I1(R), bounds  =>  forall k < K. Bg[k] = B[f(k)]
      z3::solver solver = report.solver(c, /*quantified=*/true);
      guarded(solver);
      solver.add(inverseA(valid, slot, s.K, x) && sent(Bg, s.R, s.f(x)));
      solver.add(!gathered(Bg, s.K, x));
      prove("gather.post", solver);
    }
  }
  { // Equal accumulators before iteration t < K are equal after it.
    z3::solver solver = report.solver(c);
    solver.add(s.cell());
    z3::expr accP = c.bv_const("accP", 32), accQ = c.bv_const("accQ", 32);
    solver.add(gathered(Bg, s.K, t) && z3::ult(t, s.K) && accP == accQ);
    solver.add(accP + product(s.a(t), s.b(s.f(t))) != accQ + product(s.a(t), z3::select(Bg, t)));
    prove("gemm.step", solver);
  }

  // ---- The bounded search: both nests unrolled for K, R <= bound, quantifier-free. ----
  const unsigned bound = options.bound;
  os << "search (K, R <= " << bound << ", both nests unrolled; SAT = counterexample)\n";
  z3::expr slot0 = c.constant("slot0", c.array_sort(s.index, s.index));
  z3::expr Bg0 = c.constant("Bg0", bgSort);
  z3::expr c0 = c.bv_const("C0", 32);
  auto at = [&](unsigned n) { return c.bv_val(n, w); };
  auto active = [&](unsigned k) { return z3::ult(at(k), s.K); };

  z3::expr small = z3::ule(s.K, at(bound)) && z3::ule(s.R, at(bound)) && s.cell();
  z3::expr allInBounds = c.bool_val(true), someOutOfBounds = c.bool_val(false);
  z3::expr allDistinct = c.bool_val(true);
  for (unsigned k = 0; k < bound; ++k) {
    allInBounds = allInBounds && z3::implies(active(k), z3::ult(s.f(at(k)), s.R));
    someOutOfBounds = someOutOfBounds || (active(k) && !z3::ult(s.f(at(k)), s.R));
    for (unsigned k2 = k + 1; k2 < bound; ++k2)
      allDistinct = allDistinct && z3::implies(active(k2), s.f(at(k)) != s.f(at(k2)));
  }
  // The rewritten nest, symbolically.
  z3::expr bg = Bg0;
  if (!push) {
    for (unsigned k = 0; k < bound; ++k)
      bg = z3::ite(active(k), z3::store(bg, at(k), s.b(s.f(at(k)))), bg);
  } else {
    z3::expr valid = z3::const_array(s.index, c.bool_val(false));
    z3::expr slot = slot0;
    for (unsigned k = 0; k < bound; ++k) {
      valid = z3::ite(active(k), z3::store(valid, s.f(at(k)), c.bool_val(true)), valid);
      slot = z3::ite(active(k), z3::store(slot, s.f(at(k)), at(k)), slot);
    }
    for (unsigned r = 0; r < bound; ++r)
      bg = z3::ite(z3::ult(at(r), s.R) && z3::select(valid, at(r)),
                   z3::store(bg, z3::select(slot, at(r)), s.b(at(r))), bg);
  }
  // accP != accQ. With the product uninterpreted the query is decided by congruence;
  // UNSAT then holds of the 32-bit product too, which is one of its interpretations.
  auto resultsDiffer = [&](bool uninterpreted) {
    z3::expr accP = c0, accQ = c0;
    for (unsigned k = 0; k < bound; ++k) {
      z3::expr original = s.b(s.f(at(k))), rewritten = z3::select(bg, at(k));
      accP = z3::ite(active(k), accP + (uninterpreted ? product(s.a(at(k)), original)
                                                      : s.a(at(k)) * original), accP);
      accQ = z3::ite(active(k), accQ + (uninterpreted ? product(s.a(at(k)), rewritten)
                                                      : s.a(at(k)) * rewritten), accQ);
    }
    return accP != accQ;
  };

  bool found = false, confirmed = false;
  auto extract = [&](const z3::model &model) {
    Instance in;
    in.K = valueOf(model, s.K);
    in.R = valueOf(model, s.R);
    in.c0 = static_cast<uint32_t>(valueOf(model, c0));
    for (uint64_t k = 0; k < in.K; ++k) {
      in.f.push_back(valueOf(model, s.f(at(k))));
      in.a.push_back(static_cast<uint32_t>(valueOf(model, s.a(at(k)))));
      in.bg0.push_back(static_cast<uint32_t>(valueOf(model, z3::select(Bg0, at(k)))));
    }
    for (uint64_t r = 0; r < in.R; ++r) {
      in.b.push_back(static_cast<uint32_t>(valueOf(model, s.b(at(r)))));
      in.slot0.push_back(valueOf(model, z3::select(slot0, at(r))));
    }
    return in;
  };
  { // An access out of bounds.
    z3::solver solver = report.solver(c);
    solver.add(small);
    if (keepBounds)
      solver.add(allInBounds);
    if (keepInjective)
      solver.add(allDistinct);
    solver.add(someOutOfBounds);
    if (report.check("search.out-of-bounds", solver) == z3::sat) {
      found = true;
      confirmed = replay(extract(solver.get_model()), push, os);
    }
  }
  if (!found) { // In bounds, and the two results differ.
    for (int concrete = 0; concrete < 2; ++concrete) {
      z3::solver solver = report.solver(c);
      solver.add(small && allInBounds);
      if (keepInjective)
        solver.add(allDistinct);
      solver.add(resultsDiffer(!concrete));
      z3::check_result answer = report.check(
          concrete ? "search.result-differs.i32" : "search.result-differs", solver);
      if (!concrete && answer == z3::unsat)
        break; // No model with any product: none with the 32-bit one.
      if (concrete && answer == z3::sat) {
        found = true;
        confirmed = replay(extract(solver.get_model()), push, os);
      }
    }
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
                         : "the model of the search did not replay";
  } else if (proved && searchClosed) {
    result.verdict = Verdict::Verified;
    result.note = "every obligation UNSAT; no counterexample within the bound";
  } else {
    result.note = "an obligation is not proved and the search found no counterexample";
  }
  result.rows = report.rows;
  result.totalMilliseconds = report.totalMilliseconds;
  return result;
}
