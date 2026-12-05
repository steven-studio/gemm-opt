// The replay of a counterexample: both nests of a rule, run on the inputs of a model by
// plain C++ interpreters. Nothing an interpreter computes uses Z3 or the rule table's
// expressions: a model is read into numbers (the adapters at the end of each part, which
// name the rule's symbols), and from there on the two nests are ordinary loops. A rule is
// REFUTED only when the interpreters show the difference.
#include "RuleVerifier.h"
#include "SpecTranslator.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ostream>
#include <sstream>

using namespace rule_verifier;
using namespace gemm_rules;
using namespace gemm_rules::build;

namespace {

int64_t signedValue(const z3::model &model, const z3::expr &term, unsigned width) {
  uint64_t raw = valueOf(model, term);
  if (width < 64 && (raw >> (width - 1)) & 1)
    raw |= ~uint64_t(0) << width;
  return static_cast<int64_t>(raw);
}

// ---------------------------------------------------------------------------
// Rule 1: the gather.
// ---------------------------------------------------------------------------
namespace gather {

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

/// The model as an instance: the values of the rule's symbols K, R, C0, f, A, B, and of the
/// memory before the rewritten nest (Bg0, slot0).
bool fromModel(const RewriteRule &rule, Translator &translate, const z3::model &model, std::ostream &os) {
  ExprRef i = constant("i", Sort::Index), j = constant("j", Sort::Index);
  auto at = [&](uint64_t n) { return literal(static_cast<int64_t>(n), Sort::Index); };
  auto value = [&](const ExprRef &term) { return valueOf(model, translate(term)); };
  Instance in;
  in.K = value(constant("K", Sort::Index));
  in.R = value(constant("R", Sort::Index));
  in.c0 = static_cast<uint32_t>(value(constant("C0", Sort::Element)));
  for (uint64_t k = 0; k < in.K; ++k) {
    in.f.push_back(value(apply("f", Sort::Index, {at(k)})));
    in.a.push_back(static_cast<uint32_t>(value(apply("A", Sort::Element, {i, at(k)}))));
    in.bg0.push_back(static_cast<uint32_t>(value(select(constant("Bg0", Sort::IndexToElement), at(k)))));
  }
  for (uint64_t r = 0; r < in.R; ++r) {
    in.b.push_back(static_cast<uint32_t>(value(apply("B", Sort::Element, {at(r), j}))));
    in.slot0.push_back(value(select(constant("slot0", Sort::IndexToIndex), at(r))));
  }
  return replay(in, rule.form == "push", os);
}

} // namespace gather

// ---------------------------------------------------------------------------
// Rule 2: the tail split.
// ---------------------------------------------------------------------------
namespace tail_split {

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
    return differ("rewritten: K % T divides by zero; original runs " + std::to_string(originalCount) + " bodies");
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
                    std::to_string(next) + " bodies; original runs " + std::to_string(originalCount));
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

bool fromModel(Translator &translate, const z3::model &model, std::ostream &os) {
  const unsigned w = translate.width;
  int64_t k = signedValue(model, translate(constant("K", Sort::Index)), w);
  int64_t t = signedValue(model, translate(constant("T", Sort::Index)), w);
  Outcome outcome = replay(k, t, w);
  os << "  counterexample K = " << k << "  T = " << t << "\n"
     << "  replay: " << outcome.what << "\n"
     << "  replay: " << (outcome.confirmed ? "CONFIRMED" : "NOT CONFIRMED") << "\n";
  return outcome.confirmed;
}

} // namespace tail_split

// ---------------------------------------------------------------------------
// Rule 3: the order of accumulation.
// ---------------------------------------------------------------------------
namespace reassoc {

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
  os << "]\n  replay original : " << show(original) << "\n  replay rewritten: " << show(rewritten) << "\n";
  bool differ = original != rewritten;
  os << "  replay: " << (differ ? "CONFIRMED" : "NOT CONFIRMED") << "\n";
  return differ;
}

/// The model as the terms x0, x1, ...: as many as the check says the replay reads.
bool fromModel(Shape shape, const Check &check, Translator &translate, const z3::model &model, std::ostream &os) {
  const unsigned count = check.witnesses.resolve(translate.bound);
  const bool floating = translate.element == Element::Float32;
  std::vector<float> floats;
  std::vector<uint32_t> integers;
  for (unsigned n = 0; n < count; ++n) {
    z3::expr term = translate(constant("x" + std::to_string(n), Sort::Element));
    if (floating) {
      uint32_t bits = static_cast<uint32_t>(valueOf(model, term.mk_to_ieee_bv()));
      float number;
      std::memcpy(&number, &bits, sizeof number);
      floats.push_back(number);
    } else {
      integers.push_back(static_cast<uint32_t>(valueOf(model, term)));
    }
  }
  return floating ? replay(shape, floats, os) : replay(shape, integers, os);
}

} // namespace reassoc

// ---------------------------------------------------------------------------
// Rule 4: an access under a level whose upper bound is a value of the run.
// ---------------------------------------------------------------------------
namespace dynamic_bounds {

/// One iteration of the loop and its access, on numbers: whether the loop runs the level
/// value at all, whether the caller's conditions (the guards kept) let the nest run, and
/// whether the access is then at or past the extent.
bool replay(uint64_t l, uint64_t U, uint64_t E, int64_t signedL, int64_t signedU, bool isSigned, bool covers,
            bool positive, std::ostream &os) {
  os << "  counterexample l = " << l << "  U = " << U << "  E = " << E;
  if (isSigned && (signedL < 0 || signedU < 0))
    os << "  (as signed values: l = " << signedL << ", U = " << signedU << ")";
  os << "\n";
  const bool runs = isSigned ? (0 <= signedL && signedL < signedU) : l < U;
  const bool allowed = (!covers || U <= E) && (!positive || signedU >= 1);
  const bool outside = l >= E;
  if (!runs)
    os << "  replay: the loop does not take the level value " << l << "\n";
  else if (!allowed)
    os << "  replay: a guard does not hold, so the nest is not run\n";
  else if (!outside)
    os << "  replay: X[" << l << "] is inside the extent " << E << "\n";
  else
    os << "  replay: the loop takes l = " << l << " and reads X[" << l << "] of an extent of " << E
       << ": OUT OF BOUNDS\n";
  const bool confirmed = runs && allowed && outside;
  os << "  replay: " << (confirmed ? "CONFIRMED" : "NOT CONFIRMED") << "\n";
  return confirmed;
}

bool fromModel(const RewriteRule &rule, Translator &translate, const z3::model &model, const Options &options,
               std::ostream &os) {
  const unsigned w = translate.width;
  z3::expr l = translate(constant("l", Sort::Index)), U = translate(constant("U", Sort::Index));
  z3::expr E = translate(constant("E", Sort::Index));
  // A guard is a condition of the caller when the rule has it and it was not dropped.
  auto kept = [&](const char *name) {
    for (const Guard &guard : rule.guards)
      if (guard.name == name)
        return !options.dropped.count(name);
    return false;
  };
  return replay(valueOf(model, l), valueOf(model, U), valueOf(model, E), signedValue(model, l, w),
                signedValue(model, U, w), rule.form == "signed", kept("extent-covers"), kept("upper-positive"), os);
}

} // namespace dynamic_bounds

} // namespace

bool rule_verifier::replayModel(const RewriteRule &rule, const Check &check, Translator &translate,
                                const z3::model &model, const Options &options, std::ostream &os) {
  const std::string &kind = check.replay;
  if (kind == "gather")
    return gather::fromModel(rule, translate, model, os);
  if (kind == "tail-split")
    return tail_split::fromModel(translate, model, os);
  if (kind == "reassoc.associate")
    return reassoc::fromModel(reassoc::Shape::Associate, check, translate, model, os);
  if (kind == "reassoc.commute")
    return reassoc::fromModel(reassoc::Shape::Commute, check, translate, model, os);
  if (kind == "reassoc.pipe")
    return reassoc::fromModel(reassoc::Shape::Pipe, check, translate, model, os);
  if (kind == "reassoc.tree")
    return reassoc::fromModel(reassoc::Shape::Tree, check, translate, model, os);
  if (kind == "dynamic-bounds")
    return dynamic_bounds::fromModel(rule, translate, model, options, os);
  os << "  replay: no interpreter named '" << kind << "'\n  replay: NOT CONFIRMED\n";
  return false;
}
