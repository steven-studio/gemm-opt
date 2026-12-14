//===- DynamicBounds.cpp - In bounds, for a nest whose extents are symbols -===//
//
// See GemmOpt/DynamicBounds.h.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/DynamicBounds.h"

#include "llvm/ADT/StringRef.h"

#include <chrono>
#include <map>
#include <string>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace mlir::generalized_gemm;

using mlir::gemm_opt::BoundsSymbol;
using mlir::gemm_opt::DynamicBoundsShape;
using mlir::gemm_opt::LevelUpper;

bool BoundsSymbol::operator<(const BoundsSymbol &o) const {
  return std::tie(isExtent, argument, root, dimension) < std::tie(o.isExtent, o.argument, o.root, o.dimension);
}
std::string BoundsSymbol::name() const {
  return isExtent ? "e" + std::to_string(root) + "_" + std::to_string(dimension) : "a" + std::to_string(argument);
}
std::string BoundsSymbol::text() const {
  return isExtent ? "extent " + std::to_string(dimension) + " of root " + std::to_string(root)
                  : "argument " + std::to_string(argument);
}

namespace {

using Symbol = BoundsSymbol;
using Upper = LevelUpper;

/// A signed constant of the index width, as SMT-LIB.
std::string literal(int64_t value, unsigned width) {
  // The two's complement residue, printed without a sign.
  uint64_t bits = uint64_t(value);
  if (width < 64)
    bits &= (uint64_t(1) << width) - 1;
  return "(_ bv" + std::to_string(bits) + " " + std::to_string(width) + ")";
}

/// constant + the sum of coefficient * name, in the wrapping arithmetic of the width.
std::string affine(int64_t constant, const std::vector<std::pair<std::string, int64_t>> &terms, unsigned width) {
  std::string out = literal(constant, width);
  for (const auto &[name, coefficient] : terms)
    out = "(bvadd " + out + " (bvmul " + literal(coefficient, width) + " " + name + "))";
  return out;
}

} // namespace

bool mlir::gemm_opt::dynamicBoundsShape(const NestRecord &r, const std::vector<RootExtents> &roots,
                                        DynamicBoundsShape &shape) {
  // ---- The shape. Anything else has no claim here. ----
  if (r.status != NestRecord::VerifiedNotMapped || !r.orderedFoldVerified || r.refusals.empty())
    return false;
  for (const std::string &refusal : r.refusals)
    if (!llvm::StringRef(refusal).starts_with("no constant extent: the upper bound of level "))
      return false;
  if (!r.box || r.guard != "true" || r.levels.size() != 3 || r.groupAxis || r.indexWidth == 0 || r.indexWidth > 64)
    return false;
  shape.width = r.indexWidth;
  std::vector<Upper> &upperOf = shape.upperOf;
  upperOf.assign(3, Upper());
  {
    bool seen[3] = {false, false, false};
    for (unsigned l = 0; l < 3; ++l) {
      const NestLevel &level = r.levels[l];
      if ((level.axis != 'I' && level.axis != 'J' && level.axis != 'K') || level.descending || level.stride != 1 ||
          !level.lower || *level.lower != 0)
        return false;
      unsigned axis = level.axis == 'I' ? 0 : level.axis == 'J' ? 1 : 2;
      if (seen[axis])
        return false;
      seen[axis] = true;
      // A level of a constant extent beside the others: its upper bound is that constant.
      if (level.upper) {
        if (*level.upper < 0)
          return false;
        upperOf[l].constant = true;
        upperOf[l].value = *level.upper;
        continue;
      }
      const NestParametricExtent *extent = nullptr;
      for (const NestParametricExtent &one : r.parametricExtents)
        if (one.level == l)
          extent = &one;
      if (!extent || !extent->affine || extent->readsLevels || extent->lowerConstant != 0 ||
          !extent->lowerParameters.empty() || extent->upperConstant != 0 || extent->upperParameters.size() != 1)
        return false;
      const NestBoundParameter &parameter = extent->upperParameters.front();
      if (parameter.coefficient != 1)
        return false;
      if (parameter.source == "argument" && parameter.argument)
        upperOf[l].symbol = {false, *parameter.argument, 0, 0};
      else if (parameter.source == "extent" && parameter.root && parameter.dimension)
        upperOf[l].symbol = {true, 0, *parameter.root, *parameter.dimension};
      else
        return false;
    }
  }
  for (const NestView &view : r.views) {
    if (!view.proved || !view.affine || view.root < 0 || size_t(view.root) >= roots.size() ||
        view.dimensions.size() != roots[view.root].extents.size())
      return false;
    for (const NestViewDimension &dimension : view.dimensions) {
      if (!dimension.affine || !dimension.parameters.empty())
        return false;
      for (const auto &[level, coefficient] : dimension.levels)
        if (level >= 3)
          return false;
    }
  }
  return true;
}

void mlir::gemm_opt::analyzeDynamicBounds(NestRecord &r, const std::vector<RootExtents> &roots, SmtBackend &backend,
                                          const SmtLimits &limits) {
  NestDynamicBounds &out = r.dynamicBounds;
  out = NestDynamicBounds();
  DynamicBoundsShape shape;
  if (!dynamicBoundsShape(r, roots, shape))
    return;
  const unsigned width = shape.width;
  const std::vector<Upper> &upperOf = shape.upperOf;
  out.verifiedBy = "live_z3";
  out.applies = true;
  out.solver = backend.version();

  // ---- The premises, as SMT-LIB. ----
  std::map<Symbol, bool> symbols; // Every parameter named: the levels' bounds and the open extents.
  for (const Upper &upper : upperOf)
    if (!upper.constant)
      symbols[upper.symbol] = true;
  for (const NestView &view : r.views)
    for (unsigned d = 0; d < view.dimensions.size(); ++d)
      if (roots[view.root].extents[d] < 0)
        symbols[{true, 0, unsigned(view.root), d}] = true;

  const std::string sort = "(_ BitVec " + std::to_string(width) + ")";
  std::string premises;
  for (const auto &[symbol, used] : symbols)
    premises += "(declare-const " + symbol.name() + " " + sort + ")\n";
  for (unsigned l = 0; l < 3; ++l)
    premises += "(declare-const l" + std::to_string(l) + " " + sort + ")\n";
  // No range of the record's scope is a premise here. A level's upper bound that is a
  // parameter is any value of the index width that is at least 1 as a signed value; an open
  // extent is any value at all, and only a conjunct of the guard says more of it.
  {
    std::map<Symbol, bool> said;
    for (const Upper &upper : upperOf)
      if (!upper.constant && !said[upper.symbol]) {
        said[upper.symbol] = true;
        premises += "(assert (bvsle " + literal(1, width) + " " + upper.symbol.name() + "))\n";
      }
  }
  // The levels within their bounds, each in its own comparison: 0 <= level < upper.
  for (unsigned l = 0; l < 3; ++l) {
    const std::string level = "l" + std::to_string(l);
    const std::string upper = upperOf[l].constant ? literal(upperOf[l].value, width) : upperOf[l].symbol.name();
    if (r.levels[l].isSigned) {
      premises += "(assert (bvsle " + literal(0, width) + " " + level + "))\n";
      premises += "(assert (bvslt " + level + " " + upper + "))\n";
    } else {
      premises += "(assert (bvult " + level + " " + upper + "))\n";
    }
  }

  // ---- The obligations: one per subscript of C, A and B. ----
  struct Obligation {
    unsigned view, dimension;
    std::string index, extent; // SMT-LIB terms.
    Symbol extentSymbol;       // Of an open extent.
    bool open = false;
  };
  std::vector<Obligation> obligations;
  for (unsigned v = 0; v < 3; ++v) {
    const NestView &view = r.views[v];
    for (unsigned d = 0; d < view.dimensions.size(); ++d) {
      const NestViewDimension &dimension = view.dimensions[d];
      std::vector<std::pair<std::string, int64_t>> terms;
      for (const auto &[level, coefficient] : dimension.levels)
        terms.emplace_back("l" + std::to_string(level), coefficient);
      Obligation one;
      one.view = v;
      one.dimension = d;
      one.index = affine(dimension.constant, terms, width);
      const int64_t extent = roots[view.root].extents[d];
      one.open = extent < 0;
      one.extentSymbol = {true, 0, unsigned(view.root), d};
      one.extent = one.open ? one.extentSymbol.name() : literal(extent, width);
      obligations.push_back(std::move(one));

      NestBoundsObligation said;
      said.view = v;
      said.dimension = d;
      said.index = dimension.text;
      said.extent = one.open ? one.extentSymbol.text() : std::to_string(extent);
      out.obligations.push_back(std::move(said));
    }
  }
  std::string guardText; // The guards chosen so far, as assertions.
  auto ask = [&](const Obligation &one, const std::string &guards) {
    ++out.queries;
    // Outside is index >=u extent: the negation of the claim, as the importer states it.
    const auto before = std::chrono::steady_clock::now();
    SmtResponse response =
        backend.check(premises + guards + "(assert (bvuge " + one.index + " " + one.extent + "))\n(check-sat)\n",
                      limits, /*wantModel=*/false);
    out.solverMilliseconds +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
    return response;
  };

  // ---- Without a guard; then a guard for each subscript that is not inside without one. ----
  for (size_t o = 0; o < obligations.size(); ++o) {
    const Obligation &one = obligations[o];
    SmtResponse response = ask(one, "");
    out.obligations[o].answer = stringifySmtAnswer(response.answer);
    if (response.answer == SmtAnswer::Unsat) {
      out.obligations[o].overScope = true;
      continue;
    }
    // The greatest value of the subscript, plus one, and its least value. A level takes every
    // value from 0 to its upper bound less one, so a positive coefficient takes the subscript
    // to its greatest value at the level's last value and a negative one to its least:
    //   greatest + 1 = constant + 1 + the sum, over the positive coefficients, of coefficient * (upper - 1)
    //   least        = constant     + the sum, over the negative coefficients, of coefficient * (upper - 1).
    // The guard, extent >= greatest + 1, says nothing of the least value, which must be at
    // least 0 by the nest's own constants: a level with a negative coefficient must run to a
    // constant. Computed in 64 bits; the solver is asked again under the guard below.
    const NestViewDimension &dimension = r.views[one.view].dimensions[one.dimension];
    int64_t constant = 0, least = dimension.constant;
    bool overflow = __builtin_add_overflow(dimension.constant, int64_t(1), &constant);
    bool unboundedBelow = false;
    std::map<Symbol, int64_t> coefficients;
    for (const auto &[level, coefficient] : dimension.levels) {
      if (coefficient == 0)
        continue;
      // coefficient * (upper - 1): the upper bound a constant, or a parameter.
      int64_t last = 0;
      if (coefficient < 0) {
        if (!upperOf[level].constant)
          unboundedBelow = true;
        else if (__builtin_mul_overflow(coefficient, upperOf[level].value - 1, &last) ||
                 __builtin_add_overflow(least, last, &least))
          overflow = true;
      } else if (upperOf[level].constant) {
        if (__builtin_mul_overflow(coefficient, upperOf[level].value - 1, &last) ||
            __builtin_add_overflow(constant, last, &constant))
          overflow = true;
      } else if (__builtin_sub_overflow(constant, coefficient, &constant) ||
                 __builtin_add_overflow(coefficients[upperOf[level].symbol], coefficient,
                                        &coefficients[upperOf[level].symbol])) {
        overflow = true;
      }
    }
    if (overflow || unboundedBelow || least < 0) {
      out.status = "UNKNOWN";
      out.reason = "dimension " + std::to_string(one.dimension) + " of the view of " + "CAB"[one.view] +
                   std::string(" is not inside its root without a guard, and ") +
                   (overflow ? "the bounds of its subscript overflow 64 bits"
                             : unboundedBelow ? "its subscript has a negative coefficient on a level that runs to a "
                                                "parameter, so its least value has no bound"
                                              : "the least value of its subscript is " + std::to_string(least)) +
                   ": no guard is proposed for it";
      // The guards chosen for the subscripts before this one are no guard of the nest: the
      // claim is not made, and a reader of the record is given none to rest on.
      out.guards.clear();
      return;
    }
    NestExtentGuard guard;
    guard.root = unsigned(r.views[one.view].root);
    guard.dimension = one.dimension;
    guard.constant = constant;
    std::vector<std::pair<std::string, int64_t>> terms;
    std::string text;
    for (const auto &[symbol, coefficient] : coefficients) {
      if (coefficient == 0)
        continue;
      NestGuardTerm term;
      term.coefficient = coefficient;
      term.isExtent = symbol.isExtent;
      term.argument = symbol.argument;
      term.root = symbol.root;
      term.dimension = symbol.dimension;
      guard.terms.push_back(term);
      terms.emplace_back(symbol.name(), coefficient);
      text += (text.empty() ? "" : " + ") + (coefficient == 1 ? "" : std::to_string(coefficient) + " * ") + symbol.text();
    }
    if (constant != 0 || text.empty())
      text += (text.empty() ? "" : constant < 0 ? " - " : " + ") +
              std::to_string(text.empty() ? constant : constant < 0 ? -constant : constant);
    guard.text = Symbol{true, 0, guard.root, guard.dimension}.text() + " >= " + text;
    bool known = false;
    for (const NestExtentGuard &other : out.guards)
      known = known || other.text == guard.text;
    if (!known) {
      guardText += "(assert (bvule " + affine(constant, terms, width) + " " + one.extent + "))\n";
      out.guards.push_back(std::move(guard));
    }
  }

  // ---- With the guards: every subscript again, under all of them. ----
  bool all = true;
  for (size_t o = 0; o < obligations.size(); ++o) {
    if (out.obligations[o].overScope) {
      out.obligations[o].proved = true;
      continue;
    }
    SmtResponse response = ask(obligations[o], guardText);
    out.obligations[o].answer = stringifySmtAnswer(response.answer);
    out.obligations[o].proved = response.answer == SmtAnswer::Unsat;
    if (!out.obligations[o].proved && all) {
      all = false;
      out.reason = "dimension " + std::to_string(obligations[o].dimension) + " of the view of " +
                   "CAB"[obligations[o].view] +
                   std::string(" is not proved inside its root under the guard: the solver says ") +
                   stringifySmtAnswer(response.answer) + (response.detail.empty() ? "" : " (" + response.detail + ")");
    }
  }
  if (!all) {
    out.status = "UNKNOWN";
    return;
  }
  out.status = "PROVEN";
  out.reason = out.guards.empty()
                   ? "every subscript is below its extent at every value of the parameters: no guard is needed"
                   : "every subscript is below its extent at every value of the parameters that is at least 1, "
                     "under the runtime guard";
}
