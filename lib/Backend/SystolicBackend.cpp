//===- SystolicBackend.cpp - Handing a contract to systolic-mlir ----------===//
//
// The hand-off is between processes: this file names no header, library, dialect or
// operation of the other project (test/gemm-opt/no_backend_dependency.test), and nothing
// here lowers. It says which records file and which command line the other project's
// driver takes (its pass that lowers from records alone and runs no recognizer of its own),
// and leaves every decision of the lowering to that project's own gate, which runs again
// there.
//
// What is refused here is what that gate refuses of a record by itself
// (GemmOpt/NestRecordGate.h, checkRecordAtNest with unmappedViews): a status other than
// VERIFIED, a refusal in the record, a scope, a domain that is no box, a guard. As that
// gate does, a record that is VERIFIED_NOT_MAPPED is taken when its every refusal says
// only that a view has no affine closed form (isUnmappedViewRefusal): the other project
// then reads those views off the nest by tables of its addresses, within its own budget of
// iterations, and the hand-off says so. And one whose every refusal says only that the
// family has a batch coordinate (isBatchRefusal): the other project keeps the batch loops,
// the nest's outermost, and lowers the GEMM of each of their iterations. And one whose every
// refusal says only that an axis has more than one level (isSplitAxisRefusal): what the
// further levels are is read there, from the nest, and that reading may still refuse. And one
// whose only refusal besides those of a batch is that the domain has a guard, when a level
// has a stride above 1 (a loop that steps by more than one): the guard's text is not read.
// And one whose refusals are those of an axis of more than one level and that guard: a
// tiling (the tile loop steps by the tile; its windows, min(ii + 4, 10), are read from the
// nest, which must show that they partition the coordinate's range), or a digit that steps
// by more than one. And one a refusal of which says that an axis of I, J or K has no level,
// its others being those of a batch: a coordinate with one value and no loop (a reduction of
// one term, one row, one column), which the lowering takes as one value. A batch level need
// not be among the outermost: the lowering moves a batch loop from among the GEMM's loops
// around the tiles when C reads its counter in a dimension of its own, so that no two of its
// iterations write one cell, or else when every cell still gets its contributions in the
// nest's order with the loop around the tiles, run upward or downward; here that is asked of
// the record's levels and view of C, at every point of the levels (batchOrderKept). With the
// batch refusals a record may say that two logical outputs may share a cell of C, the outputs
// of two batch iterations: the lowering checks C's view one to one within each batch iteration
// itself. With a batch every one of I, J and K may be without a level: the levels are then the
// batch levels alone, three at most, and each of their points is one multiply-accumulate (an
// element-wise nest, which the lowering runs as one GEMM of one term per iteration of its loops,
// in their order). checkStatic does not refuse such a contract, which is sound to lower; the
// hand-off does unless it is asked for (BackendOptions::allowScalarElementwise, off by
// default): the nest has no reduction for an array to run, and each iteration would cost an
// invocation. And a box whose every refusal is that two logical outputs may share a cell
// of C (C[i + j] += A[i][k] * B[k][j]) is read as ordered output batches: the outermost
// level's loop is kept as a batch loop, one GEMM over the two other coordinates for each of its
// iterations, in the nest's order, which is taken when C's view is one to one within each
// iteration; here that is asked of the record's view of C at every point of the levels
// (outputsApartWithinOutermost). The other project's gate takes further records by way of
// experiment (a pointwise family or outputs that may share a cell by a scatter-add, a gathered
// output); those readings are not judged here.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/GemmBackend.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <tuple>

namespace mlir::gemm_opt::backend {
namespace {
// 64-bit arithmetic that says when it overflows, from the standard library only (this library
// links no LLVM).
std::optional<int64_t> checkedAdd(int64_t a, int64_t b) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) || (b < 0 && a < std::numeric_limits<int64_t>::min() - b))
    return std::nullopt;
  return a + b;
}
std::optional<int64_t> checkedMul(int64_t a, int64_t b) {
  if (a == 0 || b == 0)
    return int64_t(0);
  if ((a == -1 && b == std::numeric_limits<int64_t>::min()) || (b == -1 && a == std::numeric_limits<int64_t>::min()))
    return std::nullopt;
  const int64_t product = int64_t(uint64_t(a) * uint64_t(b));
  if (product / b != a)
    return std::nullopt;
  return product;
}

//===----------------------------------------------------------------------===//
// A box whose extents are symbols (GemmContract::notMappedOnlyForDynamicExtents).
//===----------------------------------------------------------------------===//

/// A parameter of the contract: an argument (false, argument, 0, 0) or an extent of a root
/// (true, 0, root, dimension).
using ContractSymbol = std::tuple<bool, unsigned, unsigned, unsigned>;

std::string symbolText(const ContractSymbol &symbol) {
  return std::get<0>(symbol) ? "extent " + std::to_string(std::get<3>(symbol)) + " of root " +
                                   std::to_string(std::get<2>(symbol))
                             : "argument " + std::to_string(std::get<1>(symbol));
}

/// constant + the sum of coefficient * symbol.
struct SymbolForm {
  int64_t constant = 0;
  std::map<ContractSymbol, int64_t> terms;
};

/// The least (or the greatest) value of a form over the ranges of its symbols, in 64 bits:
/// nothing when a symbol it reads has no range, or the arithmetic overflows.
std::optional<int64_t> extremeOver(const SymbolForm &form,
                                   const std::map<ContractSymbol, std::pair<int64_t, int64_t>> &ranges, bool least) {
  std::optional<int64_t> value = form.constant;
  for (const auto &[symbol, coefficient] : form.terms) {
    if (coefficient == 0)
      continue;
    auto range = ranges.find(symbol);
    if (range == ranges.end())
      return std::nullopt;
    const bool low = (coefficient > 0) == least;
    std::optional<int64_t> term = checkedMul(coefficient, low ? range->second.first : range->second.second);
    value = term && value ? checkedAdd(*value, *term) : std::nullopt;
    if (!value)
      return std::nullopt;
  }
  return value;
}

/// What the hand-off of a box whose extents are symbols rests on, from the contract alone:
/// the levels are three ascending loops from 0 by 1, each to a constant or to one parameter;
/// every parameter a level runs to is named by the scope the checkers verified the nest over;
/// the record proves the accesses inside their roots; and they are, by the contract's own
/// data, at every value of the parameters that is at least 1, whatever the scope: for every
/// dimension of every view, the greatest subscript plus one, a form of the parameters that
/// does not overflow 64 bits, is at most the extent of the root there, which is known from
/// the root's type or from a conjunct of the runtime guard whose right-hand side does not
/// overflow either; and the least subscript, a form of the parameters as well, is at least 0.
/// Evaluated exactly, in integers: a level takes the values from 0 to its upper bound less one,
/// so a subscript's greatest value is at the last value of each level whose coefficient is
/// positive and the first of the others, its least value the other way round, and a form of
/// the parameters has its least value over [1, the greatest 64-bit value] at a corner.
/// The second evaluation is this tool's own: a record whose guard was taken away is refused
/// here whatever its claim says.
///
/// No range of the scope bounds the run: the lowering guards no range. What the checkers
/// verified (the ordered fold, Theorem 13) they verified over the scope, and the hand-off
/// says so; at other values the tiles rest on the in-bounds claim and on the lowering's own
/// reading of the nest.
void dynamicExtentRefusals(const GemmContract &contract, Refusals &out) {
  if (!contract.box || contract.guard != "true" || contract.levels.size() != 3 || contract.groupAxis) {
    out.push_back("the contract's extents are symbols, and its domain is no box of three levels without a guard");
    return;
  }
  // The ranges of the scope, by parameter: what the checkers verified the nest over.
  std::map<ContractSymbol, std::pair<int64_t, int64_t>> scopeRanges;
  for (const ContractScopeEntry &entry : contract.scope) {
    ContractSymbol symbol = entry.isExtent ? ContractSymbol{true, 0, entry.root, entry.dimension}
                                           : ContractSymbol{false, entry.argument, 0, 0};
    if (entry.lower > entry.upper) {
      out.push_back("the range of " + symbolText(symbol) + " in the contract's scope is empty");
      return;
    }
    auto [at, fresh] = scopeRanges.emplace(symbol, std::make_pair(entry.lower, entry.upper));
    if (!fresh) {
      at->second.first = std::max(at->second.first, entry.lower);
      at->second.second = std::min(at->second.second, entry.upper);
    }
  }
  // The values of the run: a level's upper bound that is a parameter is any value from 1.
  std::map<ContractSymbol, std::pair<int64_t, int64_t>> ranges;
  // Each level: where it stops.
  struct Upper {
    bool constant = false;
    int64_t value = 0;
    ContractSymbol symbol;
  };
  std::array<Upper, 3> upperOf;
  std::array<bool, 3> seen{false, false, false};
  for (unsigned l = 0; l < 3; ++l) {
    const ContractLevel &level = contract.levels[l];
    const int axis = level.axis == 'I' ? 0 : level.axis == 'J' ? 1 : level.axis == 'K' ? 2 : -1;
    if (axis < 0 || seen[axis] || level.descending || level.stride != 1 || !level.lower || *level.lower != 0) {
      out.push_back("level " + std::to_string(l) + " of the contract is no ascending loop from 0 by 1 of one of I, "
                    "J and K");
      return;
    }
    seen[axis] = true;
    if (level.upper) {
      if (*level.upper < 1) {
        out.push_back("level " + std::to_string(l) + " of the contract has no value");
        return;
      }
      upperOf[l].constant = true;
      upperOf[l].value = *level.upper;
      continue;
    }
    const ContractParametricExtent *extent = nullptr;
    for (const ContractParametricExtent &one : contract.parametricExtents)
      if (one.level == l)
        extent = &one;
    const ContractBoundParameter *parameter =
        extent && extent->affine && extent->uniformOverGroups && !extent->movesWithOuterLevels &&
                extent->lowerConstant == 0 && extent->lowerParameters.empty() && extent->upperConstant == 0 &&
                extent->upperParameters.size() == 1 && extent->upperParameters[0].coefficient == 1
            ? &extent->upperParameters[0]
            : nullptr;
    if (parameter && parameter->source == "argument" && parameter->argument)
      upperOf[l].symbol = ContractSymbol{false, *parameter->argument, 0, 0};
    else if (parameter && parameter->source == "extent" && parameter->root && parameter->dimension)
      upperOf[l].symbol = ContractSymbol{true, 0, *parameter->root, *parameter->dimension};
    else {
      out.push_back("the upper bound of level " + std::to_string(l) + " of the contract is neither a constant nor "
                    "one argument of the function or one extent of a root, taken once");
      return;
    }
    if (!scopeRanges.count(upperOf[l].symbol)) {
      out.push_back("level " + std::to_string(l) + " of the contract runs to " + symbolText(upperOf[l].symbol) +
                    ", which has no range in the contract's scope: the checkers verified the nest at no value of it");
      return;
    }
    ranges[upperOf[l].symbol] = {1, std::numeric_limits<int64_t>::max()};
    // The range the level's own entry repeats is the scope's.
    if (auto range = scopeRanges.find(upperOf[l].symbol);
        !parameter->scope || parameter->scope->first != range->second.first ||
        parameter->scope->second != range->second.second) {
      out.push_back("level " + std::to_string(l) + " of the contract gives " + symbolText(upperOf[l].symbol) +
                    " another range than the contract's scope does");
      return;
    }
  }
  // The record's own claim.
  if (!contract.dynamicBounds || contract.dynamicBounds->inBoundsStatus != "PROVEN" ||
      contract.dynamicBounds->inBoundsTier != "SYMBOLIC") {
    out.push_back("the contract's extents are symbols, and the record does not prove that every access of the nest "
                  "is inside its root (gemm.dynamic_bounds.in_bounds)");
    return;
  }
  // The same, from the contract's own data.
  const std::pair<const char *, const ContractView *> views[3] = {
      {"C", &contract.c}, {"A", &contract.a}, {"B", &contract.b}};
  for (const auto &[name, view] : views) {
    if (!view->proved || !view->affine) {
      out.push_back(std::string("the view of ") + name + " has no proved affine closed form, and a box whose extents "
                    "are symbols is lowered by closed forms only");
      continue;
    }
    const std::vector<int64_t> *fixed = nullptr;
    for (const auto &[id, extents] : contract.rootExtents)
      if (id == view->root.id)
        fixed = &extents;
    for (size_t d = 0; d < view->dimensions.size(); ++d) {
      const ContractViewDimension &dimension = view->dimensions[d];
      const std::string where = "dimension " + std::to_string(d) + " of the view of " + name;
      bool readable = dimension.affine && dimension.parameters == 0;
      // The greatest subscript plus one, and the least subscript, as forms of the parameters. A
      // level takes every value from 0 to its upper bound less one: a positive coefficient moves
      // the greatest value, a negative one the least.
      SymbolForm needed, lowest;
      std::optional<int64_t> constant = checkedAdd(dimension.constant, 1);
      std::optional<int64_t> lowestConstant = dimension.constant;
      for (const auto &[level, coefficient] : dimension.levels) {
        readable = readable && level < 3;
        if (!readable)
          break;
        if (coefficient == 0)
          continue;
        std::optional<int64_t> &moved = coefficient > 0 ? constant : lowestConstant;
        SymbolForm &form = coefficient > 0 ? needed : lowest;
        if (upperOf[level].constant) {
          std::optional<int64_t> last = checkedMul(coefficient, upperOf[level].value - 1);
          moved = moved && last ? checkedAdd(*moved, *last) : std::nullopt;
        } else {
          // coefficient * (parameter - 1).
          std::optional<int64_t> negated = checkedMul(coefficient, -1);
          moved = moved && negated ? checkedAdd(*moved, *negated) : std::nullopt;
          std::optional<int64_t> sum = checkedAdd(form.terms[upperOf[level].symbol], coefficient);
          if (!sum)
            moved = std::nullopt;
          else
            form.terms[upperOf[level].symbol] = *sum;
        }
      }
      if (!readable || !constant || !lowestConstant) {
        out.push_back(where + (readable ? " has bounds that overflow 64 bits"
                                        : " is no affine form of the three levels alone") +
                      ": whether it stays inside its root is not evaluated here");
        continue;
      }
      // Never below 0: the least subscript, at its least over the values of the run. No conjunct
      // of the runtime guard bounds a parameter from above, so a negative coefficient on a
      // level that runs to a parameter is refused here.
      lowest.constant = *lowestConstant;
      if (std::optional<int64_t> least = extremeOver(lowest, ranges, /*least=*/true); !least || *least < 0) {
        out.push_back(where + " is not kept at 0 or above: " +
                      (least ? "its least subscript is " + std::to_string(*least) + " at some value of the run"
                             : std::string("its least subscript overflows 64 bits at some value of the run")));
        continue;
      }
      needed.constant = *constant;
      std::optional<int64_t> most = extremeOver(needed, ranges, /*least=*/false);
      bool inside = false;
      // The extent the root's type fixes.
      if (most && fixed && d < fixed->size() && (*fixed)[d] >= 0)
        inside = *most <= (*fixed)[d];
      // A conjunct of the runtime guard on this extent: guard - needed is never negative.
      for (size_t g = 0; !inside && most && g < contract.dynamicBounds->guards.size(); ++g) {
        const ContractExtentGuard &guard = contract.dynamicBounds->guards[g];
        if (int(guard.root) != view->root.id || guard.dimension != d)
          continue;
        SymbolForm slack, right;
        right.constant = guard.constant;
        std::optional<int64_t> difference = checkedAdd(guard.constant, -needed.constant);
        bool evaluated = difference.has_value() && needed.constant != std::numeric_limits<int64_t>::min();
        for (const ContractGuardTerm &term : guard.terms) {
          ContractSymbol symbol = term.isExtent ? ContractSymbol{true, 0, term.root, term.dimension}
                                                : ContractSymbol{false, term.argument, 0, 0};
          std::optional<int64_t> sum = checkedAdd(slack.terms[symbol], term.coefficient);
          evaluated = evaluated && sum.has_value();
          if (sum)
            slack.terms[symbol] = *sum;
          std::optional<int64_t> rightSum = checkedAdd(right.terms[symbol], term.coefficient);
          evaluated = evaluated && rightSum.has_value() && term.coefficient >= 0;
          if (rightSum)
            right.terms[symbol] = *rightSum;
        }
        // The guard's right-hand side is in 64 bits at every value: it compares what it says.
        evaluated = evaluated && guard.constant >= 0 && extremeOver(right, ranges, /*least=*/false).has_value();
        for (const auto &[symbol, coefficient] : needed.terms) {
          std::optional<int64_t> sum = checkedAdd(slack.terms[symbol], -coefficient);
          evaluated = evaluated && sum.has_value();
          if (sum)
            slack.terms[symbol] = *sum;
        }
        if (!evaluated)
          continue;
        slack.constant = *difference;
        std::optional<int64_t> least = extremeOver(slack, ranges, /*least=*/true);
        inside = least && *least >= 0;
      }
      if (!inside)
        out.push_back(where + " is not kept inside root " + std::to_string(view->root.id) +
                      " by the contract's runtime guard: " +
                      (most ? std::string("neither the root's type nor a conjunct of the guard says the extent is "
                                          "as much as its greatest subscript plus one at every value of the run")
                            : std::string("its greatest subscript plus one overflows 64 bits at some value of the "
                                          "run")));
    }
  }
}

/// The hand-off's lines of a box whose extents are symbols.
std::string dynamicLines(const GemmContract &contract) {
  std::string out = "extents:";
  const char *names[3] = {"M", "N", "K"};
  const char axes[3] = {'I', 'J', 'K'};
  std::string atLeast;
  for (unsigned a = 0; a < 3; ++a) {
    out += std::string(a ? ", " : " ") + names[a] + " ";
    std::optional<unsigned> level = contract.levelOf(axes[a]);
    if (level && contract.levels[*level].upper) {
      out += std::to_string(*contract.levels[*level].upper);
      continue;
    }
    const ContractBoundParameter *parameter = nullptr;
    for (const ContractParametricExtent &extent : contract.parametricExtents)
      if (level && extent.level == *level && extent.upperParameters.size() == 1)
        parameter = &extent.upperParameters[0];
    if (!parameter) {
      out += "?";
      continue;
    }
    const std::string name =
        parameter->source == "extent" && parameter->root && parameter->dimension
            ? "extent " + std::to_string(*parameter->dimension) + " of root " + std::to_string(*parameter->root)
            : "argument " + std::to_string(parameter->argument.value_or(0));
    out += name;
    atLeast += "runtime guard: " + name + " >= 1\n";
  }
  out += "\ndynamic: the extents are values of the run; the lowering compares each level's upper bound with the "
         "nest's own, and runs the tiles where the runtime guard holds, at every value of the extents, the nest as "
         "written elsewhere\n";
  for (const ContractScopeEntry &entry : contract.scope)
    out += std::string("verified scope: ") +
           (entry.isExtent ? "extent " + std::to_string(entry.dimension) + " of root " + std::to_string(entry.root)
                           : "argument " + std::to_string(entry.argument)) +
           " in [" + std::to_string(entry.lower) + ", " + std::to_string(entry.upper) + "]\n";
  out += "beyond the verified scope: the checkers' claims (the ordered fold, Theorem 13) are of the scope alone; at "
         "other values the tiles rest on gemm.dynamic_bounds.in_bounds, proved at every value, and on the "
         "lowering's own reading of the nest as one multiply-accumulate\n";
  out += atLeast;
  if (contract.dynamicBounds)
    for (const ContractExtentGuard &guard : contract.dynamicBounds->guards)
      out += "runtime guard: " + printExtentGuard(guard) + "\n";
  return out;
}

/// Whether a level of the contract is of the batch axis P.
bool hasBatchLevel(const GemmContract &contract) {
  return std::any_of(contract.levels.begin(), contract.levels.end(),
                     [](const ContractLevel &level) { return level.axis == 'P'; });
}

/// M, N and K: the box's extents, or for a batched contract the extents of its levels of I, J
/// and K; 1 for a coordinate that has one value and no level.
std::string extentsLine(const GemmContract &contract) {
  std::array<uint64_t, 3> extents{0, 0, 0};
  if (contract.extents) {
    extents = *contract.extents;
  } else {
    const char axes[3] = {'I', 'J', 'K'};
    for (unsigned a = 0; a < 3; ++a) {
      if (contract.notMappedOnlyForUnitAxes && contract.unitAxes[a])
        extents[a] = 1;
      else if (std::optional<unsigned> level = contract.levelOf(axes[a]); level && contract.levels[*level].extent)
        extents[a] = *contract.levels[*level].extent;
    }
  }
  return "extents: M " + std::to_string(extents[0]) + ", N " + std::to_string(extents[1]) + ", K " +
         std::to_string(extents[2]) + "\n";
}

/// Whether, with the batch levels around the GEMM in the levels' order (`down[b]`: the b-th of
/// them run from its last value to its first), every cell of C gets its contributions in the
/// order the levels give them. The levels are the nest's loops, outermost first; along the
/// contributions of each cell in that order, the place of the batch iteration among the batch
/// levels must never go back. Evaluated at every point of the levels, from the record's own
/// data: nothing when a level's bounds are no constants, a dimension of C is no affine form of
/// the levels, the points are more than `limit`, or 64 bits overflow.
std::optional<bool> batchOrderKept(const GemmContract &contract, const std::vector<bool> &down, uint64_t limit) {
  uint64_t points = 1;
  std::vector<size_t> batchOf(contract.levels.size(), 0); // per level: its place among the batch levels
  size_t batchLevels = 0;
  for (size_t l = 0; l < contract.levels.size(); ++l) {
    const ContractLevel &level = contract.levels[l];
    if (!level.lower || !level.extent || level.descending || *level.extent == 0 || *level.extent > limit)
      return std::nullopt;
    points *= *level.extent;
    if (points > limit)
      return std::nullopt;
    if (level.axis == 'P')
      batchOf[l] = batchLevels++;
  }
  for (const ContractViewDimension &dimension : contract.c.dimensions)
    if (!dimension.affine || dimension.parameters != 0)
      return std::nullopt;
  std::map<std::vector<int64_t>, std::vector<uint64_t>> latest; // per cell: its latest batch iteration's place
  std::vector<uint64_t> ordinal(contract.levels.size(), 0);
  while (true) {
    std::vector<int64_t> value(contract.levels.size());
    std::vector<uint64_t> place(batchLevels, 0);
    for (size_t l = 0; l < contract.levels.size(); ++l) {
      const ContractLevel &level = contract.levels[l];
      std::optional<int64_t> step = checkedMul(int64_t(level.stride), int64_t(ordinal[l]));
      std::optional<int64_t> at = step ? checkedAdd(*level.lower, *step) : std::nullopt;
      if (!at)
        return std::nullopt;
      value[l] = *at;
      if (level.axis == 'P')
        place[batchOf[l]] = down[batchOf[l]] ? *level.extent - 1 - ordinal[l] : ordinal[l];
    }
    std::vector<int64_t> cell;
    for (const ContractViewDimension &dimension : contract.c.dimensions) {
      std::optional<int64_t> index = dimension.constant;
      for (const auto &[level, coefficient] : dimension.levels) {
        if (level >= value.size())
          return std::nullopt;
        std::optional<int64_t> term = checkedMul(coefficient, value[level]);
        index = index && term ? checkedAdd(*index, *term) : std::nullopt;
      }
      if (!index)
        return std::nullopt;
      cell.push_back(*index);
    }
    auto [slot, first] = latest.try_emplace(std::move(cell), place);
    if (!first) {
      if (place < slot->second)
        return false;
      slot->second = place;
    }
    size_t l = contract.levels.size();
    while (l > 0) {
      --l;
      if (++ordinal[l] < *contract.levels[l].extent)
        break;
      ordinal[l] = 0;
      if (l == 0)
        return true;
    }
    if (contract.levels.empty())
      return true;
  }
}

/// Ordered output batches: whether, at every value of the outermost level, two outputs of the
/// GEMM over the other levels are two cells of C. An output is a point of the other levels of I
/// and J; its cell is the record's view of C there. Evaluated at every point of the levels,
/// from the record's own data: nothing when a level's bounds are no constants, a dimension of C
/// is no affine form of the levels, the points are more than `limit`, or 64 bits overflow.
std::optional<bool> outputsApartWithinOutermost(const GemmContract &contract, uint64_t limit) {
  if (contract.levels.empty())
    return std::nullopt;
  uint64_t points = 1;
  for (const ContractLevel &level : contract.levels) {
    if (!level.lower || !level.extent || level.descending || *level.extent == 0 || *level.extent > limit)
      return std::nullopt;
    points *= *level.extent;
    if (points > limit)
      return std::nullopt;
  }
  for (const ContractViewDimension &dimension : contract.c.dimensions)
    if (!dimension.affine || dimension.parameters != 0)
      return std::nullopt;
  std::map<std::vector<int64_t>, std::vector<int64_t>> outputOf; // per (outermost value, cell): its output
  std::vector<uint64_t> ordinal(contract.levels.size(), 0);
  while (true) {
    std::vector<int64_t> value(contract.levels.size());
    for (size_t l = 0; l < contract.levels.size(); ++l) {
      const ContractLevel &level = contract.levels[l];
      std::optional<int64_t> step = checkedMul(int64_t(level.stride), int64_t(ordinal[l]));
      std::optional<int64_t> at = step ? checkedAdd(*level.lower, *step) : std::nullopt;
      if (!at)
        return std::nullopt;
      value[l] = *at;
    }
    std::vector<int64_t> key{value[0]}, output;
    for (const ContractViewDimension &dimension : contract.c.dimensions) {
      std::optional<int64_t> index = dimension.constant;
      for (const auto &[level, coefficient] : dimension.levels) {
        if (level >= value.size())
          return std::nullopt;
        std::optional<int64_t> term = checkedMul(coefficient, value[level]);
        index = index && term ? checkedAdd(*index, *term) : std::nullopt;
      }
      if (!index)
        return std::nullopt;
      key.push_back(*index);
    }
    for (size_t l = 1; l < contract.levels.size(); ++l)
      if (contract.levels[l].axis == 'I' || contract.levels[l].axis == 'J')
        output.push_back(value[l]);
    auto [slot, first] = outputOf.try_emplace(std::move(key), output);
    if (!first && slot->second != output)
      return false;
    size_t l = contract.levels.size();
    while (l > 0) {
      --l;
      if (++ordinal[l] < *contract.levels[l].extent)
        break;
      ordinal[l] = 0;
      if (l == 0)
        return true;
    }
  }
}

/// Whether a batch level of the contract is not among its outermost levels.
bool batchAmongLevels(const GemmContract &contract) {
  size_t batchLevels = 0;
  bool among = false;
  for (size_t l = 0; l < contract.levels.size(); ++l)
    if (contract.levels[l].axis == 'P') {
      among = among || l != batchLevels;
      ++batchLevels;
    }
  return among;
}

class SystolicBackend final : public IGemmBackend {
public:
  const char *name() const override { return "systolic"; }

  Refusals checkStatic(const GemmContract &contract) const override {
    Refusals out = commonStaticRefusals(contract);
    const bool stepped = contract.notMappedOnlyForStrides;
    const bool tables = contract.notMappedOnlyForViews;
    const bool unit = contract.notMappedOnlyForUnitAxes;
    const size_t unitCount = unit ? size_t(contract.unitAxes[0]) + contract.unitAxes[1] + contract.unitAxes[2] : 0;
    const bool batched = contract.notMappedOnlyForBatch || (stepped && contract.levelOf('P').has_value()) ||
                         (stepped && contract.levels.size() > 3) || (unit && hasBatchLevel(contract));
    const bool splitAxes = contract.notMappedOnlyForSplitAxes;
    const bool splitStepped = splitAxes && contract.splitAxesStepped;
    const bool shared = contract.notMappedOnlyForSharedCells;
    // A box whose extents are symbols: its scope is what the checkers verified, and bounds no run.
    const bool dynamic = contract.notMappedOnlyForDynamicExtents;
    if (contract.status == "VERIFIED_NOT_MAPPED" && !tables && !batched && !splitAxes && !stepped && !unit &&
        !shared && !dynamic) {
      // The record's first refusal, as the gate prints it; of a record that is batched or has a
      // coordinate without a level and says more, the first refusal that is neither.
      std::string first = !contract.refusalBeyondBatchAndUnit.empty()
                              ? contract.refusalBeyondBatchAndUnit
                              : contract.refusals.empty() ? std::string() : contract.refusals.front();
      out.push_back("the record is VERIFIED_NOT_MAPPED, and not only for views without a closed form, for "
                    "a batch coordinate, for an axis of more than one level, for an axis without a level, for a "
                    "loop's step or for outputs of a box that may share a cell" +
                    (first.empty() ? std::string() : ": " + first));
    } else if (contract.status == "VERIFIED" && !contract.refusals.empty()) {
      out.push_back("the record has refusals: " + contract.refusals.front());
    }
    if (!contract.scope.empty() && !dynamic)
      out.push_back("the contract's claims hold for a range of arguments only, and this lowering is for every value");
    if (contract.distinctIsPremise && !contract.distinct.empty())
      out.push_back("the contract assumes arguments pairwise distinct, and this lowering checks no such premise");
    // A guard is taken only as what the levels' strides say (a loop that steps by more than
    // one); its text is read by no one, and the lowering reads the steps from the nest.
    if (contract.guard != "true" && !stepped && !splitStepped)
      out.push_back("the contract's domain has a guard");
    if (batched) {
      // The other project keeps one to three batch loops, ascending and of constant bounds,
      // around a band of loops of constant bounds, one for each coordinate that has a level.
      size_t batchLevels = 0;
      bool constant = true;
      std::vector<size_t> among;   // the batch levels that are not among the outermost
      std::vector<size_t> sharing; // those of them that C reads in no dimension of its own
      for (size_t l = 0; l < contract.levels.size(); ++l) {
        const ContractLevel &level = contract.levels[l];
        if (level.axis == 'P') {
          if (l != batchLevels)
            among.push_back(l);
          ++batchLevels;
        }
        constant = constant && level.extent && !level.descending;
      }
      if (batchLevels > 3)
        out.push_back("the contract has " + std::to_string(batchLevels) +
                      " batch levels, and the lowering keeps one to three batch loops");
      // A batch level among the GEMM's levels: the lowering moves its loop around the tiles,
      // out of the loops around it. Where C reads the level in a dimension of its own, one that
      // reads no other level, no two of its iterations write one cell, and the order of every
      // cell's sum is kept. The lowering reads that off the nest's own indices; here it is the
      // record's view of C.
      for (size_t l : among) {
        bool own = false;
        for (const ContractViewDimension &dimension : contract.c.dimensions) {
          if (!dimension.affine || dimension.parameters != 0)
            continue;
          bool reads = false, others = false;
          for (const auto &[level, coefficient] : dimension.levels) {
            if (coefficient == 0)
              continue;
            (level == l ? reads : others) = true;
          }
          own = own || (reads && !others);
        }
        if (!own)
          sharing.push_back(l);
      }
      // Two iterations of such a level may write one cell. Taken when every cell's contributions
      // keep their order with the batch loops around the tiles, each such loop upward or
      // downward (the lowering evaluates the same of the nest and picks the direction); refused
      // when no direction keeps it; left to the lowering when it cannot be evaluated here.
      if (!sharing.empty() && sharing.size() <= 3 && batchLevels <= 3) {
        std::vector<size_t> placeOf; // the place of each sharing level among the batch levels
        size_t seen = 0;
        for (size_t l = 0; l < contract.levels.size(); ++l)
          if (contract.levels[l].axis == 'P') {
            if (std::find(sharing.begin(), sharing.end(), l) != sharing.end())
              placeOf.push_back(seen);
            ++seen;
          }
        bool kept = false, decided = true;
        for (unsigned mask = 0; mask < (1u << placeOf.size()) && !kept && decided; ++mask) {
          std::vector<bool> down(batchLevels, false);
          for (size_t n = 0; n < placeOf.size(); ++n)
            down[placeOf[n]] = (mask >> n) & 1;
          std::optional<bool> one = batchOrderKept(contract, down, uint64_t(1) << 20);
          decided = one.has_value();
          kept = one.value_or(false);
        }
        if (decided && !kept)
          out.push_back("batch level " + std::to_string(sharing.front()) + " of the contract is not among its "
                        "outermost levels, and two of its iterations write one cell of C: with its loop around the "
                        "tiles, upward or downward, that cell's contributions would come in another order");
      }
      if (!constant || contract.levels.size() != batchLevels + 3 - unitCount)
        out.push_back(unitCount == 0 ? "the contract's levels are not ascending loops of constant bounds, three "
                                       "inside the batch levels"
                                     : "the contract's levels are not ascending loops of constant bounds, one for "
                                       "each of its coordinates that has a level, with the batch levels");
    } else if (unit) {
      // A coordinate with one value and no level: the others are a loop each, ascending, of
      // constant bounds and step 1.
      bool loops = contract.levels.size() == 3 - unitCount;
      for (const ContractLevel &level : contract.levels)
        loops = loops && level.extent && !level.descending && level.stride == 1 &&
                (level.axis == 'I' || level.axis == 'J' || level.axis == 'K');
      if (!loops)
        out.push_back("the contract's levels are not ascending loops of constant bounds and step 1, one for each of "
                      "its coordinates that has a level");
    } else if (splitAxes) {
      // The other project reads from the nest what each further level is, and takes ascending
      // loops of constant bounds only.
      // A level without constant bounds must be one whose window moves with outer levels.
      for (size_t l = 0; l < contract.levels.size(); ++l) {
        const ContractLevel &level = contract.levels[l];
        bool moving = false;
        for (const ContractParametricExtent &extent : contract.parametricExtents)
          moving = moving || (extent.level == l && extent.movesWithOuterLevels);
        if (level.descending || (!level.extent && !moving)) {
          out.push_back("the contract's levels are not all ascending loops of constant bounds, or coordinates "
                        "whose window moves with an outer level");
          break;
        }
        // A level that steps by more than one is a loop of constant bounds: a tile loop, or a
        // digit.
        if (level.stride > 1 && !level.extent) {
          out.push_back("a level of the contract has a stride above 1 and no constant bounds");
          break;
        }
      }
      // A window that moves with one outer level of constant bounds (a tile's, or a coordinate
      // over two loops): its windows, at every value that level takes, must partition one range,
      // each nonempty and each beginning where the one before ends. That is what the lowering
      // checks of the nest's own loops; here it is the record's word, and a record whose windows
      // leave a value out or hold one twice is refused before the hand-off.
      for (const ContractParametricExtent &extent : contract.parametricExtents) {
        if (!extent.movesWithOuterLevels || extent.windowLower.empty() || extent.windowUpper.empty())
          continue;
        std::optional<unsigned> outer;
        bool one = true;
        for (const auto *side : {&extent.windowLower, &extent.windowUpper})
          for (const ContractParametricExtent::WindowForm &form : *side)
            for (const auto &[level, coefficient] : form.levels) {
              one = one && (!outer || *outer == level);
              outer = level;
            }
        if (!one || !outer || *outer >= contract.levels.size())
          continue; // Not one outer level: the lowering reads such a window from the nest.
        const ContractLevel &tile = contract.levels[*outer];
        if (!tile.lower || !tile.extent || *tile.extent > (uint64_t(1) << 20))
          continue;
        auto at = [](const std::vector<ContractParametricExtent::WindowForm> &forms, int64_t value,
                     bool greatest) -> std::optional<int64_t> {
          std::optional<int64_t> out;
          for (const ContractParametricExtent::WindowForm &form : forms) {
            std::optional<int64_t> sum = form.constant;
            for (const auto &[level, coefficient] : form.levels) {
              std::optional<int64_t> term = checkedMul(coefficient, value);
              sum = sum && term ? checkedAdd(*sum, *term) : std::nullopt;
            }
            if (!sum)
              return std::nullopt;
            out = !out ? *sum : greatest ? std::max(*out, *sum) : std::min(*out, *sum);
          }
          return out;
        };
        std::string problem;
        int64_t end = 0;
        for (uint64_t n = 0; n < *tile.extent && problem.empty(); ++n) {
          std::optional<int64_t> offset = checkedMul(int64_t(n), int64_t(tile.stride));
          std::optional<int64_t> value = offset ? checkedAdd(*tile.lower, *offset) : std::nullopt;
          std::optional<int64_t> low = value ? at(extent.windowLower, *value, true) : std::nullopt;
          std::optional<int64_t> high = value ? at(extent.windowUpper, *value, false) : std::nullopt;
          const std::string where = "at " + (value ? std::to_string(*value) : std::string("?")) + " of level " +
                                    std::to_string(*outer);
          if (!low || !high)
            problem = "overflow 64-bit arithmetic";
          else if (*low >= *high)
            problem = "are not all one range: the window " + where + " is empty";
          else if (n > 0 && *low > end)
            problem = "leave values out: the window " + where + " begins at " + std::to_string(*low) +
                      ", and the one before ends at " + std::to_string(end);
          else if (n > 0 && *low < end)
            problem = "overlap: the window " + where + " begins at " + std::to_string(*low) +
                      ", and the one before ends at " + std::to_string(end);
          else
            end = *high;
        }
        if (!problem.empty())
          out.push_back("the windows of level " + std::to_string(extent.level) + " of the contract " + problem);
      }
    } else if (stepped) {
      for (const ContractLevel &level : contract.levels)
        if (!level.extent || level.descending) {
          out.push_back("the contract's levels are not all ascending loops of constant bounds");
          break;
        }
    } else if (shared) {
      // Ordered output batches: a box of three ascending levels of constant bounds and step 1,
      // whose outermost becomes the batch loop. The nest's order is kept, the level being the
      // outermost; what must hold is that the outputs of one of its iterations are different
      // cells, which the lowering checks of the nest's own indices and is asked here of the
      // record's view of C. Left to the lowering where it cannot be evaluated here.
      bool loops = contract.levels.size() == 3 && contract.box && contract.extents.has_value();
      for (const ContractLevel &level : contract.levels)
        loops = loops && level.extent && !level.descending && level.stride == 1 &&
                (level.axis == 'I' || level.axis == 'J' || level.axis == 'K');
      if (!loops)
        out.push_back("the contract's outputs may share a cell of C, and its levels are not a box of three "
                      "ascending loops of constant bounds and step 1");
      else if (outputsApartWithinOutermost(contract, uint64_t(1) << 20) == std::optional<bool>(false))
        out.push_back("two outputs of one iteration of level 0 of the contract share a cell of C: with that level's "
                      "loop kept as a batch loop, the GEMM of one of its iterations would write a cell twice");
    } else if (dynamic) {
      dynamicExtentRefusals(contract, out);
    } else {
      if (!contract.box)
        out.push_back("the contract's domain is no box");
      if (!contract.extents)
        out.push_back("the extents M, N and K are not constants");
      if (contract.groupAxis)
        out.push_back("the contract has a group axis, and it is not mapped only for that");
    }
    return out;
  }

  Refusals checkRuntime(const GemmContract &contract, const RuntimeBindings &bindings) const override {
    Refusals out = checkStatic(contract);
    Refusals premises = commonRuntimeRefusals(contract, bindings);
    out.insert(out.end(), premises.begin(), premises.end());
    return out;
  }

  Refusals handoff(const GemmContract &contract, const BackendOptions &options,
                   std::string &artifact) const override {
    artifact.clear();
    Refusals out = checkStatic(contract);
    // An element-wise nest: every level a batch level, I, J and K of one value each. A policy
    // of the hand-off, not a refusal of the contract.
    const bool elementWise = contract.notMappedOnlyForUnitAxes && contract.unitAxes[0] && contract.unitAxes[1] &&
                             contract.unitAxes[2];
    if (elementWise && !options.allowScalarElementwise)
      out.push_back("every level of the contract is a batch level and each of their points is one "
                    "multiply-accumulate (an element-wise nest: a GEMM of 1 x 1 x 1 per iteration), which is "
                    "handed off only with --allow-scalar-elementwise-offload");
    if (options.recordsPath.empty())
      out.push_back("the hand-off names a records file: give --records=FILE");
    if (options.inputPath.empty() || options.inputPath == "-")
      out.push_back("the hand-off names the input file, and the input is the standard input");
    if (!out.empty())
      return out;
    artifact = "handoff: " + contract.where() + ", binding sha256 " + contract.bindingSha256 + "\n" +
               (contract.notMappedOnlyForDynamicExtents
                    ? dynamicLines(contract)
                    : contract.notMappedOnlyForSplitAxes || contract.notMappedOnlyForStrides ? std::string()
                                                                                             : extentsLine(contract)) +
               (contract.notMappedOnlyForStrides
                    ? "steps: a level has a stride above 1; the lowering reads each loop's step from the nest and "
                      "compares it with the level's stride\n"
                    : "") +
               (contract.notMappedOnlyForSplitAxes
                    ? "levels: an axis has more than one level; the lowering reads from the nest whether a further "
                      "loop is the second digit of a coordinate or repeats the GEMM, and may refuse there\n"
                    : "") +
               (contract.notMappedOnlyForSplitAxes && contract.splitAxesStepped
                    ? "tiles: a level has a stride above 1; the lowering reads each loop's step and each window's "
                      "bounds from the nest, compares them with the record's, and takes a tile loop only when the "
                      "windows of its tiles partition the coordinate's range, each value once\n"
                    : "") +
               (contract.notMappedOnlyForUnitAxes
                    ? std::string("unit: ") + (contract.unitAxes[0] ? "I " : "") + (contract.unitAxes[1] ? "J " : "") +
                          (contract.unitAxes[2] ? "K " : "") +
                          (int(contract.unitAxes[0]) + contract.unitAxes[1] + contract.unitAxes[2] == 1
                               ? "has one value and no level; the lowering takes it as one value"
                               : "have one value each and no level; the lowering takes each as one value") +
                          ", and a loop of the nest that the record has no level for must run exactly once, which "
                          "the lowering evaluates from its bounds\n"
                    : "") +
               (contract.notMappedOnlyForBatch || (contract.notMappedOnlyForUnitAxes && hasBatchLevel(contract))
                    ? "batch: the batch loops are kept around the tiles, one GEMM per iteration of theirs\n"
                    : "") +
               (batchAmongLevels(contract)
                    ? "batch: a batch level is among the GEMM's levels; the lowering moves its loop around the tiles "
                      "when the nest's C reads its counter in a dimension of its own, or else when every cell's "
                      "contributions keep their order with the loop run upward or downward, which it evaluates at "
                      "every iteration of the nest\n"
                    : "") +
               (contract.batchOutputsMayShareCells
                    ? "cells: the record does not prove that the outputs of two batch iterations are two cells of "
                      "C; the lowering checks that C's view is one to one within each batch iteration\n"
                    : "") +
               (contract.notMappedOnlyForUnitAxes && contract.unitAxes[0] && contract.unitAxes[1] &&
                        contract.unitAxes[2]
                    ? "batch: every level is a batch level; the lowering runs one multiply-accumulate per iteration "
                      "of the nest's loops, which stay in their order\n"
                    : "") +
               (contract.notMappedOnlyForSharedCells
                    ? std::string("cells: the record does not prove that two outputs are two cells of C; the lowering "
                                  "reads it as ordered output batches, the loop of level 0 (") +
                          (contract.levels.empty() ? '?' : contract.levels[0].axis) +
                          ") kept as a batch loop and one GEMM over the two other coordinates per iteration, in "
                          "the nest's order, when C's view is one to one within each iteration; where that loop "
                          "or another is a tiling, it evaluates the windows at every tile and takes them only "
                          "when they partition the coordinate's range\n"
                    : "") +
               (contract.notMappedOnlyForViews
                    ? "operands: tables of the nest's addresses (views without a closed form), within the "
                      "lowering's record-table-budget\n"
                    : "operands: the record's closed forms of the views\n") +
               "records: " + options.recordsPath + "\n" +
               "command: systolic-opt " + options.inputPath +
               " --systolic-declare-fpga-fleet --systolic-lower-from-records=\"nest-records=" + options.recordsPath +
               (elementWise ? " scalar-elementwise=true" : "") + "\"\n" +
               "note: the lowering's own records gate, alias gate and floating-point policy run there\n";
    return out;
  }
};

} // namespace

std::unique_ptr<IGemmBackend> createSystolicBackend() { return std::make_unique<SystolicBackend>(); }

} // namespace mlir::gemm_opt::backend
