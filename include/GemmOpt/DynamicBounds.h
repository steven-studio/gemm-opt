//===- DynamicBounds.h - In bounds, for a nest whose extents are symbols -*- C++ -*-===//
//
// A nest whose loops run to a value of the run (for i = 0 to %M, with %M a scalar argument of
// the function or an extent of one of its roots) has a record that is VERIFIED_NOT_MAPPED:
// its levels have no constant extent. What the checkers say of it is about the runs that
// complete, over the record's scope: a range of each argument, and of each extent of a root
// whose type leaves it open (memref<?x?xf32>). They do not say that a run completes. An
// access outside its root is undefined, the run stops there, and Theorem 13 holds of the
// others.
//
// A backend that moves the nest's accesses must know more: that every access is inside its
// root. This file states that as a claim of its own, `gemm.dynamic_bounds.in_bounds`, and
// proves it with the solver, in the bit-vector arithmetic of the index width, as the importer
// states the side condition it negates (an index is outside when index >=u extent):
//
//   for every value of the parameters in the scope that satisfies the runtime guard, and
//   every value of the levels within their bounds, every subscript of C, A and B is below
//   the extent of its root in that dimension.
//
// The runtime guard is a conjunction of `extent(root, d) >=u constant + sum of coefficient *
// parameter`, one for each subscript that the scope alone does not keep inside. The guard
// is a premise, like the scope: a caller checks it at run time, and where it does not hold
// nothing is said. Nothing here changes what the checkers verified, and a record that is not
// of the shape below has no such claim (`applies` stays false).
//
// The shape: VERIFIED_NOT_MAPPED with the ordered fold verified; every refusal a "no constant
// extent: the upper bound of level"; a box of one level each for I, J and K, ascending from
// the constant 0 by 1, each to a constant or to one parameter with coefficient 1 (an argument
// or an extent);
// the three views proved, affine in the levels, reading no parameter.
//
//===----------------------------------------------------------------------===//
#ifndef GEMMOPT_DYNAMICBOUNDS_H
#define GEMMOPT_DYNAMICBOUNDS_H

#include "GeneralizedGemm/NestRecord.h"
#include "GeneralizedGemm/SmtBackend.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir::gemm_opt {

/// The extents of one root of the function, by its type: -1 where the type leaves one open.
struct RootExtents {
  std::vector<int64_t> extents;
};

/// A parameter of the nest in the function's terms: an argument, or an extent of a root.
struct BoundsSymbol {
  bool isExtent = false;
  unsigned argument = 0, root = 0, dimension = 0;
  bool operator<(const BoundsSymbol &other) const;
  std::string name() const; // As a constant of the solver.
  std::string text() const; // As the record prints it.
};

/// Where a level stops: a constant, or a parameter.
struct LevelUpper {
  bool constant = false;
  int64_t value = 0;
  BoundsSymbol symbol;
};

/// What the claim is about, read off a record of the shape above.
struct DynamicBoundsShape {
  unsigned width = 0;
  std::vector<LevelUpper> upperOf; // By level.
};

/// Whether `record` has the shape above (the claim applies to it), and then what its levels
/// run to. It asks nothing of the solver. analyzeDynamicBounds and the rule fast path
/// (GemmOpt/RuleFastPathMatcher.h) both start from it, so the two agree on which nests have
/// the claim.
bool dynamicBoundsShape(const generalized_gemm::NestRecord &record, const std::vector<RootExtents> &roots,
                        DynamicBoundsShape &shape);

/// Sets `record.dynamicBounds`, with `verifiedBy` "live_z3" when the claim applies: the solver
/// is asked about each subscript of this nest. `roots` is indexed by the function's root ids.
void analyzeDynamicBounds(generalized_gemm::NestRecord &record, const std::vector<RootExtents> &roots,
                          generalized_gemm::SmtBackend &backend, const generalized_gemm::SmtLimits &limits);

} // namespace mlir::gemm_opt

#endif // GEMMOPT_DYNAMICBOUNDS_H
