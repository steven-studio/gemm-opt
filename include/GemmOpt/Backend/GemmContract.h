//===- GemmContract.h - What a backend is told of a verified nest -*- C++ -*-===//
//
// A contract is the part of one nest record (GeneralizedGemm/NestRecord.h, schema
// generalized-gemm-nest/2) that a backend reads, as plain data: the roles of the nest's
// levels, the extents, the views of C, A and B, the update, the premises (scope, distinct
// groups, separations), and the binding of the nest the record is about.
//
// In the gemm-opt tool a contract is made by contractFromRecord (ContractFromRecord.h) and
// by nothing else: only for a nest of the input whose binding, recomputed from the input,
// is the record's, and whose record verifies the ordered fold at the symbolic tier. The
// type itself is a plain struct, so a test can build one by hand; a backend must therefore
// never treat a contract as more than what its fields say.
//
// This header and everything a backend's checks need are free of LLVM and MLIR, so the
// host shim of a backend can use them without linking either.
//
// The epilogue: the record schema has no field for one, and no semantics of an epilogue is
// defined yet. The field is a reserved slot. contractFromRecord leaves it empty, and every
// backend refuses a contract in which it is set.
//
//===----------------------------------------------------------------------===//
#ifndef GEMMOPT_BACKEND_GEMMCONTRACT_H
#define GEMMOPT_BACKEND_GEMMCONTRACT_H

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::gemm_opt::backend {

/// One level of the nest's order, outermost first: lower <= value < upper.
struct ContractLevel {
  char axis = '?'; // 'P', 'I', 'J', 'K', or 'R' for a level that is no coordinate.
  bool descending = false, isSigned = false;
  std::optional<int64_t> lower, upper; // Set when the bound is a constant.
  std::optional<uint64_t> extent;      // Set when both are.
  std::string lowerText, upperText;    // The bound as the record prints it, when no constant.
  /// The level takes lower, lower + stride, ... below upper (the record's `stride`, which the
  /// verified coordinate order gives it); 1 when the record has none.
  uint64_t stride = 1;
};

/// One dimension of a view: constant + the sum of coefficient * level value.
struct ContractViewDimension {
  bool affine = false;
  int64_t constant = 0;
  std::vector<std::pair<unsigned, int64_t>> levels; // Level, coefficient.
  unsigned parameters = 0;                          // How many parameters the form reads.
  std::string form;
};

/// A memory root of the function, as the record names it.
struct ContractRoot {
  int id = -1;
  bool argument = false; // An argument of the function, or an allocation.
  unsigned argNumber = 0;
  bool noalias = false;
  std::string type;
};

struct ContractView {
  ContractRoot root;
  bool proposed = false, affine = false;
  bool proved = false; // The closed forms are proven at the symbolic tier.
  std::vector<ContractViewDimension> dimensions;
};

struct ContractGroupAxis {
  unsigned level = 0;
  bool descending = false;
  std::optional<int64_t> lower;
  std::optional<uint64_t> extent;
};

/// A parameter a bound reads, in the function's terms.
struct ContractBoundParameter {
  int64_t coefficient = 0;
  std::string source; // "argument", "extent" or "value".
  std::optional<unsigned> argument;
  std::optional<unsigned> root, dimension;          // For "extent": which extent of which root.
  std::optional<std::pair<int64_t, int64_t>> scope; // Inclusive, when the record has one.
};

/// A level of axis I, J or K whose bound is no constant.
struct ContractParametricExtent {
  unsigned level = 0;
  char axis = '?';
  std::string symbol;
  bool affine = false, uniformOverGroups = false;
  int64_t lowerConstant = 0, upperConstant = 0;
  std::vector<ContractBoundParameter> lowerParameters, upperParameters;
  /// The record gives both bounds as affine in the values of outer levels, or as the greatest
  /// (lower) and the least (upper) of such forms (its `level_bounds`): the window of a level
  /// whose value is a coordinate over several loops, or of a tile.
  bool movesWithOuterLevels = false;
  /// With movesWithOuterLevels, those forms: the window is [the greatest of windowLower, the
  /// least of windowUpper) at each value of the outer levels.
  struct WindowForm {
    int64_t constant = 0;
    std::vector<std::pair<unsigned, int64_t>> levels; // Level, coefficient.
  };
  std::vector<WindowForm> windowLower, windowUpper;
};

struct ContractUpdate {
  std::string element, reduction, multiply, fold, statement;
  bool accumulatorFirst = false, sitesAgree = false;
  std::vector<std::string> reductionFlags, multiplyFlags;
  int64_t otherWrites = -1; // Writes of the nest outside the multiply-accumulate.
};

/// Whether the fold's order may change, and on what basis.
struct ContractReassociation {
  bool permitted = false;
  std::string basis; // "proof", "source flag" or "none".
  bool integerReorderProven = false, floatReorderProven = false;
};

/// A premise: the claims hold for lower <= argument <= upper only. With `isExtent`, the
/// range is of an extent of a root of the function whose type leaves it open
/// (memref<?x?xf32>): lower <= extent `dimension` of `root` <= upper, and `argument` is unset.
struct ContractScopeEntry {
  unsigned argument = 0;
  int64_t lower = 0, upper = 0;
  bool isExtent = false;
  unsigned root = 0, dimension = 0;
};

/// A parameter of the nest with a coefficient: a scalar argument of the function, or an
/// extent of one of its roots.
struct ContractGuardTerm {
  int64_t coefficient = 0;
  bool isExtent = false;
  unsigned argument = 0;
  unsigned root = 0, dimension = 0;
};

/// One conjunct of the run-time guard: extent `dimension` of `root` >= constant + the sum of
/// the terms, compared as unsigned values of the index width. A premise, like the scope.
struct ContractExtentGuard {
  unsigned root = 0, dimension = 0;
  int64_t constant = 0;
  std::vector<ContractGuardTerm> terms;
};

/// The record's `gemm.dynamic_bounds` (GemmOpt/DynamicBounds.h): of a nest whose extents are
/// symbols, whether every access stays inside its root for every value of the parameters in
/// the scope that satisfies the guards. Data only: a backend checks what it rests on.
struct ContractDynamicBounds {
  std::string inBoundsStatus; // "PROVEN", or anything else.
  std::string inBoundsTier;   // "SYMBOLIC" of a proof.
  std::vector<ContractExtentGuard> guards;
  /// Where the record says the proof was made: "live_z3" (the solver was asked about this
  /// nest), "offline_rule_spec" (every subscript is an instance of a rule of the rule table
  /// that the build verified; `verifiedRules` are their ids), or empty for a record that does
  /// not say. No backend decides by it: each evaluates the guards itself.
  std::string verifiedBy;
  std::vector<std::string> verifiedRules;
};

struct ContractSeparation {
  int first = -1, second = -1; // Root ids.
  bool apart = false;
  std::string kind; // "proof", "assumption" or "unknown".
  bool used = false; // A claim of the record rests on the pair.
};

/// Reserved. No semantics is defined; see the file comment.
struct ContractEpilogue {
  std::string kind, text;
};

struct GemmContract {
  // Which nest, and the binding the record carries (GemmOpt/NestBinding.h).
  std::string function, loop, location;
  unsigned nest = 0;
  std::string bindingScheme, bindingSha256;
  unsigned indexWidth = 0;

  // What the record claims.
  std::string status;                // "VERIFIED" or "VERIFIED_NOT_MAPPED".
  std::vector<std::string> refusals; // The record's own: why the nest is not mapped.
  /// The status is VERIFIED_NOT_MAPPED and every refusal says only that a view has no affine
  /// closed form (GemmOpt/NestRecordGate.h, isUnmappedViewRefusal): the record a lowering by
  /// tables of the nest's addresses reads.
  bool notMappedOnlyForViews = false;
  /// The status is VERIFIED_NOT_MAPPED and every refusal says only that the family has a
  /// batch coordinate (axis P) or that a view reads it (isBatchRefusal), or with those that
  /// two logical outputs may share a cell of C (batchOutputsMayShareCells): a batched GEMM,
  /// with one level each for I, J and K and at least one for P.
  bool notMappedOnlyForBatch = false;
  /// The status is VERIFIED_NOT_MAPPED and every refusal says only that an axis of I, J or K
  /// has more than one level (isSplitAxisRefusal), or with such a refusal that two logical
  /// outputs may share a cell of C: a coordinate counted over two loops, or a loop that
  /// repeats the GEMM. Which, the contract does not say: it is read from the nest.
  bool notMappedOnlyForSplitAxes = false;
  /// With notMappedOnlyForSplitAxes: a further refusal says that the domain has a guard, and a
  /// level has a stride above 1. A tiling (for ii = 0; ii < 10; ii += 4, then for i = ii;
  /// i < min(ii + 4, 10)), or a digit of a coordinate that steps by more than one. The guard's
  /// text is not read by any backend: the lowering reads each loop's step and each window's
  /// bounds from the nest, and takes a tiling only when the windows of its tiles partition
  /// the coordinate's range, in increasing order, each value once.
  bool splitAxesStepped = false;
  /// The status is VERIFIED_NOT_MAPPED, a level has a stride above 1, and every refusal says
  /// only that the domain has a guard (the levels' strides), or is a batch refusal: a loop
  /// that steps by more than one. The guard's text is not read by any backend; the lowering
  /// reads the steps from the nest and compares them with the levels' strides.
  bool notMappedOnlyForStrides = false;
  /// The status is VERIFIED_NOT_MAPPED and a refusal says that an axis of I, J or K has no level
  /// ("axis K has 0 levels, and a box has one"); every other refusal is a batch refusal, and
  /// then the levels have one of P. A coordinate with one value and no loop: a reduction of one
  /// term (C[i][j] += A[i][0] * B[0][j]), a product of one row, of one column. `unitAxes` says
  /// which of I, J and K (one or two of them; with a batch level, all three may be: the levels
  /// are then batch levels only, and each of their points is one multiply-accumulate, an
  /// element-wise nest, which the systolic target hands off only when asked to:
  /// BackendOptions::allowScalarElementwise); each of the others has one level. The fold, the
  /// coordinates and the views are verified as for a box.
  bool notMappedOnlyForUnitAxes = false;
  std::array<bool, 3> unitAxes{false, false, false};
  /// The status is VERIFIED_NOT_MAPPED and every refusal says only that two logical outputs may
  /// share a cell of C; the domain is a box, one level each for I, J and K and none for P
  /// (C[i + j] += A[i][k] * B[k][j]). The fold, the coordinates and the views are verified as
  /// for a box; what the record does not prove is that two outputs are two cells. A backend
  /// may read it as ordered output batches: the outermost level's loop kept as a batch loop,
  /// one GEMM over the two other coordinates per iteration, in the nest's order, when C's view
  /// is one to one within each of its iterations.
  bool notMappedOnlyForSharedCells = false;
  /// The status is VERIFIED_NOT_MAPPED and every refusal says only that the upper bound of a
  /// level is no constant ("no constant extent: the upper bound of level"); one level each for
  /// I, J and K and none for P. A box whose extents are symbols: loops that run to a value of
  /// the run. The fold, the coordinates and the views are verified as for a box, over the
  /// scope. What a backend needs besides is in `dynamicBounds`.
  bool notMappedOnlyForDynamicExtents = false;
  /// With notMappedOnlyForBatch, or notMappedOnlyForUnitAxes and a batch level: a further
  /// refusal says that two logical outputs may share a cell of C. The record does not prove
  /// that the outputs of two batch iterations are two cells (C[i + k][j] at several k). A
  /// backend that keeps the batch loops must then check C's view one to one within each batch
  /// iteration itself, and that every cell gets its contributions in the nest's order where it
  /// runs a batch loop in another place among the nest's loops.
  bool batchOutputsMayShareCells = false;
  /// A record that says it is batched, or that a coordinate has no level, and something else:
  /// the first refusal that is neither. Those two are read by a target that keeps the batch
  /// loops, so this is why such a target does not take the record. Empty otherwise.
  std::string refusalBeyondBatchAndUnit;
  bool orderedFoldVerified = false;
  bool computationSymbolicVerified = false;
  std::string holdsFor; // Theorem 13's: which runs the claim is about.

  // The domain.
  std::vector<ContractLevel> levels;
  std::string guard; // "true", or the guard's text.
  bool box = false;
  std::optional<std::array<uint64_t, 3>> extents; // M, N, K: set when the box is constant.
  std::optional<ContractGroupAxis> groupAxis;
  std::vector<ContractParametricExtent> parametricExtents;
  /// Set when the record has `gemm.dynamic_bounds`.
  std::optional<ContractDynamicBounds> dynamicBounds;
  /// The extents of the roots of C, A and B (by the views' root ids) that their types fix:
  /// per root id, per dimension, the extent or -1 where the type leaves it open. Read off the
  /// roots' types as the record prints them; empty for a root whose type was not read.
  std::vector<std::pair<int, std::vector<int64_t>>> rootExtents;

  // The operands and the update.
  ContractView c, a, b;
  ContractUpdate update;
  ContractReassociation reassociation;

  // The premises.
  std::vector<ContractScopeEntry> scope;
  std::vector<std::vector<unsigned>> distinct; // Arguments said to be pairwise distinct.
  bool distinctIsPremise = false;              // False: the groups steered the search only.
  std::vector<ContractSeparation> separations;

  std::optional<ContractEpilogue> epilogue;

  /// The level of an axis, when exactly one level has it.
  std::optional<unsigned> levelOf(char axis) const {
    std::optional<unsigned> found;
    for (unsigned l = 0; l < levels.size(); ++l)
      if (levels[l].axis == axis) {
        if (found)
          return std::nullopt;
        found = l;
      }
    return found;
  }
  std::string where() const { return "nest " + std::to_string(nest) + " of " + function; }
};

/// The contract as text, one field a line, in a fixed order: what the abstract target
/// prints, and what a test compares.
std::string printContract(const GemmContract &contract);

/// One conjunct of the run-time guard as text: "extent 0 of root 2 >= argument 3".
std::string printExtentGuard(const ContractExtentGuard &guard);

} // namespace mlir::gemm_opt::backend

#endif // GEMMOPT_BACKEND_GEMMCONTRACT_H
