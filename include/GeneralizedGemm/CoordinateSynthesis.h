//===- CoordinateSynthesis.h - Selector CEGIS -------------------*- C++ -*-===//
//
// Assigns atoms to the axes P, I, J, K with one selector per pair, so an axis is a
// tuple of any length. The solver proposes an assignment, the G3a facts judge it
// on the sampled domains, and each failure becomes a clause that every valid
// assignment satisfies (Theorem 6). So exhausting the clauses means only that no
// assignment of these atoms works: it says nothing about other coordinates.
//
// Preference orders the search. It never changes what a candidate is worth, and
// nothing here issues a status.
//
//===----------------------------------------------------------------------===//
#ifndef GENERALIZEDGEMM_COORDINATESYNTHESIS_H
#define GENERALIZEDGEMM_COORDINATESYNTHESIS_H

#include "GeneralizedGemm/CanonicalRecovery.h"
#include "GeneralizedGemm/CoordinateGrammar.h"
#include "GeneralizedGemm/SmtBackend.h"

#include <string>
#include <vector>

namespace mlir::generalized_gemm {

struct SynthesisLimits {
  unsigned maxRounds = 300, maxClauses = 4000, maxCandidates = 5;
  unsigned maxBatchAtoms = 3;
  SmtLimits solver;
  /// Offer the family of the loop counters (each on the axis of the views it moves) before
  /// any other candidate. For nests whose addresses read index tables as parameters, where
  /// a repeated index merges logical outputs at a sample. Off: the search is unchanged.
  bool countersFirst = false;
};

/// A selector of `atom` on `axis`, or its negation.
struct SelectorLiteral {
  unsigned atom, axis;
  bool positive;
};
using SelectorClause = std::vector<SelectorLiteral>;

struct SynthesisOutcome {
  std::vector<CoordinateFamily> candidates;
  unsigned rounds = 0, clauses = 0;
  // Theorem 6, as learned: every assignment valid on the sampled domains satisfies
  // `always`, a unit one also `whenUnit`, and a box one also `whenBox`.
  std::vector<SelectorClause> always, whenUnit, whenBox;
  bool exhausted = false; // Every layer was searched to the end.
  std::string stop;       // Why the search ended early.
};

SynthesisOutcome synthesizeCoordinates(const SemanticProgram &program,
                                       const AtomBank &bank,
                                       llvm::ArrayRef<const AccessDomain *> domains,
                                       const SynthesisLimits &limits, SmtBackend &backend);

/// A lexicographic order that fits the samples, or nullopt. Only a guess: the
/// bounds may fail at other points, and then the checker says so.
std::optional<EnumerationOrder> proposeOrder(const SemanticProgram &program,
                                             const CoordinateFamily &family,
                                             llvm::ArrayRef<const AccessDomain *> domains);

/// A family whose coordinates have no lexicographic order at the samples, with the fewest loop
/// counters added that give it one, or nullopt. A counter is added to an axis only where it is
/// a function of that axis's labels at every sampled event (the first of I, J, K and P of which
/// it is one): the axis then tells the same events apart as before, so the family is the same
/// decomposition, said with one coordinate more. Two cases need it:
///
///   a coordinate over two loops that are not next to each other (J = 4 * j0 + j1 with other
///   loops between those of j0 and j1) orders the events only with its outer digit as a level
///   before it, and the search, which keeps one family of each decomposition, may have kept
///   the one without j0;
///   a nest whose loops each run once has one event, and the family the search keeps for it has
///   no coordinate at all: the counter of a loop that runs once is then its one coordinate, of
///   one value.
///
/// Sets of one, two and three counters are tried, innermost counters first. A proposal like any
/// other: the finite and the symbolic checker judge the family it returns, and the order.
std::optional<CoordinateFamily> completeFamilyForOrder(const SemanticProgram &program,
                                                       const CoordinateFamily &family,
                                                       llvm::ArrayRef<const AccessDomain *> domains);

/// The family that puts every loop counter that moves at the samples on the batch axis, and
/// nothing on I, J and K: the nest read as one multiply-accumulate per iteration, which every
/// nest whose accesses are functions of its counters is. It says nothing of a GEMM's structure;
/// it is offered where the search finds no family at all (SynthesisOptions::counterBatchFamily).
/// Nullopt when no counter moves. A proposal like any other.
std::optional<CoordinateFamily> counterBatchFamily(const SemanticProgram &program,
                                                   llvm::ArrayRef<const AccessDomain *> domains);

} // namespace mlir::generalized_gemm
#endif
