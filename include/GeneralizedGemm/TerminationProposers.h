//===- TerminationProposers.h - Untrusted candidates ------------*- C++ -*-===//
//
// Everything here only makes suggestions. A wrong invariant or rank costs an
// UNKNOWN: the output goes to checkCertificate, which re-derives the graph and
// discharges every obligation itself. This code can see CheckedVerdict::unknown
// and nothing else that issues a verdict.
//
//   Houdini: guess inductive facts, drop what a model falsifies.
//   T1 guard distance, T2 modular distance, T3 affine by CEGIS (coefficients
//   from samples, no bound on them), then, where those give no rank, T3 linear
//   by Farkas' lemma: the coefficients solved for over a linear relaxation of
//   the paths, exactly, over the rationals.
//   T2p periodic distance, last: T2 for a step that is one constant per residue class
//   modulo 2, 4 or 8, in a coordinate where every class steps alike.
//   T5 linear per cut, by Farkas' lemma, for an SCC of several cuts: a rank of its own at
//   each cut, some paths strict and the others weak; before T3. Where it finds none, relations
//   between the variables of the SCC's cuts join the invariants, and it is asked again.
//   T4 lexicographic: SCC slicing over all of them.
//   Where none of that gives a rank: invariants by CEGIS (coefficients the
//   solver chooses from counterexamples), then the ranks once more.
//   Where there is no proof and replay finds no cycle: recurrent sets, for
//   verifyNonterminationWitness to judge (TerminationRecurrence.cpp).
//
//===----------------------------------------------------------------------===//
#ifndef GENERALIZEDGEMM_TERMINATIONPROPOSERS_H
#define GENERALIZEDGEMM_TERMINATIONPROPOSERS_H

#include "GeneralizedGemm/TerminationCertificate.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include <map>
#include <optional>
#include <vector>

namespace mlir::generalized_gemm {

/// A rank to try before the templates, valid or not.
struct RankHint {
  Term rank = nullptr;
  std::string origin;
};

struct ProposalInput {
  const SemanticProgram &program;
  const PathSet &set;
  llvm::ArrayRef<unsigned> cuts;
  Term scope;
  const TerminationLimits &limits;
  SmtBackend &backend;
  llvm::ArrayRef<RankHint> hints;
};

struct ProposalStatistics {
  unsigned queries = 0, candidates = 0, invariantsKept = 0;
  std::string failure; // Why no rank was found.
  // Parameter values from failed descent, tried later as replay entries.
  std::vector<std::map<unsigned, std::string>> parameterModels;
};

/// A conjunction per cut. Exhausting the budget gives no invariants at all.
std::map<unsigned, Term> discoverInvariants(const ProposalInput &input,
                                            ProposalStatistics &statistics);

/// Levels for every cyclic SCC, or nullopt. An empty vector means none exist. Where the
/// search added relations between the cuts of an SCC to `invariants` (T5) and found the
/// levels, `invariants` is given back with them: the certificate is made of those.
std::optional<std::vector<RankLevel>>
proposeRankLevels(const ProposalInput &input, std::map<unsigned, Term> &invariants,
                  ProposalStatistics &statistics);

/// For a rank search that found nothing: linear invariants whose coefficients the solver
/// chooses from counterexamples, conjoined to `invariants` at the cuts of the stalls they
/// close. The invariants with them, or nullopt where no stall was closed by what it added
/// (switched off, nothing to close, or nothing found within its limits). Like everything here, a suggestion: the
/// certificate made of them is checked again by checkCertificate.
std::optional<std::map<unsigned, Term>>
strengthenInvariants(const ProposalInput &input,
                     const std::map<unsigned, Term> &invariants,
                     ProposalStatistics &statistics);

/// For a function left without an answer: invariants with, beside Houdini's candidates, each
/// of them under a one-bit loop-carried state of its cut and under its negation. nullopt
/// where no cut has such a state or the queries ran out. A suggestion like the rest.
std::optional<std::map<unsigned, Term>>
bitGuardedInvariants(const ProposalInput &input, ProposalStatistics &statistics);

/// Recurrent sets for one entry (TerminationCertificate.h, RecurrentSetWitness), each given
/// to `accept` as it is made, until `accept` returns true or `budget` queries are spent
/// (what is spent is taken from it). The run from the entry is followed through
/// limits.maxRecurrenceSteps cuts by the solver's models; the sets are, at the cuts of the
/// first steps, the one state the run arrives with, and at the others what Houdini keeps of
/// "this variable is what it was on arrival", "its low k bits are" and "it is not poison".
/// A counter that only grows keeps nothing and is not mentioned. Suggestions:
/// verifyNonterminationWitness judges them. In TerminationRecurrence.cpp.
bool proposeRecurrentSets(const ProposalInput &input,
                          const std::vector<llvm::APInt> &parameters,
                          const std::vector<llvm::APInt> &fill, unsigned &budget,
                          ProposalStatistics &statistics,
                          llvm::function_ref<bool(const RecurrentSetWitness &)> accept);

} // namespace mlir::generalized_gemm
#endif
