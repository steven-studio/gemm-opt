//===- TerminationCertificate.h - The G2a proof checker ---------*- C++ -*-===//
//
// checkCertificate is the only authority for a proven verdict, and
// verifyNonterminationWitness (its two forms) the only one for a refuted verdict. CheckedVerdict
// has no public constructor for any of them, so a proposer cannot issue one:
// proposers do not even link against the code that can. See
// docs/GENERALIZED_GEMM_G2A.md for the proof rule.
//
//   PROVEN_TERMINATING: every run from every entry in the domain returns.
//   PROVEN_TERMINATING_IF_DEFINED: no run from such an entry is infinite, but a
//     run may stop on a side condition. Undefined behaviour permits anything,
//     so this says nothing about the compiled program on such a run.
//   REFUTED_NONTERMINATING: one entry in the domain, replayed exactly, repeats
//     a complete configuration; or one entry in the domain has a recurrent set,
//     N0 to N4 below: sets of states at cuts that the run from it enters and
//     that no state of them leaves.
//   UNKNOWN: anything else. It never implies nontermination.
//
// The domain is the given parameter scope, defined parameters and fully
// initialized argument memory. It is an input, and a certificate cannot change
// it.
//
//===----------------------------------------------------------------------===//
#ifndef GENERALIZEDGEMM_TERMINATIONCERTIFICATE_H
#define GENERALIZEDGEMM_TERMINATIONCERTIFICATE_H

#include "GeneralizedGemm/ConcreteEvaluator.h"
#include "GeneralizedGemm/CutPaths.h"
#include "GeneralizedGemm/ProofStatus.h"
#include "GeneralizedGemm/SmtBackend.h"

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::generalized_gemm {

enum class TerminationVerdict {
  ProvenTerminating,
  ProvenTerminatingIfDefined,
  RefutedNonterminating,
  Unknown,
};
const char *stringifyTerminationVerdict(TerminationVerdict verdict);

struct CheckerAuthority; // Defined only where the checker is implemented.

class CheckedVerdict {
public:
  /// Anyone may say they do not know.
  static CheckedVerdict unknown(std::string reason);
  TerminationVerdict kind() const { return verdict; }
  const std::string &reason() const { return text; }

private:
  friend struct CheckerAuthority;
  CheckedVerdict(TerminationVerdict verdict, std::string reason)
      : verdict(verdict), text(std::move(reason)) {}
  TerminationVerdict verdict;
  std::string text;
};

/// One node of the proof that no run stays forever in a part of the path graph.
/// `paths` are all paths of one SCC of the current graph, each named by its
/// transitions. Every path weakly decreases the rank and `strict` ones strictly
/// decrease it. Those occur finitely often, so a run that stays must end up in
/// an SCC of the remaining paths: the children, one for each such SCC.
struct RankLevel {
  llvm::SmallVector<unsigned> cuts; // Sorted.
  std::vector<std::pair<unsigned, Term>> rank; // Per cut. BV of one width.
  std::vector<llvm::SmallVector<unsigned>> paths, strict;
  std::vector<RankLevel> children;
  std::string origin; // Which template proposed it. Not evidence.
};

/// Untrusted data: everything here is checked. A rank is a BV term ordered by
/// unsigned <, so it lies in a well-founded domain by its sort.
struct TerminationCertificate {
  std::string fingerprint;
  llvm::SmallVector<unsigned> cuts;
  std::vector<std::pair<unsigned, Term>> invariants; // One per cut.
  std::vector<RankLevel> levels;
};

struct ObligationRecord {
  std::string id;       // O0 to O7.
  std::string location; // The CFG path, SCC or block.
  std::string script;   // The complete formula. Empty for O0.
  std::string expected; // "unsat", "sat" or "structural".
  std::string result;   // Solver answer, "pass", "fail" or "not-run".
  std::string evidence; // The certificate part used, or a counterexample.
  std::vector<std::string> assumptions;
  bool discharged = false;
};

enum class StopStatus { Unreachable, Unknown, Reachable };
const char *stringifyStopStatus(StopStatus status);

/// What is known about the stops of one kind in the domain.
struct StopReport {
  SideKind kind = SideKind::UndefinedBehavior;
  StopStatus status = StopStatus::Unreachable;
  unsigned sites = 0, discharged = 0;
  std::string detail;
  std::optional<EntryState> witness; // Replayed, for Reachable.
};

struct TerminationLimits {
  PathLimits paths;
  SmtLimits solver;
  unsigned maxCheckerQueries = 4096, maxProposerQueries = 2500;
  unsigned maxInvariantCandidates = 600, maxRankCandidates = 96;
  unsigned maxCegisRounds = 24;
  // The linear rank by Farkas' lemma (TerminationProposers.cpp, farkasRank), after the
  // other families: one query per signedness and strict set. false: not asked.
  bool farkasRanks = true;
  // The modular distance by residue class (TerminationProposers.cpp, periodicDistances),
  // after every other family. A proposer switch like the one above: the checker reads
  // neither. false: not asked.
  bool periodicRanks = true;
  // The linear rank per cut by Farkas' lemma, for an SCC of several cuts, and the relations
  // between the cuts' variables looked for where it finds none (TerminationProposers.cpp,
  // perCutFarkas and relateCuts), before the affine search. A proposer switch like the two
  // above: the checker does not read it. false: not asked.
  bool perCutRanks = true;
  // T6: a value that only goes down, piecewise (TerminationProposers.cpp, piecewiseRanks):
  // a variable, its negation, its absolute value, the minimum, the maximum and the distance
  // of two, each as a signed number moved into the unsigned range. After every other
  // family. A proposer switch like those above: the checker does not read it. Off unless
  // asked for: such a rank needs no bound from the loop's guard, only that the value cannot
  // go down for ever in its bits, which holds where an overflow ends the run.
  bool piecewiseRanks = false;
  // The synthesis of linear invariants from counterexamples (TerminationProposers.cpp,
  // strengthenInvariants), run only where the rank search found no rank: its rounds per
  // stall and template (0: it is not run), and the proposer queries it may spend in all,
  // out of maxProposerQueries, so that the rank search after it keeps the rest. 200 is twice
  // what the most costly probe of test/lit/term_invariant_cegis.mlir needs (half_budget_stall:
  // UNKNOWN at 90, proven at 100, measured on 9b0e622 plus this change).
  unsigned maxInvariantCegisRounds = 100, maxInvariantCegisQueries = 200;
  uint64_t replayFuel = 1u << 18, replayCells = 1u << 16;
  unsigned maxReplayEntries = 96;
  /// A replay of at most replayFirstFuel steps an entry, at the boundary values, before
  /// the search for a proof (the driver's; no check reads it).
  bool replayFirst = true;
  uint64_t replayFirstFuel = 1u << 12;
  // The search for a recurrent set (TerminationRecurrence.cpp), where neither a proof nor a
  // replayed cycle was found: the entries it is tried at, the cuts it follows a run through
  // at each, its solver queries in all, and the witnesses it may hand to
  // verifyNonterminationWitness. Proposer limits: the check reads none. false: not searched.
  bool recurrentSets = true;
  unsigned maxRecurrenceEntries = 12, maxRecurrenceSteps = 4;
  unsigned maxRecurrenceQueries = 600, maxRecurrenceCandidates = 16;
};

struct CheckOptions {
  ParameterScope scope;
  TerminationLimits limits;
  Authorizations authorized;
};

struct CheckOutcome {
  CheckedVerdict verdict = CheckedVerdict::unknown("not checked");
  // Proven only for a verdict that needs no assumption.
  ProofStatus status = ProofStatus::unknown("not checked");
  std::vector<ObligationRecord> records;
  std::array<StopReport, 3> stops; // Indexed by SideKind.
  std::vector<std::string> assumptionsUsed;
  // Whether an obligation of the termination theorem (O1 to O6) reads memory.
  // Only then does that theorem rest on the separation of roots.
  bool dependsOnMemory = false;
};

/// O0 to O7. A proven verdict comes from nowhere else.
CheckOutcome checkCertificate(const SemanticProgram &program,
                              const TerminationCertificate &certificate,
                              const CheckOptions &options, SmtBackend &backend);

/// A run from `entry` that reaches, after `prefix` steps, a configuration it
/// reaches again `period` steps later.
struct NonterminationWitness {
  EntryState entry;
  uint64_t prefix = 0, period = 0;
};

enum class ReplayEnd { Returned, Stopped, Cycle, OutOfFuel, Invalid };

struct ReplayReport {
  ReplayEnd end = ReplayEnd::Invalid;
  RunStatus stop = RunStatus::InvalidEntry; // For Stopped.
  std::string reason;
  uint64_t steps = 0; // Executed, so a caller can share a budget fairly.
  std::optional<NonterminationWitness> witness; // For Cycle.
};

/// Exact execution with cycle detection in constant space. Running out of fuel
/// is OutOfFuel and proves nothing.
ReplayReport replayEntry(const SemanticProgram &program, const EntryState &entry,
                         uint64_t fuel, uint64_t maxCells);

/// Replays the witness from its entry with no help from the search: the
/// configuration after `prefix` steps must equal, in location, every state
/// value, every shadow and every memory cell, the one `period` steps later,
/// with no stop between them. The only source of a refuted verdict.
CheckedVerdict verifyNonterminationWitness(const SemanticProgram &program,
                                           const ParameterScope &scope,
                                           const NonterminationWitness &witness,
                                           uint64_t maxCells);

/// Untrusted data: a recurrent set. `parameters` and `fill` name one entry: these
/// parameter values, a pure input's among them (every call returns it, as in the
/// evaluator), and every cell of each function-argument root holding the root's fill.
/// `sets` are terms over state and shadow at some cuts of `cuts`; `entryPath` is the path
/// from the entry, by its transitions, that the run takes into one of them.
struct RecurrentSetWitness {
  std::vector<llvm::APInt> parameters, fill;
  llvm::SmallVector<unsigned> cuts; // Sorted. A cut set of the whole program.
  llvm::SmallVector<unsigned> entryPath;
  std::vector<std::pair<unsigned, Term>> sets; // One per named cut.
  std::string origin; // How it was found. Not evidence.
};

struct RecurrenceOutcome {
  CheckedVerdict verdict = CheckedVerdict::unknown("not checked");
  std::vector<ObligationRecord> records; // N0 to N4.
};

/// The second source of a refuted verdict. With every formula taken at the witness's entry
/// (TerminationObligations.h, underPolicy: no parameter and no memory is left in it):
///
///   N0  structural: a supported program that was not lowered from structured loops; the
///       parameters in the scope and no dimension negative; `cuts` breaks every cycle; the
///       sets well-sorted terms over state and shadow, one per named cut (a pure input is
///       refused as in a certificate); the entry path exists and ends at a cut with a set.
///       No path used below writes memory, and no block on one has a stop with a float in
///       it, which a path's condition would leave out.
///   N1  unsat, at each block of a path used below: no guard, or two (O2's formula). So a
///       state that satisfies a path's condition takes that path and no other.
///   N2  unsat: a state at the entry that does not take the entry path into the set at its
///       end. State is free at the entry, as in CutPaths.h, but for the pending value of
///       a pure input call, which is the entry's value of the input (initialConfiguration).
///   N3  unsat, at each cut with a set: a state of the set that takes no path to a cut with
///       a set, into that set. A path's condition says that no block on it stops and that
///       it does not end at the exit.
///   N4  sat, at each cut with a set: the set has a state. (N2 implies it of the set the run
///       enters; it is asked of every set, and a witness with an empty one is refused.)
///
/// N1 to N3 give, by induction on the cuts a run passes: the run from the entry never
/// stops and never returns. Unlike the replayed cycle, which rests on the evaluator alone,
/// this rests on the path relation that O0 to O7 rest on.
RecurrenceOutcome verifyNonterminationWitness(const SemanticProgram &program,
                                              const ParameterScope &scope,
                                              const RecurrentSetWitness &witness,
                                              const TerminationLimits &limits,
                                              SmtBackend &backend);

bool sameConfiguration(const Configuration &a, const Configuration &b);

} // namespace mlir::generalized_gemm
#endif
