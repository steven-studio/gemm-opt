//===- SynthesisAnalysis.h - G3b entry point --------------------*- C++ -*-===//
//
// Enumerates sampled domains with live state, expands the grammar level by level,
// searches for coordinates, and hands every proposal to the checkers. A candidate
// that fails at a point adds that point to the samples, and the search runs again.
// All candidates that pass are kept, up to the limit: the best one is first, which
// is a preference and no judgement of the others.
//
// Failure to find coordinates gives Unknown: a grammar not containing a function
// says nothing about the function. Nothing here authorizes a transformation.
//
//===----------------------------------------------------------------------===//
#ifndef GENERALIZEDGEMM_SYNTHESISANALYSIS_H
#define GENERALIZEDGEMM_SYNTHESISANALYSIS_H

#include "GeneralizedGemm/CoordinateSynthesis.h"
#include "GeneralizedGemm/SymbolicCandidateChecker.h"

#include "llvm/ADT/StringRef.h"

#include <string>
#include <vector>

namespace mlir::generalized_gemm {

struct SynthesisOptions {
  ParameterScope scope;
  TerminationLimits termination;
  Authorizations authorized;
  EnumerationLimits limits;
  SymbolicLimits2 symbolic;
  SynthesisLimits synthesis;
  std::optional<GrammarSpec> grammar; // A fixed grammar, instead of the levels.
  // The statement productions of IndexProgram.h at every level tried: the
  // bit-vector adaptation of the thesis's Appendix G grammar, loop-free in this
  // phase. Off by default, and then nothing in the output changes.
  bool statementGrammar = false;
  unsigned maxLevel = 3, maxSamples = 6, maxRefinements = 3;
  uint64_t referenceFill = 0;
  // The search keeps the first `synthesis.maxCandidates` candidates of its preference, which
  // puts a family with a coordinate on each of I, J and K before one that leaves an axis
  // empty. A nest whose reduction has one term (C[i][j] += A[i][0] * B[0][j]) has no such
  // family over its counters; a wider grammar then offers skewed ones (J = i + j, K = i - j),
  // enough of them to fill the limit, and none can be proved. With this set, when the symbolic
  // checker proves none of the kept candidates exact, the candidates left out are checked as
  // well, those of the narrowest grammar among them, in the preference's order and at most
  // four times `synthesis.maxCandidates` of them (each costs a symbolic check), and the first
  // proved exact is kept too, last (VerifiedCandidate::beyondLimit). A search order only: every
  // candidate is judged by the same checkers. Off by default, and then a search gives what it
  // gave.
  bool keepFirstExact = false;
  // When no candidate the search keeps has a lexicographic order over its own coordinates (the
  // symbolic checker then proves nothing of any of them), each is completed with the fewest
  // loop counters that give it one (CoordinateSynthesis.h, completeFamilyForOrder) and judged
  // again, by the finite and the symbolic checker, in the place of the family it completes, in
  // the candidates' order and until one is proved exact. A family that some candidate has an
  // order for leaves every candidate as it is. Off by default, and then a search gives what it
  // gave.
  bool completeOrders = false;
  // When the search finds no family at all, the family of the loop counters on the batch axis
  // is offered (CoordinateSynthesis.h, counterBatchFamily): the nest as one multiply-accumulate
  // per iteration. The checkers judge it like any other. Off by default, and then a search
  // that finds nothing says so as before.
  bool counterBatchFamily = false;
};

struct VerifiedCandidate {
  CoordinateFamily family;
  std::optional<EnumerationOrder> order;
  CheckedFamily finite = CheckedFamily::unknown("not checked");
  CheckedFamily symbolic = CheckedFamily::unknown("not checked");
  // The grammar level the search first found the family at (0: the program's own state).
  unsigned grammarLevel = 0;
  // Kept beyond the search's limit (SynthesisOptions::keepFirstExact): proved exact at the
  // symbolic tier where none of the candidates the preference put first was.
  bool beyondLimit = false;
  // The family is one the search found, completed with loop counters so that its coordinates
  // have an order (SynthesisOptions::completeOrders).
  bool completed = false;
  // The family of the loop counters on the batch axis, offered where the search found none
  // (SynthesisOptions::counterBatchFamily).
  bool counterBatch = false;
};

struct GroupSynthesis {
  unsigned group = 0;
  RecoveryStatus status = RecoveryStatus::Unknown;
  std::string reason;
  std::vector<VerifiedCandidate> candidates;
  unsigned level = 0, atoms = 0, rounds = 0, clauses = 0, proposals = 0, refuted = 0;
  bool exhausted = false;
  // Leaves the grammar's thin sample lost in this search (AtomBank::lostLeaves), summed over
  // its banks. Not printed: it decides whether the search runs a second time.
  unsigned lostLeaves = 0;
};

struct SynthesisResult {
  DomainEnumeration enumeration;
  std::vector<GroupSynthesis> groups;
};

SynthesisResult synthesizeProgram(const SemanticProgram &program,
                                  const TerminationCertificate *certificate,
                                  const SynthesisOptions &options, SmtBackend &backend);

/// Deterministic JSON. With `events`, the exact tables behind each point. Each
/// extra adds a pre-rendered JSON value under its key.
std::string toJSON(const SemanticProgram &program, const SynthesisResult &result, bool events,
                   llvm::ArrayRef<std::pair<std::string, std::string>> extras = {});
std::string toJSON(const SemanticProgram &program, const SynthesisResult &result, bool events,
                   llvm::StringRef extraKey, llvm::StringRef extraJSON);

/// Phase 4 (I1). JSON for the iteration counters of `instrumented` (LoopCounters.h):
/// their state ids and headers, and the side-by-side replay of `original` and
/// `instrumented` from every point (compareRuns), which is evidence for those
/// points that the instrumentation changed no transition, event or return.
std::string iterationCountersJSON(const SemanticProgram &original, const SemanticProgram &instrumented,
                                  llvm::ArrayRef<std::vector<llvm::APInt>> points, uint64_t referenceFill,
                                  const EnumerationLimits &limits);

} // namespace mlir::generalized_gemm
#endif
