//===- TerminationObligations.h - Formulas of the proof rule ----*- C++ -*-===//
//
// Each obligation is one BV1 term over the configuration at the start of a
// path. It is the NEGATION of what must hold, so `unsat` discharges it, and it
// is ordinary G1 term language: evaluateTerm can read it on a concrete
// configuration, which is how the tests check the formulas themselves.
//
// O1 domain nonempty (sat expected), O2 exactly one guard, O3 initiation,
// O4 consecution, O5 strict descent, O6 weak descent, O7 no stop.
//
//===----------------------------------------------------------------------===//
#ifndef GENERALIZEDGEMM_TERMINATIONOBLIGATIONS_H
#define GENERALIZEDGEMM_TERMINATIONOBLIGATIONS_H

#include "GeneralizedGemm/CutPaths.h"
#include "GeneralizedGemm/ProofStatus.h"

#include <string>
#include <utility>
#include <vector>

namespace mlir::generalized_gemm {

/// The parameter domain as a term. A malformed scope gives nullptr and `why`.
Term scopeFormula(const SemanticProgram &program, const ParameterScope &scope,
                  std::string &why);

/// Whether concrete parameters lie in a well-formed scope.
bool parametersInScope(const ParameterScope &scope,
                       const std::vector<llvm::APInt> &parameters);

/// Cont: some path of `candidates` leaving `location` is enabled.
Term continues(const SemanticProgram &program, const PathSet &set,
               llvm::ArrayRef<unsigned> candidates, unsigned location);

/// All negated: O2 at one location. Null when it has no transition.
Term guardViolation(const SemanticProgram &program, unsigned location);
/// O3 and O4: a path from a state satisfying `source` misses `target` at its
/// end. For a path from the entry, pass the term `true` as `source`.
Term invariantViolation(const SemanticProgram &program, Term scope,
                        const CutPath &path, Term source, Term target);
/// O5 (strict) and O6: a path of the current SCC that an infinite run could
/// take next fails to decrease. `candidates` are the paths of that SCC.
Term descentViolation(const SemanticProgram &program, const PathSet &set,
                      Term scope, const CutPath &path, Term invariant,
                      llvm::ArrayRef<unsigned> candidates, Term rankAtSource,
                      Term rankAtTarget, bool strict);
/// O7: a side condition can be violated where the walk reaches it.
Term stopViolation(const SemanticProgram &program, Term scope,
                   const StopSite &site, Term invariant);

/// The entry a recurrent set is claimed for (TerminationCertificate.h, RecurrentSetWitness):
/// a value for every parameter, a pure input among them, and one value for every cell of
/// each function-argument root.
struct InputPolicy {
  std::vector<llvm::APInt> parameters; // Parallel to program.parameters.
  std::vector<llvm::APInt> fill;       // Parallel to program.roots.
};

/// `term` at that entry and at every configuration of a run from it that has written no
/// memory: each parameter leaf is its value, and each load from a function-argument root of
/// integers, whose memory is the root as it was at the entry, is the root's fill (an access
/// out of bounds is a side condition of its block, not a value). Nullptr and `why` for
/// anything else: a float, a store, a load from a fresh allocation or through a store, a
/// memory sort left over, a value of the wrong width. The result has state and shadow
/// leaves only, so a formula made of it is in QF_BV.
Term underPolicy(const SemanticProgram &program, const InputPolicy &policy, Term term,
                 std::string &why);

/// What is known of the state at the entry: the one state read before it is assigned, the
/// pending value of each pure input call, is the value of its parameter
/// (initialConfiguration). Every other state is free there (CutPaths.h).
Term entryState(const SemanticProgram &program);

/// N2: some state at the entry (entryState) does not take `path` (from the entry) into
/// `target`, a set at the cut where the path ends. Nullptr and `why` as underPolicy.
Term initiationViolation(const SemanticProgram &program, const InputPolicy &policy,
                         const CutPath &path, Term target, std::string &why);
/// N3: some state of `source`, a set at a cut, takes none of `steps`: each a path that
/// leaves the cut and the set at the cut where it ends. A path's condition holds the
/// guards and the absence of every stop that has no float (CutPaths.h); the caller refuses
/// a path with one that has. Nullptr and `why` as underPolicy.
Term closureViolation(const SemanticProgram &program, const InputPolicy &policy,
                      Term source,
                      llvm::ArrayRef<std::pair<const CutPath *, Term>> steps,
                      std::string &why);

/// A complete script: declarations, definitions, one assertion, check-sat.
/// `aux` adds named constants equal to terms, so a model can report them.
std::string obligationScript(
    const std::string &comment, Term formula,
    llvm::ArrayRef<std::pair<std::string, Term>> aux = {});

/// Every leaf is a parameter, a state or a shadow that exists in the program
/// with this sort, and the term holds no memory or float node. Rebuilds the
/// term inside the program's context; nullptr when refused.
Term adoptProofTerm(const SemanticProgram &program, Term term, std::string &why);

/// Whether a node below `term` reads memory.
bool readsMemory(Term term);

} // namespace mlir::generalized_gemm
#endif
