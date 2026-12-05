//===- RuleFastPathMatcher.h - A claim by a rule the build verified -*- C++ -*-===//
//
// gemm-opt proves what it claims of a nest by asking the solver about that nest. Some of what
// it asks is an instance of a rule that was already proved in general: the rule table of
// GemmOpt/RewriteRuleSpec.h, which gemm-rule-verifier checked rule by rule before this tool
// was compiled (the build's gate, tools/rule-verifier/CMakeLists.txt). For such a claim the
// matcher here compares the nest with the rule's pattern, instantiates the rule's guards on
// the nest, and states the rule's claim. The solver is not asked again.
//
// What makes that sound, and where it stops:
//
//   one table       The matcher reads the same table the verifier read: the pattern is the
//                   rule's list of features (one test here per feature), the guards are the
//                   rule's expression trees (evaluated here when the nest fixes their
//                   symbols, written into the record as a run-time guard otherwise), and the
//                   claim is the rule's action. Nothing of a rule is restated in this file.
//   the certificate The build's gate writes which rules were VERIFIED, at which element and
//                   index width, and the digest of the table it checked
//                   (GemmOpt/VerifiedRules.inc, in the build tree). This file is compiled
//                   with it. A rule is used only at an instance the certificate lists, and
//                   only when the certificate's digest is the digest of the table this tool
//                   was compiled with; otherwise the matcher matches nothing.
//   a miss          A nest, or one subscript of it, that is no instance of a verified rule
//                   is not a failure: the matcher says no, and the caller asks the solver as
//                   it did before. A guard that the nest makes false is a miss as well.
//   only the rule   A hit states what the rule proves and nothing more. The checkers' claims
//                   (the ordered fold, the coordinates, Theorem 13) have no rule in the
//                   table, so no hit replaces them:
//
//     claimAccessesInBounds   The record is the checkers' own (analyzeNest ran). What is not
//                             asked again is gemm.dynamic_bounds.in_bounds, when every
//                             subscript is one level: the rule dynamic-bounds.
//     matchRewrite            A nest whose row of B is read through an index table
//                             (C[i][j] += A[i][k] * B[table[k]][j] over i32): the rule
//                             gather.pull. The checkers are not run on such a nest. Their
//                             gate closes a program whose addresses read memory as
//                             UNSUPPORTED, "the trace depends on memory contents"
//                             (lib/GeneralizedGemm/FiniteDomain.cpp, enumerateDomain), and
//                             test/gemm-opt/rule_fast_path.test shows it of this nest with
//                             the fast path off; so nothing they would say is lost, but that
//                             is this tool's reading of them, not a claim of the record. The
//                             record is NOT_VERIFIED, says that the checkers were not run,
//                             and carries the rule's claim as `rule_rewrites`. No backend of
//                             this repository reads that claim.
//
//===----------------------------------------------------------------------===//
#ifndef GEMMOPT_RULEFASTPATHMATCHER_H
#define GEMMOPT_RULEFASTPATHMATCHER_H

#include "GemmOpt/DynamicBounds.h"
#include "GeneralizedGemm/NestOutline.h"
#include "GeneralizedGemm/NestRecord.h"

#include <string>
#include <vector>

namespace mlir::gemm_opt {

class RuleFastPathMatcher {
public:
  /// Reads the rule table and the certificate this tool was compiled with.
  RuleFastPathMatcher();

  /// The certificate is of the table this tool was compiled with. False: nothing matches.
  bool enabled() const { return usable; }
  /// Why not, when not.
  const std::string &disabledReason() const { return whyNot; }
  const std::string &tableDigest() const { return digest; }
  const std::string &solver() const { return provedWith; }
  /// Whether the build verified the rule `id` at this index width (and element int32).
  bool verified(const std::string &id, unsigned width) const;

  /// gemm.dynamic_bounds.in_bounds without a query. True: `record.dynamicBounds` is set, with
  /// `verifiedBy` "offline_rule_spec", to what analyzeDynamicBounds would set but for the
  /// solver's own fields. False: the record is not touched, and the caller asks the solver.
  bool claimAccessesInBounds(generalized_gemm::NestRecord &record, const std::vector<RootExtents> &roots) const;

  /// A rewrite of the nest by a rule of the table, read off the nest's copy before any
  /// analysis. True: `rewrite` is set.
  bool matchRewrite(const generalized_gemm::OutlinedNest &nest, unsigned indexWidth,
                    generalized_gemm::NestRuleRewrite &rewrite) const;

private:
  struct Instance {
    std::string id, element;
    unsigned width;
  };
  std::vector<Instance> instances;
  std::string digest, provedWith, whyNot;
  bool usable = false;
};

} // namespace mlir::gemm_opt

#endif // GEMMOPT_RULEFASTPATHMATCHER_H
