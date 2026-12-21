//===- SemanticImport.h - MLIR to SemanticProgram ---------------*- C++ -*-===//
//
// Read-only import of one func.func into a SemanticProgram (invariant I7): all
// rewriting happens on a private clone of the enclosing module.
//
// Input: verified flat cf/arith/memref/func, or, with lowerStructured,
// anything the upstream lower-affine and convert-scf-to-cf passes reduce to it.
// Those two passes are trusted, as is the printing of the fingerprint. Calls
// are inlined on the clone when the callee has a body, is acyclic and is not
// recursive.
//
// A reachable construct outside the whitelist refuses the whole function
// (invariant I3). Unreachable blocks are verified by MLIR and otherwise
// ignored: they have no semantics.
//
//===----------------------------------------------------------------------===//
#ifndef GENERALIZEDGEMM_SEMANTICIMPORT_H
#define GENERALIZEDGEMM_SEMANTICIMPORT_H

#include "GeneralizedGemm/SemanticProgram.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::generalized_gemm {

struct ImportLimits {
  unsigned maxBlocks = 512, maxOperations = 8192, maxStates = 4096;
  unsigned maxInlinedCalls = 64, maxTerms = 1u << 20;
};

struct ImportOptions {
  // Required when `index` appears: MLIR leaves its width to the target. Zero
  // refuses such functions rather than choosing one (invariant I1).
  unsigned indexBitWidth = 0;
  bool lowerStructured = false;
  // false: a call to a function without a body refuses the function (ExternalCall).
  // true: such a call is modelled when the callee is declared a pure input, and only
  // then: the declaration carries the unit attribute `gg.pure_input` and nothing else
  // beyond its name, type and visibility, takes no argument and returns one signless
  // integer. The call then returns any value, each time it runs, and does nothing else:
  // it reads and writes no memory (Parameter::Input, StateVar::PendingInput). The
  // attribute is a claim of whoever wrote the declaration; the importer does not and
  // cannot check it. Every other external call is refused as before. Only the
  // termination analysis is written for such a model.
  bool pureInputCalls = false;
  ImportLimits limits;
};

SemanticProgram importFunction(func::FuncOp function,
                               const ImportOptions &options);

/// Whether `program` was imported from this exact function text and options.
bool matchesSource(const SemanticProgram &program, func::FuncOp function,
                   const ImportOptions &options);

} // namespace mlir::generalized_gemm
#endif
