//===- ContractFromRecord.h - A contract from a nest's record ----*- C++ -*-===//
//
// The one place where the gemm-opt tool makes a contract (GemmContract.h). A contract is
// made of the record of a nest only when
//
//   - the record is about this nest of this input: the binding it carries is the one
//     computed here of the nest (GemmOpt/NestBinding.h), the function's roots are the ones
//     the record names, and its claims are made at this program's index width;
//   - the record authorizes nothing, and neither does its function's;
//   - its status is VERIFIED or VERIFIED_NOT_MAPPED, the ordered fold is verified, and
//     Theorem 13 is VERIFIED at SYMBOLIC with logical tier SYMBOLIC;
//   - every field a contract holds is there and well formed.
//
// These are the checks of a record by itself that every reader makes
// (GemmOpt/NestRecordGate.h, checkRecordAtNest), without the ones that belong to one
// lowering: a record that is VERIFIED_NOT_MAPPED, has a scope, or is no box still makes a
// contract, and each backend then refuses what it does not take. The epilogue of the
// contract is left empty: the record has no such field.
//
//===----------------------------------------------------------------------===//
#ifndef GEMMOPT_BACKEND_CONTRACTFROMRECORD_H
#define GEMMOPT_BACKEND_CONTRACTFROMRECORD_H

#include "GemmOpt/Backend/GemmContract.h"
#include "GemmOpt/NestRecordGate.h"

#include <string>

namespace mlir::gemm_opt::backend {

struct ContractAtNest {
  bool made = false;
  std::string why; // When it is not: the first check that failed.
  GemmContract contract;
};

/// The contract of the nest whose outermost loop is `anchor`, from its record in `file`.
ContractAtNest contractFromRecord(const NestRecordFile &file, const BoundNests &bound, Operation *anchor,
                                  unsigned indexWidth);

} // namespace mlir::gemm_opt::backend

#endif // GEMMOPT_BACKEND_CONTRACTFROMRECORD_H
