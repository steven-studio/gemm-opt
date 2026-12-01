//===- SystolicBackend.cpp - Handing a contract to systolic-mlir ----------===//
//
// The hand-off is between processes: this file names no header, library, dialect or
// operation of the other project (test/gemm-opt/no_backend_dependency.test), and nothing
// here lowers. It says which records file and which command line the other project's
// driver takes, as README.md gives them, and leaves every decision of the lowering to that
// project's own gate, which runs again there.
//
// What is refused here is what that gate refuses of a record by itself
// (GemmOpt/NestRecordGate.h, checkRecordAtNest with unmappedViews): a status other than
// VERIFIED, a refusal in the record, a scope, a domain that is no box, a guard. As that
// gate does, a record that is VERIFIED_NOT_MAPPED is taken when its every refusal says
// only that a view has no affine closed form (isUnmappedViewRefusal): the other project
// then reads those views off the nest by tables of its addresses, within its own budget of
// iterations, and the hand-off says so. The other project's gate takes further records by
// way of experiment (a pointwise family, outputs that may share a cell, a gathered
// output); those are refused here.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/GemmBackend.h"

namespace mlir::gemm_opt::backend {
namespace {

class SystolicBackend final : public IGemmBackend {
public:
  const char *name() const override { return "systolic"; }

  Refusals checkStatic(const GemmContract &contract) const override {
    Refusals out = commonStaticRefusals(contract);
    if (contract.status == "VERIFIED_NOT_MAPPED" && !contract.notMappedOnlyForViews) {
      // The record's first refusal, as the gate prints it.
      std::string first = contract.refusals.empty() ? std::string() : contract.refusals.front();
      out.push_back("the record is VERIFIED_NOT_MAPPED, and not only for views without a closed form" +
                    (first.empty() ? std::string() : ": " + first));
    } else if (contract.status == "VERIFIED" && !contract.refusals.empty()) {
      out.push_back("the record has refusals: " + contract.refusals.front());
    }
    if (!contract.scope.empty())
      out.push_back("the contract's claims hold for a range of arguments only, and this lowering is for every value");
    if (contract.distinctIsPremise && !contract.distinct.empty())
      out.push_back("the contract assumes arguments pairwise distinct, and this lowering checks no such premise");
    if (!contract.box || contract.guard != "true")
      out.push_back("the contract's domain is no box");
    if (!contract.extents)
      out.push_back("the extents M, N and K are not constants");
    if (contract.groupAxis)
      out.push_back("the contract has a group axis, and batches are not mapped");
    return out;
  }

  Refusals checkRuntime(const GemmContract &contract, const RuntimeBindings &bindings) const override {
    Refusals out = checkStatic(contract);
    Refusals premises = commonRuntimeRefusals(contract, bindings);
    out.insert(out.end(), premises.begin(), premises.end());
    return out;
  }

  Refusals handoff(const GemmContract &contract, const BackendOptions &options,
                   std::string &artifact) const override {
    artifact.clear();
    Refusals out = checkStatic(contract);
    if (options.recordsPath.empty())
      out.push_back("the hand-off names a records file: give --records=FILE");
    if (options.inputPath.empty() || options.inputPath == "-")
      out.push_back("the hand-off names the input file, and the input is the standard input");
    if (!out.empty())
      return out;
    artifact = "handoff: " + contract.where() + ", binding sha256 " + contract.bindingSha256 + "\n" +
               "extents: M " + std::to_string((*contract.extents)[0]) + ", N " +
               std::to_string((*contract.extents)[1]) + ", K " + std::to_string((*contract.extents)[2]) + "\n" +
               (contract.notMappedOnlyForViews
                    ? "operands: tables of the nest's addresses (views without a closed form), within the "
                      "lowering's record-table-budget\n"
                    : "operands: the record's closed forms of the views\n") +
               "records: " + options.recordsPath + "\n" +
               "command: systolic-opt " + options.inputPath +
               " --systolic-declare-fpga-fleet --affine-matmul-to-systolic=\"nest-records=" + options.recordsPath +
               " record-driven=true\"\n" +
               "note: the lowering's own records gate, alias gate and floating-point policy run there\n";
    return out;
  }
};

} // namespace

std::unique_ptr<IGemmBackend> createSystolicBackend() { return std::make_unique<SystolicBackend>(); }

} // namespace mlir::gemm_opt::backend
