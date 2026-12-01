//===- SystolicBackend.cpp - Handing a contract to systolic-mlir ----------===//
//
// The hand-off is between processes: this file names no header, library, dialect or
// operation of the other project (test/gemm-opt/no_backend_dependency.test), and nothing
// here lowers. It says which records file and which command line the other project's
// driver takes (its pass that lowers from records alone and runs no recognizer of its own),
// and leaves every decision of the lowering to that project's own gate, which runs again
// there.
//
// What is refused here is what that gate refuses of a record by itself
// (GemmOpt/NestRecordGate.h, checkRecordAtNest with unmappedViews): a status other than
// VERIFIED, a refusal in the record, a scope, a domain that is no box, a guard. As that
// gate does, a record that is VERIFIED_NOT_MAPPED is taken when its every refusal says
// only that a view has no affine closed form (isUnmappedViewRefusal): the other project
// then reads those views off the nest by tables of its addresses, within its own budget of
// iterations, and the hand-off says so. And one whose every refusal says only that the
// family has a batch coordinate (isBatchRefusal): the other project keeps the batch loops,
// the nest's outermost, and lowers the GEMM of each of their iterations. And one whose every
// refusal says only that an axis has more than one level (isSplitAxisRefusal): what the
// further levels are is read there, from the nest, and that reading may still refuse. And one
// whose only refusal besides those of a batch is that the domain has a guard, when a level
// has a stride above 1 (a loop that steps by more than one): the guard's text is not read. The other project's gate takes further records by
// way of experiment (a pointwise family, outputs that may share a cell, a gathered
// output); those are refused here.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/GemmBackend.h"

namespace mlir::gemm_opt::backend {
namespace {

/// M, N and K: the box's extents, or for a batched contract the extents of its levels of I, J
/// and K.
std::string extentsLine(const GemmContract &contract) {
  std::array<uint64_t, 3> extents{0, 0, 0};
  if (contract.extents) {
    extents = *contract.extents;
  } else {
    const char axes[3] = {'I', 'J', 'K'};
    for (unsigned a = 0; a < 3; ++a)
      if (std::optional<unsigned> level = contract.levelOf(axes[a]); level && contract.levels[*level].extent)
        extents[a] = *contract.levels[*level].extent;
  }
  return "extents: M " + std::to_string(extents[0]) + ", N " + std::to_string(extents[1]) + ", K " +
         std::to_string(extents[2]) + "\n";
}

class SystolicBackend final : public IGemmBackend {
public:
  const char *name() const override { return "systolic"; }

  Refusals checkStatic(const GemmContract &contract) const override {
    Refusals out = commonStaticRefusals(contract);
    const bool stepped = contract.notMappedOnlyForStrides;
    const bool tables = contract.notMappedOnlyForViews;
    const bool batched = contract.notMappedOnlyForBatch || (stepped && contract.levelOf('P').has_value()) ||
                         (stepped && contract.levels.size() > 3);
    const bool splitAxes = contract.notMappedOnlyForSplitAxes;
    if (contract.status == "VERIFIED_NOT_MAPPED" && !tables && !batched && !splitAxes && !stepped) {
      // The record's first refusal, as the gate prints it.
      std::string first = contract.refusals.empty() ? std::string() : contract.refusals.front();
      out.push_back("the record is VERIFIED_NOT_MAPPED, and not only for views without a closed form, for "
                    "a batch coordinate, for an axis of more than one level or for a loop's step" +
                    (first.empty() ? std::string() : ": " + first));
    } else if (contract.status == "VERIFIED" && !contract.refusals.empty()) {
      out.push_back("the record has refusals: " + contract.refusals.front());
    }
    if (!contract.scope.empty())
      out.push_back("the contract's claims hold for a range of arguments only, and this lowering is for every value");
    if (contract.distinctIsPremise && !contract.distinct.empty())
      out.push_back("the contract assumes arguments pairwise distinct, and this lowering checks no such premise");
    // A guard is taken only as what the levels' strides say (a loop that steps by more than
    // one); its text is read by no one, and the lowering reads the steps from the nest.
    if (contract.guard != "true" && !stepped)
      out.push_back("the contract's domain has a guard");
    if (batched) {
      // The other project keeps one or two batch loops, the nest's outermost, ascending and of
      // constant bounds, around a band of three loops of constant bounds.
      size_t batchLevels = 0;
      bool prefix = true, constant = true;
      for (size_t l = 0; l < contract.levels.size(); ++l) {
        const ContractLevel &level = contract.levels[l];
        if (level.axis == 'P') {
          prefix = prefix && l == batchLevels;
          ++batchLevels;
        }
        constant = constant && level.extent && !level.descending;
      }
      if (batchLevels > 2)
        out.push_back("the contract has " + std::to_string(batchLevels) +
                      " batch levels, and the lowering keeps one or two batch loops");
      if (!prefix)
        out.push_back("a batch level of the contract is not among its outermost levels, and the lowering keeps "
                      "the batch loops outermost");
      if (!constant || contract.levels.size() != batchLevels + 3)
        out.push_back("the contract's levels are not ascending loops of constant bounds, three inside the batch "
                      "levels");
    } else if (splitAxes) {
      // The other project reads from the nest what each further level is, and takes ascending
      // loops of constant bounds only.
      // A level without constant bounds must be one whose window moves with outer levels.
      for (size_t l = 0; l < contract.levels.size(); ++l) {
        const ContractLevel &level = contract.levels[l];
        bool moving = false;
        for (const ContractParametricExtent &extent : contract.parametricExtents)
          moving = moving || (extent.level == l && extent.movesWithOuterLevels);
        if (level.descending || (!level.extent && !moving)) {
          out.push_back("the contract's levels are not all ascending loops of constant bounds, or coordinates "
                        "whose window moves with an outer level");
          break;
        }
      }
    } else if (stepped) {
      for (const ContractLevel &level : contract.levels)
        if (!level.extent || level.descending) {
          out.push_back("the contract's levels are not all ascending loops of constant bounds");
          break;
        }
    } else {
      if (!contract.box)
        out.push_back("the contract's domain is no box");
      if (!contract.extents)
        out.push_back("the extents M, N and K are not constants");
      if (contract.groupAxis)
        out.push_back("the contract has a group axis, and it is not mapped only for that");
    }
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
               (contract.notMappedOnlyForSplitAxes || contract.notMappedOnlyForStrides ? std::string()
                                                                                       : extentsLine(contract)) +
               (contract.notMappedOnlyForStrides
                    ? "steps: a level has a stride above 1; the lowering reads each loop's step from the nest and "
                      "compares it with the level's stride\n"
                    : "") +
               (contract.notMappedOnlyForSplitAxes
                    ? "levels: an axis has more than one level; the lowering reads from the nest whether a further "
                      "loop is the second digit of a coordinate or repeats the GEMM, and may refuse there\n"
                    : "") +
               (contract.notMappedOnlyForBatch
                    ? "batch: the batch loops are kept around the tiles, one GEMM per iteration of theirs\n"
                    : "") +
               (contract.notMappedOnlyForViews
                    ? "operands: tables of the nest's addresses (views without a closed form), within the "
                      "lowering's record-table-budget\n"
                    : "operands: the record's closed forms of the views\n") +
               "records: " + options.recordsPath + "\n" +
               "command: systolic-opt " + options.inputPath +
               " --systolic-declare-fpga-fleet --systolic-lower-from-records=\"nest-records=" + options.recordsPath +
               "\"\n" +
               "note: the lowering's own records gate, alias gate and floating-point policy run there\n";
    return out;
  }
};

} // namespace

std::unique_ptr<IGemmBackend> createSystolicBackend() { return std::make_unique<SystolicBackend>(); }

} // namespace mlir::gemm_opt::backend
