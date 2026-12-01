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
// has a stride above 1 (a loop that steps by more than one): the guard's text is not read.
// And one whose refusals are those of an axis of more than one level and that guard: a
// tiling (the tile loop steps by the tile; its windows, min(ii + 4, 10), are read from the
// nest, which must show that they partition the coordinate's range), or a digit that steps
// by more than one. The other project's gate takes further records by
// way of experiment (a pointwise family, outputs that may share a cell, a gathered
// output); those are refused here.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/GemmBackend.h"

#include <algorithm>
#include <limits>

namespace mlir::gemm_opt::backend {
namespace {
// 64-bit arithmetic that says when it overflows, from the standard library only (this library
// links no LLVM).
std::optional<int64_t> checkedAdd(int64_t a, int64_t b) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) || (b < 0 && a < std::numeric_limits<int64_t>::min() - b))
    return std::nullopt;
  return a + b;
}
std::optional<int64_t> checkedMul(int64_t a, int64_t b) {
  if (a == 0 || b == 0)
    return int64_t(0);
  if ((a == -1 && b == std::numeric_limits<int64_t>::min()) || (b == -1 && a == std::numeric_limits<int64_t>::min()))
    return std::nullopt;
  const int64_t product = int64_t(uint64_t(a) * uint64_t(b));
  if (product / b != a)
    return std::nullopt;
  return product;
}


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
    const bool splitStepped = splitAxes && contract.splitAxesStepped;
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
    if (contract.guard != "true" && !stepped && !splitStepped)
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
        // A level that steps by more than one is a loop of constant bounds: a tile loop, or a
        // digit.
        if (level.stride > 1 && !level.extent) {
          out.push_back("a level of the contract has a stride above 1 and no constant bounds");
          break;
        }
      }
      // A window that moves with one outer level of constant bounds (a tile's, or a coordinate
      // over two loops): its windows, at every value that level takes, must partition one range,
      // each nonempty and each beginning where the one before ends. That is what the lowering
      // checks of the nest's own loops; here it is the record's word, and a record whose windows
      // leave a value out or hold one twice is refused before the hand-off.
      for (const ContractParametricExtent &extent : contract.parametricExtents) {
        if (!extent.movesWithOuterLevels || extent.windowLower.empty() || extent.windowUpper.empty())
          continue;
        std::optional<unsigned> outer;
        bool one = true;
        for (const auto *side : {&extent.windowLower, &extent.windowUpper})
          for (const ContractParametricExtent::WindowForm &form : *side)
            for (const auto &[level, coefficient] : form.levels) {
              one = one && (!outer || *outer == level);
              outer = level;
            }
        if (!one || !outer || *outer >= contract.levels.size())
          continue; // Not one outer level: the lowering reads such a window from the nest.
        const ContractLevel &tile = contract.levels[*outer];
        if (!tile.lower || !tile.extent || *tile.extent > (uint64_t(1) << 20))
          continue;
        auto at = [](const std::vector<ContractParametricExtent::WindowForm> &forms, int64_t value,
                     bool greatest) -> std::optional<int64_t> {
          std::optional<int64_t> out;
          for (const ContractParametricExtent::WindowForm &form : forms) {
            std::optional<int64_t> sum = form.constant;
            for (const auto &[level, coefficient] : form.levels) {
              std::optional<int64_t> term = checkedMul(coefficient, value);
              sum = sum && term ? checkedAdd(*sum, *term) : std::nullopt;
            }
            if (!sum)
              return std::nullopt;
            out = !out ? *sum : greatest ? std::max(*out, *sum) : std::min(*out, *sum);
          }
          return out;
        };
        std::string problem;
        int64_t end = 0;
        for (uint64_t n = 0; n < *tile.extent && problem.empty(); ++n) {
          std::optional<int64_t> offset = checkedMul(int64_t(n), int64_t(tile.stride));
          std::optional<int64_t> value = offset ? checkedAdd(*tile.lower, *offset) : std::nullopt;
          std::optional<int64_t> low = value ? at(extent.windowLower, *value, true) : std::nullopt;
          std::optional<int64_t> high = value ? at(extent.windowUpper, *value, false) : std::nullopt;
          const std::string where = "at " + (value ? std::to_string(*value) : std::string("?")) + " of level " +
                                    std::to_string(*outer);
          if (!low || !high)
            problem = "overflow 64-bit arithmetic";
          else if (*low >= *high)
            problem = "are not all one range: the window " + where + " is empty";
          else if (n > 0 && *low > end)
            problem = "leave values out: the window " + where + " begins at " + std::to_string(*low) +
                      ", and the one before ends at " + std::to_string(end);
          else if (n > 0 && *low < end)
            problem = "overlap: the window " + where + " begins at " + std::to_string(*low) +
                      ", and the one before ends at " + std::to_string(end);
          else
            end = *high;
        }
        if (!problem.empty())
          out.push_back("the windows of level " + std::to_string(extent.level) + " of the contract " + problem);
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
               (contract.notMappedOnlyForSplitAxes && contract.splitAxesStepped
                    ? "tiles: a level has a stride above 1; the lowering reads each loop's step and each window's "
                      "bounds from the nest, compares them with the record's, and takes a tile loop only when the "
                      "windows of its tiles partition the coordinate's range, each value once\n"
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
