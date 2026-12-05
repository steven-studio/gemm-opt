//===- GemmBackend.h - The interface of a backend ----------------*- C++ -*-===//
//
// A backend takes a contract (GemmContract.h) and either hands the nest on to whatever
// lowers it, or says why it does not. That is all it can do:
//
//   - every check returns reasons to refuse, and the empty list means "not refused";
//   - the contract is const, and no member of this interface widens a scope, drops a
//     premise or marks anything as authorized. A backend that needs more than the contract
//     says must refuse.
//
// Two kinds of check. checkStatic reads the contract alone, when the contract is made.
// checkRuntime reads the contract and the values a run is about to use (RuntimeBindings):
// the premises the record assumed and could not prove are the caller's to keep, and this
// is where a backend holds the caller to them before anything runs.
//
// No LLVM, no MLIR, and nothing but the standard library: the same code runs in gemm-opt
// and in a backend's host shim.
//
//===----------------------------------------------------------------------===//
#ifndef GEMMOPT_BACKEND_GEMMBACKEND_H
#define GEMMOPT_BACKEND_GEMMBACKEND_H

#include "GemmOpt/Backend/GemmContract.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlir::gemm_opt::backend {

/// Reasons to refuse. Empty: not refused.
using Refusals = std::vector<std::string>;

/// What the command line gives a hand-off.
struct BackendOptions {
  std::string inputPath;   // The MLIR input the contract was made from.
  std::string recordsPath; // The records file, when the records came from one.
  // The systolic target: hand off an element-wise nest too. A contract whose levels are batch
  // levels only and whose I, J and K have one value each is one multiply-accumulate at each
  // point of the levels, which the lowering runs as a GEMM of 1 x 1 x 1 once per iteration.
  // That is sound and has nothing to gain from an array (no reduction, one invocation per
  // iteration): a policy, off unless asked for, and then the hand-off's command asks the
  // lowering for it (its scalar-elementwise option).
  bool allowScalarElementwise = false;
  // The triton target.
  std::string artifactsDir;                // Kernels compiled outside the pipeline, or empty.
  std::vector<int64_t> thresholds{16, 64}; // Where the scope of the row count is cut.
  std::optional<int64_t> fixedBlockM;      // One bucket with this BLOCK_M instead.
};

/// The values of one run, as plain numbers. Nothing here is read from a device.
struct RuntimeBindings {
  /// The bytes [address, address + bytes) a root of the function occupies.
  struct RootSpan {
    int root = -1;
    uint64_t address = 0, bytes = 0;
  };
  std::vector<RootSpan> roots;
  /// The value of a scalar argument of the function, as a signed integer.
  struct Argument {
    unsigned argument = 0;
    int64_t value = 0;
  };
  std::vector<Argument> arguments;
  /// The value of an extent of a root whose type leaves it open, as a signed integer.
  struct Extent {
    unsigned root = 0, dimension = 0;
    int64_t value = 0;
  };
  std::vector<Extent> extents;
};

class IGemmBackend {
public:
  virtual ~IGemmBackend();

  /// The name of the target, as --target takes it.
  virtual const char *name() const = 0;

  /// Why this backend does not take the contract, read from the contract alone.
  virtual Refusals checkStatic(const GemmContract &contract) const = 0;

  /// Why this run may not go ahead under the contract's premises.
  virtual Refusals checkRuntime(const GemmContract &contract, const RuntimeBindings &bindings) const = 0;

  /// Hands the contract on: checkStatic first, then whatever the hand-off itself needs.
  /// When nothing is refused, `artifact` is what the next stage reads (a description, a
  /// command line, a manifest), as text. When something is, `artifact` is left empty.
  virtual Refusals handoff(const GemmContract &contract, const BackendOptions &options,
                           std::string &artifact) const = 0;
};

/// The checks every backend makes of a contract by itself: a verified status, the ordered
/// fold and the computation verified, a binding, no write outside the update, and no
/// epilogue.
Refusals commonStaticRefusals(const GemmContract &contract);

/// The premises every backend holds a run to: each scoped argument is given and inside its
/// range; the arguments of each distinct group that is a premise are given and pairwise
/// distinct; the two roots of each separation that is an assumption a claim rests on are
/// given and share no byte.
Refusals commonRuntimeRefusals(const GemmContract &contract, const RuntimeBindings &bindings);

/// The names --target takes, and the backend of one of them (null for any other name).
std::vector<std::string> backendNames();
std::unique_ptr<IGemmBackend> createBackend(const std::string &name);

std::unique_ptr<IGemmBackend> createAbstractBackend();
std::unique_ptr<IGemmBackend> createSystolicBackend();
std::unique_ptr<IGemmBackend> createTritonBackend();

} // namespace mlir::gemm_opt::backend

#endif // GEMMOPT_BACKEND_GEMMBACKEND_H
