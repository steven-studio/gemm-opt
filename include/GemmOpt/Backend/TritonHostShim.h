//===- TritonHostShim.h - Launching compiled grouped-GEMM kernels -*- C++ -*-===//
//
// The host side of the triton target, in C++ and nothing else. Three parts:
//
//   the manifest   What `gemm-opt --target=triton` writes for one contract: the binding of
//                  the nest, the shape the record states (groups, N, K, the scope of the row
//                  count), the buckets of the row count, and for each bucket the kernel
//                  compiled for it outside the pipeline: its file, the SHA-256 of the file,
//                  and its parameters as the compiler left them.
//   the guards     What the record assumes or does not model, checked on the host before a
//                  launch: the row counts are inside the scope, the groups write disjoint
//                  rows of C inside C, every id a kernel reads is a row of X, C shares no
//                  byte with a buffer that is read, and the buffers and strides of the run
//                  are the ones the kernel was compiled for. Plain functions over host
//                  values: they need no device.
//   the shim       TritonHostShim, built only with GEMM_OPT_ENABLE_CUDA: loads each kernel
//                  with cuModuleLoadData after comparing the manifest's binding with the one
//                  the caller expects and the file's SHA-256 with the manifest's, and
//                  launches with cuLaunchKernel after the guards.
//
// The kernel's parameters. A kernel compiled by Triton 3.7.0 takes, in order, the
// arguments of its Python definition that are neither `tl.constexpr` nor specialized away,
// then two pointers (global scratch, profile scratch): triton/backends/nvidia/driver.c,
// lines 1351-1367 of release 3.7.0. An integer argument whose value was 1 when the kernel
// was compiled is specialized to that constant and is no parameter; a pointer or integer
// that was a multiple of 16 is compiled under that assumption (`tt.divisibility = 16` in
// the kernel's .ttir). The manifest therefore lists each parameter by name with its
// divisibility, and a run whose stride is not 1 where the kernel has no parameter for it,
// or whose value is not a multiple where the kernel assumes one, is refused.
//
// What the shim cannot check: that the file is the kernel of this contract compiled with
// the manifest's N, K and block sizes. The SHA-256 says the file is the one the manifest
// was made with, and no more; the step that compiles the kernel is outside the pipeline
// and is trusted for the rest.
//
//===----------------------------------------------------------------------===//
#ifndef GEMMOPT_BACKEND_TRITONHOSTSHIM_H
#define GEMMOPT_BACKEND_TRITONHOSTSHIM_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mlir::gemm_opt::backend {

/// The first line of a manifest.
constexpr const char *kTritonManifestFormat = "gemm-opt-triton-manifest/1";

/// SHA-256 of `data`, in lowercase hexadecimal (FIPS 180-4).
std::string sha256Hex(const std::string &data);

/// A bucket of the per-group row count: lo <= M_p <= hi, launched with these block sizes.
struct TritonBucket {
  std::string name;
  int64_t lo = 0, hi = 0;
  int64_t blockM = 0, blockN = 0, blockK = 0;
  int64_t numWarps = 0;
};

/// A parameter of a compiled kernel, in the kernel's order.
struct TritonParameter {
  std::string name;
  bool pointer = false;       // A 64-bit device pointer; else a 32-bit integer.
  int64_t divisibility = 1;   // The kernel assumes the value is a multiple of this.
};

/// The kernel of one bucket. `file` is empty when the manifest was made without artifacts:
/// such a manifest describes the launch plan and cannot be loaded.
struct TritonKernel {
  std::string bucket, symbol, file, sha256;
  int64_t sharedBytes = 0;
  std::vector<TritonParameter> parameters;
};

struct TritonManifest {
  std::string bindingScheme, bindingSha256, function, element;
  unsigned nest = 0;
  int64_t groups = 0, n = 0, k = 0;
  unsigned rowsArgument = 0;
  int64_t scopeLower = 0, scopeUpper = 0; // Inclusive.
  std::vector<TritonBucket> buckets;
  std::vector<TritonKernel> kernels; // One per bucket, in the buckets' order.
};

std::string printTritonManifest(const TritonManifest &manifest);
/// False, with the reason, for a text that is no manifest of kTritonManifestFormat.
bool parseTritonManifest(const std::string &text, TritonManifest &manifest, std::string &error);

/// The names a kernel's parameters may have, and nothing else: the pointers and strides of
/// grouped_gemm (tools/grouped-gemm-triton).
bool isTritonParameterName(const std::string &name, bool &pointer);

//===----------------------------------------------------------------------===//
// The two CSR layers of a routing (REPRODUCE.md, "Record and CSR").
//===----------------------------------------------------------------------===//

/// From the expert of each (token, choice), `experts[t * topK + j]`:
///   layer 1, expert -> rows (the GEMMs): groupRows[p] is the number of choices of expert
///     p, groupOffsets its exclusive prefix sum, and sortedTokenIds the tokens ordered by
///     expert, stably (by token, then by choice);
///   layer 2, token -> rows (the combine): source[t * topK + j] is the row of that order
///     the choice landed on.
struct TwoLevelCsr {
  std::vector<int32_t> groupRows, groupOffsets, sortedTokenIds, source;
};
/// False, with the reason: an expert outside [0, groups), a length that is no multiple of
/// topK, or more rows than an int32 counts.
bool buildTwoLevelCsr(const std::vector<int32_t> &experts, int64_t topK, int64_t groups, TwoLevelCsr &csr,
                      std::string &error);

//===----------------------------------------------------------------------===//
// The guards.
//===----------------------------------------------------------------------===//

/// The items of one bucket: group and first row of each, ceil(M_p / BLOCK_M) per group.
struct TritonWorklist {
  std::vector<int32_t> group, row;
};

/// One worklist per bucket of the manifest, in order. Refuses a number of row counts that
/// is not the manifest's groups, a count outside the scope, and a count no bucket holds.
std::vector<std::string> buildTritonWorklists(const TritonManifest &manifest, const std::vector<int32_t> &groupRows,
                                              std::vector<TritonWorklist> &worklists);

/// The groups with rows write disjoint rows of C, inside C's `rowsOfC` rows and inside the
/// `idCount` positions of the ids.
std::vector<std::string> checkTritonGroupRows(const std::vector<int32_t> &groupOffsets,
                                              const std::vector<int32_t> &groupRows, int64_t rowsOfC,
                                              int64_t idCount);

/// Every id at a position inside a group's rows is a row of X: 0 <= id < tokens. Positions
/// outside every group are not read by a kernel and not checked. Call after
/// checkTritonGroupRows has refused nothing.
std::vector<std::string> checkTritonTokenIds(const std::vector<int32_t> &sortedTokenIds,
                                             const std::vector<int32_t> &groupOffsets,
                                             const std::vector<int32_t> &groupRows, int64_t tokens);

/// The bytes [address, address + bytes) of a buffer of a run.
struct TritonSpan {
  std::string name;
  uint64_t address = 0, bytes = 0;
};
/// C shares no byte with a buffer that is read. Buffers that are only read may overlap.
std::vector<std::string> checkTritonDisjoint(const TritonSpan &c, const std::vector<TritonSpan> &reads);

/// One grouped GEMM, C[offsets[p] + i, :] += X[ids[offsets[p] + i], :] @ W[p]: device
/// pointers, sizes in elements, strides in elements.
struct TritonLaunch {
  uint64_t x = 0, w = 0, c = 0, sortedTokenIds = 0, groupOffsets = 0, groupRows = 0;
  int64_t tokens = 0;  // Rows of X.
  int64_t rowsOfC = 0; // Rows of C.
  int64_t idCount = 0; // Elements of sortedTokenIds.
  int64_t strideXt = 0, strideXk = 1;
  int64_t strideWe = 0, strideWk = 0, strideWn = 1;
  int64_t strideCr = 0, strideCn = 1;
};

/// The run is one the kernel was compiled for: every parameter has a value here; a stride
/// the kernel has no parameter for is 1; a value is a multiple of the divisibility the
/// kernel assumes; a stride fits the 32 bits the kernel takes. The two worklist buffers are
/// the shim's own, and it checks them where it allocates them.
std::vector<std::string> checkTritonKernelAbi(const TritonKernel &kernel, const TritonLaunch &launch);

/// The spans of a launch's buffers, from its sizes and strides (strides positive): C, and
/// the buffers that are read.
void tritonLaunchSpans(const TritonManifest &manifest, const TritonLaunch &launch, TritonSpan &c,
                       std::vector<TritonSpan> &reads);

//===----------------------------------------------------------------------===//
// The shim (GEMM_OPT_ENABLE_CUDA).
//===----------------------------------------------------------------------===//

/// Loads the kernels of a manifest into the CUDA context current on the calling thread,
/// and launches them. The caller owns the context and the buffers.
class TritonHostShim {
public:
  TritonHostShim();
  ~TritonHostShim();
  TritonHostShim(const TritonHostShim &) = delete;
  TritonHostShim &operator=(const TritonHostShim &) = delete;

  /// Reads the manifest at `manifestPath`, refuses one whose binding is not
  /// `expectedBindingSha256` (the binding the caller computed of the nest it is about to
  /// run), and loads each kernel from `artifactsDir` after comparing the file's SHA-256
  /// with the manifest's. Nothing is loaded when anything is refused.
  std::vector<std::string> load(const std::string &manifestPath, const std::string &artifactsDir,
                                const std::string &expectedBindingSha256);

  const TritonManifest &manifest() const;

  /// Reads the offsets, the row counts and (with `checkInputs`) the ids back to the host,
  /// runs the guards, and launches each bucket that has items, then waits for the device.
  /// Nothing is launched when anything is refused. With `checkInputs` false the id-range
  /// and memory-disjointness guards are skipped and are the caller's; the scope, the rows
  /// of C and the kernel's parameters are always checked.
  std::vector<std::string> run(const TritonLaunch &launch, bool checkInputs = true);

private:
  struct State;
  std::unique_ptr<State> state;
};

} // namespace mlir::gemm_opt::backend

#endif // GEMMOPT_BACKEND_TRITONHOSTSHIM_H
