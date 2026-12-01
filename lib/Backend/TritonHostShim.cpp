//===- TritonHostShim.cpp - Loading and launching with the CUDA driver ----===//
//
// The device half of the triton target (GemmOpt/Backend/TritonHostShim.h), on the CUDA
// driver API alone: cuModuleLoadData, cuModuleGetFunction, cuMemAlloc, cuMemcpy and
// cuLaunchKernel. Built only with GEMM_OPT_ENABLE_CUDA.
//
// The launch is the one the kernel's compiler makes of it (triton/backends/nvidia/driver.c
// of release 3.7.0, _launch): a grid of (items, ceil(N / BLOCK_N), 1) blocks of
// 32 * num_warps threads, the metadata's shared memory, the kernel's parameters followed by
// two scratch pointers. That code launches through cuLaunchKernelEx with no attribute when
// the kernel has one CTA and neither a cooperative grid nor PDL, which are the kernels the
// manifest's writer takes; cuLaunchKernel is used here for those.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/TritonHostShim.h"

#include <cuda.h>

#include <fstream>
#include <sstream>

namespace mlir::gemm_opt::backend {
namespace {

/// The static shared memory a kernel may ask for without the opt-in the compiler's own
/// loader sets (driver.c: `shared > 49152`), which this shim does not set.
constexpr int64_t kSharedWithoutOptIn = 49152;

std::string cudaError(const char *call, CUresult result) {
  const char *name = nullptr;
  cuGetErrorName(result, &name);
  return std::string("CUDA: ") + call + ": " + (name ? name : "unknown error");
}

bool readFile(const std::string &path, std::string &content) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  std::ostringstream buffer;
  buffer << in.rdbuf();
  content = buffer.str();
  return true;
}

/// Device memory freed when it goes out of scope.
struct DeviceBuffer {
  CUdeviceptr pointer = 0;
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  DeviceBuffer(DeviceBuffer &&other) noexcept : pointer(other.pointer) { other.pointer = 0; }
  ~DeviceBuffer() {
    if (pointer)
      cuMemFree(pointer);
  }
};

} // namespace

struct TritonHostShim::State {
  TritonManifest manifest;
  std::vector<CUmodule> modules;
  std::vector<CUfunction> functions; // One per bucket, when loaded.
  bool loaded = false;

  void unload() {
    for (CUmodule module : modules)
      cuModuleUnload(module);
    modules.clear();
    functions.clear();
    loaded = false;
  }
};

TritonHostShim::TritonHostShim() : state(std::make_unique<State>()) {}
TritonHostShim::~TritonHostShim() { state->unload(); }

const TritonManifest &TritonHostShim::manifest() const { return state->manifest; }

std::vector<std::string> TritonHostShim::load(const std::string &manifestPath, const std::string &artifactsDir,
                                              const std::string &expectedBindingSha256) {
  std::vector<std::string> out;
  state->unload();
  state->manifest = TritonManifest();

  std::string text, error;
  if (!readFile(manifestPath, text)) {
    out.push_back("no manifest at " + manifestPath);
    return out;
  }
  TritonManifest manifest;
  if (!parseTritonManifest(text, manifest, error)) {
    out.push_back(error);
    return out;
  }
  if (manifest.bindingSha256 != expectedBindingSha256) {
    out.push_back("the manifest is about the nest of binding " + manifest.bindingSha256 +
                  ", and the caller's nest has another binding");
    return out;
  }
  if (manifest.element != "f32") {
    out.push_back("the manifest's element type is " + manifest.element + ", and the shim's buffers are f32");
    return out;
  }

  // Every file is read and compared before anything is loaded.
  std::vector<std::string> images;
  for (const TritonKernel &kernel : manifest.kernels) {
    if (kernel.file.empty()) {
      out.push_back("the kernel of bucket " + kernel.bucket + " has no compiled file in the manifest");
      continue;
    }
    if (kernel.sharedBytes > kSharedWithoutOptIn) {
      out.push_back("kernel " + kernel.symbol + " needs " + std::to_string(kernel.sharedBytes) +
                    " bytes of shared memory, more than is launched without an opt-in the shim does not make");
      continue;
    }
    std::string image;
    if (!readFile(artifactsDir + "/" + kernel.file, image)) {
      out.push_back("no file " + kernel.file + " in " + artifactsDir);
      continue;
    }
    if (sha256Hex(image) != kernel.sha256) {
      out.push_back("the SHA-256 of " + kernel.file + " is not the manifest's: it is another file");
      continue;
    }
    images.push_back(std::move(image));
  }
  if (!out.empty())
    return out;

  CUcontext context = nullptr;
  if (CUresult result = cuCtxGetCurrent(&context); result != CUDA_SUCCESS) {
    out.push_back(cudaError("cuCtxGetCurrent", result));
    return out;
  }
  if (!context) {
    out.push_back("no CUDA context is current on this thread, and the shim makes none");
    return out;
  }
  for (size_t i = 0; i < images.size(); ++i) {
    CUmodule module = nullptr;
    // The image is a PTX text, ended by a zero byte, or a cubin.
    if (CUresult result = cuModuleLoadData(&module, images[i].c_str()); result != CUDA_SUCCESS) {
      out.push_back(cudaError("cuModuleLoadData", result) + " (" + manifest.kernels[i].file + ")");
      break;
    }
    state->modules.push_back(module);
    CUfunction function = nullptr;
    if (CUresult result = cuModuleGetFunction(&function, module, manifest.kernels[i].symbol.c_str());
        result != CUDA_SUCCESS) {
      out.push_back(cudaError("cuModuleGetFunction", result) + " (" + manifest.kernels[i].symbol + ")");
      break;
    }
    state->functions.push_back(function);
  }
  if (!out.empty()) {
    state->unload();
    return out;
  }
  state->manifest = std::move(manifest);
  state->loaded = true;
  return out;
}

std::vector<std::string> TritonHostShim::run(const TritonLaunch &launch, bool checkInputs) {
  std::vector<std::string> out;
  if (!state->loaded) {
    out.push_back("no kernels are loaded");
    return out;
  }
  const TritonManifest &manifest = state->manifest;
  auto append = [&](const std::vector<std::string> &more) { out.insert(out.end(), more.begin(), more.end()); };

  // The run is one every kernel was compiled for. This also says no pointer is null.
  for (const TritonKernel &kernel : manifest.kernels)
    append(checkTritonKernelAbi(kernel, launch));
  if (launch.tokens < 0 || launch.rowsOfC < 0 || launch.idCount < 0)
    out.push_back("a size of the launch is negative");
  if (!out.empty())
    return out;

  // One read of the offsets and the row counts, and of the ids when they are checked.
  const size_t groups = size_t(manifest.groups);
  std::vector<int32_t> offsets(groups), rows(groups), ids;
  auto readBack = [&](std::vector<int32_t> &host, uint64_t device) {
    if (host.empty())
      return true;
    CUresult result = cuMemcpyDtoH(host.data(), CUdeviceptr(device), host.size() * sizeof(int32_t));
    if (result != CUDA_SUCCESS)
      out.push_back(cudaError("cuMemcpyDtoH", result));
    return result == CUDA_SUCCESS;
  };
  if (!readBack(offsets, launch.groupOffsets) || !readBack(rows, launch.groupRows))
    return out;

  std::vector<TritonWorklist> worklists;
  append(buildTritonWorklists(manifest, rows, worklists));
  append(checkTritonGroupRows(offsets, rows, launch.rowsOfC, launch.idCount));
  if (!out.empty())
    return out;
  if (checkInputs) {
    TritonSpan c;
    std::vector<TritonSpan> reads;
    tritonLaunchSpans(manifest, launch, c, reads);
    append(checkTritonDisjoint(c, reads));
    ids.resize(size_t(launch.idCount));
    if (!readBack(ids, launch.sortedTokenIds))
      return out;
    append(checkTritonTokenIds(ids, offsets, rows, launch.tokens));
    if (!out.empty())
      return out;
  }

  // The worklists go to the device, and every launch is prepared, before the first one.
  struct Prepared {
    size_t bucket = 0;
    DeviceBuffer group, row;
    unsigned items = 0;
  };
  std::vector<Prepared> prepared;
  for (size_t b = 0; b < worklists.size(); ++b) {
    const TritonWorklist &worklist = worklists[b];
    if (worklist.group.empty())
      continue;
    Prepared one;
    one.bucket = b;
    one.items = unsigned(worklist.group.size());
    const size_t bytes = worklist.group.size() * sizeof(int32_t);
    for (auto [buffer, host, name] : {std::tuple{&one.group, &worklist.group, "work_group_ptr"},
                                      std::tuple{&one.row, &worklist.row, "work_row_ptr"}}) {
      CUresult result = cuMemAlloc(&buffer->pointer, bytes);
      if (result == CUDA_SUCCESS)
        result = cuMemcpyHtoD(buffer->pointer, host->data(), bytes);
      if (result != CUDA_SUCCESS) {
        out.push_back(cudaError("cuMemAlloc/cuMemcpyHtoD", result));
        return out;
      }
      for (const TritonParameter &parameter : manifest.kernels[b].parameters)
        if (parameter.name == name && uint64_t(buffer->pointer) % uint64_t(parameter.divisibility) != 0) {
          out.push_back(std::string(name) + " is not aligned to " + std::to_string(parameter.divisibility) +
                        " bytes, and the kernel was compiled for a pointer that is");
          return out;
        }
    }
    prepared.push_back(std::move(one));
  }

  for (const Prepared &one : prepared) {
    const TritonBucket &bucket = manifest.buckets[one.bucket];
    const TritonKernel &kernel = manifest.kernels[one.bucket];
    // The values, kept alive for the launch; cuLaunchKernel takes a pointer to each.
    std::vector<uint64_t> pointers(kernel.parameters.size() + 2, 0);
    std::vector<int32_t> integers(kernel.parameters.size() + 2, 0);
    std::vector<void *> parameters;
    for (size_t p = 0; p < kernel.parameters.size(); ++p) {
      const std::string &name = kernel.parameters[p].name;
      if (kernel.parameters[p].pointer) {
        pointers[p] = name == "x_ptr"                  ? launch.x
                      : name == "w_ptr"                ? launch.w
                      : name == "c_ptr"                ? launch.c
                      : name == "sorted_token_ids_ptr" ? launch.sortedTokenIds
                      : name == "group_offsets_ptr"    ? launch.groupOffsets
                      : name == "work_group_ptr"       ? uint64_t(one.group.pointer)
                      : name == "work_row_ptr"         ? uint64_t(one.row.pointer)
                                                       : launch.groupRows;
        parameters.push_back(&pointers[p]);
      } else {
        integers[p] = int32_t(name == "stride_xt"   ? launch.strideXt
                              : name == "stride_xk" ? launch.strideXk
                              : name == "stride_we" ? launch.strideWe
                              : name == "stride_wk" ? launch.strideWk
                              : name == "stride_wn" ? launch.strideWn
                              : name == "stride_cr" ? launch.strideCr
                                                    : launch.strideCn);
        parameters.push_back(&integers[p]);
      }
    }
    // The global and the profile scratch: the manifest's writer takes only kernels that
    // need neither.
    parameters.push_back(&pointers[kernel.parameters.size()]);
    parameters.push_back(&pointers[kernel.parameters.size() + 1]);

    const unsigned gridN = unsigned((manifest.n + bucket.blockN - 1) / bucket.blockN);
    CUresult result =
        cuLaunchKernel(state->functions[one.bucket], one.items, gridN, 1, unsigned(32 * bucket.numWarps), 1, 1,
                       unsigned(kernel.sharedBytes), nullptr, parameters.data(), nullptr);
    if (result != CUDA_SUCCESS) {
      out.push_back(cudaError("cuLaunchKernel", result) + " (" + kernel.symbol +
                    "); buckets before it were launched, and C is partly updated");
      break;
    }
  }
  // The worklists are freed after the device is done with them.
  if (CUresult result = cuCtxSynchronize(); result != CUDA_SUCCESS)
    out.push_back(cudaError("cuCtxSynchronize", result) + "; C may be partly updated");
  return out;
}

} // namespace mlir::gemm_opt::backend
