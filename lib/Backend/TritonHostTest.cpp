//===- TritonHostTest.cpp - Compiled kernels against the loop nest --------===//
//
//   gemm-opt-triton-host-test MANIFEST ARTIFACTS_DIR [tampered]
//
// Loads the kernels of a manifest with the host shim and runs a routing on the first CUDA
// device: C[offsets[p] + i, :] += X[ids[offsets[p] + i], :] @ W[p]. The result is compared
// with the same sum computed on the host in double precision, cell by cell, to a relative
// error of 1e-5 (the kernels fold K in their own order and contract to fused
// multiply-adds, so the bits differ). Before that, the refusals: a manifest of another
// binding, a missing file, a row count outside the scope, groups on the same rows of C, an
// id that is no row of X, C aliased with X, and a stride the kernels were not compiled for;
// each must launch nothing, which is checked by reading C back unchanged. With `tampered`,
// ARTIFACTS_DIR holds a file changed after the manifest was written, and the only check is
// that it is not loaded.
//
// Prints `ok: ...` or `FAILED: ...` per check and exits with 1 when any failed, with 77
// when the machine has no CUDA device.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/TritonHostShim.h"

#include <cuda.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace mlir::gemm_opt::backend;

namespace {

int failures = 0;

void check(bool condition, const std::string &what) {
  std::cout << (condition ? "ok: " : "FAILED: ") << what << "\n";
  failures += !condition;
}

bool mentions(const std::vector<std::string> &refusals, const std::string &text) {
  for (const std::string &refusal : refusals)
    if (refusal.find(text) != std::string::npos)
      return true;
  return false;
}

void print(const std::vector<std::string> &refusals) {
  for (const std::string &refusal : refusals)
    std::cout << "  refused: " << refusal << "\n";
}

void must(CUresult result, const char *call) {
  if (result == CUDA_SUCCESS)
    return;
  const char *name = nullptr;
  cuGetErrorName(result, &name);
  std::cout << "FAILED: " << call << ": " << (name ? name : "?") << "\n";
  std::exit(1);
}

/// A device buffer holding a host vector.
template <typename T> CUdeviceptr upload(const std::vector<T> &host) {
  CUdeviceptr device = 0;
  must(cuMemAlloc(&device, (host.empty() ? 1 : host.size()) * sizeof(T)), "cuMemAlloc");
  if (!host.empty())
    must(cuMemcpyHtoD(device, host.data(), host.size() * sizeof(T)), "cuMemcpyHtoD");
  return device;
}

/// A fixed generator: the same inputs on every run.
struct Random {
  uint64_t state = 0x9e3779b97f4a7c15ull;
  uint32_t next() {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return uint32_t(state >> 33);
  }
  float real() { return float(int32_t(next() % 2001) - 1000) / 500.0f; }
};

} // namespace

int main(int argc, char **argv) {
  const bool tampered = argc == 4 && std::string(argv[3]) == "tampered";
  if (argc != 3 && !tampered) {
    std::cerr << "usage: gemm-opt-triton-host-test MANIFEST ARTIFACTS_DIR [tampered]\n";
    return 2;
  }
  const std::string manifestPath = argv[1], artifacts = argv[2];

  int devices = 0;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&devices) != CUDA_SUCCESS || devices == 0) {
    std::cout << "no CUDA device\n";
    return 77;
  }
  CUdevice device = 0;
  CUcontext context = nullptr;
  must(cuDeviceGet(&device, 0), "cuDeviceGet");
  must(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
  must(cuCtxSetCurrent(context), "cuCtxSetCurrent");

  // The binding the caller expects is, here, the manifest's own: what is tested is the
  // shim, and the binding of a nest is computed by gemm-opt.
  std::string text, error;
  {
    std::ifstream in(manifestPath, std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    text = buffer.str();
  }
  TritonManifest manifest;
  if (!parseTritonManifest(text, manifest, error)) {
    std::cout << "FAILED: " << error << "\n";
    return 1;
  }

  {
    TritonHostShim other;
    std::vector<std::string> refusals = other.load(manifestPath, artifacts, std::string(64, '0'));
    check(mentions(refusals, "another binding"), "a manifest of another binding is not loaded");
    refusals = other.load(manifestPath, artifacts + "/nonexistent", manifest.bindingSha256);
    check(mentions(refusals, "no file"), "a missing kernel file is not loaded");
  }
  if (tampered) {
    // ARTIFACTS_DIR holds a kernel file that was changed after the manifest was written.
    TritonHostShim other;
    std::vector<std::string> refusals = other.load(manifestPath, artifacts, manifest.bindingSha256);
    print(refusals);
    check(mentions(refusals, "is not the manifest's"), "a kernel file with another SHA-256 is not loaded");
    check(mentions(other.run(TritonLaunch()), "no kernels are loaded"), "and nothing can be launched");
    std::cout << (failures ? "FAILED: " : "passed: ") << failures << " failures\n";
    return failures ? 1 : 0;
  }

  TritonHostShim shim;
  std::vector<std::string> refusals = shim.load(manifestPath, artifacts, manifest.bindingSha256);
  print(refusals);
  check(refusals.empty(), "the kernels load after their SHA-256 is compared");
  if (!refusals.empty())
    return 1;

  // A routing: every bucket gets a group, and the last group is empty. The rows of C are
  // the groups one after the other; the ids are random rows of X.
  const int64_t groups = manifest.groups, n = manifest.n, k = manifest.k, tokens = 37;
  std::vector<int32_t> rows(size_t(groups), 0), offsets(size_t(groups), 0);
  for (size_t b = 0; b < manifest.buckets.size() && b + 1 < size_t(groups); ++b)
    rows[b] = int32_t(manifest.buckets[b].hi - (b % 2)); // At a bucket's edge, or one inside it.
  if (manifest.buckets.size() + 1 < size_t(groups))
    rows[manifest.buckets.size()] = int32_t(manifest.buckets.front().lo);
  int64_t total = 0;
  for (size_t p = 0; p < size_t(groups); ++p) {
    offsets[p] = int32_t(total);
    total += rows[p];
  }
  Random random;
  std::vector<int32_t> ids(size_t(total) + 3);
  for (int32_t &id : ids)
    id = int32_t(random.next() % uint32_t(tokens));
  ids[size_t(total)] = -5; // Padding past every group: not read, not checked.
  std::vector<float> x(size_t(tokens * k)), w(size_t(groups * k * n)), c(size_t(total * n));
  for (std::vector<float> *buffer : {&x, &w, &c})
    for (float &value : *buffer)
      value = random.real();

  std::vector<double> expected(c.begin(), c.end());
  for (int64_t p = 0; p < groups; ++p)
    for (int64_t i = 0; i < rows[size_t(p)]; ++i)
      for (int64_t j = 0; j < n; ++j) {
        double sum = 0;
        const int64_t row = offsets[size_t(p)] + i, token = ids[size_t(row)];
        for (int64_t kk = 0; kk < k; ++kk)
          sum += double(x[size_t(token * k + kk)]) * double(w[size_t((p * k + kk) * n + j)]);
        expected[size_t(row * n + j)] += sum;
      }

  TritonLaunch launch;
  launch.x = upload(x);
  launch.w = upload(w);
  launch.c = upload(c);
  launch.sortedTokenIds = upload(ids);
  launch.groupOffsets = upload(offsets);
  launch.groupRows = upload(rows);
  launch.tokens = tokens;
  launch.rowsOfC = total;
  launch.idCount = int64_t(ids.size());
  launch.strideXt = k;
  launch.strideWe = k * n;
  launch.strideWk = n;
  launch.strideCr = n;

  auto readC = [&]() {
    std::vector<float> host(c.size());
    must(cuMemcpyDtoH(host.data(), launch.c, host.size() * sizeof(float)), "cuMemcpyDtoH");
    return host;
  };

  // The refusals first, on the untouched C.
  auto refusedUnchanged = [&](const char *what, const char *textOfRefusal, const TritonLaunch &bad) {
    std::vector<std::string> why = shim.run(bad);
    check(mentions(why, textOfRefusal) && readC() == c, std::string(what) + " launches nothing");
  };
  {
    std::vector<int32_t> badRows = rows;
    badRows[0] = int32_t(manifest.scopeUpper + 1);
    TritonLaunch bad = launch;
    bad.groupRows = upload(badRows);
    refusedUnchanged("a row count outside the scope", "outside the contract's scope", bad);
  }
  {
    std::vector<int32_t> badOffsets = offsets;
    badOffsets[1] = offsets[1] - 1;
    TritonLaunch bad = launch;
    bad.groupOffsets = upload(badOffsets);
    refusedUnchanged("two groups on the same rows of C", "same rows of C", bad);
  }
  {
    std::vector<int32_t> badIds = ids;
    badIds[0] = int32_t(tokens);
    TritonLaunch bad = launch;
    bad.sortedTokenIds = upload(badIds);
    refusedUnchanged("an id that is no row of X", "of X, which has", bad);
  }
  {
    TritonLaunch bad = launch;
    bad.x = launch.c;
    refusedUnchanged("C aliased with X", "C overlaps X", bad);
  }
  {
    TritonLaunch bad = launch;
    bad.strideXk = 2;
    refusedUnchanged("a stride the kernels were not compiled for", "stride_xk", bad);
  }

  refusals = shim.run(launch);
  print(refusals);
  check(refusals.empty(), "the run inside the contract is launched");
  std::vector<float> got = readC();
  double worst = 0;
  size_t changed = 0;
  for (size_t cell = 0; cell < got.size(); ++cell) {
    worst = std::max(worst, std::fabs(double(got[cell]) - expected[cell]) / std::max(1.0, std::fabs(expected[cell])));
    changed += got[cell] != c[cell];
  }
  std::cout << "groups " << groups << ", N " << n << ", K " << k << ", rows";
  for (int32_t r : rows)
    std::cout << " " << r;
  std::cout << "; " << got.size() << " cells of C, " << changed << " changed, worst relative error " << worst << "\n";
  check(worst <= 1e-5, "C is the loop nest's result to a relative error of 1e-5");
  check(changed > got.size() / 2, "the launch wrote C");

  std::cout << (failures ? "FAILED: " : "passed: ") << failures << " failures\n";
  return failures ? 1 : 0;
}
