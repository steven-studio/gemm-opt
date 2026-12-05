//===- TritonBackend.cpp - A contract as a grouped-GEMM launch plan -------===//
//
// The static half of the triton target. It takes the contracts that
// tools/grouped-gemm-triton/grouped_gemm_triton.py (read_record) takes of a record, and
// writes the manifest the host shim reads (GemmOpt/Backend/TritonHostShim.h): the buckets
// of the row count (make_buckets of that tool) and, when a directory of compiled kernels
// is given, each kernel's file, hash and parameters.
//
// Like that tool, the plan launches each group with its own row count inside the scope.
// The record's claim is for one value of the row-count argument for every group; that the
// groups are independent (P in dimension 0 of every view with coefficient 1, and nowhere
// else) is read off the contract's views here, as that tool reads it, and is no claim of a
// checker.
//
// Narrower than that tool on purpose: the element type must be f32 (the kernel template
// accumulates in tl.float32), the scope must hold the row-count argument and nothing else,
// and a contract that assumes arguments pairwise distinct is refused, because the shim
// checks no such premise.
//
// The kernels are compiled outside the pipeline. This file reads three files of each, as
// the compiler's cache holds them: NAME.ptx, NAME.json (the launch metadata) and NAME.ttir
// (the parameters by name). It compares what they say with each other and with the plan,
// and refuses what it cannot account for. The order of a kernel's parameters was checked
// for one release of the compiler (see TritonHostShim.h), so another release is refused.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/GemmBackend.h"
#include "GemmOpt/Backend/TritonHostShim.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace mlir::gemm_opt::backend {
namespace {

/// The release of the compiler whose parameter order TritonHostShim.h cites.
constexpr const char *kCheckedCompiler = "3.7.0";

//===----------------------------------------------------------------------===//
// What the contract must say.
//===----------------------------------------------------------------------===//

/// View `name` is [P, first, second]: each dimension one level alone, coefficient 1.
void checkView(const ContractView &view, const char *name, unsigned group, unsigned first, unsigned second,
               Refusals &out) {
  if (!view.affine || !view.proved || view.dimensions.size() != 3) {
    out.push_back(std::string("the view of ") + name + " is no proved affine view of three dimensions");
    return;
  }
  const unsigned want[3] = {group, first, second};
  for (unsigned d = 0; d < 3; ++d) {
    const ContractViewDimension &dimension = view.dimensions[d];
    if (!dimension.affine || dimension.parameters != 0 || dimension.constant != 0 || dimension.levels.size() != 1 ||
        dimension.levels[0].first != want[d] || dimension.levels[0].second != 1)
      out.push_back("dimension " + std::to_string(d) + " of the view of " + name + " is " + dimension.form +
                    ", not level" + std::to_string(want[d]) + " alone");
  }
}

int64_t pow2AtLeast(int64_t x) {
  int64_t p = 16;
  while (p < x)
    p *= 2;
  return p;
}

/// The checks of the contract and the buckets. `manifest` has no kernels yet.
Refusals plan(const GemmContract &contract, const BackendOptions &options, TritonManifest &manifest) {
  manifest = TritonManifest();
  Refusals out = commonStaticRefusals(contract);

  const ContractUpdate &update = contract.update;
  if ((update.reduction != "add" && update.reduction != "fadd") ||
      (update.multiply != "mul" && update.multiply != "fmul") || !update.accumulatorFirst ||
      update.statement != "C[h] := C[h] + A[f] * B[g]")
    out.push_back("the update is `" + update.statement + "` with " + update.reduction + "/" + update.multiply +
                  ", not C += A*B");
  if (update.element != "f32")
    out.push_back("the element type is " + update.element + ", and the kernels are compiled for f32");
  if (contract.guard != "true")
    out.push_back("the nest has a guard");
  // The kernels sum K in their own order.
  if (!contract.reassociation.permitted && !contract.reassociation.integerReorderProven &&
      !contract.reassociation.floatReorderProven)
    out.push_back("the fold may not be reordered, and the kernels reorder it");
  if (contract.distinctIsPremise && !contract.distinct.empty())
    out.push_back("the contract assumes arguments pairwise distinct, and the host shim checks no such premise");

  std::optional<unsigned> p = contract.levelOf('P'), i = contract.levelOf('I'), j = contract.levelOf('J'),
                          k = contract.levelOf('K');
  if (!contract.groupAxis)
    out.push_back("no group axis (role P) in the contract");
  else if (!contract.groupAxis->extent || contract.groupAxis->lower != std::optional<int64_t>(0))
    out.push_back("the group axis has no constant extent starting at 0");
  if (!p || !i || !j || !k || contract.levels.size() != 4) {
    out.push_back("the contract needs exactly one level each for the roles P, I, J and K");
    return out;
  }
  if (contract.groupAxis && contract.groupAxis->level != *p)
    out.push_back("the group axis is not the level of role P");
  for (unsigned level : {*j, *k}) {
    const ContractLevel &l = contract.levels[level];
    if (l.lower != std::optional<int64_t>(0) || !l.extent || l.descending)
      out.push_back(std::string("the level of role ") + l.axis + " has no constant extent from 0");
  }
  if (contract.levels[*i].descending)
    out.push_back("the level of role I descends");
  checkView(contract.a, "A", *p, *i, *k, out);
  checkView(contract.b, "B", *p, *k, *j, out);
  checkView(contract.c, "C", *p, *i, *j, out);

  const ContractBoundParameter *rows = nullptr;
  if (contract.parametricExtents.size() != 1 || contract.parametricExtents[0].axis != 'I') {
    out.push_back("the contract needs one symbolic extent, on role I");
  } else {
    const ContractParametricExtent &extent = contract.parametricExtents[0];
    if (!extent.affine || !extent.uniformOverGroups)
      out.push_back("the row count is no affine symbol that is uniform over the groups");
    else if (extent.lowerConstant != 0 || !extent.lowerParameters.empty())
      out.push_back("the rows of a group do not start at 0");
    else if (extent.upperConstant != 0 || extent.upperParameters.size() != 1 ||
             extent.upperParameters[0].coefficient != 1 || extent.upperParameters[0].source != "argument" ||
             !extent.upperParameters[0].argument || !extent.upperParameters[0].scope)
      out.push_back("the row count is not one scoped argument of the function");
    else
      rows = &extent.upperParameters[0];
  }
  if (rows) {
    // The scope the shim checks is the row count's, so the contract's scope must be that
    // and nothing more.
    if (contract.scope.size() != 1 || contract.scope[0].isExtent || contract.scope[0].argument != *rows->argument ||
        contract.scope[0].lower != rows->scope->first || contract.scope[0].upper != rows->scope->second)
      out.push_back("the contract's scope is not the range of the row-count argument alone, and the host shim "
                    "checks that range only");
    if (rows->scope->first < 0)
      out.push_back("the scope of the row count has negative values");
    if (rows->scope->second < 1)
      out.push_back("the scope of the row count has no positive value: there is nothing to launch");
  }
  if (!out.empty())
    return out;

  const int64_t groups = int64_t(*contract.groupAxis->extent), n = int64_t(*contract.levels[*j].extent),
                kk = int64_t(*contract.levels[*k].extent), top = std::numeric_limits<int32_t>::max();
  if (groups < 1 || n < 1 || kk < 1 || groups > top || n > top || kk > top || rows->scope->second > top) {
    out.push_back("the groups, N, K and the row count are positive and fit 32 bits");
    return out;
  }
  manifest.bindingScheme = contract.bindingScheme;
  manifest.bindingSha256 = contract.bindingSha256;
  manifest.function = contract.function;
  manifest.nest = contract.nest;
  manifest.element = update.element;
  manifest.groups = groups;
  manifest.n = n;
  manifest.k = kk;
  manifest.rowsArgument = *rows->argument;
  manifest.scopeLower = rows->scope->first;
  manifest.scopeUpper = rows->scope->second;

  // The buckets: the scope cut at the thresholds, or one bucket with a fixed BLOCK_M.
  const int64_t lo = std::max<int64_t>(manifest.scopeLower, 1), hi = manifest.scopeUpper;
  const int64_t blockN = std::min<int64_t>(64, pow2AtLeast(n)), blockK = std::min<int64_t>(32, pow2AtLeast(kk));
  auto bucketName = [](int64_t from, int64_t to) { return "m" + std::to_string(from) + "_" + std::to_string(to); };
  if (options.fixedBlockM) {
    const int64_t blockM = *options.fixedBlockM;
    if (blockM != 16 && blockM != 32 && blockM != 64 && blockM != 128 && blockM != 256) {
      out.push_back("a fixed BLOCK_M is one of 16, 32, 64, 128 and 256");
      return out;
    }
    manifest.buckets.push_back(
        {bucketName(lo, hi) + "_bm" + std::to_string(blockM), lo, hi, blockM, blockN, blockK, blockM <= 64 ? 4 : 8});
  } else {
    std::set<int64_t> cuts;
    for (int64_t threshold : options.thresholds)
      if (lo <= threshold && threshold < hi)
        cuts.insert(threshold);
    int64_t start = lo;
    auto add = [&](int64_t from, int64_t to) {
      const int64_t blockM = std::min<int64_t>(128, pow2AtLeast(to));
      manifest.buckets.push_back({bucketName(from, to), from, to, blockM, blockN, blockK, blockM <= 64 ? 4 : 8});
    };
    for (int64_t cut : cuts) {
      add(start, cut);
      start = cut + 1;
    }
    add(start, hi);
  }
  for (const TritonBucket &bucket : manifest.buckets) {
    TritonKernel kernel;
    kernel.bucket = bucket.name;
    kernel.symbol = "grouped_gemm_" + bucket.name;
    manifest.kernels.push_back(kernel);
  }
  return out;
}

//===----------------------------------------------------------------------===//
// The compiled kernels.
//===----------------------------------------------------------------------===//

bool readFile(const std::string &path, std::string &content) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  std::ostringstream buffer;
  buffer << in.rdbuf();
  content = buffer.str();
  return true;
}

/// The value of `"key": value` in the metadata, when the key is there exactly once and the
/// value is an integer, true, false, null or a string without escapes. The value as text.
bool metadata(const std::string &json, const std::string &key, std::string &value) {
  const std::string needle = "\"" + key + "\":";
  size_t at = json.find(needle);
  if (at == std::string::npos || json.find(needle, at + 1) != std::string::npos)
    return false;
  at += needle.size();
  while (at < json.size() && json[at] == ' ')
    ++at;
  size_t end = at;
  if (at < json.size() && json[at] == '"') {
    end = json.find('"', at + 1);
    if (end == std::string::npos || json.find('\\', at) < end)
      return false;
    value = json.substr(at + 1, end - at - 1);
    return true;
  }
  while (end < json.size() && json[end] != ',' && json[end] != '}' && json[end] != ' ')
    ++end;
  value = json.substr(at, end - at);
  return !value.empty();
}

/// The parameters of `tt.func public @symbol(...)` in the kernel's .ttir: `%name: type`,
/// with `{tt.divisibility = N : i32}` when the kernel assumes one.
bool ttirParameters(const std::string &ttir, const std::string &symbol, std::vector<TritonParameter> &out,
                    std::string &why) {
  const std::string head = "tt.func public @" + symbol + "(";
  size_t at = ttir.find(head);
  if (at == std::string::npos) {
    why = "no function " + symbol;
    return false;
  }
  at += head.size();
  // One parameter up to the next comma or closing parenthesis outside every bracket.
  for (bool last = false; !last;) {
    int depth = 0;
    size_t end = at;
    for (;; ++end) {
      if (end >= ttir.size()) {
        why = "the parameter list does not end";
        return false;
      }
      const char c = ttir[end];
      if (c == '(' || c == '{' || c == '<')
        ++depth;
      else if (depth > 0 && (c == ')' || c == '}' || c == '>'))
        --depth;
      else if (depth == 0 && (c == ',' || c == ')')) {
        last = c == ')';
        break;
      }
    }
    std::string text = ttir.substr(at, end - at);
    at = end + 1;
    const size_t percent = text.find('%'), colon = text.find(": ");
    if (percent == std::string::npos || colon == std::string::npos || colon < percent) {
      if (last && out.empty() && text.find_first_not_of(' ') == std::string::npos)
        break; // No parameters.
      why = "`" + text + "` is no parameter";
      return false;
    }
    TritonParameter parameter;
    parameter.name = text.substr(percent + 1, colon - percent - 1);
    const std::string type = text.substr(colon + 2);
    if (type.rfind("!tt.ptr<", 0) == 0)
      parameter.pointer = true;
    else if (type.rfind("i32", 0) == 0 && (type.size() == 3 || type[3] == ' '))
      parameter.pointer = false;
    else {
      why = "parameter " + parameter.name + " is neither a pointer nor an i32";
      return false;
    }
    const std::string key = "tt.divisibility = ";
    const size_t divisibility = text.find(key);
    if (divisibility != std::string::npos) {
      parameter.divisibility = 0;
      for (size_t d = divisibility + key.size(); d < text.size() && text[d] >= '0' && text[d] <= '9'; ++d) {
        parameter.divisibility = parameter.divisibility * 10 + (text[d] - '0');
        if (parameter.divisibility > (int64_t(1) << 40))
          break;
      }
      if (parameter.divisibility < 1 || parameter.divisibility > (int64_t(1) << 40)) {
        why = "parameter " + parameter.name + " has no readable divisibility";
        return false;
      }
    }
    out.push_back(parameter);
  }
  return true;
}

/// The parameters of `.entry symbol(...)` in the kernel's PTX: true for a 64-bit pointer,
/// false for a 32-bit integer.
bool ptxParameters(const std::string &ptx, const std::string &symbol, std::vector<bool> &out, std::string &why) {
  const std::string head = ".entry " + symbol + "(";
  size_t at = ptx.find(head);
  if (at == std::string::npos) {
    why = "no entry " + symbol;
    return false;
  }
  const size_t end = ptx.find(')', at);
  if (end == std::string::npos) {
    why = "the entry's parameter list does not end";
    return false;
  }
  const std::string list = ptx.substr(at + head.size(), end - at - head.size());
  const std::string word = ".param ";
  for (size_t p = list.find(word); p != std::string::npos; p = list.find(word, p + 1)) {
    const std::string rest = list.substr(p + word.size(), 12);
    if (rest.rfind(".u64 .ptr ", 0) == 0)
      out.push_back(true);
    else if (rest.rfind(".u32 ", 0) == 0)
      out.push_back(false);
    else {
      why = "a parameter of the entry is neither `.u64 .ptr` nor `.u32`";
      return false;
    }
  }
  return true;
}

/// Reads the kernel of `bucket` from `directory` into `kernel`, or says why not.
void readKernel(const std::string &directory, const TritonBucket &bucket, TritonKernel &kernel, Refusals &out) {
  const std::string base = directory + "/" + kernel.symbol;
  auto refuse = [&](const std::string &why) { out.push_back("kernel " + kernel.symbol + ": " + why); };
  std::string ptx, json, ttir;
  if (!readFile(base + ".ptx", ptx) || !readFile(base + ".json", json) || !readFile(base + ".ttir", ttir)) {
    refuse("the artifacts directory has no " + kernel.symbol + ".ptx, .json and .ttir");
    return;
  }

  // The launch metadata: only a kernel the shim launches the way it was compiled for.
  const size_t before = out.size();
  auto expect = [&](const char *key, const std::string &want, const char *meaning) {
    std::string value;
    if (!metadata(json, key, value))
      refuse(std::string("the metadata has no single `") + key + "`");
    else if (value != want)
      refuse(std::string("the metadata's ") + key + " is " + value + ", and " + meaning + " " + want);
  };
  expect("name", kernel.symbol, "the kernel's name is");
  expect("triton_version", kCheckedCompiler, "the order of a kernel's parameters was checked for release");
  expect("num_warps", std::to_string(bucket.numWarps), "the bucket is launched with");
  expect("num_ctas", "1", "the shim launches with");
  expect("global_scratch_size", "0", "the shim passes no scratch memory, which is right only for");
  expect("profile_scratch_size", "0", "the shim passes no scratch memory, which is right only for");
  expect("launch_cooperative_grid", "false", "the shim launches with");
  expect("launch_pdl", "false", "the shim launches with");
  std::string shared;
  int64_t sharedBytes = 0;
  if (!metadata(json, "shared", shared) || shared.empty() || shared.size() > 9 ||
      shared.find_first_not_of("0123456789") != std::string::npos)
    refuse("the metadata has no single `shared` that is a size in bytes");
  else
    sharedBytes = std::stoll(shared);

  // The parameters: by name from the .ttir, by type from the PTX, and the two must agree.
  std::vector<TritonParameter> parameters;
  std::vector<bool> entry;
  std::string why;
  if (!ttirParameters(ttir, kernel.symbol, parameters, why))
    refuse("the .ttir: " + why);
  else if (!ptxParameters(ptx, kernel.symbol, entry, why))
    refuse("the PTX: " + why);
  else {
    // After the kernel's own parameters come the two scratch pointers.
    bool agree = entry.size() == parameters.size() + 2 && entry[entry.size() - 1] && entry[entry.size() - 2];
    for (size_t p = 0; agree && p < parameters.size(); ++p)
      agree = entry[p] == parameters[p].pointer;
    if (!agree)
      refuse("the PTX entry's parameters are not the .ttir's followed by two pointers");
    std::set<std::string> seen;
    for (const TritonParameter &parameter : parameters) {
      bool pointer = false;
      if (!isTritonParameterName(parameter.name, pointer) || pointer != parameter.pointer)
        refuse("`" + parameter.name + "` is no parameter of a grouped-GEMM kernel");
      else if (!seen.insert(parameter.name).second)
        refuse("the parameter " + parameter.name + " is there twice");
    }
    for (const char *needed : {"x_ptr", "w_ptr", "c_ptr", "sorted_token_ids_ptr", "group_offsets_ptr",
                               "work_group_ptr", "work_row_ptr", "group_rows_ptr"})
      if (!seen.count(needed))
        refuse(std::string("the kernel has no parameter ") + needed);
  }
  if (out.size() != before)
    return;
  kernel.file = kernel.symbol + ".ptx";
  kernel.sha256 = sha256Hex(ptx);
  kernel.sharedBytes = sharedBytes;
  kernel.parameters = parameters;
}

class TritonBackend final : public IGemmBackend {
public:
  const char *name() const override { return "triton"; }

  Refusals checkStatic(const GemmContract &contract) const override {
    TritonManifest manifest;
    return plan(contract, BackendOptions(), manifest);
  }

  /// The premises of the contract. The launch itself is checked by the host shim, which
  /// knows the buffers and the row counts of each group.
  Refusals checkRuntime(const GemmContract &contract, const RuntimeBindings &bindings) const override {
    Refusals out = checkStatic(contract);
    Refusals premises = commonRuntimeRefusals(contract, bindings);
    out.insert(out.end(), premises.begin(), premises.end());
    return out;
  }

  Refusals handoff(const GemmContract &contract, const BackendOptions &options,
                   std::string &artifact) const override {
    artifact.clear();
    TritonManifest manifest;
    Refusals out = plan(contract, options, manifest);
    if (!out.empty())
      return out;
    if (!options.artifactsDir.empty())
      for (size_t b = 0; b < manifest.buckets.size(); ++b)
        readKernel(options.artifactsDir, manifest.buckets[b], manifest.kernels[b], out);
    if (!out.empty())
      return out;
    artifact = printTritonManifest(manifest);
    // What is written is what the shim will read.
    TritonManifest again;
    std::string error;
    if (!parseTritonManifest(artifact, again, error)) {
      artifact.clear();
      out.push_back("the manifest does not read back: " + error);
    }
    return out;
  }
};

} // namespace

std::unique_ptr<IGemmBackend> createTritonBackend() { return std::make_unique<TritonBackend>(); }

} // namespace mlir::gemm_opt::backend
