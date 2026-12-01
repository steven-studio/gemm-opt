//===- TritonGuards.cpp - The host checks before a grouped-GEMM launch ----===//
//
// The checks of grouped_gemm, build_worklist, check_disjoint and check_token_ids of
// tools/grouped-gemm-triton/grouped_gemm_triton.py, over host values, and the two CSR
// layers of a routing. No device is touched here.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/TritonHostShim.h"

#include <algorithm>
#include <limits>

namespace mlir::gemm_opt::backend {

bool buildTwoLevelCsr(const std::vector<int32_t> &experts, int64_t topK, int64_t groups, TwoLevelCsr &csr,
                      std::string &error) {
  csr = TwoLevelCsr();
  if (topK <= 0 || groups <= 0 || groups > std::numeric_limits<int32_t>::max()) {
    error = "top-k and the number of groups are positive";
    return false;
  }
  if (experts.size() % size_t(topK) != 0) {
    error = std::to_string(experts.size()) + " choices are no whole number of tokens of " + std::to_string(topK);
    return false;
  }
  if (experts.size() > size_t(std::numeric_limits<int32_t>::max())) {
    error = "more rows than a 32-bit index counts";
    return false;
  }
  // Layer 1: a count per group, then its exclusive prefix sum.
  csr.groupRows.assign(size_t(groups), 0);
  for (size_t slot = 0; slot < experts.size(); ++slot) {
    if (experts[slot] < 0 || experts[slot] >= groups) {
      error = "choice " + std::to_string(slot % size_t(topK)) + " of token " + std::to_string(slot / size_t(topK)) +
              " is expert " + std::to_string(experts[slot]) + ", and there are " + std::to_string(groups);
      return false;
    }
    ++csr.groupRows[size_t(experts[slot])];
  }
  csr.groupOffsets.assign(size_t(groups), 0);
  for (size_t p = 1; p < size_t(groups); ++p)
    csr.groupOffsets[p] = csr.groupOffsets[p - 1] + csr.groupRows[p - 1];
  // The choices in order (by token, then by choice) land on the next free row of their
  // group: a stable sort by group. Layer 2 is where each landed.
  std::vector<int32_t> next = csr.groupOffsets;
  csr.sortedTokenIds.assign(experts.size(), 0);
  csr.source.assign(experts.size(), 0);
  for (size_t slot = 0; slot < experts.size(); ++slot) {
    int32_t row = next[size_t(experts[slot])]++;
    csr.sortedTokenIds[size_t(row)] = int32_t(slot / size_t(topK));
    csr.source[slot] = row;
  }
  return true;
}

std::vector<std::string> buildTritonWorklists(const TritonManifest &manifest, const std::vector<int32_t> &groupRows,
                                              std::vector<TritonWorklist> &worklists) {
  std::vector<std::string> out;
  worklists.assign(manifest.buckets.size(), TritonWorklist());
  if (int64_t(groupRows.size()) != manifest.groups) {
    out.push_back(std::to_string(groupRows.size()) + " row counts for " + std::to_string(manifest.groups) +
                  " groups");
    return out;
  }
  for (size_t p = 0; p < groupRows.size(); ++p) {
    const int64_t rows = groupRows[p];
    if (rows < manifest.scopeLower || rows > manifest.scopeUpper) {
      out.push_back("group " + std::to_string(p) + " has " + std::to_string(rows) +
                    " rows, outside the contract's scope [" + std::to_string(manifest.scopeLower) + ", " +
                    std::to_string(manifest.scopeUpper) + "]");
      continue;
    }
    if (rows == 0)
      continue; // A group with no rows launches nothing.
    bool placed = false;
    for (size_t b = 0; b < manifest.buckets.size() && !placed; ++b) {
      const TritonBucket &bucket = manifest.buckets[b];
      if (rows < bucket.lo || rows > bucket.hi)
        continue;
      for (int64_t row = 0; row < rows; row += bucket.blockM) {
        worklists[b].group.push_back(int32_t(p));
        worklists[b].row.push_back(int32_t(row));
      }
      placed = true;
    }
    if (!placed)
      out.push_back("group " + std::to_string(p) + " has " + std::to_string(rows) + " rows, and no bucket holds it");
  }
  if (!out.empty())
    worklists.assign(manifest.buckets.size(), TritonWorklist());
  return out;
}

std::vector<std::string> checkTritonGroupRows(const std::vector<int32_t> &groupOffsets,
                                              const std::vector<int32_t> &groupRows, int64_t rowsOfC,
                                              int64_t idCount) {
  std::vector<std::string> out;
  if (groupOffsets.size() != groupRows.size()) {
    out.push_back("the offsets and the row counts are not one per group each");
    return out;
  }
  std::vector<std::pair<int64_t, int64_t>> spans;
  for (size_t p = 0; p < groupRows.size(); ++p) {
    if (groupRows[p] < 0) {
      out.push_back("group " + std::to_string(p) + " has a negative row count");
      return out;
    }
    if (groupRows[p] > 0)
      spans.emplace_back(int64_t(groupOffsets[p]), int64_t(groupOffsets[p]) + groupRows[p]);
  }
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i)
    if (spans[i].first < spans[i - 1].second) {
      out.push_back("two groups write the same rows of C");
      break;
    }
  if (!spans.empty() && (spans.front().first < 0 || spans.back().second > rowsOfC || spans.back().second > idCount))
    out.push_back("a group's rows fall outside C or the ids");
  return out;
}

std::vector<std::string> checkTritonTokenIds(const std::vector<int32_t> &sortedTokenIds,
                                             const std::vector<int32_t> &groupOffsets,
                                             const std::vector<int32_t> &groupRows, int64_t tokens) {
  std::vector<std::string> out;
  for (size_t p = 0; p < groupRows.size() && p < groupOffsets.size(); ++p)
    for (int64_t i = 0; i < groupRows[p]; ++i) {
      const int64_t at = int64_t(groupOffsets[p]) + i;
      if (at < 0 || at >= int64_t(sortedTokenIds.size())) {
        out.push_back("a group's rows fall outside the ids");
        return out;
      }
      const int64_t id = sortedTokenIds[size_t(at)];
      if (id < 0 || id >= tokens) {
        out.push_back("the ids read row " + std::to_string(id) + " of X, which has " + std::to_string(tokens) +
                      " rows");
        return out;
      }
    }
  return out;
}

std::vector<std::string> checkTritonDisjoint(const TritonSpan &c, const std::vector<TritonSpan> &reads) {
  std::vector<std::string> out;
  if (c.bytes == 0)
    return out;
  for (const TritonSpan &read : reads)
    if (read.bytes != 0 && read.address < c.address + c.bytes && c.address < read.address + read.bytes)
      out.push_back("C overlaps " + read.name + " in memory");
  return out;
}

void tritonLaunchSpans(const TritonManifest &manifest, const TritonLaunch &launch, TritonSpan &c,
                       std::vector<TritonSpan> &reads) {
  // The last element a buffer reaches through its sizes and strides, plus one, in bytes.
  auto bytes = [](std::initializer_list<std::pair<int64_t, int64_t>> dimensions, uint64_t element) -> uint64_t {
    uint64_t last = 0;
    for (const auto &[size, stride] : dimensions) {
      if (size <= 0)
        return 0;
      last += uint64_t(size - 1) * uint64_t(stride < 0 ? 0 : stride);
    }
    return (last + 1) * element;
  };
  const int64_t e = manifest.groups, n = manifest.n, k = manifest.k;
  c = {"C", launch.c, bytes({{launch.rowsOfC, launch.strideCr}, {n, launch.strideCn}}, 4)};
  reads = {
      {"X", launch.x, bytes({{launch.tokens, launch.strideXt}, {k, launch.strideXk}}, 4)},
      {"W", launch.w, bytes({{e, launch.strideWe}, {k, launch.strideWk}, {n, launch.strideWn}}, 4)},
      {"the ids", launch.sortedTokenIds, bytes({{launch.idCount, 1}}, 4)},
      {"the offsets", launch.groupOffsets, bytes({{e, 1}}, 4)},
      {"the row counts", launch.groupRows, bytes({{e, 1}}, 4)},
  };
}

std::vector<std::string> checkTritonKernelAbi(const TritonKernel &kernel, const TritonLaunch &launch) {
  std::vector<std::string> out;
  struct Value {
    const char *name;
    bool pointer;
    uint64_t value;
    bool given; // False: the shim allocates it, and checks it there.
  };
  const Value values[] = {
      {"x_ptr", true, launch.x, true},
      {"w_ptr", true, launch.w, true},
      {"c_ptr", true, launch.c, true},
      {"sorted_token_ids_ptr", true, launch.sortedTokenIds, true},
      {"group_offsets_ptr", true, launch.groupOffsets, true},
      {"work_group_ptr", true, 0, false},
      {"work_row_ptr", true, 0, false},
      {"group_rows_ptr", true, launch.groupRows, true},
      {"stride_xt", false, uint64_t(launch.strideXt), true},
      {"stride_xk", false, uint64_t(launch.strideXk), true},
      {"stride_we", false, uint64_t(launch.strideWe), true},
      {"stride_wk", false, uint64_t(launch.strideWk), true},
      {"stride_wn", false, uint64_t(launch.strideWn), true},
      {"stride_cr", false, uint64_t(launch.strideCr), true},
      {"stride_cn", false, uint64_t(launch.strideCn), true},
  };
  if (kernel.file.empty() || kernel.parameters.empty()) {
    out.push_back("the kernel of bucket " + kernel.bucket + " has no compiled file in the manifest");
    return out;
  }
  for (const Value &value : values) {
    const TritonParameter *parameter = nullptr;
    size_t count = 0;
    for (const TritonParameter &p : kernel.parameters)
      if (p.name == value.name) {
        parameter = &p;
        ++count;
      }
    const std::string name = value.name;
    if (count > 1) {
      out.push_back("the kernel has the parameter " + name + " more than once");
      continue;
    }
    if (value.pointer) {
      if (!parameter)
        out.push_back("the kernel has no parameter " + name);
      else if (value.given && value.value == 0)
        out.push_back(name + " is a null pointer");
      else if (value.given && value.value % uint64_t(parameter->divisibility) != 0)
        out.push_back(name + " is not aligned to " + std::to_string(parameter->divisibility) +
                      " bytes, and the kernel was compiled for a pointer that is");
      continue;
    }
    const int64_t stride = int64_t(value.value);
    if (stride <= 0 || stride > std::numeric_limits<int32_t>::max()) {
      out.push_back(name + " is " + std::to_string(stride) + ", and a stride is positive and fits 32 bits");
      continue;
    }
    if (!parameter) {
      // An integer that was 1 when the kernel was compiled is that constant in the kernel.
      if (stride != 1)
        out.push_back(name + " is " + std::to_string(stride) +
                      ", and the kernel has no parameter for it: it was compiled for 1");
    } else if (stride % parameter->divisibility != 0) {
      out.push_back(name + " is " + std::to_string(stride) + ", and the kernel was compiled for a multiple of " +
                    std::to_string(parameter->divisibility));
    }
  }
  return out;
}

} // namespace mlir::gemm_opt::backend
