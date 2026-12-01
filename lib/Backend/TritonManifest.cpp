//===- TritonManifest.cpp - The manifest of the triton target, as text ----===//
//
// One item a line, tokens separated by one space, in a fixed order. A value that is absent
// is written "-". The reader takes exactly what the writer writes and refuses the rest.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/TritonHostShim.h"

#include <sstream>

namespace mlir::gemm_opt::backend {

bool isTritonParameterName(const std::string &name, bool &pointer) {
  static const char *const pointers[] = {"x_ptr",           "w_ptr",          "c_ptr",       "sorted_token_ids_ptr",
                                         "group_offsets_ptr", "work_group_ptr", "work_row_ptr", "group_rows_ptr"};
  static const char *const strides[] = {"stride_xt", "stride_xk", "stride_we", "stride_wk",
                                        "stride_wn", "stride_cr", "stride_cn"};
  for (const char *known : pointers)
    if (name == known) {
      pointer = true;
      return true;
    }
  for (const char *known : strides)
    if (name == known) {
      pointer = false;
      return true;
    }
  return false;
}

std::string printTritonManifest(const TritonManifest &m) {
  std::ostringstream os;
  os << kTritonManifestFormat << "\n";
  os << "binding " << m.bindingScheme << " " << m.bindingSha256 << "\n";
  os << "nest " << m.function << " " << m.nest << "\n";
  os << "element " << m.element << "\n";
  os << "shape groups " << m.groups << " n " << m.n << " k " << m.k << "\n";
  os << "rows argument " << m.rowsArgument << " scope " << m.scopeLower << " " << m.scopeUpper << "\n";
  for (const TritonBucket &b : m.buckets)
    os << "bucket " << b.name << " lo " << b.lo << " hi " << b.hi << " block_m " << b.blockM << " block_n "
       << b.blockN << " block_k " << b.blockK << " num_warps " << b.numWarps << "\n";
  for (const TritonKernel &kernel : m.kernels) {
    os << "kernel " << kernel.bucket << " symbol " << kernel.symbol << " file "
       << (kernel.file.empty() ? "-" : kernel.file) << " sha256 " << (kernel.sha256.empty() ? "-" : kernel.sha256)
       << " shared " << kernel.sharedBytes << " params ";
    if (kernel.parameters.empty())
      os << "-";
    for (size_t i = 0; i < kernel.parameters.size(); ++i) {
      const TritonParameter &p = kernel.parameters[i];
      os << (i ? "," : "") << p.name << ":" << (p.pointer ? "ptr" : "i32") << ":" << p.divisibility;
    }
    os << "\n";
  }
  return os.str();
}

namespace {

std::vector<std::string> split(const std::string &text, char separator) {
  std::vector<std::string> out;
  std::string item;
  for (char c : text) {
    if (c == separator) {
      out.push_back(item);
      item.clear();
    } else {
      item.push_back(c);
    }
  }
  out.push_back(item);
  return out;
}

bool integer(const std::string &text, int64_t &value) {
  if (text.empty() || text.size() > 18)
    return false;
  size_t at = text[0] == '-' ? 1 : 0;
  if (at == text.size())
    return false;
  int64_t out = 0;
  for (size_t i = at; i < text.size(); ++i) {
    if (text[i] < '0' || text[i] > '9')
      return false;
    out = out * 10 + (text[i] - '0');
  }
  value = at ? -out : out;
  return true;
}

bool isSha256(const std::string &text) {
  if (text.size() != 64)
    return false;
  for (char c : text)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
      return false;
  return true;
}

} // namespace

bool parseTritonManifest(const std::string &text, TritonManifest &m, std::string &error) {
  m = TritonManifest();
  std::vector<std::string> lines = split(text, '\n');
  while (!lines.empty() && lines.back().empty())
    lines.pop_back();
  auto fail = [&](size_t line, const std::string &why) {
    error = "manifest line " + std::to_string(line + 1) + ": " + why;
    return false;
  };
  if (lines.empty() || lines[0] != kTritonManifestFormat) {
    error = std::string("no manifest of the format ") + kTritonManifestFormat;
    return false;
  }
  // Tokens at fixed places: the key words are compared, the values read.
  auto keys = [](const std::vector<std::string> &t, std::initializer_list<std::pair<size_t, const char *>> want) {
    for (const auto &[at, word] : want)
      if (at >= t.size() || t[at] != word)
        return false;
    return true;
  };
  size_t at = 1;
  auto next = [&](std::vector<std::string> &tokens) {
    if (at >= lines.size())
      return false;
    tokens = split(lines[at], ' ');
    return true;
  };
  std::vector<std::string> t;
  int64_t value = 0;

  if (!next(t) || t.size() != 3 || t[0] != "binding" || !isSha256(t[2]))
    return fail(at, "expected `binding SCHEME SHA256`");
  m.bindingScheme = t[1];
  m.bindingSha256 = t[2];
  ++at;
  if (!next(t) || t.size() != 3 || t[0] != "nest" || !integer(t[2], value) || value < 0)
    return fail(at, "expected `nest FUNCTION NUMBER`");
  m.function = t[1];
  m.nest = unsigned(value);
  ++at;
  if (!next(t) || t.size() != 2 || t[0] != "element")
    return fail(at, "expected `element TYPE`");
  m.element = t[1];
  ++at;
  if (!next(t) || t.size() != 7 || !keys(t, {{0, "shape"}, {1, "groups"}, {3, "n"}, {5, "k"}}) ||
      !integer(t[2], m.groups) || !integer(t[4], m.n) || !integer(t[6], m.k) || m.groups <= 0 || m.n <= 0 ||
      m.k <= 0)
    return fail(at, "expected `shape groups E n N k K`, all positive");
  ++at;
  if (!next(t) || t.size() != 6 || !keys(t, {{0, "rows"}, {1, "argument"}, {3, "scope"}}) ||
      !integer(t[2], value) || value < 0 || !integer(t[4], m.scopeLower) || !integer(t[5], m.scopeUpper) ||
      m.scopeLower > m.scopeUpper)
    return fail(at, "expected `rows argument NUMBER scope LOWER UPPER`");
  m.rowsArgument = unsigned(value);
  ++at;

  for (; next(t) && t[0] == "bucket"; ++at) {
    TritonBucket b;
    if (t.size() != 14 ||
        !keys(t, {{2, "lo"}, {4, "hi"}, {6, "block_m"}, {8, "block_n"}, {10, "block_k"}, {12, "num_warps"}}) ||
        !integer(t[3], b.lo) || !integer(t[5], b.hi) || !integer(t[7], b.blockM) || !integer(t[9], b.blockN) ||
        !integer(t[11], b.blockK) || !integer(t[13], b.numWarps) || t[1].empty())
      return fail(at, "expected `bucket NAME lo L hi H block_m M block_n N block_k K num_warps W`");
    if (b.lo < 1 || b.lo > b.hi || b.blockM <= 0 || b.blockN <= 0 || b.blockK <= 0 || b.numWarps <= 0)
      return fail(at, "a bucket's bounds and block sizes are positive, and lo <= hi");
    b.name = t[1];
    m.buckets.push_back(b);
  }
  for (; next(t) && t[0] == "kernel"; ++at) {
    TritonKernel kernel;
    if (t.size() != 12 || !keys(t, {{2, "symbol"}, {4, "file"}, {6, "sha256"}, {8, "shared"}, {10, "params"}}) ||
        !integer(t[9], kernel.sharedBytes) || kernel.sharedBytes < 0 || t[3].empty())
      return fail(at, "expected `kernel BUCKET symbol S file F sha256 H shared BYTES params P`");
    kernel.bucket = t[1];
    kernel.symbol = t[3];
    if (t[5] != "-") {
      if (t[5].find('/') != std::string::npos || t[5].find("..") != std::string::npos)
        return fail(at, "a kernel's file is a name inside the artifacts directory, not a path");
      if (!isSha256(t[7]))
        return fail(at, "a kernel with a file has the file's SHA-256");
      kernel.file = t[5];
      kernel.sha256 = t[7];
    } else if (t[7] != "-") {
      return fail(at, "a kernel with no file has no SHA-256");
    }
    if (t[11] != "-")
      for (const std::string &item : split(t[11], ',')) {
        std::vector<std::string> parts = split(item, ':');
        TritonParameter p;
        bool pointer = false;
        if (parts.size() != 3 || !isTritonParameterName(parts[0], pointer) ||
            parts[1] != (pointer ? "ptr" : "i32") || !integer(parts[2], p.divisibility) || p.divisibility < 1)
          return fail(at, "`" + item + "` is no parameter of a grouped-GEMM kernel");
        p.name = parts[0];
        p.pointer = pointer;
        kernel.parameters.push_back(p);
      }
    if (kernel.file.empty() != kernel.parameters.empty())
      return fail(at, "a kernel has a file and parameters, or neither");
    m.kernels.push_back(kernel);
  }
  if (at != lines.size())
    return fail(at, "unexpected line");
  if (m.buckets.empty() || m.kernels.size() != m.buckets.size())
    return fail(at, "a manifest has buckets, and one kernel per bucket");
  for (size_t i = 0; i < m.buckets.size(); ++i) {
    if (m.kernels[i].bucket != m.buckets[i].name)
      return fail(at, "the kernels are not in the buckets' order");
    if (i && m.buckets[i].lo != m.buckets[i - 1].hi + 1)
      return fail(at, "the buckets do not follow one another");
  }
  if (m.buckets.back().hi != m.scopeUpper || m.buckets.front().lo != (m.scopeLower < 1 ? 1 : m.scopeLower))
    return fail(at, "the buckets do not cover the scope of the row count");
  return true;
}

} // namespace mlir::gemm_opt::backend
