//===- gemm-opt.cpp - Generalized GEMM recognition, one record per nest ---===//
//
// The command-line tool of gemm-opt-mlir. It reads an MLIR module (func, affine, scf,
// arith, memref, cf), recognizes the multiply-accumulate loop nests in it, and writes what
// it proved of each nest. Nothing in the input is changed, and nothing is lowered: a
// backend (for example systolic-mlir's `--affine-matmul-to-systolic="nest-records=FILE"`)
// reads the records and decides.
//
// Modes (one of them; --nest-records is the default):
//
//   --nest-records            The interchange file: a JSON array of function objects of
//                             the schema generalized-gemm-nest/2, one function per line.
//                             This is the file a backend's records gate reads.
//   --nest-report             The same records, indented for reading.
//   --outline-only            Each nest's private copy, or why it has none; no analysis.
//   --check-nest-records=FILE The gate a backend runs (GemmOpt/NestRecordGate.h) on FILE
//                             against this input: for each outermost loop, whether the
//                             record would be used, or the first check that fails.
//
//   --target=NAME             Hand each nest's contract to a backend (GemmOpt/Backend/
//                             GemmBackend.h): `abstract` prints the contract, `systolic`
//                             the hand-off to systolic-mlir's lowering, `triton` the manifest
//                             of the grouped-GEMM host shim. The records are --records=FILE,
//                             or else the ones this run computes. A contract is made only of
//                             a record whose binding is this input's nest's, and a backend
//                             can only refuse: each nest is `accepted`, with what the next
//                             stage reads, or `refused`, with every reason.
//
// The index width of the claims is --index-bit-width, or else the module's data layout
// (64 bits without one), which is the width a backend compares a record with.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/AffineMatmulAnalysis.h"
#include "GemmOpt/Backend/ContractFromRecord.h"
#include "GemmOpt/Backend/GemmBackend.h"
#include "GemmOpt/DynamicBounds.h"
#include "GemmOpt/NestBinding.h"
#include "GemmOpt/NestRecordGate.h"
#include "GemmOpt/RuleFastPathMatcher.h"
#include "GeneralizedGemm/NestRecord.h"
#include "GeneralizedGemm/Z3Backend.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::generalized_gemm;
namespace cl = llvm::cl;

static cl::OptionCategory modeCategory("Modes");
static cl::OptionCategory analysisCategory("Analysis limits");
static cl::OptionCategory backendCategory("Backends (--target)");

static cl::opt<std::string> input(cl::Positional, cl::init("-"), cl::desc("<input.mlir>"));
static cl::opt<std::string> outputFile("o", cl::init("-"), cl::desc("Output file (default: stdout)"),
                                       cl::value_desc("file"));

static cl::opt<bool> nestRecords("nest-records", cl::init(false), cl::cat(modeCategory),
                                 cl::desc("Write the records file a backend reads: a JSON array, one "
                                          "function object per line (the default mode)"));
static cl::opt<bool> nestReport("nest-report", cl::init(false), cl::cat(modeCategory),
                                cl::desc("Write the same records indented, for reading"));
static cl::opt<bool> outlineOnly("outline-only", cl::init(false), cl::cat(modeCategory),
                                 cl::desc("Print each nest's copy, or why it has none, and analyse nothing"));
static cl::opt<std::string> checkRecords(
    "check-nest-records", cl::init(""), cl::cat(modeCategory), cl::value_desc("file"),
    cl::desc("Run the backend's records gate on FILE against the input, nest by nest"));

static cl::opt<std::string> target(
    "target", cl::init(""), cl::cat(modeCategory), cl::value_desc("abstract|systolic|triton"),
    cl::desc("Hand each nest's contract to this backend: accepted with what the next stage reads, or refused"));
static cl::opt<std::string> recordsFile(
    "records", cl::init(""), cl::cat(backendCategory), cl::value_desc("file"),
    cl::desc("With --target: the records file to make contracts of (default: the records of this run)"));
static cl::opt<int> onlyNest("nest", cl::init(-1), cl::cat(backendCategory),
                             cl::desc("With --target: this outermost loop of each function only, by number"));
static cl::opt<bool> artifactOnly(
    "artifact-only", cl::init(false), cl::cat(backendCategory),
    cl::desc("With --target: write what the next stage reads and nothing else, for exactly one nest "
             "(--function, --nest); a refusal goes to the standard error and the exit code is 3"));
static cl::opt<bool> allowScalarElementwise(
    "allow-scalar-elementwise-offload", cl::init(false), cl::cat(backendCategory),
    cl::desc("With --target=systolic: hand off an element-wise nest too (every loop a batch loop, one "
             "multiply-accumulate per iteration, lowered as a GEMM of 1 x 1 x 1 run once for each). Off by "
             "default: such a nest has no reduction for an array to run"));
static cl::opt<std::string> tritonArtifacts(
    "triton-artifacts", cl::init(""), cl::cat(backendCategory), cl::value_desc("dir"),
    cl::desc("With --target=triton: the directory of the kernels compiled outside the pipeline "
             "(NAME.ptx, NAME.json, NAME.ttir each); without it the manifest is a launch plan only"));
static cl::opt<std::string> tritonThresholds(
    "triton-thresholds", cl::init("16,64"), cl::cat(backendCategory),
    cl::desc("With --target=triton: where the scope of the row count is cut into buckets"));
static cl::opt<int> tritonFixedBlockM(
    "triton-fixed-block-m", cl::init(0), cl::cat(backendCategory),
    cl::desc("With --target=triton: one bucket with this BLOCK_M (16, 32, 64, 128 or 256)"));

static cl::opt<std::string> onlyFunction("function", cl::init(""), cl::desc("Analyse this function only"));
static cl::opt<unsigned> indexWidth(
    "index-bit-width", cl::init(0),
    cl::desc("Index width of the claims (default: the module's data layout, 64 without one)"));
static cl::opt<std::string> scopeText(
    "scope", cl::init(""),
    cl::desc("argument:lower:upper,... over the function's arguments, as signed decimals; "
             "dim(root.dimension):lower:upper for an extent of a root whose type leaves it open"));
static cl::opt<std::string> authorize(
    "authorize", cl::init(""), cl::desc("Comma separated separation names over the function's roots, e.g. "
                                        "\"roots 0 and 2 are separate\""));
static cl::opt<bool> indexInvariants(
    "index-invariants", cl::init(false),
    cl::desc("Search for inductive invariants over the integer state at each nest's loop headers (a "
             "subscript carried by iter_args)"));
static cl::opt<bool> ruleFastPath(
    "rule-fast-path", cl::init(true),
    cl::desc("State a claim that is an instance of a rule of the rule table, which the build verified, without "
             "asking the solver again (GemmOpt/RuleFastPathMatcher.h). On by default; with =false every claim "
             "is made by asking the solver about the nest"));
static cl::opt<unsigned> timeoutMs("timeout-ms", cl::init(10000), cl::cat(analysisCategory));
static cl::opt<unsigned> resourceLimit("rlimit", cl::init(20000000), cl::cat(analysisCategory));
static cl::opt<uint64_t> maxPoints("max-points", cl::init(256), cl::cat(analysisCategory));
static cl::opt<unsigned> maxLevel("max-level", cl::init(3), cl::cat(analysisCategory));
static cl::opt<unsigned> maxCandidates("max-candidates", cl::init(5), cl::cat(analysisCategory));
static cl::opt<unsigned> maxRounds("max-rounds", cl::init(300), cl::cat(analysisCategory));
static cl::opt<uint64_t> referenceFill("reference-fill", cl::init(0), cl::cat(analysisCategory));
static cl::opt<uint64_t> maxBox("max-box", cl::init(1u << 20), cl::cat(analysisCategory));
static cl::opt<unsigned> candidatesPerGroup("candidates-per-group", cl::init(2), cl::cat(analysisCategory));
static cl::opt<uint64_t> replaySteps("replay-steps", cl::init(1u << 22), cl::cat(analysisCategory));
static cl::opt<uint64_t> replayNodes("replay-nodes", cl::init(1u << 23), cl::cat(analysisCategory));
static cl::opt<unsigned> maxQueries("max-queries", cl::init(4000), cl::cat(analysisCategory));

/// The index width the claims are made at: the option, or the module's data layout.
static unsigned claimsIndexWidth(ModuleOp module) {
  if (indexWidth != 0)
    return indexWidth;
  return DataLayout(module).getTypeSizeInBits(IndexType::get(module.getContext())).getFixedValue();
}

/// --check-nest-records: what a backend's gate says of each outermost loop. A loop in which
/// the affine recognizer finds a GEMM is checked as the dense lowering checks it (the record
/// by itself, then field by field against the recognizer); any other loop as a record-driven
/// lowering checks it (the record by itself, views without a closed form allowed).
static int checkNestRecords(ModuleOp module, llvm::raw_ostream &os) {
  std::string error;
  FailureOr<gemm_opt::NestRecordFile> records = gemm_opt::NestRecordFile::load(checkRecords, error);
  if (failed(records)) {
    llvm::errs() << "gemm-opt: --check-nest-records: " << error << "\n";
    return 2;
  }
  const unsigned width = claimsIndexWidth(module);
  const gemm_opt::BoundNests bound(module);

  SmallVector<gemm_opt::AffineMatmulCandidate> candidates;
  gemm_opt::collectAffineMatmulCandidates(module.getOperation(), candidates);
  SmallVector<gemm_opt::LogicalMatmul, 1> matmuls;
  for (gemm_opt::AffineMatmulCandidate candidate : candidates) {
    gemm_opt::AffineMatmulRecognitionOptions recognition;
    recognition.countersAsWritten = true;
    FailureOr<gemm_opt::LogicalMatmul> result = gemm_opt::recognizeLogicalMatmul(candidate, nullptr, nullptr,
                                                                                   recognition);
    if (failed(result) || llvm::any_of(matmuls, [&](const gemm_opt::LogicalMatmul &m) {
          return m.outputStore == result->outputStore;
        }))
      continue;
    matmuls.push_back(*result);
  }

  os << "// gemm-opt: records gate on " << checkRecords << " at a " << width << "-bit index\n";
  unsigned usable = 0, refused = 0;
  for (auto function : module.getOps<func::FuncOp>()) {
    if (function.isExternal() || (!onlyFunction.empty() && function.getSymName() != onlyFunction))
      continue;
    for (Operation *loop : gemm_opt::outermostLoops(function)) {
      const gemm_opt::BoundNests::Nest *nest = bound.find(loop);
      std::string where = nest ? llvm::formatv("nest {0} of {1}", nest->ordinal, function.getSymName()).str()
                               : std::string("a loop of ") + function.getSymName().str();
      if (!nest) {
        os << where << ": no binding\n";
        ++refused;
        continue;
      }
      // The gate's reasons name the nest themselves.
      auto reason = [&](llvm::StringRef why) {
        why.consume_front(where + ": ");
        return why.str();
      };
      bool sawGemm = false;
      for (const gemm_opt::LogicalMatmul &matmul : matmuls) {
        if (matmul.anchor != loop && !loop->isAncestor(matmul.anchor))
          continue;
        sawGemm = true;
        gemm_opt::NestRecordDecision decision = gemm_opt::checkNestRecord(*records, bound, matmul, width);
        if (decision.agrees) {
          os << where << ": affine GEMM: record agrees: " << decision.summary << "\n";
          ++usable;
        } else {
          os << where << ": affine GEMM: record refused: " << reason(decision.why) << "\n";
          ++refused;
        }
      }
      if (sawGemm)
        continue;
      gemm_opt::RecordAtNest at = gemm_opt::checkRecordAtNest(*records, bound, loop, width,
                                                              /*unmappedViews=*/true);
      if (at.usable) {
        os << where << ": record usable" << (at.viewsUnmapped ? " (views by tables)" : "") << "\n";
        ++usable;
      } else {
        os << where << ": record refused: " << reason(at.why) << "\n";
        ++refused;
      }
    }
  }
  os << "// " << usable << " usable, " << refused << " refused\n";
  return 0;
}

/// The records of the module's functions, or (--outline-only) each nest's copy: what the
/// modes other than the gate and the backends write. 2 for an option that does not parse.
static int writeRecords(ModuleOp module, llvm::raw_ostream &os) {
  NestAnalysisOptions options;
  options.indexBitWidth = claimsIndexWidth(module);
  options.timeoutMs = timeoutMs;
  options.resourceLimit = resourceLimit;
  options.maxPoints = maxPoints;
  options.maxBox = maxBox;
  options.replaySteps = replaySteps;
  options.replayNodes = replayNodes;
  options.referenceFill = referenceFill;
  options.maxLevel = maxLevel;
  options.maxCandidates = maxCandidates;
  options.maxRounds = maxRounds;
  options.candidatesPerGroup = candidatesPerGroup;
  options.maxQueries = maxQueries;
  options.indexInvariants = indexInvariants;
  {
    llvm::SmallVector<llvm::StringRef> items;
    llvm::StringRef(scopeText).split(items, ',', -1, /*KeepEmpty=*/false);
    for (llvm::StringRef item : items) {
      llvm::SmallVector<llvm::StringRef> parts;
      item.split(parts, ':');
      NestScopeEntry entry;
      bool malformed = parts.size() != 3 || parts[1].getAsInteger(10, entry.lower) ||
                       parts[2].getAsInteger(10, entry.upper);
      // dim(ROOT.DIMENSION): an extent of a root of the function that its type leaves open.
      llvm::StringRef subject = malformed ? llvm::StringRef() : parts[0].trim();
      if (!malformed && subject.consume_front("dim(") && subject.consume_back(")")) {
        std::pair<llvm::StringRef, llvm::StringRef> pair = subject.split('.');
        entry.isExtent = true;
        malformed = pair.first.trim().getAsInteger(10, entry.root) ||
                    pair.second.trim().getAsInteger(10, entry.dimension);
      } else if (!malformed) {
        malformed = parts[0].getAsInteger(10, entry.argument);
      }
      if (malformed) {
        llvm::errs() << "gemm-opt: malformed --scope\n";
        return 2;
      }
      options.scope.push_back(entry);
    }
  }
  Authorizations authorized;
  {
    llvm::SmallVector<llvm::StringRef> names;
    llvm::StringRef(authorize).split(names, ',', -1, /*KeepEmpty=*/false);
    for (llvm::StringRef name : names)
      authorized.insert(name.trim().str());
  }

  Z3Backend backend;
  // The rules the build verified (GemmOpt/RuleFastPathMatcher.h). A nest, or a claim, that is
  // no instance of one of them goes to the solver as it did.
  const gemm_opt::RuleFastPathMatcher fastPath;
  if (ruleFastPath && !fastPath.enabled())
    llvm::errs() << "gemm-opt: the rule fast path is off: " << fastPath.disabledReason() << "\n";
  std::vector<llvm::json::Value> functions;
  for (auto function : module.getOps<func::FuncOp>()) {
    if (function.isExternal())
      continue;
    if (!onlyFunction.empty() && function.getSymName() != onlyFunction)
      continue;
    FunctionOutline outline = outlineNests(function, authorized);
    if (outlineOnly) {
      os << "// function " << outline.function;
      if (!outline.unsupported.empty())
        os << ": not outlined: " << outline.unsupported;
      os << "\n";
      for (const OutlinedNest &nest : outline.nests) {
        os << "// nest " << nest.ordinal << " (" << nest.loop << ", statement " << nest.statement << ")";
        if (!nest.unsupported.empty()) {
          os << ": no copy: " << nest.unsupported << "\n";
          continue;
        }
        os << "\n";
        nest.module.get().print(os);
      }
      continue;
    }
    // The extents of the function's roots, by their types: for GemmOpt/DynamicBounds.h.
    std::vector<gemm_opt::RootExtents> rootExtents;
    {
      gemm_opt::FunctionRoots numbered = gemm_opt::numberFunctionRoots(function);
      rootExtents.resize(numbered.roots.size());
      for (const auto &[value, id] : numbered.number)
        if (auto type = llvm::dyn_cast<MemRefType>(value.getType()); type && id < rootExtents.size())
          for (int64_t extent : type.getShape())
            rootExtents[id].extents.push_back(ShapedType::isDynamic(extent) ? -1 : extent);
    }
    SmtLimits solverLimits;
    solverLimits.timeoutMilliseconds = options.timeoutMs;
    solverLimits.resourceLimit = options.resourceLimit;
    std::vector<NestRecord> records;
    for (const OutlinedNest &nest : outline.nests) {
      // Before any analysis: a nest that has the pattern of a rule with a rewrite action. The
      // checkers make no claim of such a nest (its trace depends on memory contents), so they
      // are not run; the record says so, and carries the rule's claim and nothing else.
      NestRuleRewrite rewrite;
      if (ruleFastPath && fastPath.matchRewrite(nest, options.indexBitWidth, rewrite)) {
        NestRecord record = recordOfNest(nest, options);
        record.status = NestRecord::NotVerified;
        record.checkersSkipped = true;
        record.refusals.push_back("the checkers were not run: the nest has the pattern of rule " + rewrite.rule +
                                  " of the rule table, and what is said of it is that rule's claim "
                                  "(`rule_rewrites`), which the build verified");
        record.ruleRewrites.push_back(std::move(rewrite));
        records.push_back(std::move(record));
        continue;
      }
      records.push_back(analyzeNest(nest, options, backend));
      // A nest whose extents are symbols: whether every access is inside its root. When every
      // subscript is an instance of a rule the build verified, the claim is that rule's and
      // the solver is not asked; otherwise it is asked about each subscript.
      if (rootExtents.size() == outline.roots.size() &&
          !(ruleFastPath && fastPath.claimAccessesInBounds(records.back(), rootExtents)))
        gemm_opt::analyzeDynamicBounds(records.back(), rootExtents, backend, solverLimits);
    }
    functions.push_back(toJSON(outline, records));
  }

  if (nestReport) {
    llvm::json::Array array;
    for (llvm::json::Value &f : functions)
      array.push_back(std::move(f));
    os << llvm::formatv("{0:2}", llvm::json::Value(std::move(array))) << "\n";
  } else if (!outlineOnly) {
    // The interchange form: one function object per line, keys sorted, no spaces.
    os << "[\n";
    for (size_t i = 0; i < functions.size(); ++i)
      os << functions[i] << (i + 1 < functions.size() ? ",\n" : "\n");
    os << "]\n";
  }
  return 0;
}

/// --target: the contract of each outermost loop, handed to the backend. A nest with no
/// contract, and a contract the backend refuses, are results and not errors.
static int runTarget(ModuleOp module, llvm::raw_ostream &os) {
  namespace backend = gemm_opt::backend;
  std::unique_ptr<backend::IGemmBackend> chosen = backend::createBackend(target);
  if (!chosen) {
    llvm::errs() << "gemm-opt: --target=" << target << ": the targets are " << llvm::join(backend::backendNames(), ", ")
                 << "\n";
    return 2;
  }
  backend::BackendOptions options;
  options.inputPath = input;
  options.recordsPath = recordsFile;
  options.allowScalarElementwise = allowScalarElementwise;
  options.artifactsDir = tritonArtifacts;
  options.thresholds.clear();
  {
    llvm::SmallVector<llvm::StringRef> items;
    llvm::StringRef(tritonThresholds).split(items, ',', -1, /*KeepEmpty=*/false);
    for (llvm::StringRef item : items) {
      int64_t threshold = 0;
      if (item.trim().getAsInteger(10, threshold) || threshold < 1) {
        llvm::errs() << "gemm-opt: malformed --triton-thresholds\n";
        return 2;
      }
      options.thresholds.push_back(threshold);
    }
  }
  if (tritonFixedBlockM != 0)
    options.fixedBlockM = tritonFixedBlockM;

  // The records: the file given, or the ones of this run, written to a file of their own
  // and read back as any reader reads them.
  std::string path = recordsFile;
  std::optional<llvm::FileRemover> temporary;
  if (path.empty()) {
    llvm::SmallString<128> name;
    int descriptor = -1;
    if (std::error_code error = llvm::sys::fs::createTemporaryFile("gemm-opt-records", "json", descriptor, name)) {
      llvm::errs() << "gemm-opt: --target: no temporary file for the records: " << error.message() << "\n";
      return 2;
    }
    temporary.emplace(name);
    llvm::raw_fd_ostream records(descriptor, /*shouldClose=*/true);
    if (int status = writeRecords(module, records))
      return status;
    path = name.str().str();
  }
  std::string error;
  FailureOr<gemm_opt::NestRecordFile> records = gemm_opt::NestRecordFile::load(path, error);
  if (failed(records)) {
    llvm::errs() << "gemm-opt: --target: " << error << "\n";
    return 2;
  }
  const unsigned width = claimsIndexWidth(module);
  const gemm_opt::BoundNests bound(module);

  // --artifact-only: the report goes to the standard error, the artifact to the output.
  std::string artifacts;
  llvm::raw_ostream &report = artifactOnly ? llvm::errs() : os;
  if (!artifactOnly)
    os << "// gemm-opt: target " << chosen->name() << " on "
       << (recordsFile.empty() ? std::string("the records of this run") : std::string(recordsFile)) << " at a "
       << width << "-bit index\n";
  unsigned accepted = 0, refused = 0;
  for (auto function : module.getOps<func::FuncOp>()) {
    if (function.isExternal() || (!onlyFunction.empty() && function.getSymName() != onlyFunction))
      continue;
    for (auto [ordinal, loop] : llvm::enumerate(gemm_opt::outermostLoops(function))) {
      if (onlyNest >= 0 && ordinal != size_t(onlyNest))
        continue;
      std::string where = llvm::formatv("nest {0} of {1}", ordinal, function.getSymName()).str();
      backend::ContractAtNest at = backend::contractFromRecord(*records, bound, loop, width);
      if (!at.made) {
        report << where << ": no contract: " << at.why << "\n";
        ++refused;
        continue;
      }
      std::string artifact;
      backend::Refusals refusals = chosen->handoff(at.contract, options, artifact);
      if (refusals.empty()) {
        if (artifactOnly)
          artifacts += artifact;
        else
          os << where << ": target " << chosen->name() << ": accepted\n" << artifact;
        ++accepted;
        continue;
      }
      for (const std::string &refusal : refusals)
        report << where << ": target " << chosen->name() << ": refused: " << refusal << "\n";
      ++refused;
    }
  }
  if (artifactOnly) {
    if (accepted != 1 || refused != 0) {
      llvm::errs() << "gemm-opt: --artifact-only: " << accepted << " accepted and " << refused
                   << " refused, and it writes the artifact of exactly one nest\n";
      return 3;
    }
    os << artifacts;
    return 0;
  }
  os << "// " << accepted << " accepted, " << refused << " refused\n";
  return 0;
}

int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(argc, argv,
                              "gemm-opt: Generalized GEMM recognition, one verified record per loop nest\n");
  if (unsigned(nestRecords) + unsigned(nestReport) + unsigned(outlineOnly) + unsigned(!checkRecords.empty()) >
      1) {
    llvm::errs() << "gemm-opt: give one of --nest-records, --nest-report, --outline-only and "
                    "--check-nest-records\n";
    return 2;
  }
  const bool backendOption = artifactOnly || !recordsFile.empty() || onlyNest >= 0 || !tritonArtifacts.empty() ||
                             tritonFixedBlockM != 0 || tritonThresholds.getNumOccurrences() != 0;
  // The systolic hand-off's own option.
  if (allowScalarElementwise && target != "systolic") {
    llvm::errs() << "gemm-opt: --allow-scalar-elementwise-offload goes with --target=systolic\n";
    return 2;
  }
  if (!target.empty() && (nestRecords || nestReport || outlineOnly || !checkRecords.empty())) {
    llvm::errs() << "gemm-opt: --target takes none of --nest-records, --nest-report, --outline-only and "
                    "--check-nest-records\n";
    return 2;
  }
  if (target.empty() && backendOption) {
    llvm::errs() << "gemm-opt: --records, --nest, --artifact-only and the --triton options go with --target\n";
    return 2;
  }

  DialectRegistry registry;
  registry.insert<affine::AffineDialect, arith::ArithDialect, cf::ControlFlowDialect, DLTIDialect,
                  func::FuncDialect, LLVM::LLVMDialect, memref::MemRefDialect, scf::SCFDialect>();
  MLIRContext context(registry);
  context.allowUnregisteredDialects();
  context.loadAllAvailableDialects();
  OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(input, &context);
  if (!module)
    return 2;

  std::error_code error;
  auto output = std::make_unique<llvm::ToolOutputFile>(outputFile, error, llvm::sys::fs::OF_Text);
  if (error) {
    llvm::errs() << "gemm-opt: " << outputFile << ": " << error.message() << "\n";
    return 2;
  }
  llvm::raw_ostream &os = output->os();

  if (!checkRecords.empty() || !target.empty()) {
    int status = target.empty() ? checkNestRecords(*module, os) : runTarget(*module, os);
    if (status == 0)
      output->keep();
    return status;
  }

  int status = writeRecords(*module, os);
  if (status == 0)
    output->keep();
  return status;
}
