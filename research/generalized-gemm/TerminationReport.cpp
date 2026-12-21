//===- TerminationReport.cpp - G2a driver ---------------------------------===//
//
// Prints a JSON array with one termination result per function. Read-only.
//
// --log=<path> (or --log=- for stdout) also writes a trace: one line per solver
// query as it is answered, then the obligations, stops, witness and verdict of
// each function. Every line starts with "[gg-term]", holds key=value fields
// and is flushed when written, so `tail -f <path>` follows a run. The trace is
// made here, around the solver boundary and from the finished result: neither
// the proposers nor the checker know of it, and it changes no answer. Without
// --log nothing but the JSON is printed, as before.
//
//===----------------------------------------------------------------------===//
#include "GeneralizedGemm/PolynomialAdapter.h"
#include "GeneralizedGemm/SemanticImport.h"
#include "GeneralizedGemm/TerminationAnalysis.h"
#include "GeneralizedGemm/Z3Backend.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <memory>

using namespace mlir;
using namespace mlir::generalized_gemm;
namespace cl = llvm::cl;

static cl::opt<std::string> input(cl::Positional, cl::init("-"));
static cl::opt<std::string> onlyFunction("function", cl::init(""));
static cl::opt<unsigned> indexWidth("index-bit-width", cl::init(0));
static cl::opt<bool> lowerStructured("lower-structured", cl::init(false));
static cl::opt<std::string> scopeText(
    "scope", cl::init(""),
    cl::desc("parameter:lower:upper,... as signed decimals"));
static cl::opt<bool> polynomialHints("polynomial-hints", cl::init(true),
                                     cl::desc("try P2b candidates as ranks"));
static cl::opt<bool> pureInputCalls(
    "pure-input-calls", cl::init(true),
    cl::desc("model a call to a function declared with the attribute gg.pure_input (no "
             "argument, one integer result) as returning any value and doing nothing else; "
             "false: every external call refuses the function"));
static cl::opt<bool> printScripts("print-scripts", cl::init(false));
static cl::opt<unsigned> timeoutMs("timeout-ms", cl::init(10000));
static cl::opt<unsigned> resourceLimit("rlimit", cl::init(20000000));
static cl::opt<unsigned> proposerQueries("max-proposer-queries", cl::init(2500));
static cl::opt<unsigned> cegisRounds(
    "max-cegis-rounds", cl::init(24),
    cl::desc("rounds of the affine rank search that takes its coefficients from the solver's "
             "models (0: that search proposes nothing)"));
static cl::opt<unsigned> invariantCegisRounds(
    "max-invariant-cegis-rounds", cl::init(100),
    cl::desc("rounds, per stall and template, of the invariants whose coefficients the solver "
             "chooses from counterexamples, run only where no rank was found (0: not run)"));
static cl::opt<unsigned> invariantCegisQueries(
    "max-invariant-cegis-queries", cl::init(200),
    cl::desc("proposer queries that search may spend in all, within --max-proposer-queries"));
static cl::opt<bool> farkasRanks(
    "farkas-ranks", cl::init(true),
    cl::desc("search a linear rank by Farkas' lemma when the other families give none"));
static cl::opt<bool> periodicRanks(
    "periodic-ranks", cl::init(true),
    cl::desc("search a modular distance by residue class (T2p) when the other families give none"));
static cl::opt<unsigned> maxRankCandidates(
    "max-rank-candidates", cl::init(96),
    cl::desc("rank candidates the proposers may put to the solver for one function"));
static cl::opt<bool> piecewiseRanks(
    "piecewise-ranks", cl::init(false),
    cl::desc("search a rank among the variables, their absolute values, minima, maxima and "
             "distances (T6) when the other families give none"));
static cl::opt<bool> perCutRanks(
    "per-cut-ranks", cl::init(true),
    cl::desc("search a linear rank per cut by Farkas' lemma (T5) for an SCC of several cuts, "
             "and the relations between its cuts' variables where that finds none"));
static cl::opt<bool> recurrentSets(
    "recurrent-sets", cl::init(true),
    cl::desc("where there is no proof and replay finds no cycle, look for a recurrent set: "
             "the other way to a refuted verdict"));
static cl::opt<unsigned> leastRounds(
    "max-least-rounds", cl::init(24),
    cl::desc("kept so that earlier command lines run: the search by least coefficients is "
             "gone, and 0 here switches off the Farkas search that took its place (as "
             "--farkas-ranks=false); any other value leaves it as --farkas-ranks says"));
static cl::opt<unsigned> checkerQueries("max-checker-queries", cl::init(4096));
static cl::opt<unsigned> maxPaths("max-paths", cl::init(512));
static cl::opt<bool> replayFirst(
    "replay-first",
    cl::desc("replay the boundary entries for a few steps before any search for a proof: "
             "a short cycle is refuted without the search"),
    cl::init(true));
static cl::opt<uint64_t> replayFuel("replay-fuel", cl::init(1u << 18));
static cl::opt<std::string> authorize(
    "authorize", cl::init(""), cl::desc("comma separated assumption names"));

static cl::opt<std::string> logPath(
    "log", cl::init(""),
    cl::desc("write the trace of solver queries, obligations and verdicts to this file, "
             "flushed line by line ('-': to stdout, before and between the JSON); "
             "by default no trace is written"));

namespace {

/// The trace, or nothing. A line that cannot be written ends the run with an
/// error: a trace with holes would look like a complete one.
class Trace {
public:
  /// False, with `why`, when the file cannot be opened.
  bool open(const std::string &path, std::string &why) {
    if (path == "-") {
      stream = &llvm::outs();
      name = "<stdout>";
      return true;
    }
    std::error_code error;
    file = std::make_unique<llvm::raw_fd_ostream>(path, error, llvm::sys::fs::OF_Text);
    if (error) {
      why = error.message();
      file.reset();
      return false;
    }
    stream = file.get();
    name = path;
    return true;
  }
  bool on() const { return stream; }
  /// One line, written and flushed at once.
  void line(const llvm::Twine &text) {
    if (!stream)
      return;
    *stream << "[gg-term] " << text << "\n";
    stream->flush();
    if (stream->has_error()) {
      std::string why = stream->error().message();
      stream->clear_error();
      llvm::errs() << "error: cannot write the trace to " << name << ": " << why << "\n";
      std::exit(3);
    }
  }

private:
  std::unique_ptr<llvm::raw_fd_ostream> file;
  llvm::raw_fd_ostream *stream = nullptr;
  std::string name;
};

std::string quoted(llvm::StringRef text) {
  std::string out;
  llvm::raw_string_ostream stream(out);
  stream << '"';
  llvm::printEscapedString(text, stream);
  stream << '"';
  return out;
}

/// Names a script in few characters: the same text has the same digest, so a
/// query line and the obligation record that asked it can be matched.
std::string digestOf(llvm::StringRef script) {
  if (script.empty())
    return "-";
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(script)),
                     /*LowerCase=*/true)
      .substr(0, 16);
}

/// Passes every query on unchanged and writes what was asked and answered.
class TracingBackend : public SmtBackend {
public:
  TracingBackend(SmtBackend &inner, Trace &trace) : inner(inner), trace(trace) {}

  SmtResponse check(const std::string &script, const SmtLimits &limits,
                    bool wantModel) override {
    auto start = std::chrono::steady_clock::now();
    SmtResponse response = inner.check(script, limits, wantModel);
    auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count();
    ++queries;
    ++answers[(unsigned)response.answer];
    // obligationScript writes what the query is for as the first line, a comment.
    llvm::StringRef stage = llvm::StringRef(script).split('\n').first;
    stage.consume_front("; ");
    trace.line("fn=" + function + " q=" + llvm::Twine(queries) + " stage=" + quoted(stage) +
               " digest=" + digestOf(script) + " bytes=" + llvm::Twine(script.size()) +
               " want_model=" + llvm::Twine(wantModel ? 1 : 0) +
               " rlimit=" + llvm::Twine(limits.resourceLimit) +
               " timeout_ms=" + llvm::Twine(limits.timeoutMilliseconds) +
               " answer=" + llvm::StringRef(stringifySmtAnswer(response.answer)).upper() +
               " ms=" + llvm::Twine(milliseconds) + " detail=" + quoted(response.detail));
    if (!response.model.empty()) {
      std::string model;
      for (const auto &[constant, value] : response.model)
        model += " " + constant + "=" + value;
      trace.line("fn=" + function + " q=" + llvm::Twine(queries) + " model" + model);
    }
    return response;
  }
  std::string version() const override { return inner.version(); }

  void begin(llvm::StringRef name) {
    function = name.str();
    queries = 0;
    answers = {0, 0, 0};
  }
  unsigned asked() const { return queries; }
  unsigned count(SmtAnswer answer) const { return answers[(unsigned)answer]; }

private:
  SmtBackend &inner;
  Trace &trace;
  std::string function;
  unsigned queries = 0;
  std::array<unsigned, 3> answers = {0, 0, 0};
};

std::string entryText(const EntryState &entry) {
  std::string out;
  for (unsigned i = 0; i < entry.parameters.size(); ++i)
    out += (i ? "," : "") + llvm::toString(entry.parameters[i], 10, /*Signed=*/false);
  return "[" + out + "]";
}

/// What the analysis ended with: the checker's obligations, the stops, the
/// replayed witness and the verdict. Read from the result, after the fact.
void traceResult(Trace &trace, const TracingBackend &backend, const std::string &fn,
                 const TerminationResult &result) {
  for (const ObligationRecord &record : result.records)
    trace.line("fn=" + fn + " event=obligation id=" + record.id + " location=" +
               quoted(record.location) + " expected=" + record.expected + " result=" +
               record.result + " discharged=" + llvm::Twine(record.discharged ? 1 : 0) +
               " digest=" + digestOf(record.script) + " evidence=" + quoted(record.evidence));
  for (const StopReport &stop : result.stops)
    trace.line("fn=" + fn + " event=stop kind=" + stringifySideKind(stop.kind) + " status=" +
               stringifyStopStatus(stop.status) + " sites=" + llvm::Twine(stop.sites) +
               " discharged=" + llvm::Twine(stop.discharged) +
               (stop.witness ? " replayed_entry=" + entryText(*stop.witness) : std::string()) +
               " detail=" + quoted(stop.detail));
  if (result.witness)
    trace.line("fn=" + fn + " event=witness replayed=cycle parameters=" +
               entryText(result.witness->entry) + " prefix=" +
               llvm::Twine(result.witness->prefix) + " period=" +
               llvm::Twine(result.witness->period));
  trace.line("fn=" + fn + " event=verdict verdict=" +
             stringifyTerminationVerdict(result.verdict.kind()) + " status=" +
             result.status.name() + " q_total=" + llvm::Twine(backend.asked()) +
             " q_proposer=" + llvm::Twine(result.statistics.queries) +
             " sat=" + llvm::Twine(backend.count(SmtAnswer::Sat)) +
             " unsat=" + llvm::Twine(backend.count(SmtAnswer::Unsat)) +
             " unknown=" + llvm::Twine(backend.count(SmtAnswer::Unknown)) +
             " rank_candidates=" + llvm::Twine(result.statistics.candidates) +
             " invariants_kept=" + llvm::Twine(result.statistics.invariantsKept) +
             " obligations=" + llvm::Twine(result.records.size()) +
             " reason=" + quoted(result.verdict.reason()) +
             " proposal_failure=" + quoted(result.statistics.failure) +
             " conflict=" + quoted(result.conflict));
}

} // namespace

static std::optional<ParameterScope> parseScope(const SemanticProgram &program) {
  ParameterScope scope;
  if (scopeText.empty())
    return scope;
  scope.allParameters = false;
  llvm::SmallVector<llvm::StringRef> items;
  llvm::StringRef(scopeText).split(items, ',');
  for (llvm::StringRef item : items) {
    llvm::SmallVector<llvm::StringRef> parts;
    item.split(parts, ':');
    unsigned id;
    if (parts.size() != 3 || parts[0].getAsInteger(10, id) ||
        id >= program.parameters.size())
      return std::nullopt;
    unsigned width = program.parameters[id].sort.width;
    int64_t lower, upper;
    if (parts[1].getAsInteger(10, lower) || parts[2].getAsInteger(10, upper))
      return std::nullopt;
    // A bound the type cannot hold is a mistake, not something to truncate.
    llvm::APInt low(64, lower, /*isSigned=*/true), high(64, upper, /*isSigned=*/true);
    if (!low.isSignedIntN(width) || !high.isSignedIntN(width))
      return std::nullopt;
    scope.ranges.push_back({id, low.trunc(width), high.trunc(width)});
  }
  return scope;
}

int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(argc, argv, "G2a termination analysis\n");
  Trace trace;
  if (!logPath.empty()) {
    std::string why;
    if (!trace.open(logPath, why)) {
      llvm::errs() << "error: cannot open the trace file " << logPath << ": " << why << "\n";
      return 3;
    }
  }
  DialectRegistry registry;
  registry.insert<affine::AffineDialect, arith::ArithDialect,
                  cf::ControlFlowDialect, func::FuncDialect, LLVM::LLVMDialect,
                  memref::MemRefDialect, scf::SCFDialect>();
  MLIRContext context(registry);
  context.allowUnregisteredDialects();
  context.loadAllAvailableDialects();
  OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(input, &context);
  if (!module)
    return 2;

  ImportOptions importOptions;
  importOptions.indexBitWidth = indexWidth;
  importOptions.lowerStructured = lowerStructured;
  importOptions.pureInputCalls = pureInputCalls;
  Z3Backend solver;
  TracingBackend backend(solver, trace);
  trace.line("event=run input=" + quoted(input) + " solver=" + quoted(solver.version()) +
             " rlimit=" + llvm::Twine(resourceLimit) + " timeout_ms=" + llvm::Twine(timeoutMs) +
             " max_proposer_queries=" + llvm::Twine(proposerQueries) +
             " max_checker_queries=" + llvm::Twine(checkerQueries) +
             " scope=" + quoted(scopeText) + " authorize=" + quoted(authorize));
  bool first = true;
  llvm::outs() << "[\n";
  for (auto function : module->getOps<func::FuncOp>()) {
    if (function.isExternal())
      continue;
    if (!onlyFunction.empty() && function.getSymName() != onlyFunction)
      continue;
    SemanticProgram program = importFunction(function, importOptions);
    TerminationOptions options;
    if (program.isSupported()) {
      auto scope = parseScope(program);
      if (!scope) {
        llvm::errs() << "malformed --scope for " << program.functionName << "\n";
        return 2;
      }
      options.scope = *scope;
    }
    options.limits.solver.timeoutMilliseconds = timeoutMs;
    options.limits.solver.resourceLimit = resourceLimit;
    options.limits.maxProposerQueries = proposerQueries;
    options.limits.maxCegisRounds = cegisRounds;
    options.limits.farkasRanks = farkasRanks && leastRounds != 0;
    options.limits.periodicRanks = periodicRanks;
    options.limits.perCutRanks = perCutRanks;
    options.limits.piecewiseRanks = piecewiseRanks;
    options.limits.maxRankCandidates = maxRankCandidates;
    options.limits.recurrentSets = recurrentSets;
    options.limits.maxInvariantCegisRounds = invariantCegisRounds;
    options.limits.maxInvariantCegisQueries = invariantCegisQueries;
    options.limits.maxCheckerQueries = checkerQueries;
    options.limits.paths.maxPaths = maxPaths;
    options.limits.replayFuel = replayFuel;
    options.limits.replayFirst = replayFirst;
    llvm::SmallVector<llvm::StringRef> names;
    llvm::StringRef(authorize).split(names, ',', -1, /*KeepEmpty=*/false);
    for (llvm::StringRef name : names)
      options.authorized.insert(name.str());
    std::vector<RankHint> hints;
    if (polynomialHints && program.isSupported())
      hints = polynomialRankHints(program, function, importOptions);
    backend.begin(program.functionName);
    trace.line("fn=" + program.functionName + " event=begin fingerprint=" +
               program.fingerprint + " supported=" +
               llvm::Twine(program.isSupported() ? 1 : 0));
    TerminationResult result = analyzeTermination(program, backend, options, hints);
    if (trace.on())
      traceResult(trace, backend, program.functionName, result);
    if (!first)
      llvm::outs() << ",\n";
    first = false;
    llvm::outs() << toJSON(program, result, printScripts);
  }
  llvm::outs() << "\n]\n";
  return 0;
}
