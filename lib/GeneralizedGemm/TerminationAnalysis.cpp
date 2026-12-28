#include "GeneralizedGemm/TerminationAnalysis.h"

#include "GeneralizedGemm/ControlStructure.h"
#include "GeneralizedGemm/TerminationObligations.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <set>

using namespace mlir::generalized_gemm;
using llvm::APInt;
namespace json = llvm::json;

namespace {

/// An entry with these parameters, or nullopt when it has no valid shape.
std::optional<EntryState> makeEntry(const SemanticProgram &program,
                                    const std::vector<APInt> &parameters,
                                    bool fillOnes, uint64_t maxCells) {
  EntryState entry;
  entry.parameters = parameters;
  uint64_t total = 0;
  for (const MemoryRoot &root : program.roots) {
    RootData data;
    uint64_t cells = 1;
    for (unsigned d = 0; d < root.extents.size(); ++d) {
      uint64_t extent;
      if (root.extents[d] >= 0) {
        extent = root.extents[d];
      } else {
        const APInt &value = parameters[root.dimensionParameter[d]];
        if (value.isNegative() || value.getActiveBits() > 32)
          return std::nullopt;
        extent = value.getZExtValue();
      }
      data.shape.push_back(extent);
      if (extent && cells > maxCells / extent)
        return std::nullopt;
      cells *= extent;
    }
    total += cells;
    if (total > maxCells)
      return std::nullopt;
    bool fresh = root.origin == MemoryRoot::FreshAllocation;
    bool isFloat = root.sort.elementIsFloat;
    for (uint64_t c = 0; c < cells; ++c) {
      if (fresh)
        data.cells.emplace_back(std::nullopt);
      else
        data.cells.emplace_back(APInt(root.sort.width, fillOnes && !isFloat ? 1 : 0));
    }
    entry.memory.push_back(std::move(data));
  }
  return entry;
}

/// Deterministic parameter points to replay: models of failed obligations, then
/// boundary values. Which points are tried only decides what can be found.
std::vector<std::vector<APInt>>
parameterPoints(const SemanticProgram &program, const ParameterScope &scope,
                const TerminationLimits &limits,
                const ProposalStatistics &statistics) {
  std::vector<std::vector<APInt>> points;
  std::set<std::string> seen;
  auto add = [&](const std::vector<APInt> &point) {
    if (points.size() >= limits.maxReplayEntries ||
        !parametersInScope(scope, point))
      return;
    std::string key;
    for (const APInt &value : point) {
      llvm::SmallString<32> text;
      value.toStringUnsigned(text, 16);
      key += text.str().str() + ",";
    }
    if (seen.insert(key).second)
      points.push_back(point);
  };
  std::vector<std::vector<APInt>> values(program.parameters.size());
  for (const Parameter &p : program.parameters) {
    unsigned w = p.sort.width;
    auto &list = values[p.id];
    for (const ParameterRange &range : scope.ranges)
      if (range.parameter == p.id) {
        list.push_back(range.lower);
        list.push_back(range.upper);
      }
    list.push_back(APInt::getSignedMaxValue(w));
    list.push_back(APInt(w, 0));
    list.push_back(APInt(w, 1));
    list.push_back(APInt::getAllOnes(w));
    list.push_back(APInt::getSignedMinValue(w));
    list.push_back(APInt(w, 3 % (uint64_t(1) << std::min(w, 8u))));
    list.push_back(APInt(w, 7 % (uint64_t(1) << std::min(w, 8u))));
  }
  for (const auto &model : statistics.parameterModels) {
    std::vector<APInt> point;
    for (const Parameter &p : program.parameters) {
      auto value = model.find(p.id);
      point.push_back(value == model.end()
                          ? APInt(p.sort.width, 0)
                          : APInt(p.sort.width, value->second, 10));
    }
    add(point);
  }
  // Mixed radix over the boundary values, in a fixed order.
  std::vector<unsigned> digits(values.size(), 0);
  while (points.size() < limits.maxReplayEntries) {
    std::vector<APInt> point;
    for (unsigned k = 0; k < values.size(); ++k)
      point.push_back(values[k][digits[k]]);
    add(point);
    unsigned k = 0;
    for (; k < digits.size(); ++k) {
      if (++digits[k] < values[k].size())
        break;
      digits[k] = 0;
    }
    if (k == digits.size())
      break;
  }
  return points;
}

SideKind kindOfStop(RunStatus status) {
  switch (status) {
  case RunStatus::UndefinedBehavior: return SideKind::UndefinedBehavior;
  case RunStatus::Underspecified: return SideKind::Underspecified;
  default: return SideKind::ModelLimit;
  }
}

json::Value termJSON(Term t, unsigned &budget) {
  if (budget == 0)
    return nullptr;
  --budget;
  static const char *const names[] = {
      "Const", "FConst", "Param", "State", "Shadow", "MemVar", "Add", "Sub",
      "Mul", "SDiv", "UDiv", "SRem", "URem", "Shl", "LShr", "AShr", "And", "Or",
      "Xor", "Not", "ICmp", "Ite", "ZExt", "SExt", "Trunc", "Load", "Store",
      "FAdd", "FMul", "FIsNaN", "FIsInf", "FIsZero"};
  static const char *const predicates[] = {"eq", "ne", "slt", "sle", "sgt",
                                            "sge", "ult", "ule", "ugt", "uge"};
  json::Object object{{"op", names[(unsigned)t->op]}, {"width", (int64_t)t->sort.width}};
  if (t->op == TermOp::Const) {
    llvm::SmallString<32> text;
    t->value.toStringUnsigned(text, 10);
    object["value"] = text.str().str();
  }
  if (t->op == TermOp::Param || t->op == TermOp::State || t->op == TermOp::Shadow)
    object["index"] = (int64_t)t->index;
  if (t->op == TermOp::ICmp)
    object["predicate"] = predicates[t->aux];
  json::Array args;
  for (Term a : t->args)
    args.push_back(termJSON(a, budget));
  object["args"] = std::move(args);
  return object;
}

json::Value rankedTerm(Term t) {
  unsigned budget = 1u << 14;
  json::Value value = termJSON(t, budget);
  if (budget == 0)
    return nullptr; // Too large to print expanded. Consumers skip it.
  return value;
}

json::Array transitionList(const SemanticProgram &program,
                           llvm::ArrayRef<unsigned> transitions) {
  json::Array out;
  for (unsigned index : transitions) {
    const Transition &t = program.transitions[index];
    out.push_back(json::Array{(int64_t)t.from, (int64_t)t.slot, (int64_t)t.to});
  }
  return out;
}

json::Value levelJSON(const SemanticProgram &program, const RankLevel &level) {
  json::Array cuts, ranks, paths, strict, children;
  for (unsigned cut : level.cuts)
    cuts.push_back((int64_t)cut);
  for (const auto &[cut, term] : level.rank)
    ranks.push_back(json::Object{{"cut", (int64_t)cut}, {"term", rankedTerm(term)}});
  for (const auto &path : level.paths)
    paths.push_back(transitionList(program, path));
  for (const auto &path : level.strict)
    strict.push_back(transitionList(program, path));
  for (const RankLevel &child : level.children)
    children.push_back(levelJSON(program, child));
  return json::Object{{"cuts", std::move(cuts)},
                      {"origin", level.origin},
                      {"rank", std::move(ranks)},
                      {"paths", std::move(paths)},
                      {"strict", std::move(strict)},
                      {"children", std::move(children)}};
}

json::Value entryJSON(const EntryState &entry) {
  auto text = [](const APInt &value) {
    llvm::SmallString<32> digits;
    value.toStringUnsigned(digits, 10);
    return digits.str().str();
  };
  json::Array parameters, memory;
  for (const APInt &value : entry.parameters)
    parameters.push_back(text(value));
  for (const RootData &root : entry.memory) {
    json::Array shape, cells;
    for (uint64_t extent : root.shape)
      shape.push_back((int64_t)extent);
    for (const auto &cell : root.cells)
      if (cell)
        cells.push_back(text(*cell));
      else
        cells.push_back(nullptr);
    memory.push_back(json::Object{{"shape", std::move(shape)}, {"cells", std::move(cells)}});
  }
  return json::Object{{"parameters", std::move(parameters)}, {"memory", std::move(memory)}};
}

} // namespace

namespace mlir::generalized_gemm {

TerminationResult analyzeTermination(const SemanticProgram &program,
                                     SmtBackend &backend,
                                     const TerminationOptions &options,
                                     llvm::ArrayRef<RankHint> hints) {
  TerminationResult result;
  result.solver = backend.version();
  for (unsigned k = 0; k < 3; ++k) {
    result.stops[k].kind = (SideKind)k;
    result.stops[k].status = StopStatus::Unknown;
  }
  auto unknown = [&](std::string reason) {
    result.verdict = CheckedVerdict::unknown(reason);
    result.status = ProofStatus::unknown(std::move(reason));
    return std::move(result);
  };
  if (!program.isSupported())
    return unknown(std::string("unsupported: ") +
                   stringifyUnsupportedKind(program.unsupported->kind) + ": " +
                   program.unsupported->detail);
  std::string why;
  Term scope = scopeFormula(program, options.scope, why);
  if (!scope)
    return unknown("malformed scope: " + why);

  TerminationCertificate certificate;
  certificate.fingerprint = program.fingerprint;
  certificate.cuts = computeCutSet(program);
  std::optional<CheckOutcome> outcome;
  PathSet set;
  // An exact cycle was replayed, in the short replay before the search or in the replay after
  // it, verified as a witness or not. Read only by the last step (GG_TERM_BIT_INVARIANTS).
  bool cycleSeen = false;
  try {
    if (backend.check(obligationScript("domain", scope), options.limits.solver,
                      /*wantModel=*/false)
            .answer != SmtAnswer::Sat)
      return unknown("the parameter domain is empty or could not be shown nonempty");
    // A short replay before any search for a proof: a run that comes back to a
    // configuration within a few steps is found here at no cost to the solver, where the
    // search for a rank and its invariants would be made in full and in vain. What is
    // accepted is what verifyNonterminationWitness accepts, as after the search; the
    // entries are the boundary values, there being no model of a failed obligation yet.
    // No proof is looked for once a cycle is verified, so a proof and a cycle that
    // disagree are not seen on this way.
    if (options.limits.replayFirst) {
      uint64_t early = options.limits.replayFirstFuel * 16;
      for (const auto &point :
           parameterPoints(program, options.scope, options.limits, result.statistics)) {
        for (bool fillOnes : {false, true}) {
          if ((fillOnes && program.roots.empty()) || early == 0)
            continue;
          auto entry = makeEntry(program, point, fillOnes, options.limits.replayCells);
          if (!entry)
            continue;
          uint64_t fuel = std::min({early, options.limits.replayFirstFuel,
                                    options.limits.replayFuel});
          ReplayReport replay =
              replayEntry(program, *entry, fuel, options.limits.replayCells);
          early -= std::min(early, std::max<uint64_t>(replay.steps, 1));
          if (replay.end == ReplayEnd::Stopped) {
            StopReport &report = result.stops[(unsigned)kindOfStop(replay.stop)];
            if (report.status != StopStatus::Reachable) {
              report.status = StopStatus::Reachable;
              report.detail = replay.reason;
              report.witness = *entry;
            }
          }
          if (replay.end != ReplayEnd::Cycle)
            continue;
          cycleSeen = true;
          CheckedVerdict refuted = verifyNonterminationWitness(
              program, options.scope, *replay.witness, options.limits.replayCells);
          if (refuted.kind() != TerminationVerdict::RefutedNonterminating)
            continue;
          result.verdict = refuted;
          result.status = ProofStatus::refuted(refuted.reason());
          result.witness = replay.witness;
          return result;
        }
      }
      // A stop met here is met again by the replay after the search.
      for (unsigned k = 0; k < 3; ++k) {
        result.stops[k] = StopReport();
        result.stops[k].kind = (SideKind)k;
        result.stops[k].status = StopStatus::Unknown;
      }
    }
    set = enumerateCutPaths(program, certificate.cuts, options.limits.paths);
    if (!set.complete)
      return unknown("path enumeration: " + set.reason);
    ProposalInput input{program, set, certificate.cuts, scope,
                        options.limits, backend, hints};
    auto invariants = discoverInvariants(input, result.statistics);
    auto levels = proposeRankLevels(input, invariants, result.statistics);
    if (!levels) {
      // No rank: invariants by CEGIS, and the ranks once more under them (see
      // strengthenInvariants). A function with a rank is not touched by it. The parameter
      // values of the second search are not kept: the replay entries stay those of the
      // first, so what replay finds is as without it.
      if (auto stronger = strengthenInvariants(input, invariants, result.statistics)) {
        auto models = result.statistics.parameterModels;
        std::string failure = result.statistics.failure;
        result.statistics.failure.clear(); // as before a first search
        levels = proposeRankLevels(input, *stronger, result.statistics);
        result.statistics.parameterModels = std::move(models);
        if (levels)
          invariants = std::move(*stronger);
        else
          result.statistics.failure = failure;
      }
    }
    if (levels) {
      for (const auto &[cut, term] : invariants)
        certificate.invariants.push_back({cut, term});
      certificate.levels = std::move(*levels);
      CheckOptions check{options.scope, options.limits, options.authorized};
      outcome = checkCertificate(program, certificate, check, backend);
      result.records = outcome->records;
      result.assumptionsUsed = outcome->assumptionsUsed;
      result.stops = outcome->stops;
    }
  } catch (const TermError &error) {
    return unknown(std::string("term limit: ") + error.what());
  }

  bool proven = outcome && outcome->verdict.kind() != TerminationVerdict::Unknown;
  CheckedVerdict verdict =
      outcome ? outcome->verdict
              : CheckedVerdict::unknown(result.statistics.failure.empty()
                                            ? std::string("no ranking proof found")
                                            : result.statistics.failure);
  result.status = outcome ? outcome->status : ProofStatus::unknown(verdict.reason());

  // The entries replay did not settle: no entry of that size could be made, or the fuel
  // ran out. Where the whole of replay finds no cycle, a recurrent set is looked for at them.
  std::vector<std::pair<std::vector<APInt>, bool>> unsettled;
  uint64_t budget = options.limits.replayFuel * 4;
  for (const auto &point :
       parameterPoints(program, options.scope, options.limits, result.statistics)) {
    for (bool fillOnes : {false, true}) {
      if (fillOnes && program.roots.empty())
        continue;
      if (budget == 0) {
        unsettled.push_back({point, fillOnes});
        continue;
      }
      auto entry = makeEntry(program, point, fillOnes, options.limits.replayCells);
      if (!entry) {
        unsettled.push_back({point, fillOnes});
        continue;
      }
      uint64_t fuel = std::min(budget, options.limits.replayFuel);
      ReplayReport replay = replayEntry(program, *entry, fuel, options.limits.replayCells);
      budget -= std::min(budget, std::max<uint64_t>(replay.steps, 1));
      if (replay.end == ReplayEnd::OutOfFuel)
        unsettled.push_back({point, fillOnes});
      if (replay.end == ReplayEnd::Cycle) {
        cycleSeen = true;
        if (proven) {
          result.conflict = "a proof and an exact cycle disagree";
          verdict = CheckedVerdict::unknown(result.conflict);
          result.status = ProofStatus::unknown(result.conflict);
          proven = false;
        } else if (result.conflict.empty()) {
          CheckedVerdict refuted = verifyNonterminationWitness(
              program, options.scope, *replay.witness, options.limits.replayCells);
          verdict = refuted; // UNKNOWN, with its reason, unless it was verified.
          if (refuted.kind() == TerminationVerdict::RefutedNonterminating) {
            result.status = ProofStatus::refuted(refuted.reason());
            result.witness = replay.witness;
          }
        }
      } else if (replay.end == ReplayEnd::Stopped) {
        SideKind kind = kindOfStop(replay.stop);
        StopReport &report = result.stops[(unsigned)kind];
        if (proven && report.status == StopStatus::Unreachable) {
          result.conflict = "a proof of an unreachable stop and a replayed stop "
                            "disagree: " + replay.reason;
          verdict = CheckedVerdict::unknown(result.conflict);
          result.status = ProofStatus::unknown(result.conflict);
          proven = false;
        }
        if (report.status != StopStatus::Reachable) {
          report.status = StopStatus::Reachable;
          report.detail = replay.reason;
          report.witness = *entry;
        }
      }
    }
    if (result.witness || !result.conflict.empty())
      break;
  }

  // Only after replay, and only where there is neither a proof, a cycle nor a conflict.
  if (options.limits.recurrentSets && !proven && !result.witness &&
      result.conflict.empty() && set.complete &&
      verdict.kind() == TerminationVerdict::Unknown) {
    ProposalInput input{program, set, certificate.cuts, scope,
                        options.limits, backend, hints};
    unsigned queries = options.limits.maxRecurrenceQueries;
    unsigned candidates = options.limits.maxRecurrenceCandidates;
    unsigned entries = 0;
    // The points that are models of failed obligations come first in `unsettled`, and many
    // of them are alike; the boundary values after them are taken in turn with them.
    std::vector<std::pair<std::vector<APInt>, bool>> ordered;
    {
      size_t models = std::min<size_t>(result.statistics.parameterModels.size() *
                                           (program.roots.empty() ? 1 : 2),
                                       unsettled.size());
      for (size_t a = 0, b = models; a < models || b < unsettled.size();) {
        if (a < models)
          ordered.push_back(unsettled[a++]);
        if (b < unsettled.size())
          ordered.push_back(unsettled[b++]);
      }
    }
    for (const auto &[point, fillOnes] : ordered) {
      if (entries++ >= options.limits.maxRecurrenceEntries || queries == 0 ||
          candidates == 0 || result.recurrence)
        break;
      // A dimension of an entry is not negative (initialConfiguration).
      bool valid = true;
      for (const Parameter &p : program.parameters)
        valid = valid && !(p.kind == Parameter::Dimension && point[p.id].isNegative());
      if (!valid)
        continue;
      std::vector<APInt> fill;
      for (const MemoryRoot &root : program.roots)
        fill.push_back(APInt(root.sort.width,
                             fillOnes && !root.sort.elementIsFloat ? 1 : 0));
      proposeRecurrentSets(
          input, point, fill, queries, result.statistics,
          [&](const RecurrentSetWitness &witness) {
            if (candidates == 0)
              return true; // Nothing more is checked: stop the search.
            --candidates;
            RecurrenceOutcome checked = verifyNonterminationWitness(
                program, options.scope, witness, options.limits, backend);
            if (checked.verdict.kind() != TerminationVerdict::RefutedNonterminating)
              return false;
            verdict = checked.verdict;
            result.status = ProofStatus::refuted(checked.verdict.reason());
            result.recurrence = witness;
            result.records.insert(result.records.end(), checked.records.begin(),
                                  checked.records.end());
            return true;
          });
    }
  }
  // Last, with GG_TERM_BIT_INVARIANTS set (and not to 0), and only where everything above left no answer
  // (no proof, conditional or not, no cycle, no recurrent set, no conflict): the invariants
  // under a one-bit state (bitGuardedInvariants), the ranks under them, and checkCertificate
  // as for any certificate. A function that had an answer does not come here, so it is
  // analyzed query for query as before. The replay above is not run again: it found no
  // cycle; a stop it reached that the new proof calls unreachable is a conflict, as there.
  // A cycle that was replayed and could not be verified as a witness leaves the verdict
  // UNKNOWN: a proof found before the replay would have been a conflict with it ("a proof
  // and an exact cycle disagree"), so none is looked for after it. That holds for a cycle of
  // the short replay before the search too, which the replay after it need not reach again.
  const char *bits = std::getenv("GG_TERM_BIT_INVARIANTS");
  if (bits && llvm::StringRef(bits) != "0" && !proven && !result.witness && !cycleSeen &&
      !result.recurrence && result.conflict.empty() && set.complete &&
      verdict.kind() == TerminationVerdict::Unknown) {
    try {
      ProposalStatistics late;
      ProposalInput input{program, set, certificate.cuts, scope,
                          options.limits, backend, hints};
      std::optional<std::vector<RankLevel>> levels;
      auto guarded = bitGuardedInvariants(input, late);
      if (guarded)
        levels = proposeRankLevels(input, *guarded, late);
      result.statistics.queries += late.queries;
      result.statistics.candidates += late.candidates;
      if (levels) {
        certificate.invariants.clear();
        for (const auto &[cut, term] : *guarded)
          certificate.invariants.push_back({cut, term});
        certificate.levels = std::move(*levels);
        CheckOptions check{options.scope, options.limits, options.authorized};
        CheckOutcome checked = checkCertificate(program, certificate, check, backend);
        if (checked.verdict.kind() != TerminationVerdict::Unknown) {
          bool disagree = false;
          for (unsigned k = 0; k < 3; ++k)
            if (result.stops[k].status == StopStatus::Reachable) {
              disagree = disagree || checked.stops[k].status == StopStatus::Unreachable;
              checked.stops[k] = result.stops[k];
            }
          if (disagree) {
            result.conflict = "a proof of an unreachable stop and a replayed stop disagree";
            verdict = CheckedVerdict::unknown(result.conflict);
            result.status = ProofStatus::unknown(result.conflict);
          } else {
            verdict = checked.verdict;
            result.status = checked.status;
            result.records = checked.records;
            result.assumptionsUsed = checked.assumptionsUsed;
            result.stops = checked.stops;
            result.statistics.invariantsKept = late.invariantsKept;
            result.statistics.failure.clear();
            proven = true;
          }
        }
      }
    } catch (const TermError &) {
      // No answer, as before this step.
    }
  }
  result.verdict = verdict;
  if (proven)
    result.certificate = std::move(certificate);
  return result;
}

std::string toJSON(const SemanticProgram &program, const TerminationResult &result,
                   bool scripts) {
  json::Object out{{"function", program.functionName},
                   {"fingerprint", program.fingerprint},
                   {"verdict", stringifyTerminationVerdict(result.verdict.kind())},
                   {"reason", result.verdict.reason()},
                   {"status", result.status.name()},
                   {"solver", result.solver},
                   {"conflict", result.conflict}};
  json::Array stops;
  for (const StopReport &report : result.stops) {
    json::Object stop{{"kind", stringifySideKind(report.kind)},
                      {"status", stringifyStopStatus(report.status)},
                      {"sites", (int64_t)report.sites},
                      {"discharged", (int64_t)report.discharged},
                      {"detail", report.detail}};
    if (report.witness)
      stop["witness"] = entryJSON(*report.witness);
    stops.push_back(std::move(stop));
  }
  out["stops"] = std::move(stops);
  json::Array assumptions;
  for (const std::string &name : result.assumptionsUsed)
    assumptions.push_back(name);
  out["assumptions"] = std::move(assumptions);

  json::Array state;
  for (const StateVar &s : program.state)
    state.push_back(json::Object{
        {"id", (int64_t)s.id},
        {"kind", s.kind == StateVar::BlockArgument ? "argument"
                 : s.kind == StateVar::IterationCounter ? "counter"
                 : s.kind == StateVar::PendingInput ? "pending input" : "result"},
        {"location", (int64_t)s.location},
        {"position", (int64_t)s.position}});
  out["state"] = std::move(state);

  if (result.certificate) {
    const TerminationCertificate &c = *result.certificate;
    json::Array cuts, invariants, levels;
    for (unsigned cut : c.cuts)
      cuts.push_back((int64_t)cut);
    for (const auto &[cut, term] : c.invariants)
      invariants.push_back(json::Object{{"cut", (int64_t)cut}, {"term", rankedTerm(term)}});
    for (const RankLevel &level : c.levels)
      levels.push_back(levelJSON(program, level));
    out["certificate"] = json::Object{{"cuts", std::move(cuts)},
                                      {"invariants", std::move(invariants)},
                                      {"levels", std::move(levels)}};
  }
  if (result.witness) {
    json::Object witness{{"entry", entryJSON(result.witness->entry)},
                         {"prefix", (int64_t)result.witness->prefix},
                         {"period", (int64_t)result.witness->period}};
    // For whoever writes the run down outside (scripts/svcomp/witness.py): what each
    // parameter of the entry is, and the values the pure input calls return in the order
    // of the run, the prefix and then one period. Printed from the verdict, after the
    // fact: the run is done again, and where it does not go as the witness says nothing
    // is printed. A call returns the value of its Input parameter each time its block is
    // left (StateVar::PendingInput); the calls of a block are in the order of its ops.
    json::Array kinds;
    for (const Parameter &p : program.parameters)
      kinds.push_back(p.kind == Parameter::Input ? "input"
                      : p.kind == Parameter::Dimension ? "dimension" : "scalar");
    witness["parameter_kinds"] = std::move(kinds);
    const NonterminationWitness &w = *result.witness;
    RunLimits limits;
    std::string error;
    auto config = initialConfiguration(program, w.entry, limits, error);
    // At most this many values are printed; a longer run prints none.
    const uint64_t most = 1u << 20;
    if (config && w.prefix + w.period <= most) {
      std::vector<std::vector<const StateVar *>> calls(program.locationCount + 1);
      bool known = true;
      for (const StateVar &s : program.state)
        if (s.kind == StateVar::PendingInput) {
          if (s.location < calls.size() && s.input < w.entry.parameters.size())
            calls[s.location].push_back(&s);
          else
            known = false;
        }
      for (auto &list : calls)
        llvm::sort(list, [](const StateVar *a, const StateVar *b) {
          return a->position < b->position;
        });
      json::Array prefix, period;
      for (uint64_t i = 0; known && i < w.prefix + w.period; ++i) {
        if (config->location >= calls.size()) {
          known = false;
          break;
        }
        unsigned from = config->location;
        if (from == program.exitLocation() ||
            stepConfiguration(program, w.entry, *config).stopped) {
          known = false;
          break;
        }
        for (const StateVar *s : calls[from]) {
          llvm::SmallString<32> digits;
          w.entry.parameters[s->input].toStringUnsigned(digits, 10);
          (i < w.prefix ? prefix : period).push_back(digits.str().str());
          if (prefix.size() + period.size() > most)
            known = false;
        }
      }
      if (known)
        witness["inputs"] = json::Object{{"prefix", std::move(prefix)},
                                         {"period", std::move(period)}};
    }
    out["witness"] = std::move(witness);
  }

  if (result.recurrence) {
    const RecurrentSetWitness &w = *result.recurrence;
    auto text = [](const APInt &value) {
      llvm::SmallString<32> digits;
      value.toStringUnsigned(digits, 10);
      return digits.str().str();
    };
    json::Array parameters, fill, cuts, sets;
    for (const APInt &value : w.parameters)
      parameters.push_back(text(value));
    for (const APInt &value : w.fill)
      fill.push_back(text(value));
    for (unsigned cut : w.cuts)
      cuts.push_back((int64_t)cut);
    for (const auto &[cut, term] : w.sets)
      sets.push_back(json::Object{{"cut", (int64_t)cut}, {"term", rankedTerm(term)}});
    // What each parameter is, as for a replayed witness above.
    json::Array kinds;
    for (const Parameter &p : program.parameters)
      kinds.push_back(p.kind == Parameter::Input ? "input"
                      : p.kind == Parameter::Dimension ? "dimension" : "scalar");
    out["recurrent_set"] = json::Object{{"parameters", std::move(parameters)},
                                        {"parameter_kinds", std::move(kinds)},
                                        {"fill", std::move(fill)},
                                        {"cuts", std::move(cuts)},
                                        {"entry_path", transitionList(program, w.entryPath)},
                                        {"sets", std::move(sets)},
                                        {"origin", w.origin}};
  }

  json::Array records;
  for (const ObligationRecord &record : result.records) {
    json::Array premises;
    for (const std::string &name : record.assumptions)
      premises.push_back(name);
    json::Object entry{{"id", record.id},
                       {"location", record.location},
                       {"expected", record.expected},
                       {"result", record.result},
                       {"evidence", record.evidence},
                       {"assumptions", std::move(premises)},
                       {"discharged", record.discharged}};
    if (scripts && !record.script.empty())
      entry["script"] = record.script;
    records.push_back(std::move(entry));
  }
  out["obligations"] = std::move(records);
  out["proposal"] = json::Object{
      {"queries", (int64_t)result.statistics.queries},
      {"rank_candidates", (int64_t)result.statistics.candidates},
      {"invariants_kept", (int64_t)result.statistics.invariantsKept},
      {"failure", result.statistics.failure}};
  std::string text;
  llvm::raw_string_ostream stream(text);
  stream << llvm::formatv("{0:1}", json::Value(std::move(out)));
  return stream.str();
}

} // namespace mlir::generalized_gemm
