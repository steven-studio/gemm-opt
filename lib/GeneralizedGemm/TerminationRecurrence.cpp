//===- TerminationRecurrence.cpp - Recurrent sets, proposed ------------------===//
//
// Untrusted, like TerminationProposers.cpp: what is made here is a RecurrentSetWitness, and
// only verifyNonterminationWitness says whether it is one. The formulas are those of the
// check (TerminationObligations.h: underPolicy), asked of the solver for another purpose:
// to follow one run from cut to cut, and to see which facts about its state a path keeps.
//
//===----------------------------------------------------------------------===//
#include "GeneralizedGemm/TerminationProposers.h"

#include "GeneralizedGemm/TerminationObligations.h"

#include <map>
#include <set>

using namespace mlir::generalized_gemm;
using llvm::APInt;

namespace {

struct Spent {};

/// One arrival of the followed run at a cut.
struct Arrival {
  unsigned cut = 0;
  std::map<unsigned, APInt> values; // The integer state assigned so far.
};

/// What is still claimed of one variable at a cut: that its low `bits` bits are those of the
/// value it arrived with (all of them: that it is that value), and that it is not poison.
/// Each claim follows from the one with more bits, so a path that breaks one is asked about
/// the next weaker only.
struct Kept {
  unsigned id = 0;
  APInt value;
  unsigned bits = 0;
  bool defined = true;
};

class Recurrence {
public:
  Recurrence(const ProposalInput &in, const std::vector<APInt> &parameters,
             const std::vector<APInt> &fill, unsigned &budget, ProposalStatistics &stats)
      : in(in), program(in.program), terms(*in.program.terms), policy{parameters, fill},
        budget(budget), stats(stats) {}

  bool run(llvm::function_ref<bool(const RecurrentSetWitness &)> accept);

private:
  Term at(Term term) {
    std::string why;
    return underPolicy(program, policy, term, why);
  }
  SmtResponse ask(const char *what, Term formula,
                  llvm::ArrayRef<std::pair<std::string, Term>> aux = {}) {
    if (budget == 0)
      throw Spent();
    --budget;
    ++stats.queries;
    return in.backend.check(obligationScript(std::string("recurrent set: ") + what, formula, aux),
                            in.limits.solver, /*wantModel=*/!aux.empty());
  }
  Term stateTerm(unsigned id) { return terms.state(id, program.state[id].sort); }
  /// The one state of an arrival: every value, and no poison.
  Term pinned(const Arrival &arrival) {
    Term all = terms.boolean(true);
    for (const auto &[id, value] : arrival.values) {
      all = terms.logicalAnd(all, terms.icmp(Predicate::Eq, stateTerm(id), terms.bv(value)));
      all = terms.logicalAnd(all, terms.logicalNot(terms.shadow(id)));
    }
    return all;
  }
  /// The arrival after `path` from `before` (nullptr: from the entry), or nullopt where the
  /// path is not the one taken.
  std::optional<Arrival> step(const CutPath &path, const Arrival *before);
  Term fact(const Kept &kept);
  std::vector<Kept> facts(const Arrival &arrival);

  const ProposalInput &in;
  const SemanticProgram &program;
  TermContext &terms;
  InputPolicy policy;
  unsigned &budget;
  ProposalStatistics &stats;
};

std::optional<Arrival> Recurrence::step(const CutPath &path, const Arrival *before) {
  Arrival next;
  next.cut = path.to;
  std::set<unsigned> ids;
  if (before)
    for (const auto &[id, value] : before->values)
      ids.insert(id);
  for (unsigned id = 0; id < path.state.size(); ++id)
    if (program.state[id].sort.kind == Sort::BV &&
        (path.state[id] || (!before && program.state[id].kind == StateVar::PendingInput)))
      ids.insert(id);
  std::vector<std::pair<std::string, Term>> aux;
  for (unsigned id : ids) {
    Term value = at(postTerm(program, path, stateTerm(id)));
    if (!value)
      return std::nullopt;
    aux.push_back({"rv" + std::to_string(id), value});
  }
  Term formula = at(terms.logicalAnd(before ? pinned(*before) : entryState(program),
                                     path.condition));
  if (!formula)
    return std::nullopt;
  SmtResponse response = ask("the path taken", formula, aux);
  if (response.answer != SmtAnswer::Sat)
    return std::nullopt;
  for (unsigned id : ids) {
    auto found = response.model.find("rv" + std::to_string(id));
    if (found == response.model.end())
      return std::nullopt;
    next.values[id] = APInt(program.state[id].sort.width, found->second, 10);
  }
  return next;
}

Term Recurrence::fact(const Kept &kept) {
  Term x = stateTerm(kept.id);
  Term all = kept.defined ? terms.logicalNot(terms.shadow(kept.id)) : terms.boolean(true);
  if (kept.bits == kept.value.getBitWidth())
    return terms.logicalAnd(all, terms.icmp(Predicate::Eq, x, terms.bv(kept.value)));
  if (kept.bits)
    all = terms.logicalAnd(all, terms.icmp(Predicate::Eq, terms.trunc(x, kept.bits),
                                           terms.bv(kept.value.trunc(kept.bits))));
  return all;
}

std::vector<Kept> Recurrence::facts(const Arrival &arrival) {
  std::vector<Kept> out;
  for (const auto &[id, value] : arrival.values)
    out.push_back(Kept{id, value, value.getBitWidth(), true});
  return out;
}

bool Recurrence::run(llvm::function_ref<bool(const RecurrentSetWitness &)> accept) {
  if (policy.parameters.size() != program.parameters.size() ||
      policy.fill.size() != program.roots.size())
    return false;
  auto isCut = [&](unsigned location) {
    return std::binary_search(in.cuts.begin(), in.cuts.end(), location);
  };
  // The run, cut by cut. It is one run: the entry is one state but for what nothing reads.
  std::vector<Arrival> arrivals;
  const CutPath *entry = nullptr;
  for (const CutPath &path : in.set.paths) {
    if (!path.fromEntry || !isCut(path.to))
      continue;
    if (auto first = step(path, nullptr)) {
      entry = &path;
      arrivals.push_back(std::move(*first));
      break;
    }
  }
  if (!entry)
    return false;
  while (arrivals.size() <= in.limits.maxRecurrenceSteps) {
    std::optional<Arrival> next;
    bool returns = false;
    for (const CutPath &path : in.set.paths) {
      if (path.fromEntry || path.from != arrivals.back().cut)
        continue;
      if ((next = step(path, &arrivals.back()))) {
        returns = !isCut(path.to);
        break;
      }
    }
    if (!next || returns)
      return false; // The run stops or returns, or the solver did not say where it goes.
    arrivals.push_back(std::move(*next));
  }

  std::set<std::vector<std::pair<unsigned, Term>>> tried;
  // The first `prefix` arrivals as they are, the cuts of the others generalized: once for
  // each set of such cuts, from the last arrival that leaves it whole (the run has settled
  // most there), the smallest set first.
  std::vector<unsigned> prefixes;
  for (unsigned prefix = arrivals.size(); prefix-- > 0;) {
    bool before = false; // Whether the arrival before it is at one of the cuts after it.
    if (prefix)
      for (unsigned i = prefix; i < arrivals.size(); ++i)
        before = before || arrivals[i].cut == arrivals[prefix - 1].cut;
    if (prefix + 1 == arrivals.size() || !before)
      prefixes.push_back(prefix);
  }
  for (unsigned prefix : prefixes) {
    std::map<unsigned, std::vector<Kept>> kept;
    for (unsigned i = prefix; i < arrivals.size(); ++i)
      if (!kept.count(arrivals[i].cut))
        kept[arrivals[i].cut] = facts(arrivals[i]);
    auto conjunction = [&](unsigned cut) {
      Term all = terms.boolean(true);
      for (const Kept &one : kept.at(cut))
        all = terms.logicalAnd(all, fact(one));
      return all;
    };
    // Houdini over the paths between those cuts: a claim stays while every path into its
    // cut, from the claims at the path's source, keeps it.
    bool changed = true, usable = true;
    while (changed && usable) {
      changed = false;
      for (const CutPath &path : in.set.paths) {
        if (path.fromEntry || !kept.count(path.from) || !kept.count(path.to))
          continue;
        Term premise = terms.logicalAnd(conjunction(path.from), path.condition);
        auto broken = [&](Term goal) {
          Term formula = at(terms.logicalAnd(
              premise, terms.logicalNot(postTerm(program, path, goal))));
          if (!formula) {
            usable = false;
            return true;
          }
          return ask("what a path keeps", formula).answer != SmtAnswer::Unsat;
        };
        if (!broken(conjunction(path.to)))
          continue;
        if (!usable)
          break;
        for (Kept &one : kept.at(path.to)) {
          while ((one.bits || one.defined) && broken(fact(one))) {
            changed = true;
            // Weaker, one step: all the bits, then four, three, two, one, none, and last
            // that it is not poison.
            if (one.bits > 4)
              one.bits = 4;
            else if (one.bits)
              --one.bits;
            else
              one.defined = false;
          }
        }
      }
    }
    if (!usable)
      continue;
    std::map<unsigned, Term> sets;
    for (const auto &[cut, list] : kept)
      sets[cut] = conjunction(cut);
    for (unsigned i = 0; i < prefix; ++i) {
      Term one = pinned(arrivals[i]);
      auto found = sets.find(arrivals[i].cut);
      sets[arrivals[i].cut] = found == sets.end() ? one : terms.logicalOr(found->second, one);
    }
    // The check's own question of each set, asked here first: a witness that fails it is
    // not handed over.
    bool closed = true;
    for (const auto &[cut, source] : sets) {
      std::vector<std::pair<const CutPath *, Term>> steps;
      for (const CutPath &path : in.set.paths)
        if (!path.fromEntry && path.from == cut && sets.count(path.to))
          steps.push_back({&path, sets.at(path.to)});
      std::string why;
      Term formula = closureViolation(program, policy, source, steps, why);
      if (!formula || ask("whether a set is left", formula).answer != SmtAnswer::Unsat) {
        closed = false;
        break;
      }
    }
    if (!closed)
      continue;
    RecurrentSetWitness witness;
    witness.parameters = policy.parameters;
    witness.fill = policy.fill;
    witness.cuts.assign(in.cuts.begin(), in.cuts.end());
    witness.entryPath = entry->transitions;
    witness.sets.assign(sets.begin(), sets.end());
    witness.origin = "arrival values kept by Houdini, after " + std::to_string(prefix) +
                     " cuts of the run";
    if (!tried.insert(witness.sets).second)
      continue;
    if (accept(witness))
      return true;
  }
  return false;
}

} // namespace

namespace mlir::generalized_gemm {

bool proposeRecurrentSets(const ProposalInput &input, const std::vector<APInt> &parameters,
                          const std::vector<APInt> &fill, unsigned &budget,
                          ProposalStatistics &statistics,
                          llvm::function_ref<bool(const RecurrentSetWitness &)> accept) {
  try {
    return Recurrence(input, parameters, fill, budget, statistics).run(accept);
  } catch (const Spent &) {
    return false;
  } catch (const TermError &) {
    return false;
  }
}

} // namespace mlir::generalized_gemm
