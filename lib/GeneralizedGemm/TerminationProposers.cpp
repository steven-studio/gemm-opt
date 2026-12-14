#include "GeneralizedGemm/TerminationProposers.h"

#include "GeneralizedGemm/ControlStructure.h"
#include "GeneralizedGemm/TerminationObligations.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>
#include <set>

using namespace mlir::generalized_gemm;
using llvm::APInt;

namespace {

/// Thrown when the query budget runs out. The search ends with what it has.
struct BudgetExhausted {};

class Proposer {
public:
  Proposer(const ProposalInput &input, ProposalStatistics &statistics)
      : in(input), stats(statistics), program(input.program),
        terms(*input.program.terms) {}

  std::map<unsigned, Term> invariants();
  std::optional<std::vector<RankLevel>>
  levels(const std::map<unsigned, Term> &invariants);
  std::optional<std::map<unsigned, Term>> strengthen(const std::map<unsigned, Term> &invariants);

private:
  using Aux = std::vector<std::pair<std::string, Term>>;

  SmtResponse ask(Term formula, const Aux &aux, bool wantModel);
  Term conjunction(llvm::ArrayRef<Term> list);
  Term invariantAt(unsigned location) const;
  void comparisons(Term root, std::vector<Term> &out, llvm::DenseSet<Term> &seen);

  // Houdini.
  /// The candidates of one cut, and what is left of them. The 150 is storage only: the
  /// first 150 terms (1200 bytes of pointers) lie in the object, more go to the heap as in
  /// a std::vector. It cuts nothing: what is made is decided by candidateLimit alone.
  using CandidateList = llvm::SmallVector<Term, 150>;
  CandidateList invariantCandidates(unsigned cut);
  std::map<unsigned, std::set<unsigned>> liveStates();
  std::vector<int> loopOf();
  std::vector<Term> cutOrderings(unsigned cut);
  std::map<unsigned, size_t> arityMade; // of the higher ones, by the variables they name
  size_t candidatesMade = 0, linearMade = 0, boundsMade = 0, higherMade = 0; // prototype measurement (GG_TERM_CANDIDATE_COUNTS)
  Term guarded(Term fact);
  bool refine(const CutPath &path, std::map<unsigned, CandidateList> &active,
              bool &changed);
  // Invariants by CEGIS, after a rank search that found nothing: see synthesizeInvariants.
  void synthesizeInvariants(std::map<unsigned, CandidateList> &active);
  bool invariantCegis(const CutPath &stall, llvm::ArrayRef<Term> atoms, bool equality,
                      std::map<unsigned, CandidateList> &active);
  bool cegisRoom(); // a query of the invariant CEGIS is within its own limit
  unsigned cegisRounds = 0, cegisFirstQuery = 0, cegisClosed = 0;
  bool cegisSpent = false;

  // Ranks.
  bool solve(llvm::ArrayRef<unsigned> current, std::vector<RankLevel> &out);
  bool solveComponent(llvm::ArrayRef<unsigned> component,
                      llvm::ArrayRef<unsigned> inside, RankLevel &out);
  bool attempt(Term rank, const std::string &origin,
               llvm::ArrayRef<unsigned> component,
               llvm::ArrayRef<unsigned> inside, RankLevel &out);
  std::vector<std::pair<Term, std::string>>
  guardDistances(llvm::ArrayRef<unsigned> component);
  std::vector<std::pair<Term, std::string>>
  modularDistances(llvm::ArrayRef<unsigned> component,
                   llvm::ArrayRef<unsigned> inside);
  std::vector<std::pair<Term, std::string>>
  affineRanks(llvm::ArrayRef<unsigned> component,
              llvm::ArrayRef<unsigned> inside);
  std::optional<Term> cegis(llvm::ArrayRef<Term> atoms, bool isSigned,
                            llvm::ArrayRef<unsigned> inside,
                            const std::set<unsigned> &strict);
  std::vector<Term> affineAtoms(llvm::ArrayRef<unsigned> component,
                                llvm::ArrayRef<unsigned> inside);
  std::vector<std::pair<Term, std::string>>
  leastAffineRanks(llvm::ArrayRef<unsigned> component,
                   llvm::ArrayRef<unsigned> inside);
  std::optional<Term> leastAffine(llvm::ArrayRef<Term> atoms, bool isSigned,
                                  llvm::ArrayRef<unsigned> inside,
                                  const std::set<unsigned> &strict);
  std::vector<Term> leavingComparisons(llvm::ArrayRef<unsigned> component);
  void rememberParameters(const SmtResponse &response);

  const ProposalInput &in;
  ProposalStatistics &stats;
  const SemanticProgram &program;
  TermContext &terms;
  std::map<unsigned, Term> known;
  std::map<unsigned, std::set<unsigned>> live; // liveStates(), made once by invariants()
  std::vector<int> loop;                       // loopOf(), likewise
  unsigned rankAttempts = 0;
};

SmtResponse Proposer::ask(Term formula, const Aux &aux, bool wantModel) {
  if (stats.queries >= in.limits.maxProposerQueries)
    throw BudgetExhausted{};
  ++stats.queries;
  return in.backend.check(obligationScript("proposal", formula, aux),
                          in.limits.solver, wantModel);
}

Term Proposer::conjunction(llvm::ArrayRef<Term> list) {
  Term all = terms.boolean(true);
  for (Term t : list)
    all = terms.logicalAnd(all, t);
  return all;
}

Term Proposer::invariantAt(unsigned location) const {
  auto found = known.find(location);
  return found == known.end() ? terms.boolean(true) : found->second;
}

void Proposer::comparisons(Term root, std::vector<Term> &out,
                           llvm::DenseSet<Term> &seen) {
  if (!seen.insert(root).second)
    return;
  if (root->op == TermOp::ICmp && !readsMemory(root) &&
      !(root->args[0]->op == TermOp::Const && root->args[1]->op == TermOp::Const))
    out.push_back(root);
  for (Term a : root->args)
    comparisons(a, out, seen);
}

/// A fact about values only has to hold where they are not poison.
Term Proposer::guarded(Term fact) {
  Term excused = terms.boolean(false);
  for (unsigned id : stateSupport(fact))
    excused = terms.logicalOr(excused, terms.shadow(id));
  return terms.logicalOr(excused, fact);
}

/// The states whose value, or whose shadow, a run that stands at a cut may still read: by the
/// condition of a path that leaves the cut, by a value such a path writes to memory, by a side
/// condition of a block reached from the cut, or by the value a path gives a state that is
/// read after the cut where the path ends. The least such sets, over the paths between cuts.
/// It only chooses what is proposed: a state wrongly left out costs a candidate, never a proof.
std::map<unsigned, std::set<unsigned>> Proposer::liveStates() {
  auto reads = [](Term root, std::set<unsigned> &into) {
    if (!root)
      return false;
    bool grew = false;
    llvm::DenseSet<Term> seen;
    std::function<void(Term)> visit = [&](Term t) {
      if (!seen.insert(t).second)
        return;
      if (t->op == TermOp::State || t->op == TermOp::Shadow)
        grew = into.insert(t->index).second || grew;
      for (Term a : t->args)
        visit(a);
    };
    visit(root);
    return grew;
  };
  std::map<unsigned, std::set<unsigned>> at;
  for (unsigned cut : in.cuts)
    at[cut];
  for (const StopSite &site : in.set.sites)
    if (!site.fromEntry && at.count(site.from)) {
      reads(site.reached, at[site.from]);
      reads(site.violated, at[site.from]);
    }
  for (const CutPath &path : in.set.paths)
    if (!path.fromEntry && at.count(path.from)) {
      reads(path.condition, at[path.from]);
      for (Term written : path.memory)
        reads(written, at[path.from]);
    }
  for (bool changed = true; changed;) {
    changed = false;
    for (const CutPath &path : in.set.paths) {
      if (path.fromEntry || !at.count(path.from) || !at.count(path.to))
        continue;
      std::set<unsigned> &source = at[path.from];
      for (unsigned id : std::set<unsigned>(at[path.to])) // a copy: from and to may be one cut
        for (Term value : {path.state[id], path.shadow[id]})
          changed = (value ? reads(value, source) : source.insert(id).second) || changed;
    }
  }
  return at;
}

/// For each location, the number of the outermost loop it stands in (the cyclic component of
/// the transitions that do not leave the function), or -1.
std::vector<int> Proposer::loopOf() {
  llvm::SmallVector<std::pair<unsigned, unsigned>> edges;
  for (const Transition &t : program.transitions)
    if (t.to != program.exitLocation())
      edges.push_back({t.from, t.to});
  std::vector<int> componentOf(program.locationCount, -1);
  int number = 0;
  for (const auto &component : cyclicComponents(program.locationCount, edges)) {
    for (unsigned location : component)
      componentOf[location] = number;
    ++number;
  }
  return componentOf;
}

/// Orderings between the variables that a loop carries and that belong to `cut`, and the
/// parameters: the first eight such variables by state id, and parameters up to ten terms in
/// all. A variable belongs to a cut where it is live (liveStates), or where it is a variable
/// of the nest the cut stands in (loopOf). The second is needed where the first fails: the
/// counter of an outer loop that the inner loop's exit overwrites is read by nothing at the
/// inner loop's cut, and the outer loop's rank still needs the inner counter at or above it.
std::vector<Term> Proposer::cutOrderings(unsigned cut) {
  std::vector<Term> ordered, out;
  auto found = live.find(cut);
  for (const StateVar &s : program.state) { // by state id
    if (!s.loopCarried || s.sort.kind != Sort::BV || ordered.size() >= 8)
      continue;
    bool here = found != live.end() && found->second.count(s.id);
    bool nest = cut < loop.size() && s.location < loop.size() && loop[cut] >= 0 && loop[cut] == loop[s.location];
    if (here || nest)
      ordered.push_back(terms.state(s.id, s.sort));
  }
  for (const Parameter &p : program.parameters)
    if (p.sort.kind == Sort::BV && ordered.size() < 10)
      ordered.push_back(terms.param(p.id, p.sort));
  for (Term x : ordered)
    for (Term y : ordered) {
      if (x == y || x->sort != y->sort)
        continue;
      for (Predicate predicate : {Predicate::Sle, Predicate::Ule, Predicate::Slt, Predicate::Ult})
        out.push_back(terms.icmp(predicate, x, y));
    }
  return out;
}

static Term extended(TermContext &terms, Term value, bool isSigned, unsigned width);

// EXPERIMENT (branch exp/houdini-uncapped only): GG_TERM_UNCAPPED lifts the limit of the
// invariant candidates, and with it the bounds derived from it (the orderings' half, and the
// quarters of the relations, of relations 6 and 7 and of the triples). Unset, the limit is
// TerminationLimits::maxInvariantCandidates as before.
static size_t candidateLimit(const TerminationLimits &limits) {
  return std::getenv("GG_TERM_UNCAPPED") ? size_t(1000000) : size_t(limits.maxInvariantCandidates);
}

// EXPERIMENT (branch exp/houdini-linear-general only): a number from the environment, for the
// limits of the linear equalities (relation 6): GG_TERM_LINEAR_MAX_VARS, the variables of a cut
// they and relation 7 are made over (8), and GG_TERM_LINEAR_MAX_ARITY, the most variables one
// equality names (all of them; 2 leaves the pairs alone).
static unsigned environmentNumber(const char *name, unsigned fallback) {
  const char *text = std::getenv(name);
  unsigned value = 0;
  return text && !llvm::StringRef(text).getAsInteger(10, value) ? value : fallback;
}

Proposer::CandidateList Proposer::invariantCandidates(unsigned cut) {
  CandidateList out;
  llvm::DenseSet<Term> unique;
  auto add = [&](Term t) {
    if (t && unique.insert(t).second)
      out.push_back(t);
  };
  auto addFact = [&](Term fact) {
    add(fact);
    add(guarded(fact));
  };
  // Values a state takes that depend on no other state. These are what make
  // an entry-block constant visible inside a loop.
  auto closed = [&](Term t) {
    if (!t || !stateSupport(t).empty() || readsMemory(t) ||
        containsOp(t, TermOp::Shadow))
      return false;
    return true;
  };
  std::vector<std::vector<Term>> values(program.state.size());
  for (const CutPath &path : in.set.paths)
    for (unsigned id = 0; id < program.state.size(); ++id) {
      Term value = path.state[id];
      if (closed(value) && program.state[id].sort.kind == Sort::BV &&
          values[id].size() < 3 && !llvm::is_contained(values[id], value))
        values[id].push_back(value);
    }
  // A state that no loop carries and that takes one closed value (an entry-block constant
  // kept in state: an scf.for bound defined before the nest) stands for that value inside
  // another state's value: a counter that starts at such a bound starts at the constant.
  // Proposals only: each fact made of them is checked like any other.
  llvm::DenseMap<unsigned, Term> constantOf;
  for (unsigned id = 0; id < program.state.size(); ++id)
    if (!program.state[id].loopCarried && program.state[id].sort.kind == Sort::BV && values[id].size() == 1)
      constantOf[id] = values[id].front();
  if (!constantOf.empty())
    for (const CutPath &path : in.set.paths)
      for (unsigned id = 0; id < program.state.size(); ++id) {
        Term value = path.state[id];
        if (!value || closed(value) || program.state[id].sort.kind != Sort::BV || values[id].size() >= 3 ||
            readsMemory(value) || containsOp(value, TermOp::Shadow) ||
            llvm::any_of(stateSupport(value), [&](unsigned other) { return !constantOf.count(other); }))
          continue; // only a value of such states and constants is rebuilt, so no other term is made
        Term replaced = nullptr;
        try {
          replaced = terms.substitute(value, [&](Term leaf) -> Term {
            if (leaf->op != TermOp::State)
              return nullptr;
            auto found = constantOf.find(leaf->index);
            return found == constantOf.end() ? nullptr : found->second;
          });
        } catch (const TermError &) {
          continue;
        }
        if (closed(replaced) && !llvm::is_contained(values[id], replaced))
          values[id].push_back(replaced);
      }
  auto stateTerm = [&](unsigned id) {
    return terms.state(id, program.state[id].sort);
  };

  for (unsigned id = 0; id < program.state.size(); ++id)
    for (Term value : values[id])
      addFact(terms.icmp(Predicate::Eq, stateTerm(id), value));
  for (unsigned id = 0; id < program.state.size(); ++id)
    add(terms.logicalNot(terms.shadow(id)));

  std::vector<Term> atoms;
  llvm::DenseSet<Term> seen;
  for (const CutPath &path : in.set.paths)
    comparisons(path.condition, atoms, seen);
  for (Term atom : atoms) {
    addFact(atom);
    addFact(terms.logicalNot(atom));
  }

  for (unsigned id = 0; id < program.state.size(); ++id) {
    const StateVar &s = program.state[id];
    if (s.sort.kind != Sort::BV || !s.loopCarried)
      continue;
    Term x = stateTerm(id);
    Term zero = terms.bv(APInt(s.sort.width, 0));
    addFact(terms.icmp(Predicate::Sgt, x, zero));
    addFact(terms.icmp(Predicate::Sge, x, zero));
    addFact(terms.icmp(Predicate::Ne, x, zero));
    for (Term value : values[id]) {
      addFact(terms.icmp(Predicate::Sge, x, value));
      addFact(terms.icmp(Predicate::Sle, x, value));
      addFact(terms.icmp(Predicate::Uge, x, value));
      addFact(terms.icmp(Predicate::Ule, x, value));
      for (unsigned bits = 1; bits <= 3 && bits < s.sort.width; ++bits) {
        Term mask = terms.bv(APInt::getLowBitsSet(s.sort.width, bits));
        addFact(terms.icmp(Predicate::Eq, terms.binary(TermOp::And, x, mask),
                           terms.binary(TermOp::And, value, mask)));
      }
      for (unsigned modulus : {3u, 5u, 7u})
        if (s.sort.width > 3)
          addFact(terms.icmp(
              Predicate::Eq,
              terms.binary(TermOp::SRem, terms.binary(TermOp::Sub, x, value),
                           terms.bv(APInt(s.sort.width, modulus))),
              zero));
    }
  }

  if (out.size() > candidateLimit(in.limits))
    out.resize(candidateLimit(in.limits));

  // Orderings, for this cut alone: between the loop-carried variables live here and the
  // parameters (cutOrderings). Everything above is made for every cut alike and cut at the
  // limit by itself; the orderings have a bound of their own, half the limit, so a function of
  // many nests, whose variables fill the limit above, still gets the orderings of the nest
  // that a cut stands in. A variable that nothing reads after the cut gets none.
  {
    unique.clear();
    unique.insert(out.begin(), out.end());
    const size_t before = out.size(), bound = candidateLimit(in.limits) / 2;
    for (Term fact : cutOrderings(cut))
      if (out.size() - before + 2 <= bound)
        addFact(fact);
  }

  // Relations that the program's own paths state. They are made after the cut above and have a
  // bound of their own, a quarter of the limit: every candidate made before them is made, and
  // cut, exactly as it was without them, so a search that found its facts above still has them
  // all. Like every candidate they are guesses: refine keeps one only where the solver shows
  // it on every path into a cut, and the certificate made of them is checked again by itself.
  //   1. A state whose every change, along every path, gives it the value of one other state
  //      that is no constant: their equality. The argument of an scf.while's after region is
  //      given the loop's counter at each iteration, and the rank of the loop needs the two
  //      equal in the body. (The orderings above say so only of the variables that belong to
  //      a cut, eight at most, and under their bound; an scf.while has two such variables a
  //      loop, and a nest of three has six of its own.)
  //   2. A state that some path copies into a loop-carried variable, and that a path gives the
  //      sum of another state and a state or a constant: that equality. A counter stepped
  //      before the inner loop is held as such a sum across that loop.
  //   3. For a comparison x != y, or x == y, of the path conditions, between a state and a
  //      state, a parameter or a constant: x <= y and y <= x, signed and unsigned. A loop that
  //      goes on while its counter differs from its bound stays in its bounds only if the
  //      counter stays at or below the bound, and nothing above says so. (A comparison of
  //      computed values, as the overflow check of an index's addition is, gets none.)
  unique.clear();
  unique.insert(out.begin(), out.end());
  const size_t made = out.size(), room = candidateLimit(in.limits) / 4;
  auto relation = [&](Term fact) {
    if (out.size() - made + 2 <= room)
      addFact(fact);
  };
  for (unsigned id = 0; id < program.state.size(); ++id) {
    if (program.state[id].sort.kind != Sort::BV)
      continue;
    Term source = nullptr;
    bool single = true;
    for (const CutPath &path : in.set.paths) {
      Term value = path.state[id];
      if (!value || (value->op == TermOp::State && value->index == id))
        continue; // not changed along this path
      if (value->op != TermOp::State || (source && value != source)) {
        single = false;
        break;
      }
      source = value;
    }
    if (single && source && source->sort == program.state[id].sort && !constantOf.count(source->index))
      relation(terms.icmp(Predicate::Eq, stateTerm(id), source));
  }
  llvm::DenseSet<unsigned> stepped; // states that some path copies into a loop-carried variable
  for (const CutPath &path : in.set.paths)
    for (unsigned id = 0; id < program.state.size(); ++id) {
      Term value = path.state[id];
      if (value && program.state[id].loopCarried && value->op == TermOp::State && value->index != id)
        stepped.insert(value->index);
    }
  for (const CutPath &path : in.set.paths)
    for (unsigned id = 0; id < program.state.size(); ++id) {
      Term value = path.state[id];
      if (!value || !stepped.count(id) || program.state[id].sort.kind != Sort::BV || value->op != TermOp::Add ||
          value->args.size() != 2)
        continue;
      auto other = [&](Term t) { return t->op == TermOp::State && t->index != id; };
      Term left = value->args[0], right = value->args[1];
      if ((other(left) && (other(right) || right->op == TermOp::Const)) ||
          (left->op == TermOp::Const && other(right)))
        relation(terms.icmp(Predicate::Eq, stateTerm(id), value));
    }
  auto leaf = [](Term t) { return t->op == TermOp::State || t->op == TermOp::Param || t->op == TermOp::Const; };
  for (Term atom : atoms) {
    Predicate predicate = static_cast<Predicate>(atom->aux);
    if (predicate != Predicate::Ne && predicate != Predicate::Eq)
      continue;
    Term x = atom->args[0], y = atom->args[1];
    if (!leaf(x) || !leaf(y) || (x->op != TermOp::State && y->op != TermOp::State))
      continue;
    relation(terms.icmp(Predicate::Sle, x, y));
    relation(terms.icmp(Predicate::Sle, y, x));
    relation(terms.icmp(Predicate::Ule, x, y));
    relation(terms.icmp(Predicate::Ule, y, x));
  }
  //   4. A state that no loop carries, given one value in the whole program (CutPaths.h,
  //      onceAssignedDefinitions), that value reading other state: the equality of the state
  //      with that value. Only for a state that a transition inside a loop reads in its guard
  //      or in the value it gives a loop-carried variable: a step, a start or a bound computed
  //      in the outer loop's body (s = i + 1 before the inner loop, j += s inside it). Nothing
  //      above says anything of such a state: the signs, bounds and orderings are of
  //      loop-carried variables, and the equalities are to values that read no state. The
  //      equality holds at the inner loop's cut, where the outer counter stands still, and not
  //      at the outer loop's, where it has moved: refine keeps it where it holds. A state read
  //      only by a memory access or a side condition gets none (it bounds no loop). Made last,
  //      under the same bound as 1 to 3, so those are made as they were.
  {
    const std::vector<int> &componentOf = loop;
    llvm::DenseSet<unsigned> readInLoop;
    for (const Transition &t : program.transitions) {
      if (t.to == program.exitLocation() || componentOf[t.from] < 0 || componentOf[t.from] != componentOf[t.to])
        continue;
      if (t.guard)
        for (unsigned id : stateSupport(t.guard))
          readInLoop.insert(id);
      for (const auto &[id, value] : t.assignments)
        if (program.state[id].loopCarried)
          for (unsigned read : stateSupport(value))
            readInLoop.insert(read);
    }
    for (const auto &[id, definition] : onceAssignedDefinitions(program)) { // by state id
      const StateVar &s = program.state[id];
      if (s.sort.kind != Sort::BV || s.loopCarried || !readInLoop.count(id) || definition->sort != s.sort ||
          stateSupport(definition).empty())
        continue;
      relation(terms.icmp(Predicate::Eq, stateTerm(id), definition));
    }

    //   5. Orderings between a loop-carried variable and a state of 4 (no loop carries it, one
    //      definition that reads other state), where the two are related by use: a transition
    //      inside a loop gives the variable a value that reads the state, or has a guard that
    //      reads both, directly or through the definitions of other such states. An inner
    //      counter that starts at d = 2 * i and steps by j - d + 1 moves forward only because
    //      j >= d; 4 says what d is and not how the counter stands to it, and the orderings
    //      above are of loop-carried variables. Only such pairs, and only at a cut that both
    //      belong to (as in cutOrderings: live there, or of the cut's nest). They have no
    //      bound of their own: the pairs are few, and they are made last, so every candidate
    //      above is made as it was.
    const std::map<unsigned, Term> definitions = onceAssignedDefinitions(program);
    auto derived = [&](unsigned id) {
      auto found = definitions.find(id);
      const StateVar &s = program.state[id];
      return found != definitions.end() && s.sort.kind == Sort::BV && !s.loopCarried &&
             found->second->sort == s.sort && !stateSupport(found->second).empty();
    };
    auto derivedBelow = [&](Term root) { // the states of 4 that root reads, through their definitions
      std::set<unsigned> reached;
      std::vector<unsigned> work;
      for (unsigned id : stateSupport(root))
        work.push_back(id);
      while (!work.empty()) {
        unsigned id = work.back();
        work.pop_back();
        if (!derived(id) || !reached.insert(id).second)
          continue;
        for (unsigned read : stateSupport(definitions.at(id)))
          work.push_back(read);
      }
      return reached;
    };
    std::set<std::pair<unsigned, unsigned>> related; // (loop-carried variable, state of 4)
    for (const Transition &t : program.transitions) {
      if (t.to == program.exitLocation() || componentOf[t.from] < 0 || componentOf[t.from] != componentOf[t.to])
        continue;
      if (t.guard) {
        std::set<unsigned> below = derivedBelow(t.guard);
        for (unsigned id : stateSupport(t.guard))
          if (program.state[id].loopCarried && program.state[id].sort.kind == Sort::BV)
            for (unsigned other : below)
              related.insert({id, other});
      }
      for (const auto &[id, value] : t.assignments)
        if (program.state[id].loopCarried && program.state[id].sort.kind == Sort::BV)
          for (unsigned other : derivedBelow(value))
            related.insert({id, other});
    }
    auto found = live.find(cut);
    auto belongs = [&](unsigned id) {
      const StateVar &s = program.state[id];
      return (found != live.end() && found->second.count(id)) ||
             (cut < loop.size() && s.location < loop.size() && loop[cut] >= 0 && loop[cut] == loop[s.location]);
    };
    for (const auto &[id, other] : related) { // by state ids
      if (program.state[id].sort != program.state[other].sort || !belongs(id) || !belongs(other))
        continue;
      Term x = stateTerm(id), y = stateTerm(other);
      for (Predicate predicate : {Predicate::Sle, Predicate::Ule, Predicate::Slt, Predicate::Ult}) {
        addFact(terms.icmp(predicate, x, y));
        addFact(terms.icmp(predicate, y, x));
      }
    }
  }

  //   6. (Prototype.) Linear equalities of the loop-carried variables of this cut:
  //      c1 x1 + ... + cn xn == v with every c in {-1, 0, 1}, at least two of them not 0 and at
  //      least one 1 (the negation of a sum is not made: v is not negated either). v is a
  //      parameter, zero, or a closed value that a variable of the equality takes (its start).
  //      A counter and a budget that move against each other keep their sum (a + b == n), two
  //      that move together keep their difference (y - x == m), a counter and several budgets
  //      keep the sum of them all, and nothing above says any of it: the orderings and bounds
  //      are of one variable against another or against a value, never of a combination. The
  //      equalities are of bit-vectors, so they hold under wrap as they stand. One generator
  //      (linearEqualities) makes them by the number k of variables named and by the signs;
  //      a pair, a triple and the sum of all the variables are the same rule at k = 2, 3, n.
  //      The variables are those that belong to the cut as in cutOrderings (eight at most,
  //      GG_TERM_LINEAR_MAX_VARS). They are made in three passes, each in the order of the
  //      variables' ids, which decides what a bound cuts:
  //        a. k = 2, every sign (x + y, x - y, y - x), before relation 7 and under a bound of
  //           their own, a quarter of the limit: as they were made before the generator.
  //        b. k >= 3, all signs +, from k = n down to 3: the conserved sums, few
  //           (C(n,k) a k) and the larger the rarer, so the sum of all is made first.
  //        c. k >= 3, the mixed signs, from k = 3 up (C(n,k) (2^k - 2) a k).
  //      b and c are made after relation 7, under one more bound of a quarter of the limit,
  //      only of variables that one block carries (as relation 7), and are held also against
  //      the one closed value of a state that no loop carries, where it is no constant
  //      (%t = n + k). GG_TERM_LINEAR_MAX_ARITY bounds k (2: pass a alone);
  //      GG_TERM_LINEAR_SIGNS=plus leaves pass c out; GG_TERM_UNCAPPED lifts the bounds.
  {
    const size_t before = out.size(), bound = candidateLimit(in.limits) / 4;
    auto found = live.find(cut);
    const unsigned maxVars = environmentNumber("GG_TERM_LINEAR_MAX_VARS", 8);
    std::vector<unsigned> pairVars;
    for (const StateVar &s : program.state) { // by state id
      if (!s.loopCarried || s.sort.kind != Sort::BV || pairVars.size() >= maxVars)
        continue;
      bool here = found != live.end() && found->second.count(s.id);
      bool nest = cut < loop.size() && s.location < loop.size() && loop[cut] >= 0 && loop[cut] == loop[s.location];
      if (here || nest)
        pairVars.push_back(s.id);
    }
    // The values a pair is held against: the parameters (four at most), zero, and the closed
    // values either variable takes.
    auto pairValues = [&](const StateVar &sx, const StateVar &sy) {
      std::vector<Term> rhs;
      auto side = [&](Term v) {
        if (v->sort == sx.sort && !llvm::is_contained(rhs, v))
          rhs.push_back(v);
      };
      for (const Parameter &p : program.parameters)
        if (p.sort.kind == Sort::BV && rhs.size() < 4)
          side(terms.param(p.id, p.sort));
      side(terms.bv(APInt(sx.sort.width, 0)));
      for (unsigned id : {sx.id, sy.id})
        for (Term v : values[id])
          side(v);
      return rhs;
    };
    // The values an equality is held against: those of its first two variables, and for three
    // or more also the closed values of the others and of the states that no loop carries.
    auto supportValues = [&](llvm::ArrayRef<unsigned> support) {
      const StateVar &sx = program.state[support[0]];
      std::vector<Term> rhs = pairValues(sx, program.state[support[1]]);
      if (support.size() == 2)
        return rhs;
      auto side = [&](Term v) {
        if (v->sort == sx.sort && !llvm::is_contained(rhs, v))
          rhs.push_back(v);
      };
      for (size_t i = 2; i < support.size(); ++i)
        for (Term v : values[support[i]])
          side(v);
      for (unsigned id = 0; id < program.state.size(); ++id) { // by state id
        auto closedValue = constantOf.find(id);
        if (closedValue != constantOf.end() && closedValue->second->op != TermOp::Const)
          side(closedValue->second);
      }
      return rhs;
    };
    // The equalities of k variables of pairVars: every choice of k of them in the order of
    // their ids, every value, and the signs asked for. In `negative`, the bit of the last
    // variable is the lowest, and the term starts at the first variable with sign +.
    enum class Signs { AllPlus, Mixed, Every };
    auto linearEqualities = [&](unsigned k, Signs signs, size_t start, size_t limit) {
      const unsigned n = pairVars.size();
      if (k < 2 || k > n || k > 62)
        return;
      auto full = [&] { return out.size() - start + 2 > limit; };
      std::vector<unsigned> at(k);
      for (unsigned i = 0; i < k; ++i)
        at[i] = i;
      while (!full()) {
        llvm::SmallVector<unsigned> support;
        for (unsigned i : at)
          support.push_back(pairVars[i]);
        const StateVar &first = program.state[support[0]];
        bool made = llvm::all_of(support, [&](unsigned id) {
          return program.state[id].sort == first.sort && (k == 2 || program.state[id].location == first.location);
        });
        if (made)
          for (Term v : supportValues(support))
            for (uint64_t negative = 0; negative + 1 < (uint64_t(1) << k) && !full(); ++negative) {
              if (signs == Signs::AllPlus && negative)
                break;
              if (signs == Signs::Mixed && !negative)
                continue;
              auto minus = [&](unsigned i) { return (negative >> (k - 1 - i)) & 1; };
              unsigned lead = 0;
              while (minus(lead))
                ++lead;
              Term sum = stateTerm(support[lead]);
              for (unsigned i = 0; i < k; ++i)
                if (i != lead)
                  sum = terms.binary(minus(i) ? TermOp::Sub : TermOp::Add, sum, stateTerm(support[i]));
              addFact(terms.icmp(Predicate::Eq, sum, v));
            }
        int i = int(k) - 1; // the next choice
        while (i >= 0 && at[i] == n - k + i)
          --i;
        if (i < 0)
          return;
        ++at[i];
        for (unsigned j = i + 1; j < k; ++j)
          at[j] = at[j - 1] + 1;
      }
    };
    linearEqualities(2, Signs::Every, before, bound); // pass a
    linearMade += out.size() - before;

    //   7. (Prototype.) Bounds on the sum and on the difference of the same pairs, against the
    //      same values: x + y <= v, x + y >= v, y - x <= v and x - y <= v. A budget that falls
    //      no faster than its counter rises keeps a + b >= n and no equality; an inner loop
    //      reset to j = i + 1 with a budget n - i keeps j + r >= n. They are made of the
    //      integers the variables stand for and not of the bit-vectors: both sides are
    //      extended by two bits, so the sum and the difference do not wrap, and the comparison
    //      is signed at that width. A pair is read as signed, as unsigned, or as both,
    //      according to the comparisons of the path conditions that read either variable (as
    //      both where none does, or where they are all eq/ne). Zero is no bound of a
    //      difference (the orderings of cutOrderings say that), and the unsigned x + y >= 0
    //      says nothing. Only for two variables that one block carries (the arguments of one
    //      loop header): made for every pair of a cut, the bounds between the counters of an
    //      outer and an inner loop were kept where no rank needed them, and the kept counts
    //      that term_relations.mlir and term_definitions.mlir pin (105, 54) moved. A bound of
    //      their own, a quarter of the limit, after relation 6.
    const size_t beforeBounds = out.size();
    for (size_t i = 0; i < pairVars.size(); ++i)
      for (size_t j = i + 1; j < pairVars.size(); ++j) {
        const StateVar &sx = program.state[pairVars[i]], &sy = program.state[pairVars[j]];
        if (sx.sort != sy.sort || sx.location != sy.location)
          continue;
        bool readSigned = false, readUnsigned = false;
        for (Term atom : atoms) {
          auto support = stateSupport(atom);
          if (!llvm::is_contained(support, sx.id) && !llvm::is_contained(support, sy.id))
            continue;
          switch (static_cast<Predicate>(atom->aux)) {
          case Predicate::Slt: case Predicate::Sle: case Predicate::Sgt: case Predicate::Sge:
            readSigned = true;
            break;
          case Predicate::Ult: case Predicate::Ule: case Predicate::Ugt: case Predicate::Uge:
            readUnsigned = true;
            break;
          default:
            break;
          }
        }
        if (!readSigned && !readUnsigned)
          readSigned = readUnsigned = true;
        const unsigned wide = sx.sort.width + 2;
        Term zero = terms.bv(APInt(sx.sort.width, 0));
        for (Term v : pairValues(sx, sy))
          for (bool isSigned : {true, false}) {
            if (!(isSigned ? readSigned : readUnsigned))
              continue;
            Term x = extended(terms, stateTerm(sx.id), isSigned, wide);
            Term y = extended(terms, stateTerm(sy.id), isSigned, wide);
            Term bound7 = extended(terms, v, isSigned, wide);
            std::vector<Term> facts;
            Term sum = terms.binary(TermOp::Add, x, y);
            facts.push_back(terms.icmp(Predicate::Sle, sum, bound7));
            if (isSigned || v != zero)
              facts.push_back(terms.icmp(Predicate::Sge, sum, bound7));
            if (v != zero) {
              facts.push_back(terms.icmp(Predicate::Sle, terms.binary(TermOp::Sub, y, x), bound7));
              facts.push_back(terms.icmp(Predicate::Sle, terms.binary(TermOp::Sub, x, y), bound7));
            }
            for (Term fact : facts)
              if (out.size() - beforeBounds + 2 <= bound)
                addFact(fact);
          }
      }
    boundsMade += out.size() - beforeBounds;

    // Relation 6, passes b and c.
    {
      const size_t beforeHigher = out.size();
      const unsigned most = std::min<unsigned>(pairVars.size(), environmentNumber("GG_TERM_LINEAR_MAX_ARITY", ~0u));
      const char *signSet = std::getenv("GG_TERM_LINEAR_SIGNS");
      auto pass = [&](unsigned k, Signs signs) {
        const size_t beforePass = out.size();
        linearEqualities(k, signs, beforeHigher, bound);
        if (out.size() != beforePass)
          arityMade[k] += out.size() - beforePass;
      };
      for (unsigned k = most; k >= 3; --k)
        pass(k, Signs::AllPlus);
      if (!signSet || llvm::StringRef(signSet) != "plus")
        for (unsigned k = 3; k <= most; ++k)
          pass(k, Signs::Mixed);
      higherMade += out.size() - beforeHigher;
    }
  }
  candidatesMade += out.size();
  return out;
}

/// Removes targets of `path` until none can be falsified along it.
bool Proposer::refine(const CutPath &path,
                      std::map<unsigned, CandidateList> &active,
                      bool &changed) {
  CandidateList &targets = active[path.to];
  Term source = path.fromEntry ? terms.boolean(true)
                               : conjunction(active[path.from]);
  while (!targets.empty()) {
    Aux aux;
    for (unsigned i = 0; i < targets.size(); ++i)
      aux.push_back({"h" + std::to_string(i), postTerm(program, path, targets[i])});
    SmtResponse response =
        ask(invariantViolation(program, in.scope, path, source,
                               conjunction(targets)),
            aux, /*wantModel=*/true);
    if (response.answer == SmtAnswer::Unsat)
      return true;
    CandidateList kept;
    if (response.answer == SmtAnswer::Sat) {
      for (unsigned i = 0; i < targets.size(); ++i) {
        auto value = response.model.find("h" + std::to_string(i));
        if (value != response.model.end() && value->second == "1")
          kept.push_back(targets[i]);
      }
      if (kept.size() == targets.size())
        kept.clear(); // The model excuses nothing: keep no guess.
    } else {
      // Too hard together. One at a time keeps what is easy.
      for (Term target : targets) {
        SmtResponse single = ask(
            invariantViolation(program, in.scope, path, source, target), {}, false);
        if (single.answer == SmtAnswer::Unsat)
          kept.push_back(target);
      }
    }
    changed = changed || kept.size() != targets.size();
    targets = std::move(kept);
  }
  return true;
}

std::map<unsigned, Term> Proposer::invariants() {
  std::map<unsigned, Term> result;
  if (in.cuts.empty())
    return result;
  std::map<unsigned, CandidateList> active;
  live = liveStates();
  loop = loopOf();
  for (unsigned cut : in.cuts)
    active[cut] = invariantCandidates(cut);
  if (std::getenv("GG_TERM_CANDIDATE_COUNTS")) { // prototype measurement only
    llvm::errs() << "invariant candidates made: " << candidatesMade << " over " << in.cuts.size()
                 << " cuts, of them linear pairs (relation 6): " << linearMade
                 << ", pair bounds (relation 7): " << boundsMade << ", higher arity (relation 6, k >= 3): " << higherMade;
    for (const auto &[k, made] : arityMade)
      llvm::errs() << (k == arityMade.begin()->first ? " [" : ", ") << "k=" << k << ": " << made;
    llvm::errs() << (arityMade.empty() ? "" : "]") << "\n";
  }
  try {
    bool changed = true;
    while (changed) {
      changed = false;
      for (const CutPath &path : in.set.paths)
        if (path.to != program.exitLocation())
          refine(path, active, changed);
    }
  } catch (const BudgetExhausted &) {
    stats.failure = "invariant search ran out of queries";
    return result;
  }
  for (unsigned cut : in.cuts) {
    stats.invariantsKept += active[cut].size();
    result[cut] = conjunction(active[cut]);
  }
  return result;
}

// Linear invariants whose coefficients are not chosen from a list but asked of the solver.
// On by default; run only where the rank search found no rank (strengthenInvariants, called
// by analyzeTermination), so that a function with a rank without them is analyzed query for
// query as before, and the ranks are searched once more after it.
//
// Where it looks: a path from a cut back to itself that changes no loop-carried variable and
// writes no memory (a stall). While the invariants kept leave such a path enabled, no rank
// exists. Its atoms are the loop-carried variables of the cut's block, the states that the
// path from the entry gives a closed value that is no constant, and the parameters; all of
// one bit-vector sort of 2 to 64 bits, six at most.
//
// What it does, per stall, first for an equality and then for a bound:
//   1. Asks the solver whether the stall is enabled under the invariants of the cut. Unsat:
//      done. Sat: the atoms' values in the model are a state the invariant must exclude.
//   2. Asks the solver (integers) for coefficients in [-4, 4] and a constant in [-4, 4] such
//      that the template  k + sum k_i * atom_i == 0 (mod 2^w)  or, of the sign-extended atoms,
//      k + sum k_i * atom_i >= 0  is false of every excluded state, true of every state seen
//      to be reached, and carried by every step seen. These are samples: they prove nothing.
//      The congruence is written without mod: the sum at a sample is 2^w q + r with
//      0 <= r < 2^w and q bounded (see `congruent`), and it holds where r = 0.
//   3. Asks the solver whether that candidate is an invariant, with the obligation Houdini
//      uses (invariantViolation) on every path into the cut, the candidate assumed at the
//      source of the paths that start at the cut. Unsat on all: it joins the invariants of
//      the cut, and 1 is asked again. Sat: the model is a new sample (a state reached, when
//      the path starts elsewhere; a step, when it starts at the cut), and 2 is asked again.
// Any other answer (unknown, a timeout, the rlimit, a solver error) ends the synthesis for
// the whole function, with what was kept before it: no further stall or template is tried.
//
// Limits: rounds of 2 and 3 per stall and template, TerminationLimits::maxInvariantCegisRounds
// (100; at 24 the bound of half_budget_stall was not reached, it took 27 rounds); queries in
// all, maxInvariantCegisQueries (200), within maxProposerQueries, so the rank search after it
// keeps the rest. Each query has the solver limits of every other (rlimit and timeout).
// GG_TERM_INV_CEGIS=0 switches it off and GG_TERM_INV_CEGIS_ROUNDS=<n> sets the rounds, over
// the limits; they are for measurements. With GG_TERM_CANDIDATE_COUNTS set, each stall's
// outcome is written to stderr ([inv-cegis] lines); otherwise nothing is.
//
// Whatever joins the invariants is checked again with everything else by the certificate's
// checker: a wrong candidate can cost a rank, never give a verdict.
static unsigned invariantCegisRounds(const TerminationLimits &limits) {
  if (const char *on = std::getenv("GG_TERM_INV_CEGIS"); on && llvm::StringRef(on) == "0")
    return 0;
  return environmentNumber("GG_TERM_INV_CEGIS_ROUNDS", limits.maxInvariantCegisRounds);
}

bool Proposer::cegisRoom() {
  if (stats.queries - cegisFirstQuery < in.limits.maxInvariantCegisQueries)
    return true;
  cegisSpent = true;
  return false;
}

void Proposer::synthesizeInvariants(std::map<unsigned, CandidateList> &active) {
  for (const CutPath &stall : in.set.paths) {
    if (cegisSpent)
      return;
    if (stall.fromEntry || stall.from != stall.to)
      continue;
    bool still = true;
    for (const StateVar &s : program.state)
      if (s.loopCarried && stall.state[s.id] && stall.state[s.id] != terms.state(s.id, s.sort))
        still = false;
    for (Term written : stall.memory)
      still = still && !written;
    if (!still)
      continue;
    const unsigned cut = stall.from;
    std::vector<Term> atoms;
    // The samples are int64_t: atoms of 2 to 64 bits only.
    auto add = [&](Term t) {
      if (t->sort.kind == Sort::BV && t->sort.width >= 2 && t->sort.width <= 64 &&
          (atoms.empty() || atoms[0]->sort == t->sort) && !llvm::is_contained(atoms, t) &&
          atoms.size() < 6)
        atoms.push_back(t);
    };
    for (const StateVar &s : program.state)
      if (s.loopCarried && s.location == cut)
        add(terms.state(s.id, s.sort));
    if (atoms.empty())
      continue;
    for (const CutPath &path : in.set.paths)
      if (path.fromEntry && path.to == cut)
        for (const StateVar &s : program.state) {
          Term value = path.state[s.id];
          if (!s.loopCarried && value && value->op != TermOp::Const &&
              stateSupport(value).empty() && !readsMemory(value) &&
              !containsOp(value, TermOp::Shadow))
            add(terms.state(s.id, s.sort));
        }
    for (const Parameter &p : program.parameters)
      add(terms.param(p.id, p.sort));
    const size_t had = active[cut].size();
    bool closed = invariantCegis(stall, atoms, /*equality=*/true, active) ||
                  invariantCegis(stall, atoms, /*equality=*/false, active);
    if (closed && active[cut].size() > had)
      ++cegisClosed; // a stall that only what it kept excludes
  }
}

std::optional<std::map<unsigned, Term>>
Proposer::strengthen(const std::map<unsigned, Term> &invariants) {
  cegisRounds = invariantCegisRounds(in.limits);
  if (!cegisRounds || in.cuts.empty())
    return std::nullopt;
  cegisFirstQuery = stats.queries;
  std::map<unsigned, CandidateList> active;
  for (unsigned cut : in.cuts) {
    auto found = invariants.find(cut);
    if (found != invariants.end())
      active[cut].push_back(found->second);
  }
  std::map<unsigned, size_t> before;
  for (const auto &[cut, list] : active)
    before[cut] = list.size();
  try {
    synthesizeInvariants(active);
  } catch (const BudgetExhausted &) {
    // What was added before the queries ran out stands; it is checked like the rest.
  }
  size_t added = 0;
  std::map<unsigned, Term> result;
  for (unsigned cut : in.cuts) {
    added += active[cut].size() - before[cut];
    result[cut] = conjunction(active[cut]);
  }
  // Only a stall closed by what it kept makes a rank possible where there was none; the
  // ranks are not searched again for anything less.
  if (!added || !cegisClosed)
    return std::nullopt;
  stats.invariantsKept += added;
  return result;
}

/// True when the stall is no longer enabled under the invariants of its cut.
bool Proposer::invariantCegis(const CutPath &stall, llvm::ArrayRef<Term> atoms, bool equality,
                              std::map<unsigned, CandidateList> &active) {
  const unsigned cut = stall.from, count = atoms.size(), width = atoms[0]->sort.width;
  const unsigned wide = width + 5; // 6 atoms * 4 * 2^(w-1) + 4 < 2^(w+4)
  const int bound = 4;
  const unsigned rounds = cegisRounds;
  using Point = std::vector<int64_t>;
  std::vector<Point> reached, excluded;
  std::vector<std::pair<Point, Point>> steps;
  auto note = [&](const std::string &text) {
    if (!std::getenv("GG_TERM_CANDIDATE_COUNTS"))
      return;
    llvm::errs() << "[inv-cegis] cut L" << cut << " path " << stall.id << " "
                 << (equality ? "equality" : "bound") << ": " << text << "\n";
  };
  auto name = [&](Term atom) {
    return (atom->op == TermOp::Param ? "p" : "s") + std::to_string(atom->index);
  };
  auto read = [&](const SmtResponse &response, const std::string &prefix) {
    Point point;
    for (unsigned k = 0; k < count; ++k) {
      auto value = response.model.find(prefix + std::to_string(k));
      point.push_back(value == response.model.end()
                          ? 0
                          : APInt(width, value->second, 10).getSExtValue());
    }
    return point;
  };
  // An SMT-LIB integer: a numeral, negated where it is below 0 (INT64_MIN included).
  auto integer = [](int64_t v) {
    return v < 0 ? "(- " + std::to_string(uint64_t(0) - uint64_t(v)) + ")" : std::to_string(v);
  };
  // 2^w, for w up to 64.
  llvm::SmallString<24> power;
  APInt::getOneBitSet(width + 1, width).toStringUnsigned(power, 10);
  const std::string modulus = power.str().str();
  // At a sample the sum is at most 4 + count * 4 * 2^(w-1) = 4 + 2 count 2^w in magnitude,
  // so with 0 <= r < 2^w the quotient q of sum = 2^w q + r is within 2 count + 3 of 0.
  const std::string quotient = std::to_string(2 * count + 3);
  unsigned fresh = 0;
  std::string declarations;
  auto sumAt = [&](const Point &point) {
    std::string sum = "k";
    for (unsigned k = 0; k < count; ++k)
      sum = "(+ " + sum + " (* k" + std::to_string(k) + " " + integer(point[k]) + "))";
    return sum;
  };
  // The template holds at a sample. For the congruence, a remainder of its own per sample.
  auto holds = [&](const Point &point) {
    if (!equality)
      return "(>= " + sumAt(point) + " 0)";
    std::string q = "q" + std::to_string(fresh), r = "r" + std::to_string(fresh);
    ++fresh;
    declarations += "(declare-const " + q + " Int)\n(declare-const " + r + " Int)\n";
    declarations += "(assert (and (<= (- " + quotient + ") " + q + ") (<= " + q + " " +
                    quotient + ") (<= 0 " + r + ") (< " + r + " " + modulus + ")))\n";
    declarations += "(assert (= " + sumAt(point) + " (+ (* " + modulus + " " + q + ") " + r +
                    ")))\n";
    return "(= " + r + " 0)";
  };

  for (unsigned round = 0; round < rounds;) {
    // 1. Is the stall enabled?
    Aux before;
    for (unsigned k = 0; k < count; ++k)
      before.push_back({"u" + std::to_string(k), atoms[k]});
    Term enabled = terms.logicalAnd(terms.logicalAnd(in.scope, conjunction(active[cut])),
                                    stall.condition);
    if (!cegisRoom()) {
      note("its queries are spent");
      return false;
    }
    SmtResponse open = ask(enabled, before, /*wantModel=*/true);
    if (open.answer == SmtAnswer::Unsat) {
      note("the stall is not enabled, after " + std::to_string(round) + " rounds");
      return true;
    }
    if (open.answer != SmtAnswer::Sat) {
      cegisSpent = true;
      note("the solver does not say whether the stall is enabled: " + open.detail);
      return false;
    }
    excluded.push_back(read(open, "u"));

    for (bool accepted = false; !accepted;) {
      if (round++ >= rounds) {
        note("gave up after " + std::to_string(round - 1) + " rounds");
        return false;
      }
      // 2. Coefficients that fit the samples.
      std::string body;
      fresh = 0;
      declarations.clear();
      for (const Point &point : reached)
        body += "(assert " + holds(point) + ")\n";
      for (const Point &point : excluded)
        body += "(assert (not " + holds(point) + "))\n";
      for (const auto &[from, to] : steps)
        body += "(assert (=> " + holds(from) + " " + holds(to) + "))\n";
      std::string script = std::string("; invariant synthesis, ") +
                           (equality ? "equality" : "bound") + "\n";
      for (unsigned k = 0; k <= count; ++k) {
        std::string k_ = k == count ? "k" : "k" + std::to_string(k);
        script += "(declare-const " + k_ + " Int)\n(assert (and (<= " + integer(-bound) +
                  " " + k_ + ") (<= " + k_ + " " + integer(bound) + ")))\n";
      }
      script += declarations + body + "(check-sat)\n";
      if (!cegisRoom()) {
        note("its queries are spent");
        return false;
      }
      if (stats.queries >= in.limits.maxProposerQueries)
        throw BudgetExhausted{};
      ++stats.queries;
      SmtResponse solved = in.backend.check(script, in.limits.solver, /*wantModel=*/true);
      if (solved.answer != SmtAnswer::Sat) {
        cegisSpent = cegisSpent || solved.answer != SmtAnswer::Unsat;
        note(solved.answer == SmtAnswer::Unsat
                 ? "no coefficients fit the samples, after " + std::to_string(round) + " rounds"
                 : "the solver does not say which coefficients fit: " + solved.detail);
        return false;
      }
      auto coefficient = [&](const std::string &k_) {
        auto value = solved.model.find(k_);
        return value == solved.model.end() ? int64_t(0)
                                           : APInt(16, value->second, 10).getSExtValue();
      };
      const unsigned at = equality ? width : wide;
      Term sum = terms.bv(APInt(at, coefficient("k"), /*isSigned=*/true));
      std::string text = std::to_string(coefficient("k"));
      for (unsigned k = 0; k < count; ++k) {
        int64_t c = coefficient("k" + std::to_string(k));
        if (c == 0)
          continue;
        sum = terms.binary(TermOp::Add, sum,
                           terms.binary(TermOp::Mul, terms.bv(APInt(at, c, /*isSigned=*/true)),
                                        equality ? atoms[k] : terms.sext(atoms[k], at)));
        text += " + " + std::to_string(c) + "*" + name(atoms[k]);
      }
      Term zero = terms.bv(APInt(at, 0));
      Term candidate = terms.icmp(equality ? Predicate::Eq : Predicate::Sge, sum, zero);
      text += equality ? " == 0 (mod 2^" + std::to_string(width) + ")"
                       : " >= 0 (sign-extended to " + std::to_string(at) + " bits)";

      // 3. Is it an invariant? The solver says, path by path.
      accepted = true;
      for (const CutPath &path : in.set.paths) {
        if (path.to != cut)
          continue;
        Term source = path.fromEntry ? terms.boolean(true) : conjunction(active[path.from]);
        if (!path.fromEntry && path.from == cut)
          source = terms.logicalAnd(source, candidate);
        Aux aux = before;
        for (unsigned k = 0; k < count; ++k)
          aux.push_back({"v" + std::to_string(k), postTerm(program, path, atoms[k])});
        if (!cegisRoom()) {
          note("its queries are spent");
          return false;
        }
        SmtResponse checked = ask(
            invariantViolation(program, in.scope, path, source, candidate), aux,
            /*wantModel=*/true);
        if (checked.answer == SmtAnswer::Unsat)
          continue;
        if (checked.answer != SmtAnswer::Sat) {
          cegisSpent = true;
          note("the solver does not say whether " + text + " is an invariant: " +
               checked.detail);
          return false;
        }
        if (path.fromEntry || path.from != cut)
          reached.push_back(read(checked, "v"));
        else
          steps.push_back({read(checked, "u"), read(checked, "v")});
        accepted = false;
        break;
      }
      if (accepted) {
        active[cut].push_back(candidate);
        note("kept after " + std::to_string(round) + " rounds: " + text);
      }
    }
  }
  note("gave up after " + std::to_string(rounds) + " rounds");
  return false;
}

std::vector<Term>
Proposer::leavingComparisons(llvm::ArrayRef<unsigned> component) {
  std::vector<Term> atoms;
  llvm::DenseSet<Term> seen;
  for (const CutPath &path : in.set.paths)
    if (!path.fromEntry && llvm::is_contained(component, path.from))
      comparisons(path.condition, atoms, seen);
  return atoms;
}

static Term extended(TermContext &terms, Term value, bool isSigned, unsigned width) {
  if (value->sort.width == width)
    return value;
  return isSigned ? terms.sext(value, width) : terms.zext(value, width);
}

std::vector<std::pair<Term, std::string>>
Proposer::guardDistances(llvm::ArrayRef<unsigned> component) {
  std::vector<std::pair<Term, std::string>> out;
  auto add = [&](Term a, Term b, bool isSigned) {
    unsigned width = a->sort.width + 2;
    Term x = extended(terms, a, isSigned, width);
    Term y = extended(terms, b, isSigned, width);
    Term one = terms.bv(APInt(width, 1));
    for (Term rank : {terms.binary(TermOp::Sub, y, x), terms.binary(TermOp::Sub, x, y)}) {
      out.push_back({rank, "T1 guard distance"});
      out.push_back({terms.binary(TermOp::Add, rank, one), "T1 guard distance"});
    }
  };
  for (Term atom : leavingComparisons(component)) {
    Predicate p = (Predicate)atom->aux;
    bool isSignedOnly = p == Predicate::Slt || p == Predicate::Sle ||
                        p == Predicate::Sgt || p == Predicate::Sge;
    bool isUnsignedOnly = p == Predicate::Ult || p == Predicate::Ule ||
                          p == Predicate::Ugt || p == Predicate::Uge;
    if (!isUnsignedOnly)
      add(atom->args[0], atom->args[1], /*isSigned=*/true);
    if (!isSignedOnly)
      add(atom->args[0], atom->args[1], /*isSigned=*/false);
  }
  return out;
}

std::vector<std::pair<Term, std::string>>
Proposer::modularDistances(llvm::ArrayRef<unsigned> component,
                           llvm::ArrayRef<unsigned> inside) {
  std::vector<std::pair<Term, std::string>> out;
  std::vector<Term> atoms = leavingComparisons(component);
  std::vector<Term> variables;
  for (Term atom : atoms)
    for (Term side : atom->args)
      if (side->op == TermOp::State && !llvm::is_contained(variables, side))
        variables.push_back(side);
  if (variables.empty())
    return out;
  Aux aux;
  for (unsigned k = 0; k < variables.size(); ++k)
    aux.push_back({}); // Filled per path.
  // One step of every path, as a sample. A step that is not constant only
  // yields a rank that the checks reject.
  std::vector<std::optional<APInt>> step(variables.size());
  std::vector<bool> consistent(variables.size(), true);
  for (unsigned id : inside) {
    const CutPath &path = in.set.paths[id];
    for (unsigned k = 0; k < variables.size(); ++k)
      aux[k] = {"d" + std::to_string(k),
                terms.binary(TermOp::Sub, postTerm(program, path, variables[k]),
                             variables[k])};
    Term enabled = terms.logicalAnd(
        terms.logicalAnd(in.scope, invariantAt(path.from)), path.condition);
    SmtResponse response = ask(enabled, aux, /*wantModel=*/true);
    if (response.answer == SmtAnswer::Unsat)
      continue; // An infeasible path constrains nothing.
    if (response.answer != SmtAnswer::Sat)
      return out;
    for (unsigned k = 0; k < variables.size(); ++k) {
      auto value = response.model.find("d" + std::to_string(k));
      APInt delta(variables[k]->sort.width, 0);
      if (value != response.model.end())
        delta = APInt(variables[k]->sort.width, value->second, 10);
      if (step[k] && *step[k] != delta)
        consistent[k] = false;
      step[k] = delta;
    }
  }
  for (unsigned k = 0; k < variables.size(); ++k) {
    if (!consistent[k] || !step[k] || !(*step[k])[0])
      continue;
    Term x = variables[k];
    unsigned width = x->sort.width;
    Term inverse = terms.bv(step[k]->multiplicativeInverse());
    std::vector<Term> targets{terms.bv(APInt(width, 0))};
    for (Term atom : atoms) {
      if (atom->args[0] == x)
        targets.push_back(atom->args[1]);
      if (atom->args[1] == x)
        targets.push_back(atom->args[0]);
    }
    for (Term target : targets)
      out.push_back({terms.binary(TermOp::Mul, inverse,
                                  terms.binary(TermOp::Sub, target, x)),
                     "T2 modular distance"});
  }
  return out;
}

static std::string decimal(const APInt &value) {
  llvm::SmallString<32> text;
  value.toStringSigned(text, 10);
  return text.str().str();
}
static std::string smtInteger(const APInt &value) {
  std::string text = decimal(value);
  return text[0] == '-' ? "(- " + text.substr(1) + ")" : text;
}

/// Coefficients from concrete descent failures. Samples prove nothing: a
/// result here is one more candidate for the checks.
std::optional<Term> Proposer::cegis(llvm::ArrayRef<Term> atoms, bool isSigned,
                                    llvm::ArrayRef<unsigned> inside,
                                    const std::set<unsigned> &strict) {
  unsigned sourceWidth = 0;
  for (Term atom : atoms)
    sourceWidth = std::max(sourceWidth, atom->sort.width);
  unsigned width = sourceWidth + 6, count = atoms.size();
  struct Sample {
    unsigned path;
    std::vector<APInt> before, after;
  };
  std::vector<Sample> samples;
  std::vector<APInt> coefficient(count, APInt(width, 0));
  APInt constant(width, 0);
  auto wide = [&](Term t) { return extended(terms, t, isSigned, width); };
  auto rankOf = [&]() {
    Term rank = terms.bv(constant);
    for (unsigned k = 0; k < count; ++k)
      rank = terms.binary(TermOp::Add, rank,
                          terms.binary(TermOp::Mul, terms.bv(coefficient[k]),
                                       wide(atoms[k])));
    return rank;
  };

  for (unsigned round = 0; round < in.limits.maxCegisRounds; ++round) {
    Term rank = rankOf();
    bool failed = false;
    for (unsigned id : inside) {
      const CutPath &path = in.set.paths[id];
      Aux aux;
      for (unsigned k = 0; k < count; ++k) {
        aux.push_back({"u" + std::to_string(k), wide(atoms[k])});
        aux.push_back({"v" + std::to_string(k),
                       postTerm(program, path, wide(atoms[k]))});
      }
      SmtResponse response = ask(
          descentViolation(program, in.set, in.scope, path, invariantAt(path.from),
                           inside, rank, rank, strict.count(id) != 0),
          aux, /*wantModel=*/true);
      if (response.answer == SmtAnswer::Unsat)
        continue;
      if (response.answer != SmtAnswer::Sat)
        return std::nullopt;
      rememberParameters(response);
      Sample sample{id, {}, {}};
      for (unsigned k = 0; k < count; ++k) {
        auto read = [&](const std::string &name) {
          auto value = response.model.find(name);
          APInt bits(width, 0);
          if (value != response.model.end())
            bits = APInt(width, value->second, 10);
          return bits;
        };
        sample.before.push_back(read("u" + std::to_string(k)));
        sample.after.push_back(read("v" + std::to_string(k)));
      }
      samples.push_back(std::move(sample));
      failed = true;
      break;
    }
    if (!failed)
      return rank;

    std::string script;
    auto coefficientName = [](unsigned k) { return "a" + std::to_string(k); };
    for (unsigned k = 0; k < count; ++k) {
      script += "(declare-const " + coefficientName(k) + " Int)\n";
      script += "(assert (and (<= (- 4) " + coefficientName(k) + ") (<= " +
                coefficientName(k) + " 4)))\n";
    }
    APInt limit = APInt::getOneBitSet(width, sourceWidth + 1);
    script += "(declare-const c Int)\n(assert (and (<= " + smtInteger(-limit) +
              " c) (<= c " + smtInteger(limit) + ")))\n";
    auto linear = [&](const std::vector<APInt> &values, bool withConstant) {
      std::string sum = withConstant ? "c" : "0";
      for (unsigned k = 0; k < count; ++k)
        sum = "(+ " + sum + " (* " + coefficientName(k) + " " +
              smtInteger(values[k]) + "))";
      return sum;
    };
    for (const Sample &sample : samples) {
      script += "(assert (>= (- " + linear(sample.before, false) + " " +
                linear(sample.after, false) + ") " +
                (strict.count(sample.path) ? "1" : "0") + "))\n";
      script += "(assert (>= " + linear(sample.before, true) + " 0))\n";
      script += "(assert (>= " + linear(sample.after, true) + " 0))\n";
    }
    script += "(check-sat)\n";
    if (stats.queries >= in.limits.maxProposerQueries)
      throw BudgetExhausted{};
    ++stats.queries;
    SmtResponse solved = in.backend.check(script, in.limits.solver, /*wantModel=*/true);
    if (solved.answer != SmtAnswer::Sat)
      return std::nullopt;
    auto read = [&](const std::string &name) {
      auto value = solved.model.find(name);
      return value == solved.model.end() ? APInt(width, 0)
                                         : APInt(width, value->second, 10);
    };
    for (unsigned k = 0; k < count; ++k)
      coefficient[k] = read(coefficientName(k));
    constant = read("c");
  }
  return std::nullopt;
}

/// What an affine rank of the SCC is written over: what varies in it, then the
/// values it is compared with; six at most.
std::vector<Term> Proposer::affineAtoms(llvm::ArrayRef<unsigned> component,
                                        llvm::ArrayRef<unsigned> inside) {
  std::vector<Term> atoms;
  auto add = [&](Term t) {
    if (t && t->sort.kind == Sort::BV && !llvm::is_contained(atoms, t) &&
        atoms.size() < 6)
      atoms.push_back(t);
  };
  for (unsigned id : inside)
    for (unsigned s = 0; s < program.state.size(); ++s) {
      Term before = program.state[s].sort.kind == Sort::BV
                        ? terms.state(s, program.state[s].sort)
                        : nullptr;
      Term after = in.set.paths[id].state[s];
      if (before && after && after != before)
        add(before);
    }
  for (Term comparison : leavingComparisons(component))
    for (Term side : comparison->args)
      if (side->op == TermOp::State || side->op == TermOp::Param)
        add(side);
  return atoms;
}

std::vector<std::pair<Term, std::string>>
Proposer::affineRanks(llvm::ArrayRef<unsigned> component,
                      llvm::ArrayRef<unsigned> inside) {
  std::vector<std::pair<Term, std::string>> out;
  std::vector<Term> atoms = affineAtoms(component, inside);
  if (atoms.empty())
    return out;
  for (bool isSigned : {true, false}) {
    std::set<unsigned> all(inside.begin(), inside.end());
    if (auto rank = cegis(atoms, isSigned, inside, all))
      out.push_back({*rank, "T3 bounded affine"});
    if (inside.size() > 1)
      for (unsigned pivot : inside) {
        if (auto rank = cegis(atoms, isSigned, inside, {pivot}))
          out.push_back({*rank, "T3 bounded affine"});
      }
  }
  return out;
}

/// The template of cegis once more, with nothing of it taken from a model.
///
/// cegis asks the solver for coefficients and a constant that fit its samples and
/// takes the model it is given. Which model that is, is the solver's choice, and
/// the search stands or falls with it: for `while (x > 0 && y > 0) (x, y) =
/// (y - 1, x)` the rank is x + y, one solver (Z3 4.8) reaches it, and another
/// (Z3 4.13) finds the coefficients in its first round and then answers every
/// round with the least constant its samples allow, one more than the round
/// before, until the rounds are spent. Here the solver is asked for
/// counterexamples and for nothing else.
///
///   The constant is the largest the template has, 2^(w+1) for atoms of w bits.
///   No other is better. The rank is c + L(atoms) in w + 6 bits, |L| at most
///   24 * 2^w (six atoms, coefficients to 4): with this c it stays below
///   2^(w+6), so it wraps only by being negative, and wherever it is not
///   negative with a smaller c it is not negative with this one. The descent
///   does not read c.
///
///   The coefficients are tried in one order: by the sum of their magnitudes,
///   then atom by atom, each through 1, -1, 2, -2, ..., 0. A candidate that a
///   sample refutes, in exact arithmetic, is passed over; the first one left is
///   put to the solver, and a counterexample is one more sample. That sample
///   refutes the candidate it came from (below 2^(w+6) the bit-vector order is
///   the integers'), so every round moves on.
///
/// What comes of it: a rank that descends and stays in range as an integer is
/// refuted by no sample, whatever the solver answers, so it is reached once the
/// candidates before it are gone, each in one round at most. A result is one
/// more candidate for the checks, as cegis's is.
std::optional<Term> Proposer::leastAffine(llvm::ArrayRef<Term> atoms, bool isSigned,
                                          llvm::ArrayRef<unsigned> inside,
                                          const std::set<unsigned> &strict) {
  unsigned sourceWidth = 0;
  for (Term atom : atoms)
    sourceWidth = std::max(sourceWidth, atom->sort.width);
  const unsigned width = sourceWidth + 6, count = atoms.size();
  // Sums of the samples, exactly: 24 values of `width` bits and the constant.
  const unsigned exact = width + 8;
  const APInt constant = APInt::getOneBitSet(width, sourceWidth + 1);
  auto wide = [&](Term t) { return extended(terms, t, isSigned, width); };

  // The candidates in their order, the null one left out: it descends nowhere.
  using Coefficients = std::array<int, 6>;
  std::vector<Coefficients> candidates;
  for (int norm = 1; norm <= 4 * int(count) &&
                     candidates.size() < in.limits.maxLeastCandidates; ++norm) {
    Coefficients current{};
    std::function<void(unsigned, int)> place = [&](unsigned at, int left) {
      if (candidates.size() >= in.limits.maxLeastCandidates)
        return;
      if (at == count) {
        if (left == 0)
          candidates.push_back(current);
        return;
      }
      // What the atoms after this one can still take.
      const int after = 4 * int(count - at - 1);
      for (int magnitude = 1; magnitude <= std::min(4, left); ++magnitude)
        for (int value : {magnitude, -magnitude})
          if (left - magnitude <= after) {
            current[at] = value;
            place(at + 1, left - magnitude);
          }
      current[at] = 0;
      if (left <= after)
        place(at + 1, left);
    };
    place(0, norm);
  }

  struct Sample {
    bool strict;
    std::vector<APInt> before, after;
  };
  std::vector<Sample> samples;
  auto linear = [&](const Coefficients &a, const std::vector<APInt> &values) {
    APInt sum(exact, 0);
    for (unsigned k = 0; k < count; ++k)
      sum += APInt(exact, a[k], /*isSigned=*/true) * values[k];
    return sum;
  };
  const APInt top = constant.zext(exact), zero(exact, 0), one(exact, 1);
  auto fits = [&](const Coefficients &a) {
    for (const Sample &sample : samples) {
      APInt before = linear(a, sample.before), after = linear(a, sample.after);
      if ((before - after).slt(sample.strict ? one : zero) ||
          (top + before).isNegative() || (top + after).isNegative())
        return false;
    }
    return true;
  };

  size_t next = 0;
  for (unsigned round = 0; round < in.limits.maxLeastRounds; ++round) {
    while (next < candidates.size() && !fits(candidates[next]))
      ++next;
    if (next == candidates.size())
      return std::nullopt;
    const Coefficients &a = candidates[next];
    Term rank = terms.bv(constant);
    for (unsigned k = 0; k < count; ++k)
      if (a[k] != 0)
        rank = terms.binary(TermOp::Add, rank,
                            terms.binary(TermOp::Mul,
                                         terms.bv(APInt(width, a[k], /*isSigned=*/true)),
                                         wide(atoms[k])));
    bool refuted = false;
    for (unsigned id : inside) {
      const CutPath &path = in.set.paths[id];
      Aux aux;
      for (unsigned k = 0; k < count; ++k) {
        aux.push_back({"u" + std::to_string(k), wide(atoms[k])});
        aux.push_back({"v" + std::to_string(k),
                       postTerm(program, path, wide(atoms[k]))});
      }
      SmtResponse response = ask(
          descentViolation(program, in.set, in.scope, path, invariantAt(path.from),
                           inside, rank, rank, strict.count(id) != 0),
          aux, /*wantModel=*/true);
      if (response.answer == SmtAnswer::Unsat)
        continue;
      if (response.answer != SmtAnswer::Sat)
        return std::nullopt;
      rememberParameters(response);
      Sample sample{strict.count(id) != 0, {}, {}};
      for (unsigned k = 0; k < count; ++k) {
        auto read = [&](const std::string &name) {
          auto value = response.model.find(name);
          APInt bits(width, 0);
          if (value != response.model.end())
            bits = APInt(width, value->second, 10);
          return bits.sext(exact);
        };
        sample.before.push_back(read("u" + std::to_string(k)));
        sample.after.push_back(read("v" + std::to_string(k)));
      }
      samples.push_back(std::move(sample));
      refuted = true;
      break;
    }
    if (!refuted)
      return rank;
    ++next; // Its own sample refutes it.
  }
  return std::nullopt;
}

/// The candidates of leastAffine, asked for as affineRanks asks cegis: every path
/// strict, then one path strict at a time; signed, then unsigned.
std::vector<std::pair<Term, std::string>>
Proposer::leastAffineRanks(llvm::ArrayRef<unsigned> component,
                           llvm::ArrayRef<unsigned> inside) {
  std::vector<std::pair<Term, std::string>> out;
  std::vector<Term> atoms = affineAtoms(component, inside);
  if (atoms.empty())
    return out;
  for (bool isSigned : {true, false}) {
    std::set<unsigned> all(inside.begin(), inside.end());
    if (auto rank = leastAffine(atoms, isSigned, inside, all))
      out.push_back({*rank, "T3 bounded affine, least coefficients"});
    if (inside.size() > 1)
      for (unsigned pivot : inside) {
        if (auto rank = leastAffine(atoms, isSigned, inside, {pivot}))
          out.push_back({*rank, "T3 bounded affine, least coefficients"});
      }
  }
  return out;
}

void Proposer::rememberParameters(const SmtResponse &response) {
  if (stats.parameterModels.size() >= in.limits.maxReplayEntries)
    return;
  std::map<unsigned, std::string> values;
  for (const Parameter &p : program.parameters) {
    auto value = response.model.find("p" + std::to_string(p.id));
    if (value != response.model.end())
      values[p.id] = value->second;
  }
  if (std::find(stats.parameterModels.begin(), stats.parameterModels.end(),
                values) == stats.parameterModels.end())
    stats.parameterModels.push_back(std::move(values));
}

bool Proposer::attempt(Term rank, const std::string &origin,
                       llvm::ArrayRef<unsigned> component,
                       llvm::ArrayRef<unsigned> inside, RankLevel &out) {
  if (rankAttempts >= in.limits.maxRankCandidates)
    return false;
  ++rankAttempts;
  ++stats.candidates;
  std::set<unsigned> strict;
  for (unsigned id : inside) {
    const CutPath &path = in.set.paths[id];
    auto violated = [&](bool isStrict) {
      return descentViolation(program, in.set, in.scope, path,
                              invariantAt(path.from), inside, rank, rank, isStrict);
    };
    SmtResponse first = ask(violated(true), {}, /*wantModel=*/true);
    if (first.answer == SmtAnswer::Unsat) {
      strict.insert(id);
      continue;
    }
    if (first.answer == SmtAnswer::Sat)
      rememberParameters(first);
    SmtResponse second = ask(violated(false), {}, /*wantModel=*/true);
    if (second.answer != SmtAnswer::Unsat) {
      if (second.answer == SmtAnswer::Sat)
        rememberParameters(second);
      return false;
    }
  }
  if (strict.empty())
    return false;
  std::vector<unsigned> rest;
  for (unsigned id : inside)
    if (!strict.count(id))
      rest.push_back(id);
  std::vector<RankLevel> children;
  if (!solve(rest, children))
    return false;

  out = RankLevel();
  out.cuts.assign(component.begin(), component.end());
  for (unsigned cut : component)
    out.rank.push_back({cut, rank});
  for (unsigned id : inside) {
    out.paths.push_back(in.set.paths[id].transitions);
    if (strict.count(id))
      out.strict.push_back(in.set.paths[id].transitions);
  }
  out.children = std::move(children);
  out.origin = origin;
  return true;
}

bool Proposer::solveComponent(llvm::ArrayRef<unsigned> component,
                              llvm::ArrayRef<unsigned> inside, RankLevel &out) {
  std::set<Term> tried;
  auto tryAll = [&](const std::vector<std::pair<Term, std::string>> &list) {
    for (const auto &[rank, origin] : list)
      if (rank && tried.insert(rank).second &&
          attempt(rank, origin, component, inside, out))
        return true;
    return false;
  };
  std::vector<std::pair<Term, std::string>> hints;
  for (const RankHint &hint : in.hints)
    if (hint.rank && hint.rank->sort.kind == Sort::BV && !readsMemory(hint.rank))
      hints.push_back({hint.rank, hint.origin});
  // The least coefficients last, and only when nothing before them gave a rank:
  // whatever was proved without them is proved as it was, query for query.
  //
  // The three searches below ask the solver to make their candidates, and attempt
  // takes none once the attempts are spent: then they are not asked at all. What
  // they would have added to the parameter models for the replay is not added.
  auto spent = [&] { return rankAttempts >= in.limits.maxRankCandidates; };
  return tryAll(hints) || tryAll(guardDistances(component)) ||
         (!spent() && tryAll(modularDistances(component, inside))) ||
         (!spent() && tryAll(affineRanks(component, inside))) ||
         (!spent() && tryAll(leastAffineRanks(component, inside)));
}

bool Proposer::solve(llvm::ArrayRef<unsigned> current, std::vector<RankLevel> &out) {
  llvm::SmallVector<std::pair<unsigned, unsigned>> edges;
  for (unsigned id : current)
    edges.push_back({in.set.paths[id].from, in.set.paths[id].to});
  for (const auto &component : cyclicComponents(program.locationCount, edges)) {
    std::vector<unsigned> inside;
    for (unsigned id : current)
      if (llvm::is_contained(component, in.set.paths[id].from) &&
          llvm::is_contained(component, in.set.paths[id].to))
        inside.push_back(id);
    RankLevel level;
    if (!solveComponent(component, inside, level)) {
      if (stats.failure.empty()) {
        stats.failure = "no rank for the SCC at L" + std::to_string(component[0]);
      }
      return false;
    }
    out.push_back(std::move(level));
  }
  return true;
}

std::optional<std::vector<RankLevel>>
Proposer::levels(const std::map<unsigned, Term> &invariants) {
  known = invariants;
  std::vector<unsigned> everyCutPath;
  for (const CutPath &path : in.set.paths)
    if (!path.fromEntry && path.to != program.exitLocation())
      everyCutPath.push_back(path.id);
  std::vector<RankLevel> result;
  try {
    if (solve(everyCutPath, result))
      return result;
  } catch (const BudgetExhausted &) {
    stats.failure = "rank search ran out of queries";
  }
  return std::nullopt;
}

} // namespace

namespace mlir::generalized_gemm {

std::map<unsigned, Term> discoverInvariants(const ProposalInput &input,
                                            ProposalStatistics &statistics) {
  return Proposer(input, statistics).invariants();
}

std::optional<std::vector<RankLevel>>
proposeRankLevels(const ProposalInput &input,
                  const std::map<unsigned, Term> &invariants,
                  ProposalStatistics &statistics) {
  return Proposer(input, statistics).levels(invariants);
}

std::optional<std::map<unsigned, Term>>
strengthenInvariants(const ProposalInput &input,
                     const std::map<unsigned, Term> &invariants,
                     ProposalStatistics &statistics) {
  return Proposer(input, statistics).strengthen(invariants);
}

} // namespace mlir::generalized_gemm
