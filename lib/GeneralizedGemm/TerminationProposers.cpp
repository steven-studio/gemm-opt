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
        terms(*input.program.terms),
        anyInput(llvm::any_of(input.program.parameters, [](const Parameter &p) {
          return p.kind == Parameter::Input;
        })) {}

  std::map<unsigned, Term> invariants();
  std::optional<std::vector<RankLevel>> levels(std::map<unsigned, Term> &invariants);
  std::optional<std::map<unsigned, Term>> strengthen(const std::map<unsigned, Term> &invariants);
  std::optional<std::map<unsigned, Term>> bitGuarded();

private:
  /// Whether `t` names the parameter of a pure input call (Parameter::Input). The checker
  /// refuses an invariant or a rank that does, so none is proposed: the parameter is the
  /// value of one call, and the next call returns another.
  bool namesInput(Term t) {
    if (!anyInput)
      return false;
    llvm::DenseSet<Term> seen;
    std::function<bool(Term)> visit = [&](Term n) {
      if (!seen.insert(n).second)
        return false;
      if (n->op == TermOp::Param && n->index < program.parameters.size() &&
          program.parameters[n->index].kind == Parameter::Input)
        return true;
      return llvm::any_of(n->args, visit);
    };
    return visit(t);
  }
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
  /// The same with a rank of its own at each cut of the component.
  /// `decided`: a path whose strict descent the solver does not decide ends the attempt
  /// (its weak descent is not asked): T5's ranks are wide, and a query that is cancelled
  /// costs seconds.
  bool attempt(const std::map<unsigned, Term> &ranks, const std::string &origin,
               llvm::ArrayRef<unsigned> component,
               llvm::ArrayRef<unsigned> inside, RankLevel &out, bool decided = false);
  // T5: a linear rank per cut, and the relations between the cuts' variables it may need.
  using CutRanks = std::map<unsigned, Term>;
  std::optional<CutRanks> perCutFarkas(bool isSigned, llvm::ArrayRef<unsigned> component,
                                       llvm::ArrayRef<unsigned> inside, bool allStrict);
  bool perCutRanks(llvm::ArrayRef<unsigned> component, llvm::ArrayRef<unsigned> inside,
                   RankLevel &out);
  bool relateCuts(llvm::ArrayRef<unsigned> component);
  std::set<unsigned> related; // The components relateCuts was run for, by their first cut.
  std::vector<std::pair<Term, std::string>>
  guardDistances(llvm::ArrayRef<unsigned> component);
  std::vector<std::pair<Term, std::string>>
  modularDistances(llvm::ArrayRef<unsigned> component,
                   llvm::ArrayRef<unsigned> inside);
  // T2p: the modular distance of a variable whose step depends on its residue class.
  /// The step of one variable by its residue modulo 2^bits, sampled from models: one per
  /// path and class. Nothing here is proved: a step that is not what the sample says gives
  /// a rank that the checks reject.
  struct ResidueTable {
    Term variable = nullptr;
    unsigned bits = 0;                      // The classes are x mod 2^bits.
    std::vector<std::optional<APInt>> step; // By class. nullopt: no path is enabled there.
  };
  /// A step c and an offset per class with y = x + offset[x mod 2^bits] stepping by c on
  /// every sampled class: y' = y + c (mod 2^w). Where c is even the offsets are those of the
  /// classes on the cycles only, and a class off them has the steps that lead it to one:
  /// their sum (toCycle, the cycle class's offset included) and their number (depth).
  struct PeriodicSolution {
    APInt c;
    std::vector<APInt> offset;
    std::vector<APInt> toCycle;
    std::vector<unsigned> depth;
    std::vector<bool> onCycle;
  };
  std::optional<ResidueTable> residueSteps(Term variable, unsigned bits,
                                           llvm::ArrayRef<unsigned> inside);
  static std::vector<PeriodicSolution> solvePeriodic(const ResidueTable &table);
  Term classOffset(Term value, unsigned bits, llvm::ArrayRef<APInt> byClass);
  Term evenStepDistance(const ResidueTable &table, const ResidueTable *fine,
                        const PeriodicSolution &solution, Term target);
  std::vector<std::pair<Term, std::string>>
  periodicDistances(llvm::ArrayRef<unsigned> component,
                    llvm::ArrayRef<unsigned> inside);
  // T2p: which residue classes modulo 8 a loop-carried variable is ever in.
  bool residueInvariants(std::map<unsigned, CandidateList> &active);
  std::vector<std::pair<Term, std::string>>
  affineRanks(llvm::ArrayRef<unsigned> component,
              llvm::ArrayRef<unsigned> inside);
  std::optional<Term> cegis(llvm::ArrayRef<Term> atoms, bool isSigned,
                            llvm::ArrayRef<unsigned> inside,
                            const std::set<unsigned> &strict);
  std::vector<Term> affineAtoms(llvm::ArrayRef<unsigned> component,
                                llvm::ArrayRef<unsigned> inside);
  std::vector<std::pair<Term, std::string>>
  piecewiseRanks(llvm::ArrayRef<unsigned> component, llvm::ArrayRef<unsigned> inside);
  std::vector<std::pair<Term, std::string>>
  farkasRanks(llvm::ArrayRef<unsigned> component, llvm::ArrayRef<unsigned> inside);
  std::optional<Term> farkasRank(bool isSigned, llvm::ArrayRef<unsigned> inside,
                                 const std::set<unsigned> &strict);
  SmtResponse solveScript(const std::string &script); // one proposer query
  std::vector<Term> leavingComparisons(llvm::ArrayRef<unsigned> component);
  void rememberParameters(const SmtResponse &response);

  const ProposalInput &in;
  ProposalStatistics &stats;
  const SemanticProgram &program;
  TermContext &terms;
  bool anyInput = false; // Whether the program has a pure input call.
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
    if (p.kind != Parameter::Input && p.sort.kind == Sort::BV && ordered.size() < 10)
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
    if (t && !namesInput(t) && unique.insert(t).second)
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
        if (p.kind != Parameter::Input && p.sort.kind == Sort::BV && rhs.size() < 4)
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
  // "s is below the extent d", unsigned, for the states a run at the cut may still read and
  // each extent that is a parameter (a memory whose size the caller gives), sixteen at most.
  // An offset that the loop does not move (where a string's end was written) is such a state,
  // and that it is in range is what puts every offset at or under it in range. Made last: a
  // program with no such extent gets no candidate here, and the lists above are as they were.
  {
    auto found = live.find(cut);
    unsigned made = 0;
    for (const Parameter &p : program.parameters) {
      if (p.kind != Parameter::Dimension || p.sort.kind != Sort::BV || found == live.end())
        continue;
      for (unsigned id : found->second) {
        const StateVar &state = program.state[id];
        if (state.sort != p.sort || made >= 16)
          continue;
        addFact(terms.icmp(Predicate::Ult, terms.state(id, state.sort), terms.param(p.id, p.sort)));
        ++made;
      }
    }
  }
  // Sums with an extent d that is a parameter, for the states a run at the cut may still read
  // and that a loop carries: a state x of d's width and a narrower state y, extended with its
  // sign and without. They are an offset into the memory and the count of what is left of it,
  // an int beside a 64-bit offset, and relation 6 makes sums only of variables of one width.
  // Going up (dst++ while n--): x + y == d. Going down from the last element (dst-- while
  // n--): x + 1 == y, and y <= d, unsigned, which puts x below d.
  // Sixty at most, after everything else, and none for a program with no such extent.
  // (Not made: x + y + 1 == d for two states of d's width, one offset going down as the other
  // goes up. Tried on SV-COMP's cstrcpy_mixed_alloca, the one task found that needs it: kept,
  // it left the checker's O4 of the rank undecided by the solver, where without it the
  // program is proven under a condition.)
  {
    auto found = live.find(cut);
    unsigned made = 0;
    auto carried = [&](unsigned id) { return program.state[id].loopCarried && program.state[id].sort.kind == Sort::BV; };
    for (const Parameter &p : program.parameters) {
      if (p.kind != Parameter::Dimension || p.sort.kind != Sort::BV || found == live.end())
        continue;
      Term extent = terms.param(p.id, p.sort), one = terms.bv(APInt(p.sort.width, 1));
      for (unsigned x : found->second) {
        if (!carried(x) || program.state[x].sort != p.sort)
          continue;
        Term offset = terms.state(x, p.sort);
        for (unsigned y : found->second) {
          const StateVar &other = program.state[y];
          if (!carried(y))
            continue;
          if (other.sort.width < p.sort.width && made + 6 <= 60) {
            Term count = terms.state(y, other.sort);
            for (Term wide : {terms.sext(count, p.sort.width), terms.zext(count, p.sort.width)}) {
              addFact(terms.icmp(Predicate::Eq, terms.binary(TermOp::Add, offset, wide), extent));
              addFact(terms.icmp(Predicate::Eq, terms.binary(TermOp::Add, offset, one), wide));
              addFact(terms.icmp(Predicate::Ule, wide, extent));
            }
            made += 6;
          }
        }
      }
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

// Invariants under a one-bit state, for a function the whole analysis left without an answer
// (bitGuardedInvariants, called last by analyzeTermination, and only with the environment
// variable GG_TERM_BIT_INVARIANTS set). At each cut, with the candidates Houdini starts from
// (invariantCandidates), for each one-bit loop-carried state b that is live there (two at
// most) and each candidate c:  "b implies c"  and  "not b implies c".  Houdini then drops
// what a model falsifies, as in invariants(). A fact that holds only once a flag is set
// (the value of a cell from its first write on) is none of the plain candidates.
// nullopt where no cut has such a state: nothing is asked, and the analysis ends as it did.
// Candidates like the others: what is kept goes to checkCertificate with the ranks.
std::optional<std::map<unsigned, Term>> Proposer::bitGuarded() {
  if (in.cuts.empty())
    return std::nullopt;
  live = liveStates();
  loop = loopOf();
  std::map<unsigned, std::vector<Term>> bits;
  for (unsigned cut : in.cuts)
    for (unsigned id : live[cut])
      if (program.state[id].loopCarried && program.state[id].sort.kind == Sort::BV &&
          program.state[id].sort.width == 1 && bits[cut].size() < 2)
        bits[cut].push_back(terms.state(id, program.state[id].sort));
  if (llvm::all_of(bits, [](const auto &entry) { return entry.second.empty(); }))
    return std::nullopt;
  std::map<unsigned, CandidateList> active;
  for (unsigned cut : in.cuts) {
    active[cut] = invariantCandidates(cut);
    CandidateList plain = active[cut];
    llvm::DenseSet<Term> unique(plain.begin(), plain.end());
    for (Term b : bits[cut])
      for (Term c : plain)
        for (Term fact : {terms.logicalOr(terms.logicalNot(b), c), terms.logicalOr(b, c)})
          if (unique.insert(fact).second)
            active[cut].push_back(fact);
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
    return std::nullopt;
  }
  std::map<unsigned, Term> result;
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
      if (p.kind != Parameter::Input)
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
  bool residues = false;
  try {
    residues = in.limits.periodicRanks && residueInvariants(active);
  } catch (const BudgetExhausted &) {
    // Nothing of an unfinished pass is kept: residueInvariants adds at its end only.
  }
  size_t added = 0;
  std::map<unsigned, Term> result;
  for (unsigned cut : in.cuts) {
    added += active[cut].size() - before[cut];
    result[cut] = conjunction(active[cut]);
  }
  // Only a stall closed by what it kept makes a rank possible where there was none; the
  // ranks are not searched again for anything less.
  // A class that a variable is never in can make T2p's rank one (periodicDistances).
  if (!added || (!cegisClosed && !residues))
    return std::nullopt;
  stats.invariantsKept += added;
  return result;
}

/// T2p's invariants, for a rank search that found nothing: "x is not in class r modulo 8"
/// (modulo 2^(w-1) of a variable narrower than four bits) for each loop-carried variable of
/// a cut, four at most, and each r. A loop that adds 5, 1, 1, 1 by the class modulo 4 from 0
/// is only ever at 0, 5, 6, 7 modulo 8, and from 4 modulo 8 it does not end: without that
/// fact it has no rank at all.
///
/// Houdini over these candidates alone: `active` (what is kept so far) is assumed at the
/// source of every path and never dropped; a candidate that a path can falsify goes, until
/// none does. An answer that is neither sat nor unsat drops every candidate of that cut.
/// What is left is added to `active`; true when that is anything. Like every invariant here
/// it is a suggestion, checked again with the certificate.
bool Proposer::residueInvariants(std::map<unsigned, CandidateList> &active) {
  std::map<unsigned, CandidateList> candidates;
  for (unsigned cut : in.cuts) {
    unsigned variables = 0;
    for (const StateVar &s : program.state) {
      if (!s.loopCarried || s.location != cut || s.sort.kind != Sort::BV ||
          s.sort.width < 2 || variables == 4)
        continue;
      ++variables;
      unsigned bits = std::min(3u, s.sort.width - 1);
      Term x = terms.state(s.id, s.sort);
      Term low = terms.binary(TermOp::And, x, terms.bv(APInt::getLowBitsSet(s.sort.width, bits)));
      for (unsigned r = 0; r < (1u << bits); ++r)
        candidates[cut].push_back(
            guarded(terms.icmp(Predicate::Ne, low, terms.bv(APInt(s.sort.width, r)))));
    }
  }
  if (candidates.empty())
    return false;
  auto all = [&](unsigned cut) {
    Term kept = conjunction(active[cut]);
    auto found = candidates.find(cut);
    return found == candidates.end() ? kept
                                     : terms.logicalAnd(kept, conjunction(found->second));
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (const CutPath &path : in.set.paths) {
      auto found = candidates.find(path.to);
      if (path.to == program.exitLocation() || found == candidates.end())
        continue;
      CandidateList &targets = found->second;
      while (!targets.empty()) {
        Aux aux;
        for (unsigned i = 0; i < targets.size(); ++i)
          aux.push_back({"h" + std::to_string(i), postTerm(program, path, targets[i])});
        Term source = path.fromEntry ? terms.boolean(true) : all(path.from);
        SmtResponse response = ask(
            invariantViolation(program, in.scope, path, source, conjunction(targets)), aux,
            /*wantModel=*/true);
        if (response.answer == SmtAnswer::Unsat)
          break;
        CandidateList kept;
        if (response.answer == SmtAnswer::Sat)
          for (unsigned i = 0; i < targets.size(); ++i) {
            auto value = response.model.find("h" + std::to_string(i));
            if (value != response.model.end() && value->second == "1")
              kept.push_back(targets[i]);
          }
        if (kept.size() == targets.size())
          kept.clear(); // The model excuses nothing: keep no guess.
        targets = std::move(kept);
        changed = true;
      }
    }
  }
  bool any = false;
  for (auto &[cut, list] : candidates)
    for (Term kept : list) {
      active[cut].push_back(kept);
      any = true;
    }
  return any;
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

/// T2p, the samples. For each class r of x modulo 2^bits and each path of the SCC: one
/// model of "the path is enabled and x is in r", and x' - x in it. Two paths (or none) may
/// be enabled in a class; two different steps in one class give no table at this modulus.
std::optional<Proposer::ResidueTable>
Proposer::residueSteps(Term variable, unsigned bits, llvm::ArrayRef<unsigned> inside) {
  unsigned width = variable->sort.width;
  ResidueTable table;
  table.variable = variable;
  table.bits = bits;
  table.step.resize(size_t(1) << bits);
  Term mask = terms.bv(APInt::getLowBitsSet(width, bits));
  Term low = terms.binary(TermOp::And, variable, mask);
  for (unsigned id : inside) {
    const CutPath &path = in.set.paths[id];
    Aux aux{{"d", terms.binary(TermOp::Sub, postTerm(program, path, variable), variable)}};
    Term enabled = terms.logicalAnd(
        terms.logicalAnd(in.scope, invariantAt(path.from)), path.condition);
    for (unsigned r = 0; r < table.step.size(); ++r) {
      Term inClass = terms.icmp(Predicate::Eq, low, terms.bv(APInt(width, r)));
      SmtResponse response =
          ask(terms.logicalAnd(enabled, inClass), aux, /*wantModel=*/true);
      if (response.answer == SmtAnswer::Unsat)
        continue;
      if (response.answer != SmtAnswer::Sat)
        return std::nullopt;
      auto value = response.model.find("d");
      APInt delta(width, 0);
      if (value != response.model.end())
        delta = APInt(width, value->second, 10);
      if (table.step[r] && *table.step[r] != delta)
        return std::nullopt; // The class does not decide the step.
      table.step[r] = delta;
    }
  }
  return table;
}

/// T2p, the arithmetic: no query. With a_r the step of class r and s(r) = (r + a_r) mod m
/// the class after it (a function of r because m divides 2^w), y = x + offset[x mod m]
/// steps by c on every class when
///     offset[s(r)] - offset[r] + a_r = c   (mod 2^w)   for every sampled r.
/// Around a cycle of s of length L and step sum S that is L*c = S (mod 2^w): with
/// L = 2^l * q, q odd, it has a solution when 2^l divides S, c = (S >> l) * q^-1 modulo
/// 2^(w-l), and c is odd exactly when the lowest set bit of S is bit l. The w-l low bits of
/// c are then fixed and the l high ones free; every cycle must agree. Two values of c are
/// returned at most: the free bits zero, and the top bit set.
///
/// An odd c: off the cycles the offsets follow backwards from the equation; a class that no
/// sample reached has offset 0 and constrains nothing. An even c (c = 2^e * o): the offsets
/// are kept for the classes on the cycles, and a class off them is described by the steps
/// that lead it to a cycle (toCycle, depth), because the rank of an even c has room to count
/// those steps apart (evenStepDistance).
std::vector<Proposer::PeriodicSolution>
Proposer::solvePeriodic(const ResidueTable &table) {
  std::vector<PeriodicSolution> out;
  const unsigned width = table.variable->sort.width;
  const unsigned m = table.step.size();
  if (table.bits >= width)
    return out;
  auto next = [&](unsigned r) {
    return unsigned((APInt(width, r) + *table.step[r]).getLoBits(table.bits).getZExtValue());
  };
  // The cycles of s among the sampled classes.
  std::vector<std::vector<unsigned>> cycles;
  std::vector<int> mark(m, 0); // 0 unseen, 1 on the walk, 2 done
  for (unsigned start = 0; start < m; ++start) {
    std::vector<unsigned> walk;
    unsigned r = start;
    while (table.step[r] && mark[r] == 0) {
      mark[r] = 1;
      walk.push_back(r);
      r = next(r);
    }
    if (table.step[r] && mark[r] == 1) {
      auto at = std::find(walk.begin(), walk.end(), r);
      cycles.emplace_back(at, walk.end());
    }
    for (unsigned seen : walk)
      mark[seen] = 2;
  }
  if (cycles.empty())
    return out;
  unsigned known = 0; // Low bits of c that the cycles fix.
  APInt c(width, 0);
  for (const auto &cycle : cycles) {
    APInt sum(width, 0);
    for (unsigned r : cycle)
      sum += *table.step[r];
    unsigned length = cycle.size(), l = llvm::countr_zero(length);
    if (sum.isZero() || sum.countr_zero() < l)
      return out; // No c at all.
    unsigned bits = width - l;
    APInt odd(width, length >> l);
    APInt value = (sum.lshr(l) * odd.multiplicativeInverse()).getLoBits(bits);
    unsigned common = std::min(known, bits);
    if (c.getLoBits(common) != value.getLoBits(common))
      return out; // Two cycles want different steps.
    if (bits > known) {
      known = bits;
      c = value;
    }
  }
  std::vector<APInt> steps{c};
  if (known < width) {
    APInt high = c;
    high.setBit(width - 1);
    steps.push_back(high);
  }
  for (const APInt &step : steps) {
    if (step.isZero())
      continue;
    PeriodicSolution solution;
    solution.c = step;
    solution.offset.assign(m, APInt(width, 0));
    solution.toCycle.assign(m, APInt(width, 0));
    solution.depth.assign(m, 0);
    solution.onCycle.assign(m, false);
    std::vector<bool> set(m, false);
    for (unsigned r = 0; r < m; ++r)
      if (!table.step[r])
        set[r] = true;
    for (const auto &cycle : cycles) {
      set[cycle[0]] = true;
      solution.onCycle[cycle[0]] = true;
      for (unsigned k = 0; k + 1 < cycle.size(); ++k) {
        solution.offset[cycle[k + 1]] =
            solution.offset[cycle[k]] + step - *table.step[cycle[k]];
        set[cycle[k + 1]] = true;
        solution.onCycle[cycle[k + 1]] = true;
      }
    }
    for (unsigned r = 0; r < m; ++r)
      if (solution.onCycle[r])
        solution.toCycle[r] = solution.offset[r];
    for (bool changed = true; changed;) {
      changed = false;
      for (unsigned r = 0; r < m; ++r)
        if (!set[r] && set[next(r)]) {
          unsigned to = next(r);
          solution.offset[r] = solution.offset[to] + *table.step[r] - step;
          solution.toCycle[r] = solution.toCycle[to] + *table.step[r];
          solution.depth[r] = solution.depth[to] + 1;
          set[r] = changed = true;
        }
    }
    out.push_back(std::move(solution));
  }
  return out;
}

/// byClass[value mod 2^bits], as a chain of ite over the classes.
Term Proposer::classOffset(Term value, unsigned bits, llvm::ArrayRef<APInt> byClass) {
  unsigned width = value->sort.width;
  Term low = terms.binary(TermOp::And, value, terms.bv(APInt::getLowBitsSet(width, bits)));
  Term offset = terms.bv(byClass[0]);
  for (unsigned r = 1; r < byClass.size(); ++r)
    if (byClass[r] != byClass[0])
      offset = terms.ite(terms.icmp(Predicate::Eq, low, terms.bv(APInt(width, r))),
                         terms.bv(byClass[r]), offset);
  return offset;
}

/// T2p where the common step c = 2^e * o is even (x += 3 where x is even, x += 6 where it
/// is odd: c = 6). y = x + toCycle[x mod m] then keeps its e low bits, the classes off the
/// cycles are left after depth steps, and with o^-1 the inverse of o
///     ((o^-1 * ceil((T - y(x)) / 2^e)) mod 2^(w-e)) + depth[x mod m]
/// falls by one at every step: the quotient by 2^e falls by o modulo 2^(w-e) whatever the
/// low bits of T - y are, and the w-e bits leave room for the depth above them. It is zero
/// where y(x) is T or up to 2^e - 1 above it.
///
/// T is where the run leaves: the first value at or above `target` that is in a class the
/// variable is ever in on a cycle, in the coordinate y. Which classes modulo 2^fine.bits
/// those are is read from `fine` (the classes with a sample, under the invariants kept: see
/// residueInvariants); without it every class counts. Nothing of this is proved here.
Term Proposer::evenStepDistance(const ResidueTable &table, const ResidueTable *fine,
                                const PeriodicSolution &solution, Term target) {
  Term x = table.variable;
  const unsigned width = x->sort.width, m = table.step.size();
  const unsigned e = solution.c.countr_zero();
  if (e == 0 || e + 1 >= width)
    return nullptr;
  unsigned deepest = 0;
  for (unsigned d : solution.depth)
    deepest = std::max(deepest, d);
  if (width < 64 && (uint64_t(1) << (width - e)) + deepest > (uint64_t(1) << width))
    return nullptr; // No room for the depth.
  const unsigned fineBits = fine ? fine->bits : table.bits;
  const unsigned classes = 1u << fineBits;
  // The first class at or after each one that is reached and on a cycle.
  std::vector<APInt> toTarget(classes, APInt(width, 0));
  for (unsigned r = 0; r < classes; ++r) {
    unsigned d = 0;
    for (; d < classes; ++d) {
      unsigned at = (r + d) % classes;
      if ((!fine || fine->step[at]) && solution.onCycle[at % m])
        break;
    }
    if (d == classes)
      return nullptr;
    toTarget[r] = APInt(width, d) + solution.toCycle[((r + d) % classes) % m];
  }
  std::vector<APInt> depth;
  for (unsigned d : solution.depth)
    depth.push_back(APInt(width, d));
  Term y = terms.binary(TermOp::Add, x, classOffset(x, table.bits, solution.toCycle));
  Term t = terms.binary(TermOp::Add, target, classOffset(target, fineBits, toTarget));
  Term distance = terms.binary(TermOp::Sub, t, y);
  Term quotient = terms.binary(
      TermOp::LShr,
      terms.binary(TermOp::Add, distance, terms.bv(APInt::getLowBitsSet(width, e))),
      terms.bv(APInt(width, e)));
  Term steps = terms.binary(
      TermOp::And,
      terms.binary(TermOp::Mul, terms.bv(solution.c.lshr(e).multiplicativeInverse()),
                   quotient),
      terms.bv(APInt::getLowBitsSet(width, width - e)));
  return terms.binary(TermOp::Add, steps, classOffset(x, table.bits, depth));
}

/// T2p: T2 for a variable whose step is not one constant but one constant per residue
/// class modulo 2, 4 or 8 (x += 3 where x is even, x += 7 where it is odd). In the
/// coordinate y of solvePeriodic every path steps by the same odd c, so
///     c^-1 * (y(t) - y(x))   (mod 2^w)
/// is the number of steps until x is t, and falls by exactly one where it is not zero:
/// T2's argument, with no overflow argument either. Whether the samples were the steps,
/// whether the guard keeps x from t, and whether t stays where it is: descent decides
/// (attempt here, O5 and O6 in the checker).
std::vector<std::pair<Term, std::string>>
Proposer::periodicDistances(llvm::ArrayRef<unsigned> component,
                            llvm::ArrayRef<unsigned> inside) {
  std::vector<std::pair<Term, std::string>> out;
  std::vector<Term> atoms = leavingComparisons(component);
  std::vector<Term> variables;
  for (Term atom : atoms)
    for (Term side : atom->args)
      if (side->op == TermOp::State && !llvm::is_contained(variables, side))
        variables.push_back(side);
  for (Term x : variables) {
    unsigned width = x->sort.width;
    for (unsigned bits = 1; bits <= 3 && bits < width; ++bits) {
      std::optional<ResidueTable> table = residueSteps(x, bits, inside);
      if (!table)
        continue; // The classes are too coarse, or the solver did not say: a finer modulus.
      // A table at this modulus is the table at every finer one. One step everywhere is
      // T2's case, and T2 came before.
      const std::optional<APInt> *first = nullptr;
      bool uniform = true;
      for (const auto &step : table->step)
        if (step) {
          if (first && **first != *step)
            uniform = false;
          if (!first)
            first = &step;
        }
      if (!first || uniform)
        break;
      Term one = terms.bv(APInt(width, 1));
      std::vector<Term> targets;
      auto target = [&](Term t) {
        if (t->sort == x->sort && !llvm::is_contained(targets, t))
          targets.push_back(t);
      };
      for (Term atom : atoms) {
        if (atom->args[0] != x && atom->args[1] != x)
          continue;
        Term other = atom->args[0] == x ? atom->args[1] : atom->args[0];
        target(other);
        Predicate p = (Predicate)atom->aux;
        if (p == Predicate::Sle || p == Predicate::Ule || p == Predicate::Sge ||
            p == Predicate::Uge) {
          // x <= t leaves at t + 1, x >= t at t - 1.
          target(terms.binary(TermOp::Add, other, one));
          target(terms.binary(TermOp::Sub, other, one));
        }
      }
      target(terms.bv(APInt(width, 0)));
      std::optional<ResidueTable> fine; // asked for once, and only for an even step
      bool fineAsked = false;
      for (const PeriodicSolution &solution : solvePeriodic(*table)) {
        if (!solution.c[0]) {
          if (!fineAsked) {
            fineAsked = true;
            unsigned fineBits = std::min(3u, width - 1);
            if (fineBits > bits)
              fine = residueSteps(x, fineBits, inside);
          }
          for (Term t : targets)
            if (Term rank = evenStepDistance(*table, fine ? &*fine : nullptr, solution, t))
              out.push_back({rank, "T2p periodic distance"});
          continue;
        }
        // c^-1 * (y(t) - y(x)), written with the offsets already multiplied by c^-1 and
        // outside the product: c^-1 * (t - x) + k[t mod m] - k[x mod m], k = c^-1 * offset.
        // The same value. The solver is left one product of a difference and constants to
        // choose between, and no product of a choice (measured at 64 bits:
        // docs/GENERALIZED_GEMM_G2B_P1.md).
        APInt inverse = solution.c.multiplicativeInverse();
        std::vector<APInt> scaled;
        for (const APInt &offset : solution.offset)
          scaled.push_back(inverse * offset);
        Term kx = classOffset(x, bits, scaled);
        for (Term t : targets)
          out.push_back(
              {terms.binary(TermOp::Sub,
                            terms.binary(TermOp::Add,
                                         terms.binary(TermOp::Mul, terms.bv(inverse),
                                                      terms.binary(TermOp::Sub, t, x)),
                                         classOffset(t, bits, scaled)),
                            kx),
               "T2p periodic distance"});
      }
      break;
    }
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

/// An integer the solver wrote in decimal ("-12"), or a rational ("-3/2", "4/1"), exactly: the
/// numerator and the denominator, of `width` bits each, the denominator positive. False where
/// the text is neither or does not fit.
static bool parseRational(const std::string &text, unsigned width, APInt &numerator,
                          APInt &denominator) {
  size_t slash = text.find('/');
  std::string top = text.substr(0, slash), bottom = slash == std::string::npos
                                                         ? std::string("1")
                                                         : text.substr(slash + 1);
  auto parse = [&](const std::string &digits, APInt &out) {
    bool negative = !digits.empty() && digits[0] == '-';
    std::string body = negative ? digits.substr(1) : digits;
    if (body.empty() || body.size() * 4 + 2 > width ||
        !std::all_of(body.begin(), body.end(), [](char c) { return c >= '0' && c <= '9'; }))
      return false;
    out = APInt(width, body, 10);
    if (negative)
      out.negate();
    return true;
  };
  return parse(top, numerator) && parse(bottom, denominator) && denominator.isStrictlyPositive();
}

/// c + sum a_k * atom_k, the atoms extended by their sign or not, in as many bits as the
/// coefficients need: wherever the atoms are, |c| + sum |a_k| * 2^w (w the widest atom) is
/// below 2^(W-1), so the sum is the integer's own value in W bits, and it wraps only by
/// being negative. There is no bound on the coefficients; the width follows them.
static Term affineRank(TermContext &terms, llvm::ArrayRef<Term> atoms,
                       llvm::ArrayRef<APInt> coefficient, const APInt &constant,
                       bool isSigned, unsigned atLeast = 0) {
  unsigned sourceWidth = 0, given = constant.getBitWidth();
  for (Term atom : atoms)
    sourceWidth = std::max(sourceWidth, atom->sort.width);
  for (const APInt &a : coefficient)
    given = std::max(given, a.getBitWidth());
  const unsigned sum = given + sourceWidth + 8 + llvm::Log2_32_Ceil(atoms.size() + 1);
  APInt magnitude = constant.sext(sum).abs();
  for (const APInt &a : coefficient)
    magnitude += a.sext(sum).abs().shl(sourceWidth);
  // `atLeast`: the ranks of one SCC have one width, so the widest of them is given here.
  const unsigned width =
      std::max({magnitude.getActiveBits() + 2, sourceWidth + 2, atLeast});
  auto fit = [&](const APInt &value) { return value.sext(sum).sextOrTrunc(width); };
  Term rank = terms.bv(fit(constant));
  for (unsigned k = 0; k < atoms.size(); ++k)
    if (!coefficient[k].isZero())
      rank = terms.binary(TermOp::Add, rank,
                          terms.binary(TermOp::Mul, terms.bv(fit(coefficient[k])),
                                       extended(terms, atoms[k], isSigned, width)));
  return rank;
}

SmtResponse Proposer::solveScript(const std::string &script) {
  if (stats.queries >= in.limits.maxProposerQueries)
    throw BudgetExhausted{};
  ++stats.queries;
  return in.backend.check(script, in.limits.solver, /*wantModel=*/true);
}

/// Coefficients from concrete descent failures. Samples prove nothing: a
/// result here is one more candidate for the checks. The coefficients and the
/// constant are integers with no bound: the rank's width follows them (affineRank).
std::optional<Term> Proposer::cegis(llvm::ArrayRef<Term> atoms, bool isSigned,
                                    llvm::ArrayRef<unsigned> inside,
                                    const std::set<unsigned> &strict) {
  unsigned sourceWidth = 0;
  for (Term atom : atoms)
    sourceWidth = std::max(sourceWidth, atom->sort.width);
  // The samples: each atom's value, extended by one bit, holds it as an integer.
  const unsigned sampled = sourceWidth + 1, count = atoms.size();
  struct Sample {
    unsigned path;
    std::vector<APInt> before, after;
  };
  std::vector<Sample> samples;
  std::vector<APInt> coefficient(count, APInt(sampled, 0));
  APInt constant(sampled, 0);
  auto wide = [&](Term t) { return extended(terms, t, isSigned, sampled); };

  for (unsigned round = 0; round < in.limits.maxCegisRounds; ++round) {
    Term rank = affineRank(terms, atoms, coefficient, constant, isSigned);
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
          APInt bits(sampled, 0);
          if (value != response.model.end())
            bits = APInt(sampled, value->second, 10);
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
    for (unsigned k = 0; k < count; ++k)
      script += "(declare-const " + coefficientName(k) + " Int)\n";
    script += "(declare-const c Int)\n";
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
    SmtResponse solved = solveScript(script);
    if (solved.answer != SmtAnswer::Sat)
      return std::nullopt;
    // Integers of any size: as wide as the longest the model holds.
    unsigned width = sampled;
    for (const auto &[name, value] : solved.model)
      width = std::max<unsigned>(width, value.size() * 4 + 8);
    auto read = [&](const std::string &name) {
      APInt numerator(width, 0), denominator(width, 1);
      auto value = solved.model.find(name);
      if (value != solved.model.end() &&
          !parseRational(value->second, width, numerator, denominator))
        numerator = APInt(width, 0);
      return numerator;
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
      out.push_back({*rank, "T3 affine, CEGIS"});
    if (inside.size() > 1)
      for (unsigned pivot : inside) {
        if (auto rank = cegis(atoms, isSigned, inside, {pivot}))
          out.push_back({*rank, "T3 affine, CEGIS"});
      }
  }
  return out;
}

/// T6: values that may only go down, with no bound asked of the guard. Over the atoms of
/// the affine search, read as signed numbers of w bits and written in w + 3: v and -v, |v|,
/// then for two of them min, max, their negations and |a - b|. Each is within 2^w of zero,
/// and 2^(w+1) is added, so the candidate is its own value as an unsigned number and goes
/// down exactly where the value does. Nothing here is proved: attempt asks, path by path,
/// whether the candidate goes down, and a candidate that goes down on some paths and never
/// up on the others is the first component of a lexicographic rank, as for every family.
std::vector<std::pair<Term, std::string>>
Proposer::piecewiseRanks(llvm::ArrayRef<unsigned> component,
                         llvm::ArrayRef<unsigned> inside) {
  std::vector<std::pair<Term, std::string>> out;
  std::vector<Term> atoms = affineAtoms(component, inside);
  unsigned source = 1;
  for (Term atom : atoms)
    source = std::max(source, atom->sort.width);
  const unsigned width = source + 3;
  // A constant first: it is a rank exactly where no path of the SCC can be taken at all
  // (while (0) { }), and then nothing varies and there is no atom to write another over.
  out.push_back({terms.bv(APInt(width, 0)), "T6 piecewise, a constant"});
  Term zero = terms.bv(APInt(width, 0));
  Term bias = terms.bv(APInt::getOneBitSet(width, source + 1));
  auto negated = [&](Term t) { return terms.binary(TermOp::Sub, zero, t); };
  auto absolute = [&](Term t) {
    return terms.ite(terms.icmp(Predicate::Slt, t, zero), negated(t), t);
  };
  auto add = [&](Term value, const char *what) {
    out.push_back({terms.binary(TermOp::Add, value, bias),
                   std::string("T6 piecewise, ") + what});
  };
  std::vector<Term> wide;
  for (Term atom : atoms)
    wide.push_back(extended(terms, atom, /*isSigned=*/true, width));
  for (Term v : wide) {
    add(v, "a variable");
    add(negated(v), "a variable negated");
  }
  for (Term v : wide)
    add(absolute(v), "an absolute value");
  for (unsigned a = 0; a < wide.size(); ++a)
    for (unsigned b = a + 1; b < wide.size(); ++b) {
      Term less = terms.icmp(Predicate::Slt, wide[a], wide[b]);
      Term low = terms.ite(less, wide[a], wide[b]), high = terms.ite(less, wide[b], wide[a]);
      add(low, "a minimum");
      add(high, "a maximum");
      add(negated(low), "a minimum negated");
      add(negated(high), "a maximum negated");
      add(absolute(terms.binary(TermOp::Sub, wide[a], wide[b])), "a distance");
    }
  return out;
}

/// T3 by Farkas' lemma: a linear rank of the SCC, its coefficients solved for, not sampled
/// and not listed.
///
/// The paths are read as linear constraints over the integers (LinearRelaxation): the
/// program's values as integers, signed or unsigned as the search is, with no wrapping; a
/// comparison of the search's signedness, or an equality, is a constraint; what is not linear
/// (a product of two values, a bitwise operation, a load) is a value of its own, of which only
/// its range is known; a disjunction is left out. Each of those steps keeps every state the
/// relaxed path allows, and lets more.
///
/// The rank is f(x) = c + sum a_k x_k over the parameters and the states the paths compare,
/// change or read. On each path p, with its constraints A_p v <= b_p over the values v at its
/// start (the invariant of its cut and the scope included, and every value's range), it must
/// hold that
///     f(x) - f(x') >= d_p,   f(x) >= 0,   f(x') >= 0,
/// x' the path's updates (linear forms of v), d_p 1 on the strict paths and 0 on the others.
/// Each is "A_p v <= b_p implies t(v) >= 0" with t linear in v, its coefficients linear in the
/// unknowns a and c. By the affine form of Farkas' lemma, for a system that has a solution
/// that holds if and only if there are multipliers l >= 0 with
///     l^T A_p = -(the coefficients of t in v),   l^T b_p <= (the constant of t).
/// The universally quantified implication is so replaced by linear constraints over the
/// unknowns a, c and l, which the solver decides exactly over the rationals (QF_LRA): there
/// is no bound on the coefficients, and where the relaxed paths have a linear rank of this
/// form, it is found. Where a path's relaxation has no solution at all the lemma asks more
/// than is needed; that path may then make the search fail, never pass.
///
/// The solver's rationals are brought to integers: times the least common multiple of their
/// denominators, then the coefficients divided by their greatest common divisor g and the
/// constant by g rounded up. On integer values that keeps f(x) - f(x') >= 1 on the strict
/// paths (a positive integer) and >= 0 on the rest, and f >= 0. The rank is then built in as many bits as its coefficients need
/// (affineRank) and goes to attempt and to checkCertificate like any other: the relaxation
/// knows nothing of wrapping, and it is the bit-vector checks that decide.
namespace {

/// Exact integers of the relaxation. A program's constants are at most 64 bits; past
/// kExactLimit bits a scaled form is not kept, and the term is a value of its own.
constexpr unsigned kExact = 512, kExactLimit = 384;

struct Linear {
  std::map<unsigned, APInt> coefficient; // by the relaxation's index of the value
  APInt constant = APInt(kExact, 0);
  void add(const Linear &other, bool negated) {
    for (const auto &[at, value] : other.coefficient) {
      auto [it, made] = coefficient.try_emplace(at, APInt(kExact, 0));
      it->second = negated ? it->second - value : it->second + value;
      if (it->second.isZero())
        coefficient.erase(it);
    }
    constant = negated ? constant - other.constant : constant + other.constant;
  }
  bool scale(const APInt &by) {
    if (by.isZero()) {
      coefficient.clear();
      constant = APInt(kExact, 0);
      return true;
    }
    for (auto &[at, value] : coefficient) {
      value *= by;
      if (value.getSignificantBits() > kExactLimit)
        return false;
    }
    constant *= by;
    return constant.getSignificantBits() <= kExactLimit;
  }
};

class LinearRelaxation {
public:
  explicit LinearRelaxation(bool isSigned) : isSigned(isSigned) {}

  std::vector<Term> values; // by index: a parameter, a state, or a term not linear

  unsigned valueOf(Term t) {
    auto [it, made] = index.try_emplace(t, values.size());
    if (made)
      values.push_back(t);
    return it->second;
  }

  /// The integer that a constant's bits are, as the search reads them.
  APInt integer(const APInt &bits) const {
    if (bits.getBitWidth() > kExactLimit)
      return APInt(kExact, 0);
    return isSigned ? bits.sext(kExact) : bits.zext(kExact);
  }

  Linear linear(Term t) {
    auto known = memo.find(t);
    if (known != memo.end())
      return known->second;
    Linear out;
    bool done = true;
    auto opaque = [&] {
      out = Linear();
      out.coefficient[valueOf(t)] = APInt(kExact, 1);
    };
    auto constantOf = [](Term n) { return n->op == TermOp::Const; };
    if (t->sort.kind != Sort::BV || t->sort.width > kExactLimit) {
      opaque();
    } else {
      switch (t->op) {
      case TermOp::Const:
        out.constant = integer(t->value);
        break;
      case TermOp::Add:
      case TermOp::Sub:
        out = linear(t->args[0]);
        out.add(linear(t->args[1]), t->op == TermOp::Sub);
        break;
      case TermOp::Mul:
        if (constantOf(t->args[0]) || constantOf(t->args[1])) {
          Term c = constantOf(t->args[0]) ? t->args[0] : t->args[1];
          Term x = c == t->args[0] ? t->args[1] : t->args[0];
          out = linear(x);
          done = out.scale(integer(c->value));
        } else {
          done = false;
        }
        break;
      case TermOp::Shl:
        if (constantOf(t->args[1]) && t->args[1]->value.ult(t->sort.width)) {
          out = linear(t->args[0]);
          done = out.scale(
              APInt::getOneBitSet(kExact, (unsigned)t->args[1]->value.getZExtValue()));
        } else {
          done = false;
        }
        break;
      case TermOp::SExt:
      case TermOp::ZExt:
        // The same integer, where the extension is the one the search reads values by.
        if ((t->op == TermOp::SExt) == isSigned)
          out = linear(t->args[0]);
        else
          done = false;
        break;
      default:
        // A parameter, a state, or what is not linear: a value of its own.
        done = false;
        break;
      }
      if (!done)
        opaque();
    }
    memo[t] = out;
    return out;
  }

  /// Constraints row <= 0 that `condition` (negated, if so) implies; false where it is the
  /// constant false.
  bool rows(Term condition, bool negated, std::vector<Linear> &out) {
    switch (condition->op) {
    case TermOp::Const:
      return condition->value.isOne() != negated;
    case TermOp::Not:
      return rows(condition->args[0], !negated, out);
    case TermOp::And:
    case TermOp::Or:
      // A conjunction: both sides. A disjunction: left out.
      if ((condition->op == TermOp::And) != negated)
        return rows(condition->args[0], negated, out) &&
               rows(condition->args[1], negated, out);
      return true;
    case TermOp::ICmp:
      break;
    default:
      return true;
    }
    auto predicate = (Predicate)condition->aux;
    if (negated)
      predicate = negation(predicate);
    Linear a = linear(condition->args[0]), b = linear(condition->args[1]);
    auto lessThan = [&](const Linear &lo, const Linear &hi, bool strict) {
      Linear row = lo; // lo - hi (+ 1) <= 0
      row.add(hi, /*negated=*/true);
      if (strict)
        row.constant += 1;
      out.push_back(std::move(row));
    };
    switch (predicate) {
    case Predicate::Eq:
      lessThan(a, b, false);
      lessThan(b, a, false);
      return true;
    case Predicate::Ne:
      return true;
    case Predicate::Slt:
    case Predicate::Sle:
    case Predicate::Sgt:
    case Predicate::Sge:
      if (!isSigned)
        return true;
      break;
    default:
      if (isSigned)
        return true;
      break;
    }
    switch (predicate) {
    case Predicate::Slt:
    case Predicate::Ult:
      lessThan(a, b, true);
      break;
    case Predicate::Sle:
    case Predicate::Ule:
      lessThan(a, b, false);
      break;
    case Predicate::Sgt:
    case Predicate::Ugt:
      lessThan(b, a, true);
      break;
    default:
      lessThan(b, a, false);
      break;
    }
    return true;
  }

  /// lo <= v <= hi for the value's bits, as the search reads them.
  void range(unsigned at, std::vector<Linear> &out) const {
    unsigned width = values[at]->sort.width;
    if (values[at]->sort.kind != Sort::BV || width > kExactLimit)
      return;
    APInt lo = isSigned ? APInt::getSignedMinValue(width).sext(kExact) : APInt(kExact, 0);
    APInt hi = isSigned ? APInt::getSignedMaxValue(width).sext(kExact)
                        : APInt::getMaxValue(width).zext(kExact);
    Linear below, above; // lo - v <= 0, v - hi <= 0
    below.coefficient[at] = APInt::getAllOnes(kExact);
    below.constant = lo;
    above.coefficient[at] = APInt(kExact, 1);
    above.constant = -hi;
    out.push_back(std::move(below));
    out.push_back(std::move(above));
  }

private:
  static Predicate negation(Predicate p) {
    switch (p) {
    case Predicate::Eq: return Predicate::Ne;
    case Predicate::Ne: return Predicate::Eq;
    case Predicate::Slt: return Predicate::Sge;
    case Predicate::Sle: return Predicate::Sgt;
    case Predicate::Sgt: return Predicate::Sle;
    case Predicate::Sge: return Predicate::Slt;
    case Predicate::Ult: return Predicate::Uge;
    case Predicate::Ule: return Predicate::Ugt;
    case Predicate::Ugt: return Predicate::Ule;
    case Predicate::Uge: return Predicate::Ult;
    }
    return p;
  }

  bool isSigned;
  std::map<Term, unsigned> index;
  std::map<Term, Linear> memo;
};

/// An SMT-LIB real of an exact integer.
std::string smtReal(const APInt &value) {
  llvm::SmallString<64> text;
  value.abs().toStringUnsigned(text, 10);
  std::string body = text.str().str() + ".0";
  return value.isNegative() ? "(- " + body + ")" : body;
}

/// A linear combination over the unknowns, as SMT-LIB text; the constant may be 0.
std::string smtSum(const std::vector<std::pair<std::string, APInt>> &terms,
                   const APInt &constant) {
  std::string sum = smtReal(constant);
  for (const auto &[name, coefficient] : terms)
    if (!coefficient.isZero())
      sum = "(+ " + sum + " (* " + smtReal(coefficient) + " " + name + "))";
  return sum;
}

} // namespace

std::optional<Term> Proposer::farkasRank(bool isSigned, llvm::ArrayRef<unsigned> inside,
                                         const std::set<unsigned> &strict) {
  LinearRelaxation relax(isSigned);
  struct PathSystem {
    unsigned id;
    std::vector<Linear> rows;
  };
  std::vector<PathSystem> systems;
  // The constraints at the start of each path; a path whose relaxation is plainly empty
  // (a constant false) owes nothing.
  std::vector<unsigned> rankOver; // indices of the relaxation's values the rank reads
  auto rankValue = [&](unsigned at) {
    Term value = relax.values[at];
    if ((value->op == TermOp::State || value->op == TermOp::Param) &&
        value->sort.kind == Sort::BV && !llvm::is_contained(rankOver, at))
      rankOver.push_back(at);
  };
  for (unsigned id : inside) {
    const CutPath &path = in.set.paths[id];
    PathSystem system{id, {}};
    if (!relax.rows(in.scope, false, system.rows) ||
        !relax.rows(invariantAt(path.from), false, system.rows) ||
        !relax.rows(path.condition, false, system.rows))
      continue;
    for (const Linear &row : system.rows)
      for (const auto &[at, value] : row.coefficient)
        rankValue(at);
    for (const StateVar &s : program.state)
      if (s.sort.kind == Sort::BV && path.state[s.id] &&
          path.state[s.id] != terms.state(s.id, s.sort))
        rankValue(relax.valueOf(terms.state(s.id, s.sort)));
    systems.push_back(std::move(system));
  }
  if (systems.empty())
    return std::nullopt;
  // What the updates read are values of the rank too, once.
  for (size_t k = 0, known = rankOver.size(); k < known; ++k)
    for (const PathSystem &system : systems)
      for (const auto &[at, value] :
           relax.linear(postTerm(program, in.set.paths[system.id], relax.values[rankOver[k]]))
               .coefficient)
        rankValue(at);
  const unsigned count = rankOver.size();
  if (!count)
    return std::nullopt;

  // The unknowns: a<k> and c, and the multipliers l<path>_<obligation>_<row> >= 0.
  std::string script = "; T3 linear rank by Farkas' lemma\n";
  auto a = [](unsigned k) { return "a" + std::to_string(k); };
  for (unsigned k = 0; k < count; ++k)
    script += "(declare-const " + a(k) + " Real)\n";
  script += "(declare-const c Real)\n";
  const APInt zero(kExact, 0), one(kExact, 1), minusOne = APInt::getAllOnes(kExact);
  for (size_t j = 0; j < systems.size(); ++j) {
    PathSystem &system = systems[j];
    const CutPath &path = in.set.paths[system.id];
    std::vector<Linear> after; // x'_k as linear forms of the values at the start
    for (unsigned k = 0; k < count; ++k)
      after.push_back(relax.linear(postTerm(program, path, relax.values[rankOver[k]])));
    // Every value the obligations read, and its range.
    std::vector<unsigned> read;
    auto note = [&](unsigned at) {
      if (!llvm::is_contained(read, at))
        read.push_back(at);
    };
    for (const Linear &row : system.rows)
      for (const auto &[at, value] : row.coefficient)
        note(at);
    for (unsigned k = 0; k < count; ++k) {
      note(rankOver[k]);
      for (const auto &[at, value] : after[k].coefficient)
        note(at);
    }
    for (unsigned at : read)
      relax.range(at, system.rows);

    // t(v) = sum_v T_v v + T_0, each T a combination of a<k> and c.
    struct Target {
      std::map<unsigned, std::vector<std::pair<std::string, APInt>>> at;
      std::vector<std::pair<std::string, APInt>> constant;
      APInt fixed = APInt(kExact, 0);
    };
    auto coefficientOf = [](const Linear &form, unsigned at) {
      auto found = form.coefficient.find(at);
      return found == form.coefficient.end() ? APInt(kExact, 0) : found->second;
    };
    Target descent, before, later;
    for (unsigned k = 0; k < count; ++k) {
      // f(x) - f(x'): a_k (x_k - x'_k).
      descent.at[rankOver[k]].push_back({a(k), one});
      for (const auto &[at, value] : after[k].coefficient)
        descent.at[at].push_back({a(k), -value});
      descent.constant.push_back({a(k), -after[k].constant});
      // f(x) and f(x').
      before.at[rankOver[k]].push_back({a(k), one});
      for (const auto &[at, value] : after[k].coefficient)
        later.at[at].push_back({a(k), value});
      later.constant.push_back({a(k), after[k].constant});
    }
    descent.fixed = strict.count(system.id) ? minusOne : zero;
    before.constant.push_back({"c", one});
    later.constant.push_back({"c", one});

    const Target *targets[] = {&descent, &before, &later};
    for (unsigned o = 0; o < 3; ++o) {
      const Target &target = *targets[o];
      std::string prefix = "l" + std::to_string(j) + "_" + std::to_string(o) + "_";
      for (size_t i = 0; i < system.rows.size(); ++i)
        script += "(declare-const " + prefix + std::to_string(i) +
                  " Real)\n(assert (>= " + prefix + std::to_string(i) + " 0.0))\n";
      // sum_i l_i A_iv + T_v = 0, for every value v.
      for (unsigned at : read) {
        std::vector<std::pair<std::string, APInt>> sum;
        for (size_t i = 0; i < system.rows.size(); ++i)
          sum.push_back({prefix + std::to_string(i), coefficientOf(system.rows[i], at)});
        auto found = target.at.find(at);
        if (found != target.at.end())
          sum.insert(sum.end(), found->second.begin(), found->second.end());
        script += "(assert (= " + smtSum(sum, zero) + " 0.0))\n";
      }
      // sum_i l_i b_i <= T_0, with b_i = -(the constant of row i), as
      // T_0 + sum_i l_i (the constant of row i) >= 0.
      std::vector<std::pair<std::string, APInt>> sum;
      for (size_t i = 0; i < system.rows.size(); ++i)
        sum.push_back({prefix + std::to_string(i), system.rows[i].constant});
      sum.insert(sum.end(), target.constant.begin(), target.constant.end());
      script += "(assert (>= " + smtSum(sum, target.fixed) + " 0.0))\n";
    }
  }
  script += "(check-sat)\n";
  SmtResponse solved = solveScript(script);
  if (solved.answer != SmtAnswer::Sat)
    return std::nullopt;

  // Rationals to integers: times the lcm of the denominators, over the gcd of the whole.
  unsigned width = 64;
  for (unsigned k = 0; k <= count; ++k) {
    auto value = solved.model.find(k == count ? std::string("c") : a(k));
    if (value != solved.model.end())
      width += value->second.size() * 4 + 8;
  }
  std::vector<APInt> numerator(count + 1, APInt(width, 0)),
      denominator(count + 1, APInt(width, 1));
  for (unsigned k = 0; k <= count; ++k) {
    auto value = solved.model.find(k == count ? std::string("c") : a(k));
    if (value != solved.model.end() &&
        !parseRational(value->second, width, numerator[k], denominator[k]))
      return std::nullopt;
  }
  APInt lcm(width, 1);
  for (const APInt &d : denominator)
    lcm = lcm.udiv(llvm::APIntOps::GreatestCommonDivisor(lcm, d)) * d;
  // The coefficients over their gcd g, and the constant c/g rounded up: on integer values
  // f(x) - f(x') is then a multiple of nothing but itself over g, so a positive descent stays
  // at least 1, and c/g rounded up keeps f >= f/g >= 0.
  APInt gcd(width, 0);
  std::vector<APInt> whole;
  for (unsigned k = 0; k <= count; ++k) {
    whole.push_back(numerator[k] * lcm.udiv(denominator[k]));
    if (k < count)
      gcd = llvm::APIntOps::GreatestCommonDivisor(gcd, whole.back().abs());
  }
  if (gcd.isZero())
    return std::nullopt; // every coefficient 0: no descent
  APInt constant = whole.back();
  whole.pop_back();
  for (APInt &value : whole)
    value = value.sdiv(gcd);
  constant = llvm::APIntOps::RoundingSDiv(constant, gcd, APInt::Rounding::UP);
  std::vector<Term> atoms;
  for (unsigned at : rankOver)
    atoms.push_back(relax.values[at]);
  return affineRank(terms, atoms, whole, constant, isSigned);
}

/// The ranks of farkasRank, asked for as affineRanks asks cegis: every path strict, then one
/// path strict at a time; signed, then unsigned.
std::vector<std::pair<Term, std::string>>
Proposer::farkasRanks(llvm::ArrayRef<unsigned> /*component*/,
                      llvm::ArrayRef<unsigned> inside) {
  std::vector<std::pair<Term, std::string>> out;
  for (bool isSigned : {true, false}) {
    std::set<unsigned> all(inside.begin(), inside.end());
    if (auto rank = farkasRank(isSigned, inside, all))
      out.push_back({*rank, "T3 linear, Farkas"});
    if (inside.size() > 1)
      for (unsigned pivot : inside)
        if (auto rank = farkasRank(isSigned, inside, {pivot}))
          out.push_back({*rank, "T3 linear, Farkas"});
  }
  return out;
}

// T5: a linear rank of its own at each cut of an SCC, by Farkas' lemma.
//
// farkasRank above solves for one f, the rank at every cut. A loop nest often has none: the
// outer loop's header and the inner loop's stand at different points of one round, and what
// falls from the one to the other is the place in the round (the inner loop has run at least
// once, say), which one linear function of the variables cannot tell. Here each cut c has its
// own f_c(x) = k_c + sum a_c,k x_k over the same values, and a path p from cut c to cut d must
// have
//     f_c(x) - f_d(x') >= d_p,   f_c(x) >= 0,   f_d(x') >= 0
// on the linear relaxation of p (LinearRelaxation), with the invariant of c and the scope, as
// above. The constants alone order the cuts; the coefficients measure the loops.
//
// Which paths are strict is asked two ways, one query each: every path (d_p = 1), and then
// some path, the others weak: d_p is an unknown in [0, 1] and the d_p sum to at least 1. The
// second is what a nest needs where a path from the inner cut back to the outer one changes
// nothing: it can only be weak, and the path into the inner loop pays for it. attempt then
// asks, with the bit-vector obligations, which paths are strict, and the rest goes to solve
// again (T4): the levels below have ranks of their own, per cut too.
//
// The rationals are brought to integers by their common denominator, coefficients and
// constants alike, and then divided by the greatest common divisor of them all: a descent
// that is positive stays positive, and of integers it is then at least 1; f >= 0 is kept by
// any positive factor. (farkasRank rounds its one constant; with a constant per cut that
// would change the difference between two cuts.) The ranks of the cuts are built in one width,
// the widest any of them needs, as the certificate requires of one SCC.
//
// Like every rank here these are candidates: the relaxation knows nothing of wrapping, and
// attempt and then checkCertificate decide with the obligations themselves.
std::optional<Proposer::CutRanks>
Proposer::perCutFarkas(bool isSigned, llvm::ArrayRef<unsigned> component,
                       llvm::ArrayRef<unsigned> inside, bool allStrict) {
  LinearRelaxation relax(isSigned);
  struct PathSystem {
    unsigned id;
    std::vector<Linear> rows;
  };
  std::vector<PathSystem> systems;
  std::vector<unsigned> rankOver; // indices of the relaxation's values the ranks read
  auto rankValue = [&](unsigned at) {
    Term value = relax.values[at];
    if ((value->op == TermOp::State || value->op == TermOp::Param) &&
        value->sort.kind == Sort::BV && !namesInput(value) &&
        !llvm::is_contained(rankOver, at))
      rankOver.push_back(at);
  };
  for (unsigned id : inside) {
    const CutPath &path = in.set.paths[id];
    PathSystem system{id, {}};
    if (!relax.rows(in.scope, false, system.rows) ||
        !relax.rows(invariantAt(path.from), false, system.rows) ||
        !relax.rows(path.condition, false, system.rows))
      continue;
    for (const Linear &row : system.rows)
      for (const auto &[at, value] : row.coefficient)
        rankValue(at);
    for (const StateVar &s : program.state)
      if (s.sort.kind == Sort::BV && path.state[s.id] &&
          path.state[s.id] != terms.state(s.id, s.sort))
        rankValue(relax.valueOf(terms.state(s.id, s.sort)));
    systems.push_back(std::move(system));
  }
  if (systems.empty())
    return std::nullopt;
  for (size_t k = 0, had = rankOver.size(); k < had; ++k)
    for (const PathSystem &system : systems)
      for (const auto &[at, value] :
           relax.linear(postTerm(program, in.set.paths[system.id], relax.values[rankOver[k]]))
               .coefficient)
        rankValue(at);
  const unsigned count = rankOver.size();
  if (!count)
    return std::nullopt;

  // The unknowns: a<cut>_<k> and k<cut>, d<path>, and the multipliers l<path>_<o>_<row>.
  auto a = [](unsigned cut, unsigned k) {
    return "a" + std::to_string(cut) + "_" + std::to_string(k);
  };
  auto constantOf = [](unsigned cut) { return "k" + std::to_string(cut); };
  std::string script = "; T5 linear rank per cut by Farkas' lemma\n";
  for (unsigned cut : component) {
    for (unsigned k = 0; k < count; ++k)
      script += "(declare-const " + a(cut, k) + " Real)\n";
    script += "(declare-const " + constantOf(cut) + " Real)\n";
  }
  const APInt zero(kExact, 0), one(kExact, 1), minusOne = APInt::getAllOnes(kExact);
  std::string someStrict = "0.0";
  for (size_t j = 0; j < systems.size(); ++j) {
    PathSystem &system = systems[j];
    const CutPath &path = in.set.paths[system.id];
    const unsigned from = path.from, to = path.to;
    std::vector<Linear> after; // x'_k as linear forms of the values at the start
    for (unsigned k = 0; k < count; ++k)
      after.push_back(relax.linear(postTerm(program, path, relax.values[rankOver[k]])));
    std::vector<unsigned> read;
    auto note = [&](unsigned at) {
      if (!llvm::is_contained(read, at))
        read.push_back(at);
    };
    for (const Linear &row : system.rows)
      for (const auto &[at, value] : row.coefficient)
        note(at);
    for (unsigned k = 0; k < count; ++k) {
      note(rankOver[k]);
      for (const auto &[at, value] : after[k].coefficient)
        note(at);
    }
    for (unsigned at : read)
      relax.range(at, system.rows);

    struct Target {
      std::map<unsigned, std::vector<std::pair<std::string, APInt>>> at;
      std::vector<std::pair<std::string, APInt>> constant;
      APInt fixed = APInt(kExact, 0);
    };
    auto coefficientOf = [](const Linear &form, unsigned at) {
      auto found = form.coefficient.find(at);
      return found == form.coefficient.end() ? APInt(kExact, 0) : found->second;
    };
    Target descent, before, later;
    for (unsigned k = 0; k < count; ++k) {
      // f_from(x) - f_to(x').
      descent.at[rankOver[k]].push_back({a(from, k), one});
      for (const auto &[at, value] : after[k].coefficient)
        descent.at[at].push_back({a(to, k), -value});
      descent.constant.push_back({a(to, k), -after[k].constant});
      // f_from(x) and f_to(x').
      before.at[rankOver[k]].push_back({a(from, k), one});
      for (const auto &[at, value] : after[k].coefficient)
        later.at[at].push_back({a(to, k), value});
      later.constant.push_back({a(to, k), after[k].constant});
    }
    descent.constant.push_back({constantOf(from), one});
    descent.constant.push_back({constantOf(to), minusOne});
    before.constant.push_back({constantOf(from), one});
    later.constant.push_back({constantOf(to), one});
    if (allStrict) {
      descent.fixed = minusOne;
    } else {
      std::string d = "d" + std::to_string(j);
      script += "(declare-const " + d + " Real)\n(assert (and (<= 0.0 " + d + ") (<= " + d +
                " 1.0)))\n";
      descent.constant.push_back({d, minusOne});
      someStrict = "(+ " + someStrict + " " + d + ")";
    }

    const Target *targets[] = {&descent, &before, &later};
    for (unsigned o = 0; o < 3; ++o) {
      const Target &target = *targets[o];
      std::string prefix = "l" + std::to_string(j) + "_" + std::to_string(o) + "_";
      for (size_t i = 0; i < system.rows.size(); ++i)
        script += "(declare-const " + prefix + std::to_string(i) +
                  " Real)\n(assert (>= " + prefix + std::to_string(i) + " 0.0))\n";
      for (unsigned at : read) {
        std::vector<std::pair<std::string, APInt>> sum;
        for (size_t i = 0; i < system.rows.size(); ++i)
          sum.push_back({prefix + std::to_string(i), coefficientOf(system.rows[i], at)});
        auto found = target.at.find(at);
        if (found != target.at.end())
          sum.insert(sum.end(), found->second.begin(), found->second.end());
        script += "(assert (= " + smtSum(sum, zero) + " 0.0))\n";
      }
      std::vector<std::pair<std::string, APInt>> sum;
      for (size_t i = 0; i < system.rows.size(); ++i)
        sum.push_back({prefix + std::to_string(i), system.rows[i].constant});
      sum.insert(sum.end(), target.constant.begin(), target.constant.end());
      script += "(assert (>= " + smtSum(sum, target.fixed) + " 0.0))\n";
    }
  }
  if (!allStrict)
    script += "(assert (>= " + someStrict + " 1.0))\n";
  script += "(check-sat)\n";
  SmtResponse solved = solveScript(script);
  if (solved.answer != SmtAnswer::Sat)
    return std::nullopt;

  // Rationals to integers: every unknown of the ranks times the lcm of their denominators,
  // over the gcd of them all.
  std::vector<std::string> names;
  for (unsigned cut : component) {
    for (unsigned k = 0; k < count; ++k)
      names.push_back(a(cut, k));
    names.push_back(constantOf(cut));
  }
  unsigned width = 64;
  for (const std::string &name : names) {
    auto value = solved.model.find(name);
    if (value != solved.model.end())
      width += value->second.size() * 4 + 8;
  }
  std::vector<APInt> numerator(names.size(), APInt(width, 0)),
      denominator(names.size(), APInt(width, 1));
  for (size_t n = 0; n < names.size(); ++n) {
    auto value = solved.model.find(names[n]);
    if (value != solved.model.end() &&
        !parseRational(value->second, width, numerator[n], denominator[n]))
      return std::nullopt;
  }
  APInt lcm(width, 1), gcd(width, 0);
  for (const APInt &d : denominator)
    lcm = lcm.udiv(llvm::APIntOps::GreatestCommonDivisor(lcm, d)) * d;
  std::vector<APInt> whole;
  for (size_t n = 0; n < names.size(); ++n) {
    whole.push_back(numerator[n] * lcm.udiv(denominator[n]));
    gcd = llvm::APIntOps::GreatestCommonDivisor(gcd, whole.back().abs());
  }
  if (gcd.isZero())
    return std::nullopt; // every rank 0: no descent
  for (APInt &value : whole)
    value = value.sdiv(gcd);
  std::vector<Term> atoms;
  for (unsigned at : rankOver)
    atoms.push_back(relax.values[at]);
  CutRanks ranks;
  unsigned widest = 0;
  for (unsigned pass = 0; pass < 2; ++pass) { // the second in the widest of the first
    size_t n = 0;
    for (unsigned cut : component) {
      llvm::ArrayRef<APInt> coefficients(whole.data() + n, count);
      ranks[cut] = affineRank(terms, atoms, coefficients, whole[n + count], isSigned, widest);
      n += count + 1;
    }
    for (const auto &[cut, rank] : ranks)
      widest = std::max(widest, rank->sort.width);
  }
  return ranks;
}

/// T5's candidates, to attempt: signed and then unsigned, every path strict and then some.
/// Where none of them is a rank, the relations between the cuts' variables are looked for
/// once (relateCuts), and with any found the same four are asked for again.
bool Proposer::perCutRanks(llvm::ArrayRef<unsigned> component,
                           llvm::ArrayRef<unsigned> inside, RankLevel &out) {
  auto search = [&] {
    // Of this search alone: the same ranks may hold under the relations where they did not
    // without them.
    std::vector<CutRanks> tried;
    for (bool isSigned : {true, false})
      for (bool allStrict : {true, false}) {
        if (rankAttempts >= in.limits.maxRankCandidates)
          return false;
        auto ranks = perCutFarkas(isSigned, component, inside, allStrict);
        if (!ranks || llvm::is_contained(tried, *ranks))
          continue;
        tried.push_back(*ranks);
        if (attempt(*ranks, "T5 linear per cut, Farkas", component, inside, out,
                    /*decided=*/true))
          return true;
      }
    return false;
  };
  return search() || (relateCuts(component) && search());
}

/// Relations between the variables of the cuts of one SCC, for a T5 search that found no
/// rank. Houdini's candidates (invariantCandidates) relate the variables of one block to one
/// another and to parameters and constants, and hold the guards as they stand; what the rank
/// of a nest needs is how the inner loop's variables stand to the outer loop's, which stay
/// as they were while the inner loop runs, and how far past its bound a counter can be:
///   1. x == z, x - y == z and x + y == z, for x and y loop-carried variables of the cut's
///      block and z a loop-carried variable of another cut of the SCC, all of one sort. An
///      inner counter that starts at 0 beside a copy of the outer one that it steps with
///      keeps copy - counter == outer. Equalities of bit-vectors: they hold under wrap.
///   2. a <= b for a guard a < b of a path that leaves the cut (and a >= b for a > b),
///      signed or unsigned as the guard is. A counter stepped by one under j < n stays at
///      or below n, and it is that bound that keeps a rank over j from falling below zero
///      on the path that leaves the loop.
/// Sixty-four candidates a cut at most, each excused where a state it reads is poison
/// (guarded). Houdini over them alone, as residueInvariants does it: what is known of a cut
/// is assumed at the source of every path and never dropped, and a candidate that some path
/// into its cut can falsify goes, until none does; an answer that is neither sat nor unsat
/// drops every candidate of that cut. What is left joins the invariants (known), and goes to
/// the certificate with them: suggestions, checked there like the rest. Once per SCC.
bool Proposer::relateCuts(llvm::ArrayRef<unsigned> component) {
  if (component.empty() || !related.insert(component[0]).second)
    return false;
  std::map<unsigned, CandidateList> candidates;
  for (unsigned cut : component) {
    CandidateList &list = candidates[cut];
    llvm::DenseSet<Term> unique;
    auto add = [&](Term fact) {
      Term t = guarded(fact);
      if (list.size() < 64 && !namesInput(t) && unique.insert(t).second)
        list.push_back(t);
    };
    std::vector<Term> own, others;
    for (const StateVar &s : program.state) {
      if (!s.loopCarried || s.sort.kind != Sort::BV)
        continue;
      if (s.location == cut)
        own.push_back(terms.state(s.id, s.sort));
      else if (llvm::is_contained(component, s.location))
        others.push_back(terms.state(s.id, s.sort));
    }
    for (Term z : others)
      for (Term x : own)
        if (x->sort == z->sort)
          add(terms.icmp(Predicate::Eq, x, z));
    for (Term z : others)
      for (size_t i = 0; i < own.size(); ++i)
        for (size_t j = 0; j < own.size(); ++j) {
          Term x = own[i], y = own[j];
          if (i == j || x->sort != z->sort || y->sort != z->sort)
            continue;
          add(terms.icmp(Predicate::Eq, terms.binary(TermOp::Sub, x, y), z));
          if (i < j)
            add(terms.icmp(Predicate::Eq, terms.binary(TermOp::Add, x, y), z));
        }
    std::vector<Term> atoms;
    llvm::DenseSet<Term> seen;
    for (const CutPath &path : in.set.paths)
      if (!path.fromEntry && path.from == cut)
        comparisons(path.condition, atoms, seen);
    for (Term atom : atoms) {
      if (stateSupport(atom).empty() || containsOp(atom, TermOp::Shadow))
        continue;
      switch ((Predicate)atom->aux) {
      case Predicate::Slt:
        add(terms.icmp(Predicate::Sle, atom->args[0], atom->args[1]));
        break;
      case Predicate::Ult:
        add(terms.icmp(Predicate::Ule, atom->args[0], atom->args[1]));
        break;
      case Predicate::Sgt:
        add(terms.icmp(Predicate::Sge, atom->args[0], atom->args[1]));
        break;
      case Predicate::Ugt:
        add(terms.icmp(Predicate::Uge, atom->args[0], atom->args[1]));
        break;
      default:
        break;
      }
    }
    if (list.empty())
      candidates.erase(cut);
  }
  if (candidates.empty())
    return false;
  auto all = [&](unsigned cut) {
    Term kept = invariantAt(cut);
    auto found = candidates.find(cut);
    return found == candidates.end() ? kept
                                     : terms.logicalAnd(kept, conjunction(found->second));
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (const CutPath &path : in.set.paths) {
      auto found = candidates.find(path.to);
      if (path.to == program.exitLocation() || found == candidates.end())
        continue;
      CandidateList &targets = found->second;
      while (!targets.empty()) {
        Aux aux;
        for (unsigned i = 0; i < targets.size(); ++i)
          aux.push_back({"h" + std::to_string(i), postTerm(program, path, targets[i])});
        Term source = path.fromEntry ? terms.boolean(true) : all(path.from);
        SmtResponse response = ask(
            invariantViolation(program, in.scope, path, source, conjunction(targets)), aux,
            /*wantModel=*/true);
        if (response.answer == SmtAnswer::Unsat)
          break;
        CandidateList kept;
        if (response.answer == SmtAnswer::Sat)
          for (unsigned i = 0; i < targets.size(); ++i) {
            auto value = response.model.find("h" + std::to_string(i));
            if (value != response.model.end() && value->second == "1")
              kept.push_back(targets[i]);
          }
        if (kept.size() == targets.size())
          kept.clear(); // The model excuses nothing: keep no guess.
        targets = std::move(kept);
        changed = true;
      }
    }
  }
  size_t added = 0;
  for (auto &[cut, list] : candidates) {
    if (list.empty())
      continue;
    known[cut] = terms.logicalAnd(invariantAt(cut), conjunction(list));
    added += list.size();
  }
  stats.invariantsKept += added;
  return added != 0;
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
  std::map<unsigned, Term> ranks;
  for (unsigned cut : component)
    ranks[cut] = rank;
  return attempt(ranks, origin, component, inside, out);
}

bool Proposer::attempt(const std::map<unsigned, Term> &ranks, const std::string &origin,
                       llvm::ArrayRef<unsigned> component,
                       llvm::ArrayRef<unsigned> inside, RankLevel &out, bool decided) {
  if (rankAttempts >= in.limits.maxRankCandidates)
    return false;
  for (unsigned cut : component) {
    auto found = ranks.find(cut);
    if (found == ranks.end() || !found->second || namesInput(found->second))
      return false;
  }
  ++rankAttempts;
  ++stats.candidates;
  std::set<unsigned> strict;
  for (unsigned id : inside) {
    const CutPath &path = in.set.paths[id];
    auto violated = [&](bool isStrict) {
      return descentViolation(program, in.set, in.scope, path,
                              invariantAt(path.from), inside, ranks.at(path.from),
                              ranks.at(path.to), isStrict);
    };
    SmtResponse first = ask(violated(true), {}, /*wantModel=*/true);
    if (first.answer == SmtAnswer::Unsat) {
      strict.insert(id);
      continue;
    }
    if (first.answer == SmtAnswer::Sat)
      rememberParameters(first);
    else if (decided)
      return false;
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
    out.rank.push_back({cut, ranks.at(cut)});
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
  // The Farkas search last, and only when nothing before them gave a rank:
  // whatever was proved without them is proved as it was, query for query.
  //
  // The three searches below ask the solver to make their candidates, and attempt
  // takes none once the attempts are spent: then they are not asked at all. What
  // they would have added to the parameter models for the replay is not added.
  auto spent = [&] { return rankAttempts >= in.limits.maxRankCandidates; };
  // T5 before the searches that take their candidates from the solver's models: for an SCC
  // of several cuts those have one rank for every cut, and where the cuts need ranks of
  // their own they find none, at the cost of all their rounds.
  return tryAll(hints) || tryAll(guardDistances(component)) ||
         (!spent() && tryAll(modularDistances(component, inside))) ||
         (!spent() && in.limits.perCutRanks && component.size() > 1 &&
          perCutRanks(component, inside, out)) ||
         (!spent() && tryAll(affineRanks(component, inside))) ||
         (!spent() && in.limits.farkasRanks && tryAll(farkasRanks(component, inside))) ||
         // T2p after everything: what had a rank before it keeps that rank and its queries.
         (!spent() && in.limits.periodicRanks &&
          tryAll(periodicDistances(component, inside))) ||
         // T6 after everything, and only where asked for: nothing proved without it changes.
         (!spent() && in.limits.piecewiseRanks &&
          tryAll(piecewiseRanks(component, inside)));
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
Proposer::levels(std::map<unsigned, Term> &invariants) {
  known = invariants;
  std::vector<unsigned> everyCutPath;
  for (const CutPath &path : in.set.paths)
    if (!path.fromEntry && path.to != program.exitLocation())
      everyCutPath.push_back(path.id);
  std::vector<RankLevel> result;
  try {
    if (solve(everyCutPath, result)) {
      invariants = known; // With what relateCuts added, where it added anything.
      return result;
    }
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
proposeRankLevels(const ProposalInput &input, std::map<unsigned, Term> &invariants,
                  ProposalStatistics &statistics) {
  return Proposer(input, statistics).levels(invariants);
}

std::optional<std::map<unsigned, Term>>
strengthenInvariants(const ProposalInput &input,
                     const std::map<unsigned, Term> &invariants,
                     ProposalStatistics &statistics) {
  return Proposer(input, statistics).strengthen(invariants);
}

std::optional<std::map<unsigned, Term>>
bitGuardedInvariants(const ProposalInput &input, ProposalStatistics &statistics) {
  return Proposer(input, statistics).bitGuarded();
}

} // namespace mlir::generalized_gemm
