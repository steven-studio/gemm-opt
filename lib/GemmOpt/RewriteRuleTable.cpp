//===- RewriteRuleTable.cpp - The table of rewrite rules ------------------===//
//
// See GemmOpt/RewriteRuleSpec.h. This file is compiled into gemm-rule-verifier and into
// gemm-opt, and includes the standard library only.
//
// The proofs the checks of a rule add up to are written next to the rule. What Z3 decides is
// each check; that the checks together imply the equivalence of the two nests is an
// induction on the trip count, which Z3 does not check.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/RewriteRuleSpec.h"

#include <cstdio>

using namespace gemm_rules;
using namespace gemm_rules::build;

// ---------------------------------------------------------------------------
// Builders.
// ---------------------------------------------------------------------------

ExprRef build::node(Op op, Sort sort, std::vector<ExprRef> args) {
  auto out = std::make_shared<Expr>();
  out->op = op;
  out->sort = sort;
  out->args = std::move(args);
  return out;
}
ExprRef build::leaf(Op op, Sort sort) { return node(op, sort, {}); }
static ExprRef named(Op op, Sort sort, const std::string &name, std::vector<ExprRef> args = {}) {
  auto out = std::make_shared<Expr>();
  out->op = op;
  out->sort = sort;
  out->name = name;
  out->args = std::move(args);
  return out;
}
static ExprRef counted(Op op, Sort sort, Count count, std::vector<ExprRef> args) {
  auto out = std::make_shared<Expr>();
  out->op = op;
  out->sort = sort;
  out->count = count;
  out->args = std::move(args);
  return out;
}
ExprRef build::constant(const std::string &name, Sort sort) { return named(Op::Constant, sort, name); }
ExprRef build::variable(const std::string &name, Sort sort) { return named(Op::Variable, sort, name); }
ExprRef build::member(const std::string &family, Sort sort, const ExprRef &unrollingVariable) {
  return named(Op::Member, sort, family, {unrollingVariable});
}
ExprRef build::literal(int64_t value, Sort sort) {
  auto out = std::make_shared<Expr>();
  out->op = Op::Literal;
  out->sort = sort;
  out->value = value;
  return out;
}
ExprRef build::yes() { return leaf(Op::True, Sort::Bool); }
ExprRef build::no() { return leaf(Op::False, Sort::Bool); }

ExprRef build::negation(const ExprRef &a) { return node(Op::Not, Sort::Bool, {a}); }
ExprRef build::both(std::vector<ExprRef> args) { return node(Op::And, Sort::Bool, std::move(args)); }
ExprRef build::either(std::vector<ExprRef> args) { return node(Op::Or, Sort::Bool, std::move(args)); }
ExprRef build::implies(const ExprRef &a, const ExprRef &b) { return node(Op::Implies, Sort::Bool, {a, b}); }
ExprRef build::ite(const ExprRef &condition, const ExprRef &then, const ExprRef &otherwise) {
  return node(Op::Ite, then->sort, {condition, then, otherwise});
}
ExprRef build::equal(const ExprRef &a, const ExprRef &b) { return node(Op::Equal, Sort::Bool, {a, b}); }
ExprRef build::distinct(const ExprRef &a, const ExprRef &b) { return node(Op::Distinct, Sort::Bool, {a, b}); }

ExprRef build::add(const ExprRef &a, const ExprRef &b) { return node(Op::Add, a->sort, {a, b}); }
ExprRef build::subtract(const ExprRef &a, const ExprRef &b) { return node(Op::Subtract, a->sort, {a, b}); }
ExprRef build::multiply(const ExprRef &a, const ExprRef &b) { return node(Op::Multiply, a->sort, {a, b}); }
ExprRef build::negate(const ExprRef &a) { return node(Op::Negate, a->sort, {a}); }
ExprRef build::remainder(const ExprRef &a, const ExprRef &b) { return node(Op::Remainder, a->sort, {a, b}); }
ExprRef build::quotient(const ExprRef &a, const ExprRef &b) { return node(Op::Quotient, a->sort, {a, b}); }

ExprRef build::slt(const ExprRef &a, const ExprRef &b) { return node(Op::SignedLess, Sort::Bool, {a, b}); }
ExprRef build::sle(const ExprRef &a, const ExprRef &b) { return node(Op::SignedLessEqual, Sort::Bool, {a, b}); }
ExprRef build::ult(const ExprRef &a, const ExprRef &b) { return node(Op::UnsignedLess, Sort::Bool, {a, b}); }
ExprRef build::ule(const ExprRef &a, const ExprRef &b) { return node(Op::UnsignedLessEqual, Sort::Bool, {a, b}); }
ExprRef build::sgt(const ExprRef &a, const ExprRef &b) { return node(Op::SignedGreater, Sort::Bool, {a, b}); }
ExprRef build::sge(const ExprRef &a, const ExprRef &b) { return node(Op::SignedGreaterEqual, Sort::Bool, {a, b}); }
ExprRef build::addFits(const ExprRef &a, const ExprRef &b) { return node(Op::AddFits, Sort::Bool, {a, b}); }
ExprRef build::subtractFits(const ExprRef &a, const ExprRef &b) { return node(Op::SubtractFits, Sort::Bool, {a, b}); }
ExprRef build::multiplyFits(const ExprRef &a, const ExprRef &b) { return node(Op::MultiplyFits, Sort::Bool, {a, b}); }

ExprRef build::differs(const ExprRef &a, const ExprRef &b) { return node(Op::Differs, Sort::Bool, {a, b}); }
ExprRef build::finite(const ExprRef &a) { return node(Op::Finite, Sort::Bool, {a}); }

static Sort cellSort(Sort array) {
  return array == Sort::IndexToIndex ? Sort::Index : array == Sort::IndexToBool ? Sort::Bool : Sort::Element;
}
ExprRef build::select(const ExprRef &array, const ExprRef &index) {
  return node(Op::Select, cellSort(array->sort), {array, index});
}
ExprRef build::store(const ExprRef &array, const ExprRef &index, const ExprRef &value) {
  return node(Op::Store, array->sort, {array, index, value});
}
ExprRef build::constantArray(Sort sort, const ExprRef &value) { return node(Op::ConstantArray, sort, {value}); }
ExprRef build::apply(const std::string &function, Sort result, std::vector<ExprRef> args) {
  return named(Op::Apply, result, function, std::move(args));
}

ExprRef build::forAll(std::vector<ExprRef> variables, const ExprRef &body) {
  variables.push_back(body);
  return node(Op::ForAll, Sort::Bool, std::move(variables));
}
ExprRef build::allOf(const ExprRef &variable, Count count, const ExprRef &body) {
  return counted(Op::AllOf, Sort::Bool, count, {variable, body});
}
ExprRef build::anyOf(const ExprRef &variable, Count count, const ExprRef &body) {
  return counted(Op::AnyOf, Sort::Bool, count, {variable, body});
}
ExprRef build::fold(const ExprRef &variable, const ExprRef &accumulator, Count count, const ExprRef &initial,
                    const ExprRef &step) {
  return counted(Op::Fold, initial->sort, count, {variable, accumulator, initial, step});
}

// ---------------------------------------------------------------------------
// Names and the canonical text.
// ---------------------------------------------------------------------------

const char *gemm_rules::elementName(Element element) { return element == Element::Int32 ? "int32" : "fp32"; }

const char *gemm_rules::featureName(Feature feature) {
  switch (feature) {
  case Feature::SubscriptIsOneLevel:
    return "subscript-is-one-level";
  case Feature::LevelAscendsFromZeroByOne:
    return "level-ascends-from-zero-by-one";
  case Feature::LevelUpperIsConstantOrSymbol:
    return "level-upper-is-constant-or-symbol";
  case Feature::LevelComparesSigned:
    return "level-compares-signed";
  case Feature::LevelComparesUnsigned:
    return "level-compares-unsigned";
  case Feature::ThreeCountedLoops:
    return "three-counted-loops";
  case Feature::UpdateIsMultiplyAccumulate:
    return "update-is-multiply-accumulate";
  case Feature::RowOfBThroughTable:
    return "row-of-b-through-table";
  case Feature::TableIsReadOnly:
    return "table-is-read-only";
  case Feature::WrittenRootApart:
    return "written-root-apart";
  case Feature::ElementIsWrappingInt32:
    return "element-is-wrapping-int32";
  }
  return "?";
}

const char *gemm_rules::actionName(Action::Kind kind) {
  switch (kind) {
  case Action::None:
    return "none";
  case Action::ClaimAccessInBounds:
    return "claim-access-in-bounds";
  case Action::GatherThenGemm:
    return "gather-then-gemm";
  }
  return "?";
}

static const char *opName(Op op) {
  static const char *const names[] = {
      "const",   "var",      "member", "lit",     "true",     "false",   "least-signed", "search-bound",
      "int-least", "int-greatest", "not", "and",  "or",       "=>",      "ite",          "=",
      "distinct",
      "+",       "-",        "*",      "neg",     "srem",     "sdiv",    "<s",           "<=s",
      "<u",      "<=u",      ">s", ">=s", "add-fits", "sub-fits", "mul-fits", "differs", "finite",    "select",
      "store",   "const-array", "apply", "forall", "all-of",  "any-of",  "fold"};
  return names[static_cast<unsigned>(op)];
}
static const char *sortName(Sort sort) {
  static const char *const names[] = {"Bool", "Index", "Element", "Integer", "Index->Index", "Index->Bool",
                                      "Index->Element"};
  return names[static_cast<unsigned>(sort)];
}
static std::string countText(Count count) {
  return count.searchBound ? "bound>=" + std::to_string(count.atLeast) : std::to_string(count.atLeast);
}

std::string gemm_rules::print(const ExprRef &e) {
  if (!e)
    return "()";
  switch (e->op) {
  case Op::Constant:
  case Op::Variable:
    return std::string(e->op == Op::Constant ? "" : "$") + e->name + ":" + sortName(e->sort);
  case Op::Literal:
    return std::to_string(e->value) + ":" + sortName(e->sort);
  default:
    break;
  }
  std::string out = std::string("(") + opName(e->op);
  if (!e->name.empty())
    out += " " + e->name;
  if (e->op == Op::Apply || e->op == Op::ConstantArray || e->op == Op::Member)
    out += std::string(":") + sortName(e->sort);
  if (e->op == Op::AllOf || e->op == Op::AnyOf || e->op == Op::Fold)
    out += " #" + countText(e->count);
  for (const ExprRef &arg : e->args)
    out += " " + print(arg);
  return out + ")";
}

std::string gemm_rules::print(const RewriteRule &rule) {
  std::string out = "rule " + rule.id + " (" + rule.rule + (rule.form.empty() ? "" : " " + rule.form) + ")\n";
  out += "  pattern:";
  for (Feature feature : rule.pattern.features)
    out += std::string(" ") + featureName(feature);
  out += "\n  elements:";
  for (Element element : rule.elements)
    out += std::string(" ") + elementName(element);
  out += "\n  widths:";
  for (unsigned width : rule.widths)
    out += " " + std::to_string(width);
  out += "\n";
  for (const Guard &guard : rule.guards)
    out += "  guard " + guard.name + (guard.quantified ? " quantified" : "") + (guard.optional ? " optional" : "") +
           "\n    statement " +
           print(guard.statement) + "\n    integer " + print(guard.integer) + "\n    bounded " + print(guard.bounded) +
           "\n";
  for (const Check &check : rule.checks) {
    out += "  check " + check.name + (check.obligation ? " obligation" : " search") + " guards=" +
           std::to_string(check.guards) + (check.quantified ? " quantified" : "") +
           (check.maxWidth ? " max-width=" + std::to_string(check.maxWidth) : "") +
           (check.replay.empty() ? "" : " replay=" + check.replay) +
           (check.skipAfterCounterexample ? " skip-after-counterexample" : "") +
           (check.abstractsNext ? " abstracts-next" : "") + " witnesses=" + countText(check.witnesses) + "\n";
    for (const ExprRef &hypothesis : check.assume)
      out += "    assume " + print(hypothesis) + "\n";
    out += "    refute " + print(check.refute) + "\n";
    if (check.small)
      out += "    small " + print(check.small) + "\n";
  }
  out += std::string("  action ") + actionName(rule.action.kind) + " " + rule.action.claim + "\n";
  return out;
}

std::string gemm_rules::tableDigest(const std::vector<RewriteRule> &table) {
  uint64_t hash = 0xcbf29ce484222325ull; // FNV-1a, 64 bits.
  for (const RewriteRule &rule : table)
    for (unsigned char byte : print(rule)) {
      hash ^= byte;
      hash *= 0x100000001b3ull;
    }
  char text[17];
  std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(hash));
  return text;
}

const RewriteRule *gemm_rules::findRule(const std::string &id) {
  for (const RewriteRule &rule : ruleTable())
    if (rule.id == id)
      return &rule;
  return nullptr;
}

// ---------------------------------------------------------------------------
// The rules.
// ---------------------------------------------------------------------------
namespace {

const Count searchBound{true, 0};
ExprRef index(const std::string &name) { return constant(name, Sort::Index); }
ExprRef at(int64_t value) { return literal(value, Sort::Index); }

// ---- Rule 1: the non-affine gather. ----------------------------------------
//
//   original P       for i < M, j < N, k < K:   C[i][j] += A[i][k] * B[f(k)][j]
//
//   rewritten Q      a gather of the rows f(0), ..., f(K-1) of B into a contiguous Bg,
//                    then a standard GEMM:      C[i][j] += A[i][k] * Bg[k][j]
//
// f is an uninterpreted function, M, N, K and R (the row count of B) are symbolic
// bit-vectors, A and B are uninterpreted. Elements are 32-bit and wrap (arith.addi/muli).
// The output cell (i, j) is symbolic, so one cell stands for all of them; the gather of
// column j touches column j only. A, B and f are functions here, and nothing writes them:
// that C is apart from them is a premise of the rule which no check states (the pattern's
// written-root-apart and table-is-read-only).
//
// The gather is materialised in one of two ways.
//
//   pull   for k < K:  Bg[k][j] = B[f(k)][j]
//          Each store goes to its own slot k. Nothing is ever overwritten.
//
//   push   The rows of B are read once, in storage order, and each is sent to its slot.
//          That needs the inverse of f, which is built by storing through f:
//            stage 0   for k < K:  valid[f(k)] = true;  slot[f(k)] = k
//            stage 1   for r < R:  if valid[r]:  Bg[slot[r]][j] = B[r][j]
//          Two k with the same f(k) store to the same slot[.] cell: the second overwrites
//          the first (run in parallel over k, they race), and the Bg row of the loser is
//          never written.
//
// Guards.  bounds      forall k < K.                 f(k) < R
//          injective   forall k1 != k2 below K.      f(k1) != f(k2)
//
// Proof (induction on the trip count of each loop; Z3 checks the steps):
//   pull   Ig(t):  forall k < t.  Bg[k] = B[f(k)]
//   push   I0(t):  (a) forall k < t.  valid[f(k)] and slot[f(k)] = k
//                  (b) forall r.      valid[r] -> slot[r] < t and f(slot[r]) = r
//          I1(s):  forall r < s.  valid[r] -> Bg[slot[r]] = B[r]
//          post:   forall k < K.  Bg[k] = B[f(k)]        (from I0(K), I1(R), bounds)
//   gemm   Both accumulators are equal before iteration k, and Bg[k] = B[f(k)], so they are
//          equal after it. The two GEMMs run the same k in the same order: no reordering
//          of the sum is involved, and no property of + and * is used.
//
// The guards are quantified, and are hypotheses of the checks that need one. The invariants
// are not quantified: a check takes the bound variable of its goal as a fresh constant (x)
// and its hypotheses at the terms it names. An instance of a hypothesis follows from the
// hypothesis, so UNSAT with the instances is UNSAT with the quantified invariant.
// (Quantified, I0(a) and I0(b) feed each other new terms f(slot[f(...)]) without end.)
RewriteRule gatherRule(bool push) {
  ExprRef M = index("M"), N = index("N"), K = index("K"), R = index("R"), i = index("i"), j = index("j");
  auto f = [](const ExprRef &k) { return apply("f", Sort::Index, {k}); };
  auto a = [&](const ExprRef &k) { return apply("A", Sort::Element, {i, k}); };   // A[i][k]
  auto b = [&](const ExprRef &row) { return apply("B", Sort::Element, {row, j}); }; // B[row][j]
  // The product of the obligations is uninterpreted: they hold of any multiplication, and
  // Z3 need not reason about a 32-bit multiplier to see that equal operands give equal
  // products.
  auto product = [](const ExprRef &x, const ExprRef &y) { return apply("product", Sort::Element, {x, y}); };
  ExprRef cell = both({ult(i, M), ult(j, N)});

  RewriteRule rule;
  rule.id = push ? "gather.push" : "gather.pull";
  rule.rule = "gather";
  rule.form = push ? "push" : "pull";
  rule.original = "C[i][j] += A[i][k] * B[f(k)][j]";
  rule.rewritten = std::string(push ? "slot[f(k)] = k;  Bg[slot[r]][j] = B[r][j];" : "Bg[k][j] = B[f(k)][j];") +
                   "  C[i][j] += A[i][k] * Bg[k][j]";
  rule.domainNote = "index width {width}, element i32 (wrapping), f uninterpreted";
  rule.elements = {Element::Int32};
  rule.widths = {32, 64};
  rule.proofHeading = "proof obligations (UNSAT = holds)";
  rule.searchHeading = "search (K, R <= {bound}, both nests unrolled; SAT = counterexample)";
  rule.verifiedNote = "every obligation UNSAT; no counterexample within the bound";
  rule.pattern.summary = "for i < M, j < N, k < K: C[i][j] += A[i][k] * B[table[k]][j], over i32";
  rule.pattern.features = {Feature::ThreeCountedLoops,  Feature::UpdateIsMultiplyAccumulate,
                           Feature::RowOfBThroughTable, Feature::TableIsReadOnly,
                           Feature::WrittenRootApart,   Feature::ElementIsWrappingInt32};
  if (!push) {
    // The pushed gather is checked, and no contract offers it: its second guard is a
    // condition on every pair of entries of the table.
    rule.action.kind = Action::GatherThenGemm;
    rule.action.claim = "rule_rewrites";
    rule.action.statement =
        "under the runtime guard, the nest computes every cell of C as `for k < K: Bg[k][j] = B[table[k]][j]` "
        "followed by `C[i][j] += A[i][k] * Bg[k][j]` in the same order of k, and the gather reads no row of B at "
        "or past its extent";
  }

  // The guards, and their instances over the runs a search unrolls.
  ExprRef n = variable("n", Sort::Index), n2 = variable("n2", Sort::Index);
  auto active = [&](const ExprRef &k) { return ult(k, K); };
  {
    ExprRef k = variable("gb_k", Sort::Index);
    Guard bounds;
    bounds.name = bounds.label = "bounds";
    bounds.quantified = true;
    bounds.statement = forAll({k}, implies(ult(k, K), ult(f(k), R)));
    bounds.bounded = allOf(n, searchBound, implies(active(n), ult(f(n), R)));
    rule.guards.push_back(bounds);
  }
  {
    ExprRef k1 = variable("gi_k1", Sort::Index), k2 = variable("gi_k2", Sort::Index);
    Guard injective;
    injective.name = injective.label = "injective";
    injective.quantified = true;
    injective.optional = !push; // A guard of the pushed gather; the pulled one never overwrites a slot.
    injective.statement =
        forAll({k1, k2}, implies(both({ult(k1, K), ult(k2, K), distinct(k1, k2)}), distinct(f(k1), f(k2))));
    injective.bounded =
        allOf(n, searchBound,
              allOf(n2, searchBound, implies(both({ult(n, n2), active(n2)}), distinct(f(n), f(n2)))));
    rule.guards.push_back(injective);
  }

  ExprRef x = index("x"), t = index("t"), zero = at(0), one = at(1);
  ExprRef Bg = constant("Bg", Sort::IndexToElement);
  // Ig at q:  q < upTo  ->  Bg[q] = B[f(q)]
  auto gathered = [&](const ExprRef &bg, const ExprRef &upTo, const ExprRef &q) {
    return implies(ult(q, upTo), equal(select(bg, q), b(f(q))));
  };
  auto obligation = [&](const std::string &name, std::vector<ExprRef> assume, const ExprRef &refute,
                        bool guarded = false) {
    Check check;
    check.name = name;
    check.guards = guarded ? Check::Statement : Check::NoGuards;
    check.quantified = guarded;
    check.assume = std::move(assume);
    check.assume.insert(check.assume.begin(), cell);
    check.refute = refute;
    rule.checks.push_back(check);
  };

  if (!push) {
    // Ig(0) holds of uninitialised memory.
    obligation("gather.init", {}, negation(gathered(Bg, zero, x)));
    // Ig(t), t < K  =>  Ig(t + 1) after Bg[t] = B[f(t)].
    obligation("gather.step", {ult(t, K), gathered(Bg, t, x)},
               negation(gathered(store(Bg, t, b(f(t))), add(t, one), x)));
    // The read of B[f(t)] is in bounds.
    obligation("gather.in-bounds", {ult(t, K)}, negation(ult(f(t), R)), /*guarded=*/true);
  } else {
    ExprRef valid = constant("valid", Sort::IndexToBool), slot = constant("slot", Sort::IndexToIndex);
    // I0(a) at q:  q < upTo  ->  valid[f(q)] and slot[f(q)] = q
    auto inverseA = [&](const ExprRef &v, const ExprRef &g, const ExprRef &upTo, const ExprRef &q) {
      return implies(ult(q, upTo), both({select(v, f(q)), equal(select(g, f(q)), q)}));
    };
    // I0(b) at r:  valid[r]  ->  slot[r] < upTo and f(slot[r]) = r
    auto inverseB = [&](const ExprRef &v, const ExprRef &g, const ExprRef &upTo, const ExprRef &r) {
      return implies(select(v, r), both({ult(select(g, r), upTo), equal(f(select(g, r)), r)}));
    };
    // I1 at r:  r < upTo and valid[r]  ->  Bg[slot[r]] = B[r]
    auto sent = [&](const ExprRef &bg, const ExprRef &upTo, const ExprRef &r) {
      return implies(both({ult(r, upTo), select(valid, r)}), equal(select(bg, select(slot, r)), b(r)));
    };
    ExprRef noneValid = constantArray(Sort::IndexToBool, no());
    // I0(0): no row is valid yet.
    obligation("stage0.init", {},
               negation(both({inverseA(noneValid, slot, zero, x), inverseB(noneValid, slot, zero, x)})));
    ExprRef valid1 = store(valid, f(t), yes()), slot1 = store(slot, f(t), t);
    // I0(a)(t), t < K  =>  I0(a)(t + 1). The one obligation that needs injectivity.
    obligation("stage0.step(a)", {ult(t, K), inverseA(valid, slot, t, x)},
               negation(inverseA(valid1, slot1, add(t, one), x)), /*guarded=*/true);
    // I0(b)(t), t < K  =>  I0(b)(t + 1)
    obligation("stage0.step(b)", {ult(t, K), inverseB(valid, slot, t, x)},
               negation(inverseB(valid1, slot1, add(t, one), x)));
    // The stores to valid[f(t)] and slot[f(t)] are in bounds.
    obligation("stage0.in-bounds", {ult(t, K)}, negation(ult(f(t), R)), /*guarded=*/true);
    // I1(0).
    obligation("stage1.init", {}, negation(sent(Bg, zero, x)));
    ExprRef Bg1 = ite(select(valid, t), store(Bg, select(slot, t), b(t)), Bg);
    // I0(b)(K), I1(t), t < R  =>  I1(t + 1): two valid rows have two slots.
    obligation("stage1.step",
               {inverseB(valid, slot, K, x), inverseB(valid, slot, K, t), ult(t, R), sent(Bg, t, x)},
               negation(sent(Bg1, add(t, one), x)));
    // The store to Bg[slot[t]] is in bounds.
    obligation("stage1.in-bounds", {inverseB(valid, slot, K, t), ult(t, R), select(valid, t)},
               negation(ult(select(slot, t), K)));
    // I0(a)(K), I1(R), bounds  =>  forall k < K. Bg[k] = B[f(k)]
    obligation("gather.post", {inverseA(valid, slot, K, x), sent(Bg, R, f(x))}, negation(gathered(Bg, K, x)),
               /*guarded=*/true);
  }
  { // Equal accumulators before iteration t < K are equal after it.
    ExprRef accP = constant("accP", Sort::Element), accQ = constant("accQ", Sort::Element);
    obligation("gemm.step", {gathered(Bg, K, t), ult(t, K), equal(accP, accQ)},
               distinct(add(accP, product(a(t), b(f(t)))), add(accQ, product(a(t), select(Bg, t)))));
  }

  // ---- The bounded search: both nests unrolled for K, R <= bound, quantifier-free. ----
  ExprRef bound = leaf(Op::SearchBound, Sort::Index);
  ExprRef small = both({ule(K, bound), ule(R, bound), cell});
  ExprRef allInBounds = rule.guards[0].bounded;
  ExprRef someOutOfBounds = anyOf(n, searchBound, both({active(n), negation(ult(f(n), R))}));
  // The rewritten nest, symbolically. slot0 and Bg0 are the memory before it: uninitialised.
  ExprRef Bg0 = constant("Bg0", Sort::IndexToElement), slot0 = constant("slot0", Sort::IndexToIndex);
  ExprRef accBg = variable("bg", Sort::IndexToElement);
  ExprRef bg;
  if (!push) {
    bg = fold(n, accBg, searchBound, Bg0, ite(active(n), store(accBg, n, b(f(n))), accBg));
  } else {
    ExprRef accValid = variable("valid", Sort::IndexToBool), accSlot = variable("slot", Sort::IndexToIndex);
    ExprRef valid = fold(n, accValid, searchBound, constantArray(Sort::IndexToBool, no()),
                         ite(active(n), store(accValid, f(n), yes()), accValid));
    ExprRef slot = fold(n, accSlot, searchBound, slot0, ite(active(n), store(accSlot, f(n), n), accSlot));
    bg = fold(n, accBg, searchBound, Bg0,
              ite(both({ult(n, R), select(valid, n)}), store(accBg, select(slot, n), b(n)), accBg));
  }
  // accP != accQ. With the product uninterpreted the query is decided by congruence;
  // UNSAT then holds of the 32-bit product too, which is one of its interpretations.
  ExprRef c0 = constant("C0", Sort::Element), acc = variable("acc", Sort::Element);
  auto resultsDiffer = [&](bool uninterpreted) {
    auto times = [&](const ExprRef &p, const ExprRef &q) { return uninterpreted ? product(p, q) : multiply(p, q); };
    ExprRef accP = fold(n, acc, searchBound, c0, ite(active(n), add(acc, times(a(n), b(f(n)))), acc));
    ExprRef accQ = fold(n, acc, searchBound, c0, ite(active(n), add(acc, times(a(n), select(bg, n))), acc));
    return distinct(accP, accQ);
  };
  auto search = [&](const std::string &name, std::vector<ExprRef> assume, const ExprRef &refute) {
    Check check;
    check.name = name;
    check.obligation = false;
    check.guards = Check::Bounded;
    check.assume = std::move(assume);
    check.refute = refute;
    return check;
  };
  { // An access out of bounds.
    Check check = search("search.out-of-bounds", {small}, someOutOfBounds);
    check.replay = "gather";
    rule.checks.push_back(check);
  }
  { // In bounds, and the two results differ: with any product, then with the 32-bit one.
    Check abstract = search("search.result-differs", {small, allInBounds}, resultsDiffer(true));
    abstract.skipAfterCounterexample = true;
    abstract.abstractsNext = true;
    rule.checks.push_back(abstract);
    Check concrete = search("search.result-differs.i32", {small, allInBounds}, resultsDiffer(false));
    concrete.skipAfterCounterexample = true;
    concrete.replay = "gather";
    rule.checks.push_back(concrete);
  }
  return rule;
}

// ---- Rule 2: the padding-free tail split of a loop over a dynamic dimension. ----
//
//   original P       for (k = 0; k < K; ++k)  body(k)
//
//   rewritten Q      Kmain = K - K % T                     // the aligned part, no padding
//                    for (kb = 0; kb < Kmain; kb += T)     // main blocks of T
//                      for (t = 0; t < T; ++t)  body(kb + t)
//                    for (k = Kmain; k < K; ++k)  body(k)  // the tail, fewer than T
//
// K and T are symbolic signed bit-vectors of the index width; <, % and the overflow
// conditions are the signed ones (% is bvsrem: truncated, the sign of the dividend, as
// arith.remsi). Signed overflow and division by zero are undefined, as in C and as the
// poison/undefined results of arith: a nest that reaches one has no meaning to preserve.
// body is opaque: the two nests are equivalent when they run the same body indices in the
// same order, which is what the obligations establish (so the result holds of any body).
//
// Guards.  k-nonneg     K >= 0
//          t-positive   T > 0
//
// Proof. Q is in one of two places when it runs a body: the main nest at (kb, t), or the
// tail at k. P's counter is coupled to it: kb + t in the main nest, k in the tail.
//   split.defined   Kmain is computed without undefined behaviour.
//   split.entry     Q's first step is P's: either Q enters the main nest and runs body(0)
//                   (so 0 < T and 0 < K), or it starts the tail at 0, or both nests are
//                   empty.
//   main.step       At (kb, t) with the invariant
//                     0 <= kb < Kmain,  kb % T = 0,  0 <= t < T
//                   body(kb + t) is in P's range (kb + t < K, no overflow), and Q's next
//                   place has the counter kb + t + 1: (kb, t + 1) if t + 1 < T, else
//                   (kb + T, 0) with the invariant again if kb + T < Kmain, else the tail
//                   starting at exactly Kmain = kb + t + 1.
//   tail.step       The tail is P's loop from the coupled counter: the same test, the same
//                   body, and an increment that does not overflow.
// By induction on the number of bodies run, Q runs body(0), body(1), ... as P does, and
// stops when P stops.
//
// main.step is about divisibility (stepping by T from 0 lands exactly on Kmain), which in
// bit-vectors is a divider and a multiplier for the SAT solver. Measured on Z3 4.13.3:
// UNSAT in 0.2 s at 8 bits, about 3 s at 12, no answer in 60 s at 16 or 32. So:
//   up to 12 bits    main.step is a bit-vector query like the others, and so is
//                    division.model, which says that K % T has the integer
//                    characterisation used below;
//   at any width     main.step(int) is the same obligation over the mathematical integers
//                    confined to the range of the width, where Z3's nonlinear arithmetic
//                    proves it at once. There K % T is r with K = Q * T + r, |r| < |T| and
//                    the sign of K: the definition of bvsrem (SMT-LIB, logic QF_BV:
//                    bvurem of the absolute values, negated when the dividend is
//                    negative; https://smt-lib.org/logics-all.shtml).
// Past 12 bits the step therefore rests on that definition and not on a bit-vector query.
RewriteRule tailSplitRule() {
  ExprRef K = index("K"), T = index("T"), zero = at(0), one = at(1);
  ExprRef lowest = leaf(Op::LeastSigned, Sort::Index);
  auto integer = [](const std::string &name) { return constant(name, Sort::Integer); };
  auto number = [](int64_t value) { return literal(value, Sort::Integer); };
  ExprRef Ki = integer("K"), Ti = integer("T");

  RewriteRule rule;
  rule.id = "tail-split";
  rule.rule = "tail-split";
  rule.original = "for (k = 0; k < K; ++k) body(k)";
  rule.rewritten = "Kmain = K - K % T;\n"
                   "for (kb = 0; kb < Kmain; kb += T) for (t = 0; t < T; ++t) body(kb + t);\n"
                   "for (k = Kmain; k < K; ++k) body(k)";
  rule.domainNote = "index width {width}, signed; overflow and division by zero are undefined";
  rule.elements = {Element::Int32};
  rule.widths = {32};
  rule.proofHeading = "proof obligations (UNSAT = holds)";
  rule.searchHeading = "search (over the inputs K, T; SAT = counterexample)";
  rule.verifiedNote = "every obligation UNSAT, main.step over the integers; no input goes wrong at entry";
  rule.verifiedNoteNarrow = "every obligation UNSAT; no input goes wrong at entry";
  rule.narrowWidth = 12;
  rule.pattern.summary = "for (k = 0; k < K; ++k) body(k), K a value of the run";

  Guard nonneg;
  nonneg.name = "k-nonneg";
  nonneg.label = "K >= 0";
  nonneg.statement = sge(K, zero);
  nonneg.integer = sge(Ki, number(0));
  nonneg.optional = true; // With T > 0 and K < 0 neither nest runs a body.
  Guard positive;
  positive.name = "t-positive";
  positive.label = "T > 0";
  positive.statement = sgt(T, zero);
  positive.integer = sgt(Ti, number(0));
  rule.guards = {nonneg, positive};

  ExprRef dividesByZero = equal(T, zero);
  ExprRef remainderOverflows = both({equal(K, lowest), equal(T, at(-1))});
  ExprRef rem = remainder(K, T);
  ExprRef Kmain = subtract(K, rem);
  ExprRef subtractionOverflows = negation(subtractFits(K, rem));
  ExprRef defined = both({negation(dividesByZero), negation(remainderOverflows), negation(subtractionOverflows)});
  // Q's first step agrees with P's.
  ExprRef entersMain = slt(zero, Kmain);
  ExprRef entryAgrees = ite(entersMain, both({slt(zero, T), slt(zero, K)}),
                            either({equal(Kmain, zero), both({negation(slt(Kmain, K)), negation(slt(zero, K))})}));

  auto prove = [&](const std::string &name, const ExprRef &negated, unsigned maxWidth = 0) {
    Check check;
    check.name = name;
    check.guards = Check::Statement;
    check.refute = negated;
    check.maxWidth = maxWidth;
    rule.checks.push_back(check);
  };
  prove("split.defined", negation(defined));
  prove("split.entry", both({defined, negation(entryAgrees)}));
  {
    ExprRef kb = index("kb"), t = index("t");
    auto invariant = [&](const ExprRef &block, const ExprRef &offset) {
      return both({sle(zero, block), slt(block, Kmain), equal(remainder(block, T), zero), sle(zero, offset),
                   slt(offset, T)});
    };
    ExprRef at2 = add(kb, t), nextBlock = add(kb, T);
    ExprRef bodyInRange = both({addFits(kb, t), slt(at2, K)});
    ExprRef successor =
        ite(slt(add(t, one), T), invariant(kb, add(t, one)),
            both({addFits(kb, T), equal(nextBlock, add(at2, one)),
                  ite(slt(nextBlock, Kmain), invariant(nextBlock, zero), equal(nextBlock, Kmain))}));
    prove("main.step", both({defined, invariant(kb, t), negation(both({bodyInRange, successor}))}), 12);

    ExprRef quot = quotient(K, T); // bvsdiv
    ExprRef prod = multiply(quot, T);
    ExprRef exact = both({multiplyFits(quot, T), addFits(prod, rem), equal(K, add(prod, rem))});
    ExprRef below = ite(sge(K, zero), both({sle(zero, rem), ite(sgt(T, zero), slt(rem, T), slt(T, negate(rem)))}),
                        both({sle(rem, zero), ite(sgt(T, zero), slt(negate(T), rem), slt(T, rem))}));
    prove("division.model", both({defined, negation(both({exact, below}))}), 12);
  }
  { // The same step over the integers of the width's range.
    ExprRef kb = integer("kb"), t = integer("t"), q = integer("q"), Q = integer("Q"), r = integer("r");
    ExprRef low = leaf(Op::IntegerLeast, Sort::Integer), high = leaf(Op::IntegerGreatest, Sort::Integer);
    auto inRange = [&](const ExprRef &value) { return both({sle(low, value), sle(value, high)}); };
    ExprRef magnitude = ite(sge(Ti, number(0)), Ti, negate(Ti));
    ExprRef KmainInt = subtract(Ki, r);
    ExprRef nextBlock = add(kb, Ti);
    ExprRef successor =
        ite(slt(add(t, number(1)), Ti), yes(), // (kb, t + 1): the invariant, at sight
            both({inRange(nextBlock), equal(nextBlock, add(add(kb, t), number(1))),
                  ite(slt(nextBlock, KmainInt),
                      both({sle(number(0), nextBlock), equal(nextBlock, multiply(add(q, number(1)), Ti))}),
                      equal(nextBlock, KmainInt))}));
    Check check;
    check.name = "main.step(int)";
    check.guards = Check::Integer;
    check.assume = {
        both({inRange(Ki), inRange(Ti), inRange(kb), inRange(t)}),
        // defined
        both({distinct(Ti, number(0)), negation(both({equal(Ki, low), equal(Ti, number(-1))})), inRange(KmainInt)}),
        both({equal(Ki, add(multiply(Q, Ti), r)),
              ite(sge(Ki, number(0)), both({sle(number(0), r), slt(r, magnitude)}),
                  both({slt(negate(magnitude), r), sle(r, number(0))}))}),
        // the invariant
        both({sle(number(0), kb), slt(kb, KmainInt), equal(kb, multiply(q, Ti)), sle(number(0), t), slt(t, Ti)})};
    check.refute = negation(both({inRange(add(kb, t)), slt(add(kb, t), Ki), successor}));
    rule.checks.push_back(check);
  }
  {
    ExprRef k = index("k");
    prove("tail.step", both({slt(k, K), negation(addFits(k, one))}));
  }

  // ---- The search. Its queries are over the inputs (K, T) alone, so a model is a pair on
  // which Q, started from its first statement, goes wrong. A small pair first, for a
  // readable counterexample; then any pair. ----
  ExprRef small = both({sle(at(-16), K), sle(K, at(16)), sle(at(-16), T), sle(T, at(16))});
  auto search = [&](const std::string &name, const ExprRef &wrong) {
    Check check;
    check.name = name;
    check.obligation = false;
    check.guards = Check::Statement;
    check.refute = wrong;
    check.small = small;
    check.replay = "tail-split";
    rule.checks.push_back(check);
  };
  search("search.divide-by-zero", dividesByZero);
  search("search.signed-overflow",
         both({negation(dividesByZero), either({remainderOverflows, subtractionOverflows})}));
  search("search.wrong-iterations", both({defined, negation(entryAgrees)}));
  return rule;
}

// ---- Rule 3: the order of accumulation. --------------------------------------
//
//   original P       acc = 0;  for k < K:  acc = acc + x[k]            (one adder, in order)
//
//   rewritten Q      pipe2   two lanes, as a pipelined adder of latency 2 runs them:
//                              p[k % 2] = p[k % 2] + x[k];   result p[0] + p[1]
//                    tree4   a balanced adder tree over 4 terms: (x0 + x1) + (x2 + x3)
//                    tree8   the same over 8
//                    laws    the two laws every reordering is made of:
//                              (a + b) + c = a + (b + c)   and   a + b = b + a
//
// x[k] stands for the product A[i][k] * B[k][j] of a systolic cell; it is a free symbol, so
// the result holds of any terms.
//
// Elements.  int32   32-bit vectors, + is bvadd (wraps, as arith.addi).
//            fp32    IEEE 754 binary32 in Z3's floating-point theory, + is fp.add with
//                    round-to-nearest-even. Two results differ when they are not fp.eq.
//                    The inputs and both results are required to be finite, so a model is a
//                    difference of rounding and not a NaN or an infinity (NaN is not fp.eq
//                    to itself, which would make every query trivially SAT).
//
// There is no guard: the rule is stated for int32 (`elements`), where it is unconditional;
// over fp32, which the verifier can be asked for as a control, no condition on the
// dimensions repairs it.
//
// Proof (int32).
//   pipe2   Coupling: acc = p[0] + p[1]. It holds at the start (pipe.init) and a step into
//           either lane preserves it (pipe.step(lane0), pipe.step(lane1)); the result of Q
//           is p[0] + p[1]. By induction on K the results are equal for every K, whichever
//           lane each k goes to.
//   tree4, tree8, laws   Closed terms: the query is the whole claim.
// A tree over any other number of terms follows from the two laws by the generalised
// associative law; that step is not checked by Z3.
//
// Over fp32 a failed pipe.step is not by itself a counterexample (the coupling it starts
// from need not be reachable), so, as for the other rules, only the search over whole runs
// refutes, and its models are replayed with the float of the host.
RewriteRule reassocRule(const std::string &form) {
  auto element = [](const std::string &name) { return constant(name, Sort::Element); };
  ExprRef zero = literal(0, Sort::Element);

  RewriteRule rule;
  rule.id = "reassoc." + form;
  rule.rule = "reassoc";
  rule.form = form;
  rule.original = "acc = 0; for k < K: acc = acc + x[k]";
  rule.rewritten = form == "pipe2"   ? "p[k % 2] = p[k % 2] + x[k]; result p[0] + p[1]"
                   : form == "tree4" ? "(x0 + x1) + (x2 + x3)"
                   : form == "tree8" ? "((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))"
                                     : "(a + b) + c -> a + (b + c);  a + b -> b + a";
  rule.domainNote = "element {element}";
  rule.elements = {Element::Int32};
  rule.widths = {32};
  rule.proofHeading = form == "pipe2" ? "proof obligations (UNSAT = holds)"
                                      : "proof obligations (UNSAT = holds; closed terms, so a model is a "
                                        "counterexample)";
  rule.searchHeading = "search (K = max(3, {bound}), both adders unrolled; SAT = counterexample)";
  rule.verifiedNote = "every obligation UNSAT";
  rule.pattern.summary = "acc = 0; for k < K: acc = acc + x[k], over a wrapping integer";

  // A query over whole runs: UNSAT is the claim, a model is replayed.
  auto whole = [&](const std::string &name, const std::string &replay, std::vector<ExprRef> terms,
                   const ExprRef &original, const ExprRef &rewritten) {
    Check check;
    check.name = name;
    for (const ExprRef &term : terms)
      check.assume.push_back(finite(term));
    check.refute = differs(original, rewritten);
    check.replay = replay;
    check.witnesses = Count{false, static_cast<unsigned>(terms.size())};
    rule.checks.push_back(check);
  };
  auto terms = [&](unsigned count) {
    std::vector<ExprRef> x;
    for (unsigned n = 0; n < count; ++n)
      x.push_back(element("x" + std::to_string(n)));
    return x;
  };
  auto chainOf = [&](const std::vector<ExprRef> &x) {
    ExprRef acc = zero;
    for (const ExprRef &value : x)
      acc = add(acc, value);
    return acc;
  };
  auto treeOf = [&](std::vector<ExprRef> x) {
    while (x.size() > 1) {
      std::vector<ExprRef> next;
      for (size_t n = 0; n + 1 < x.size(); n += 2)
        next.push_back(add(x[n], x[n + 1]));
      x = next;
    }
    return x[0];
  };

  if (form == "pipe2") {
    ExprRef p0 = element("p0"), p1 = element("p1"), x = element("x");
    auto step = [&](const std::string &name, const ExprRef &before, const ExprRef &after) {
      Check check;
      check.name = name;
      check.assume = {both({finite(p0), finite(p1), finite(x)})};
      check.refute = differs(before, after);
      rule.checks.push_back(check);
    };
    step("pipe.init", zero, add(zero, zero));
    step("pipe.step(lane0)", add(add(p0, p1), x), add(add(p0, x), p1));
    step("pipe.step(lane1)", add(add(p0, p1), x), add(p0, add(p1, x)));
    // Both adders unrolled over max(3, bound) terms x0, x1, ...
    const Count count{true, 3};
    ExprRef n = variable("n", Sort::Index), acc = variable("acc", Sort::Element);
    ExprRef term = member("x", Sort::Element, n);
    auto lane = [&](int64_t which) {
      return fold(n, acc, count, zero,
                  ite(equal(remainder(n, literal(2, Sort::Index)), literal(which, Sort::Index)), add(acc, term), acc));
    };
    Check check;
    check.name = "search.result-differs";
    check.obligation = false;
    check.assume = {allOf(n, count, finite(term))};
    check.refute = differs(fold(n, acc, count, zero, add(acc, term)), add(lane(0), lane(1)));
    check.replay = "reassoc.pipe";
    check.witnesses = count;
    rule.checks.push_back(check);
  } else if (form == "tree4" || form == "tree8") {
    std::vector<ExprRef> x = terms(form == "tree4" ? 4 : 8);
    whole("tree.result-differs", "reassoc.tree", x, chainOf(x), treeOf(x));
  } else {
    std::vector<ExprRef> x = terms(3);
    whole("law.associative", "reassoc.associate", x, add(add(x[0], x[1]), x[2]), add(x[0], add(x[1], x[2])));
    whole("law.commutative", "reassoc.commute", {x[0], x[1]}, add(x[0], x[1]), add(x[1], x[0]));
  }
  return rule;
}

// ---- Rule 4: an access under a level whose upper bound is a value of the run. ----
//
//   original P       for (l = 0; l < U; ++l)  ... X[.., l, ..] ...     X's extent there is E
//
//   claim            every such access is inside its root:  l <u E
//
// U and E are symbolic bit-vectors of the index width: U a constant, an argument of the
// function or an extent of a root; E an extent of X that its type fixes or leaves open. The
// level's comparison with U is the signed one (scf.for, affine.for) or the unsigned one; an
// index is outside its root when index >=u extent, as the importer states that side
// condition. This is gemm.dynamic_bounds.in_bounds (GemmOpt/DynamicBounds.h) for a subscript
// that is one level; a subscript of another form (a coefficient, a constant, two levels) is
// not an instance of this rule, and the tool asks the solver about it as it did.
//
// Guards.  extent-covers    E >=u U     The caller checks it at run time (the contract's
//                                       runtime guard), unless U and E are both constants.
//          upper-positive   U >= 1      A premise of the record's claim ("at every value of
//                                       the parameters that is at least 1"). The check does
//                                       not need it: a level with a value has 0 < U.
//
// Proof. One closed query: under the guards and the level's bounds, l >=u E has no model.
// Nothing is unrolled and no induction is involved, so UNSAT is the whole claim at that
// width.
RewriteRule dynamicBoundsRule(bool isSigned) {
  ExprRef l = index("l"), U = index("U"), E = index("E"), zero = at(0);

  RewriteRule rule;
  rule.id = isSigned ? "dynamic-bounds.signed" : "dynamic-bounds.unsigned";
  rule.rule = "dynamic-bounds";
  rule.form = isSigned ? "signed" : "unsigned";
  rule.original = std::string("for (l = 0; l ") + (isSigned ? "<s" : "<u") + " U; ++l) ... X[.., l, ..] ...";
  rule.rewritten = "the same access, known inside its root: l <u E";
  rule.domainNote = "index width {width}; U the level's upper bound, E the extent of X in that dimension";
  rule.elements = {Element::Int32};
  rule.widths = {8, 16, 32, 64};
  rule.proofHeading = "proof obligations (UNSAT = holds; a closed term, so a model is a counterexample)";
  rule.searchHeading = "search (over l, U, E; SAT = counterexample)";
  rule.verifiedNote = "every obligation UNSAT; no level value is at or past the extent";
  rule.pattern.summary = "a subscript that is one level, the level from 0 by 1 to a constant or a symbol";
  rule.pattern.features = {Feature::SubscriptIsOneLevel, Feature::LevelAscendsFromZeroByOne,
                           Feature::LevelUpperIsConstantOrSymbol,
                           isSigned ? Feature::LevelComparesSigned : Feature::LevelComparesUnsigned};
  rule.action.kind = Action::ClaimAccessInBounds;
  rule.action.claim = "gemm.dynamic_bounds.in_bounds";
  rule.action.statement = "every subscript is below its extent at every value of the parameters that is at least "
                          "1, under the runtime guard";

  Guard covers;
  covers.name = "extent-covers";
  covers.label = "E >=u U";
  covers.statement = ule(U, E);
  Guard positive;
  positive.name = "upper-positive";
  positive.label = "U >= 1";
  positive.statement = sle(at(1), U);
  positive.optional = true;
  rule.guards = {covers, positive};

  ExprRef within = isSigned ? both({sle(zero, l), slt(l, U)}) : ult(l, U);
  ExprRef outside = ule(E, l);
  Check proof;
  proof.name = "access.in-bounds";
  proof.guards = Check::Statement;
  proof.assume = {within};
  proof.refute = outside;
  rule.checks.push_back(proof);

  Check search;
  search.name = "search.out-of-bounds";
  search.obligation = false;
  search.guards = Check::Statement;
  search.assume = {within};
  search.refute = outside;
  search.small = both({ule(l, at(16)), ule(U, at(16)), ule(E, at(16))});
  search.replay = "dynamic-bounds";
  rule.checks.push_back(search);
  return rule;
}

} // namespace

const std::vector<RewriteRule> &gemm_rules::ruleTable() {
  static const std::vector<RewriteRule> table = {
      gatherRule(false),      gatherRule(true),       tailSplitRule(),         reassocRule("laws"),
      reassocRule("pipe2"),   reassocRule("tree4"),   reassocRule("tree8"),    dynamicBoundsRule(true),
      dynamicBoundsRule(false)};
  return table;
}
