//===- RuleFastPathMatcher.cpp - A claim by a rule the build verified -----===//
//
// See GemmOpt/RuleFastPathMatcher.h.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/RuleFastPathMatcher.h"

#include "GemmOpt/RewriteRuleSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <optional>

using namespace mlir;
using namespace mlir::gemm_opt;
using namespace mlir::generalized_gemm;
using gemm_rules::Action;
using gemm_rules::ExprRef;
using gemm_rules::Feature;
using gemm_rules::Guard;
using RuleOp = gemm_rules::Op;
using gemm_rules::RewriteRule;

// ---------------------------------------------------------------------------
// The certificate of the build's gate (tools/rule-verifier/CMakeLists.txt).
// ---------------------------------------------------------------------------
namespace {

struct CertifiedInstance {
  const char *id, *element;
  unsigned width, queries;
};

const CertifiedInstance certifiedInstances[] = {
#define GEMM_RULE_TABLE_DIGEST(digest)
#define GEMM_RULE_TABLE_SOLVER(solver)
#define GEMM_VERIFIED_RULE(id, element, width, queries) {id, element, width, queries},
#include "GemmOpt/VerifiedRules.inc"
#undef GEMM_RULE_TABLE_DIGEST
#undef GEMM_RULE_TABLE_SOLVER
#undef GEMM_VERIFIED_RULE
};

const char *const certifiedDigest =
#define GEMM_RULE_TABLE_DIGEST(digest) digest
#define GEMM_RULE_TABLE_SOLVER(solver)
#define GEMM_VERIFIED_RULE(id, element, width, queries)
#include "GemmOpt/VerifiedRules.inc"
#undef GEMM_RULE_TABLE_DIGEST
#undef GEMM_RULE_TABLE_SOLVER
#undef GEMM_VERIFIED_RULE
    ;

const char *const certifiedSolver =
#define GEMM_RULE_TABLE_DIGEST(digest)
#define GEMM_RULE_TABLE_SOLVER(solver) solver
#define GEMM_VERIFIED_RULE(id, element, width, queries)
#include "GemmOpt/VerifiedRules.inc"
#undef GEMM_RULE_TABLE_DIGEST
#undef GEMM_RULE_TABLE_SOLVER
#undef GEMM_VERIFIED_RULE
    ;

double microsecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
}

// ---------------------------------------------------------------------------
// A rule's guard on a nest.
// ---------------------------------------------------------------------------

/// What a symbol of a rule stands for in a nest.
struct Binding {
  enum Kind { Number, Parameter, Extent, Table } kind = Number;
  int64_t number = 0;           // Number; and Extent when the root's type fixes it.
  bool known = true;            // Extent: the type fixes it.
  BoundsSymbol parameter;       // Parameter: an argument, or an extent a level runs to.
  unsigned root = 0, dimension = 0; // Extent and Table.
};
using Bindings = std::map<std::string, Binding>;

uint64_t maskOf(unsigned width) { return width >= 64 ? ~uint64_t(0) : (uint64_t(1) << width) - 1; }
int64_t asSigned(uint64_t value, unsigned width) {
  if (width < 64 && (value >> (width - 1)) & 1)
    value |= ~uint64_t(0) << width;
  return int64_t(value);
}

/// The value of an expression of the rule table when the bindings fix every symbol it reads,
/// in the arithmetic of the index width (a Bool as 0 or 1). Unset when they do not, or when
/// the expression has an operator that has no value here (a function, a quantifier).
std::optional<uint64_t> evaluate(const ExprRef &e, const Bindings &bindings, unsigned width) {
  const uint64_t mask = maskOf(width);
  auto arg = [&](size_t n) { return evaluate(e->args.at(n), bindings, width); };
  auto binary = [&](auto &&apply) -> std::optional<uint64_t> {
    std::optional<uint64_t> a = arg(0), b = arg(1);
    if (!a || !b)
      return std::nullopt;
    return apply(*a, *b);
  };
  switch (e->op) {
  case RuleOp::Constant: {
    auto found = bindings.find(e->name);
    if (found == bindings.end() || e->sort != gemm_rules::Sort::Index)
      return std::nullopt;
    const Binding &binding = found->second;
    if (binding.kind == Binding::Number || (binding.kind == Binding::Extent && binding.known))
      return uint64_t(binding.number) & mask;
    return std::nullopt;
  }
  case RuleOp::Literal:
    return e->sort == gemm_rules::Sort::Index ? std::optional<uint64_t>(uint64_t(e->value) & mask) : std::nullopt;
  case RuleOp::True:
    return 1;
  case RuleOp::False:
    return 0;
  case RuleOp::Not: {
    std::optional<uint64_t> a = arg(0);
    return a ? std::optional<uint64_t>(!*a) : std::nullopt;
  }
  case RuleOp::And:
  case RuleOp::Or: {
    uint64_t all = e->op == RuleOp::And;
    for (const ExprRef &part : e->args) {
      std::optional<uint64_t> value = evaluate(part, bindings, width);
      if (!value)
        return std::nullopt;
      all = e->op == RuleOp::And ? (all && *value) : (all || *value);
    }
    return all;
  }
  case RuleOp::Implies:
    return binary([](uint64_t a, uint64_t b) { return uint64_t(!a || b); });
  case RuleOp::Equal:
    return binary([](uint64_t a, uint64_t b) { return uint64_t(a == b); });
  case RuleOp::Distinct:
    return binary([](uint64_t a, uint64_t b) { return uint64_t(a != b); });
  case RuleOp::Add:
    return binary([&](uint64_t a, uint64_t b) { return (a + b) & mask; });
  case RuleOp::Subtract:
    return binary([&](uint64_t a, uint64_t b) { return (a - b) & mask; });
  case RuleOp::UnsignedLess:
    return binary([](uint64_t a, uint64_t b) { return uint64_t(a < b); });
  case RuleOp::UnsignedLessEqual:
    return binary([](uint64_t a, uint64_t b) { return uint64_t(a <= b); });
  case RuleOp::SignedLess:
    return binary([&](uint64_t a, uint64_t b) { return uint64_t(asSigned(a, width) < asSigned(b, width)); });
  case RuleOp::SignedLessEqual:
    return binary([&](uint64_t a, uint64_t b) { return uint64_t(asSigned(a, width) <= asSigned(b, width)); });
  case RuleOp::SignedGreater:
    return binary([&](uint64_t a, uint64_t b) { return uint64_t(asSigned(a, width) > asSigned(b, width)); });
  case RuleOp::SignedGreaterEqual:
    return binary([&](uint64_t a, uint64_t b) { return uint64_t(asSigned(a, width) >= asSigned(b, width)); });
  default:
    return std::nullopt;
  }
}

enum class Holds { Here, AtRunTime, No };

/// A guard of the form  X <=u E  on a nest, with E an extent of a root. Here: the nest fixes
/// both sides and the guard is true. AtRunTime: it is a conjunct of the record's run-time
/// guard, `extent >= X`, which `out` is set to. No: the nest makes it false, or the guard is
/// no statement the record's run-time guard can carry.
Holds instantiateExtentGuard(const Guard &guard, const Bindings &bindings, unsigned width, NestExtentGuard &out) {
  if (std::optional<uint64_t> value = evaluate(guard.statement, bindings, width))
    return *value ? Holds::Here : Holds::No;
  const ExprRef &e = guard.statement;
  if (!e || e->op != RuleOp::UnsignedLessEqual || e->args[0]->op != RuleOp::Constant || e->args[1]->op != RuleOp::Constant)
    return Holds::No;
  auto lhs = bindings.find(e->args[0]->name), rhs = bindings.find(e->args[1]->name);
  if (lhs == bindings.end() || rhs == bindings.end() || rhs->second.kind != Binding::Extent)
    return Holds::No;
  out = NestExtentGuard();
  out.root = rhs->second.root;
  out.dimension = rhs->second.dimension;
  std::string need;
  if (lhs->second.kind == Binding::Number) {
    out.constant = lhs->second.number;
    need = std::to_string(out.constant);
  } else if (lhs->second.kind == Binding::Parameter) {
    const BoundsSymbol &symbol = lhs->second.parameter;
    NestGuardTerm term;
    term.coefficient = 1;
    term.isExtent = symbol.isExtent;
    term.argument = symbol.argument;
    term.root = symbol.root;
    term.dimension = symbol.dimension;
    out.terms.push_back(term);
    need = symbol.text();
  } else {
    return Holds::No;
  }
  out.text = BoundsSymbol{true, 0, out.root, out.dimension}.text() + " >= " + need;
  return Holds::AtRunTime;
}

/// A guard of the form  forall k. k <u K -> f(k) <u R  on a nest, with f an index table, K a
/// count and R an extent of a root: a conjunct `out` of a rewrite's run-time guard. False when
/// the guard is another statement.
bool instantiateTableGuard(const Guard &guard, const Bindings &bindings, NestTableGuard &out) {
  const ExprRef &e = guard.statement;
  if (!e || e->op != RuleOp::ForAll || e->args.size() != 2 || e->args[1]->op != RuleOp::Implies)
    return false;
  const ExprRef &variable = e->args[0], &below = e->args[1]->args[0], &entry = e->args[1]->args[1];
  auto isVariable = [&](const ExprRef &x) { return x->op == RuleOp::Variable && x->name == variable->name; };
  if (below->op != RuleOp::UnsignedLess || !isVariable(below->args[0]) || below->args[1]->op != RuleOp::Constant)
    return false;
  if (entry->op != RuleOp::UnsignedLess || entry->args[0]->op != RuleOp::Apply || entry->args[0]->args.size() != 1 ||
      !isVariable(entry->args[0]->args[0]) || entry->args[1]->op != RuleOp::Constant)
    return false;
  auto count = bindings.find(below->args[1]->name), table = bindings.find(entry->args[0]->name);
  auto extent = bindings.find(entry->args[1]->name);
  if (count == bindings.end() || table == bindings.end() || extent == bindings.end() ||
      table->second.kind != Binding::Table || extent->second.kind != Binding::Extent)
    return false;
  out = NestTableGuard();
  out.table = table->second.root;
  out.root = extent->second.root;
  out.dimension = extent->second.dimension;
  std::string countText;
  if (count->second.kind == Binding::Number) {
    out.countConstant = count->second.number;
    countText = std::to_string(out.countConstant);
  } else if (count->second.kind == Binding::Parameter && !count->second.parameter.isExtent) {
    out.countIsArgument = true;
    out.countArgument = count->second.parameter.argument;
    countText = count->second.parameter.text();
  } else {
    return false;
  }
  out.text = "every entry of root " + std::to_string(out.table) + " at an index below " + countText + " is below " +
             BoundsSymbol{true, 0, out.root, out.dimension}.text() + " (unsigned, at the index width)";
  return true;
}

// ---------------------------------------------------------------------------
// The features of a subscript and its level (the rule dynamic-bounds).
// ---------------------------------------------------------------------------

struct SubscriptAtLevel {
  const NestViewDimension &dimension;
  const NestLevel *level = nullptr; // The one level the subscript reads, when it reads one.
  const LevelUpper *upper = nullptr;
};

bool hasFeature(Feature feature, const SubscriptAtLevel &at) {
  switch (feature) {
  case Feature::SubscriptIsOneLevel:
    return at.dimension.affine && at.dimension.parameters.empty() && at.dimension.constant == 0 &&
           at.dimension.levels.size() == 1 && at.dimension.levels.front().second == 1 && at.level;
  case Feature::LevelAscendsFromZeroByOne:
    return at.level && !at.level->descending && at.level->stride == 1 && at.level->lower && *at.level->lower == 0;
  case Feature::LevelUpperIsConstantOrSymbol:
    return at.upper != nullptr; // dynamicBoundsShape: a constant, or one parameter with coefficient 1.
  case Feature::LevelComparesSigned:
    return at.level && at.level->isSigned;
  case Feature::LevelComparesUnsigned:
    return at.level && !at.level->isSigned;
  default:
    return false; // A feature of a whole nest: no subscript has it.
  }
}

// ---------------------------------------------------------------------------
// The features of a whole nest, read off its copy (the rule gather).
// ---------------------------------------------------------------------------

/// What the copy of a nest is, as far as it could be read. Each part is set only when the
/// parts before it are.
struct NestShape {
  // Three perfectly nested scf.for, outermost first, each from 0 by 1.
  bool counted = false, unsignedLoops = false;
  Value levels[3];                     // The induction variables i, j, k.
  NestRuleRewrite::Extent extents[3];  // What each runs to.
  // The body: C[i][j] = C[i][j] + A[i][k] * B[row][j].
  bool multiplyAccumulate = false;
  Value rootC, rootA, rootB, row;
  Operation *multiply = nullptr, *accumulate = nullptr;
  // The row of B: table[k].
  bool rowThroughTable = false;
  Value rootTable;
};

bool isConstantIndex(Value value, int64_t expected) {
  APInt constant;
  return matchPattern(value, m_ConstantInt(&constant)) && constant.getSExtValue() == expected;
}

/// A memref.load of `root` at exactly `indices`, or null.
memref::LoadOp loadOf(Value value, std::initializer_list<Value> indices) {
  auto load = value.getDefiningOp<memref::LoadOp>();
  if (!load || load.getIndices().size() != indices.size())
    return nullptr;
  size_t n = 0;
  for (Value index : indices)
    if (load.getIndices()[n++] != index)
      return nullptr;
  return load;
}

NestShape readShape(const OutlinedNest &nest) {
  NestShape shape;
  if (!nest.unsupported.empty() || !nest.module)
    return shape;
  func::FuncOp function = nest.outlined();
  if (!function || function.isExternal())
    return shape;
  Block &entry = function.getBody().front();
  auto isArgument = [&](Value value) {
    auto argument = llvm::dyn_cast<BlockArgument>(value);
    return argument && argument.getOwner() == &entry;
  };
  // The copy's arguments: its roots, then its scalars.
  auto extentOf = [&](Value upper, NestRuleRewrite::Extent &out) {
    APInt constant;
    if (matchPattern(upper, m_ConstantInt(&constant))) {
      out.constant = constant.getSExtValue();
      return true;
    }
    if (!isArgument(upper))
      return false;
    const unsigned number = llvm::cast<BlockArgument>(upper).getArgNumber();
    for (const NestScalar &scalar : nest.scalars)
      if (scalar.outlined == number && scalar.source == NestScalar::FunctionArgument) {
        out.isArgument = true;
        out.argument = scalar.argument;
        return true;
      }
    return false;
  };

  // The copy is constants, one loop, and the return.
  scf::ForOp loop;
  for (Operation &op : entry) {
    if (op.hasTrait<OpTrait::ConstantLike>() || op.hasTrait<OpTrait::IsTerminator>())
      continue;
    if (loop || !(loop = llvm::dyn_cast<scf::ForOp>(&op)))
      return shape;
  }
  bool anyUnsigned = false, allUnsigned = true;
  for (unsigned depth = 0; depth < 3; ++depth) {
    if (!loop || loop.getNumResults() != 0 || !isConstantIndex(loop.getLowerBound(), 0) ||
        !isConstantIndex(loop.getStep(), 1) || !loop.getInductionVar().getType().isIndex() ||
        !extentOf(loop.getUpperBound(), shape.extents[depth]))
      return shape;
    shape.levels[depth] = loop.getInductionVar();
    anyUnsigned |= loop.getUnsignedCmp();
    allUnsigned &= loop.getUnsignedCmp();
    if (depth == 2)
      break;
    // The body is the next loop and nothing else.
    Block &body = *loop.getBody();
    if (std::distance(body.begin(), body.end()) != 2)
      return shape;
    loop = llvm::dyn_cast<scf::ForOp>(&body.front());
  }
  if (anyUnsigned != allUnsigned)
    return shape;
  shape.unsignedLoops = allUnsigned;
  shape.counted = true;

  // The innermost body: four loads, a multiplication, an addition, a store, the terminator.
  Block &body = *loop.getBody();
  if (std::distance(body.begin(), body.end()) != 8)
    return shape;
  memref::StoreOp store;
  for (Operation &op : body)
    if (auto one = llvm::dyn_cast<memref::StoreOp>(&op)) {
      if (store)
        return shape;
      store = one;
    }
  const Value i = shape.levels[0], j = shape.levels[1], k = shape.levels[2];
  if (!store || store.getIndices().size() != 2 || store.getIndices()[0] != i || store.getIndices()[1] != j)
    return shape;
  Operation *accumulate = store.getValueToStore().getDefiningOp();
  if (!accumulate || accumulate->getNumOperands() != 2 || accumulate->getNumResults() != 1)
    return shape;
  // The accumulator first, then the product, each as the rule writes it.
  memref::LoadOp loadC = loadOf(accumulate->getOperand(0), {i, j});
  Operation *multiply = accumulate->getOperand(1).getDefiningOp();
  if (!loadC || loadC.getMemRef() != store.getMemRef() || !multiply || multiply->getNumOperands() != 2 ||
      multiply->getNumResults() != 1)
    return shape;
  memref::LoadOp loadA = loadOf(multiply->getOperand(0), {i, k});
  auto loadB = multiply->getOperand(1).getDefiningOp<memref::LoadOp>();
  if (!loadA || !loadB || loadB.getIndices().size() != 2 || loadB.getIndices()[1] != j)
    return shape;
  for (Value root : {store.getMemRef(), loadA.getMemRef(), loadB.getMemRef()})
    if (!isArgument(root))
      return shape;
  shape.rootC = store.getMemRef();
  shape.rootA = loadA.getMemRef();
  shape.rootB = loadB.getMemRef();
  shape.row = loadB.getIndices()[0];
  shape.multiply = multiply;
  shape.accumulate = accumulate;
  shape.multiplyAccumulate = true;

  // The row: a load of a one-dimensional table of indices at k.
  memref::LoadOp loadRow = loadOf(shape.row, {k});
  if (!loadRow || !isArgument(loadRow.getMemRef()))
    return shape;
  auto tableType = llvm::dyn_cast<MemRefType>(loadRow.getMemRef().getType());
  if (!tableType || tableType.getRank() != 1 || !tableType.getElementType().isIndex())
    return shape;
  shape.rootTable = loadRow.getMemRef();
  shape.rowThroughTable = true;
  return shape;
}

/// The function's root of an argument of the copy, and the record of the nest's use of it.
const NestRoot *rootOf(const OutlinedNest &nest, Value argument) {
  const unsigned number = llvm::cast<BlockArgument>(argument).getArgNumber();
  for (const NestRoot &root : nest.roots)
    if (root.outlined == number)
      return &root;
  return nullptr;
}

/// How two roots of the nest stand in the function: the separation of the pair, or null.
const NestSeparation *separationOf(const OutlinedNest &nest, unsigned a, unsigned b) {
  for (const NestSeparation &separation : nest.separations)
    if ((separation.first == a && separation.second == b) || (separation.first == b && separation.second == a))
      return &separation;
  return nullptr;
}

bool hasFeature(Feature feature, const NestShape &shape, const OutlinedNest &nest) {
  switch (feature) {
  case Feature::ThreeCountedLoops:
    return shape.counted;
  case Feature::UpdateIsMultiplyAccumulate:
    return shape.multiplyAccumulate;
  case Feature::RowOfBThroughTable:
    return shape.rowThroughTable;
  case Feature::TableIsReadOnly: {
    // The body's one store is to C; the table is another argument, and the nest's own account
    // of its accesses (NestOutline.h) has no write of it.
    if (!shape.rowThroughTable || shape.rootTable == shape.rootC)
      return false;
    const NestRoot *table = rootOf(nest, shape.rootTable);
    return table && !(table->access & NestWrites);
  }
  case Feature::WrittenRootApart: {
    if (!shape.rowThroughTable)
      return false;
    const NestRoot *written = rootOf(nest, shape.rootC);
    for (Value other : {shape.rootA, shape.rootB, shape.rootTable}) {
      const NestRoot *read = rootOf(nest, other);
      const NestSeparation *separation =
          written && read && written->root != read->root ? separationOf(nest, written->root, read->root) : nullptr;
      if (!separation || !separation->apart)
        return false;
    }
    return true;
  }
  case Feature::ElementIsWrappingInt32: {
    if (!shape.multiplyAccumulate)
      return false;
    for (Value root : {shape.rootC, shape.rootA, shape.rootB}) {
      auto type = llvm::dyn_cast<MemRefType>(root.getType());
      auto element = type ? llvm::dyn_cast<IntegerType>(type.getElementType()) : IntegerType();
      if (!type || type.getRank() != 2 || !element || element.getWidth() != 32 || !element.isSignless())
        return false;
    }
    // arith.muli and arith.addi with no overflow flag: both wrap. (With nsw or nuw an
    // overflow is poison, which the rule's bvmul and bvadd do not model.)
    auto multiply = llvm::dyn_cast<arith::MulIOp>(shape.multiply);
    auto accumulate = llvm::dyn_cast<arith::AddIOp>(shape.accumulate);
    return multiply && accumulate && multiply.getOverflowFlags() == arith::IntegerOverflowFlags::none &&
           accumulate.getOverflowFlags() == arith::IntegerOverflowFlags::none;
  }
  default:
    return false; // A feature of a subscript: not asked of a nest.
  }
}

} // namespace

// ---------------------------------------------------------------------------
// The matcher.
// ---------------------------------------------------------------------------

RuleFastPathMatcher::RuleFastPathMatcher() {
  digest = gemm_rules::tableDigest(gemm_rules::ruleTable());
  provedWith = certifiedSolver;
  for (const CertifiedInstance &instance : certifiedInstances)
    instances.push_back({instance.id, instance.element, instance.width});
  usable = digest == certifiedDigest;
  if (!usable)
    whyNot = "the build's certificate is of rule table " + std::string(certifiedDigest) +
             ", and this tool was compiled with rule table " + digest;
}

bool RuleFastPathMatcher::verified(const std::string &id, unsigned width) const {
  if (!usable)
    return false;
  for (const Instance &instance : instances)
    if (instance.id == id && instance.width == width && instance.element == "int32")
      return true;
  return false;
}

bool RuleFastPathMatcher::claimAccessesInBounds(NestRecord &r, const std::vector<RootExtents> &roots) const {
  const auto start = std::chrono::steady_clock::now();
  if (!usable)
    return false;
  DynamicBoundsShape shape;
  if (!dynamicBoundsShape(r, roots, shape))
    return false;

  NestDynamicBounds out;
  out.applies = true;
  out.verifiedBy = "offline_rule_spec";
  out.ruleTable = digest;
  out.solver = provedWith + ", when the tool was built";
  std::string statement;
  for (unsigned v = 0; v < 3; ++v) {
    const NestView &view = r.views[v];
    for (unsigned d = 0; d < view.dimensions.size(); ++d) {
      const NestViewDimension &dimension = view.dimensions[d];
      SubscriptAtLevel at{dimension};
      if (dimension.levels.size() == 1 && dimension.levels.front().first < shape.upperOf.size()) {
        at.level = &r.levels[dimension.levels.front().first];
        at.upper = &shape.upperOf[dimension.levels.front().first];
      }
      // The rule this subscript is an instance of: its features, at a width the build verified.
      const RewriteRule *rule = nullptr;
      for (const RewriteRule &candidate : gemm_rules::ruleTable()) {
        if (candidate.action.kind != Action::ClaimAccessInBounds || candidate.pattern.features.empty() ||
            !verified(candidate.id, shape.width))
          continue;
        bool all = true;
        for (Feature feature : candidate.pattern.features)
          all = all && hasFeature(feature, at);
        if (all) {
          rule = &candidate;
          break;
        }
      }
      if (!rule)
        return false;

      // The rule's symbols on this subscript: U the level's upper bound, E the extent.
      const int64_t extent = roots[view.root].extents[d];
      Bindings bindings;
      Binding &upper = bindings["U"];
      if (at.upper->constant) {
        upper.kind = Binding::Number;
        upper.number = at.upper->value;
      } else {
        upper.kind = Binding::Parameter;
        upper.parameter = at.upper->symbol;
      }
      Binding &covered = bindings["E"];
      covered.kind = Binding::Extent;
      covered.root = unsigned(view.root);
      covered.dimension = d;
      covered.known = extent >= 0;
      covered.number = extent;

      NestBoundsObligation said;
      said.view = v;
      said.dimension = d;
      said.index = dimension.text;
      said.extent = extent < 0 ? BoundsSymbol{true, 0, unsigned(view.root), d}.text() : std::to_string(extent);
      said.overScope = true;
      for (const Guard &guard : rule->guards) {
        if (guard.optional)
          continue;
        NestExtentGuard conjunct;
        Holds holds = instantiateExtentGuard(guard, bindings, shape.width, conjunct);
        if (holds == Holds::No)
          return false;
        if (holds == Holds::Here)
          continue;
        said.overScope = false;
        bool known = false;
        for (const NestExtentGuard &other : out.guards)
          known = known || other.text == conjunct.text;
        if (!known)
          out.guards.push_back(std::move(conjunct));
      }
      said.proved = true;
      said.answer = "not asked: an instance of rule " + rule->id;
      out.obligations.push_back(std::move(said));
      if (std::find(out.rules.begin(), out.rules.end(), rule->id) == out.rules.end())
        out.rules.push_back(rule->id);
      statement = rule->action.statement;
    }
  }
  if (out.obligations.empty())
    return false;
  out.status = "PROVEN";
  out.reason = out.guards.empty()
                   ? "every subscript is below its extent at every value of the parameters: no guard is needed"
                   : statement;
  out.matchMicroseconds = microsecondsSince(start);
  r.dynamicBounds = std::move(out);
  return true;
}

bool RuleFastPathMatcher::matchRewrite(const OutlinedNest &nest, unsigned indexWidth,
                                       NestRuleRewrite &rewrite) const {
  const auto start = std::chrono::steady_clock::now();
  if (!usable)
    return false;
  std::optional<NestShape> shape; // Read once, for the first rule that asks.
  for (const RewriteRule &rule : gemm_rules::ruleTable()) {
    if (rule.action.kind != Action::GatherThenGemm || rule.pattern.features.empty() ||
        !verified(rule.id, indexWidth))
      continue;
    if (!shape)
      shape = readShape(nest);
    bool all = true;
    for (Feature feature : rule.pattern.features)
      all = all && hasFeature(feature, *shape, nest);
    if (!all)
      continue;

    const NestRoot *rootC = rootOf(nest, shape->rootC), *rootA = rootOf(nest, shape->rootA);
    const NestRoot *rootB = rootOf(nest, shape->rootB), *rootTable = rootOf(nest, shape->rootTable);
    if (!rootC || !rootA || !rootB || !rootTable)
      continue;
    // The rule's symbols on this nest: K the count of the innermost loop, f the table, R the
    // row count of B.
    Bindings bindings;
    Binding &count = bindings["K"];
    if (shape->extents[2].isArgument) {
      count.kind = Binding::Parameter;
      count.parameter = BoundsSymbol{false, shape->extents[2].argument, 0, 0};
    } else {
      count.kind = Binding::Number;
      count.number = shape->extents[2].constant;
    }
    Binding &table = bindings["f"];
    table.kind = Binding::Table;
    table.root = rootTable->root;
    Binding &rows = bindings["R"];
    rows.kind = Binding::Extent;
    rows.known = false;
    rows.root = rootB->root;
    rows.dimension = 0;

    NestRuleRewrite out;
    bool instantiated = true;
    for (const Guard &guard : rule.guards) {
      if (guard.optional)
        continue;
      NestTableGuard conjunct;
      instantiated = instantiated && instantiateTableGuard(guard, bindings, conjunct);
      if (instantiated)
        out.guards.push_back(std::move(conjunct));
    }
    if (!instantiated)
      continue;

    out.rule = rule.id;
    out.action = gemm_rules::actionName(rule.action.kind);
    out.statement = rule.action.statement;
    out.ruleTable = digest;
    out.solver = provedWith;
    out.element = "int32";
    for (Feature feature : rule.pattern.features)
      out.features.push_back(gemm_rules::featureName(feature));
    out.rootC = rootC->root;
    out.rootA = rootA->root;
    out.rootB = rootB->root;
    out.rootTable = rootTable->root;
    for (unsigned n = 0; n < 3; ++n)
      out.extents[n] = shape->extents[n];
    // What the rule's proof takes as given, and what this nest has for it.
    for (const NestRoot *read : {rootA, rootB, rootTable})
      if (const NestSeparation *separation = separationOf(nest, rootC->root, read->root)) {
        std::string premise = separation->name + " (" + separation->basis + ")";
        if (std::find(out.premises.begin(), out.premises.end(), premise) == out.premises.end())
          out.premises.push_back(std::move(premise));
      }
    out.premises.push_back("the nest writes C only: A, B and the table are the same before and after it");
    if (!shape->unsignedLoops)
      out.premises.push_back("M, N and K are not negative as signed values: the rule's loops compare as unsigned "
                             "and the nest's as signed, and for such values both take the same level values");
    out.matchMicroseconds = microsecondsSince(start);
    rewrite = std::move(out);
    return true;
  }
  return false;
}
