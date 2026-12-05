//===- GemmBackend.cpp - The checks every backend shares, and the registry -===//
#include "GemmOpt/Backend/GemmBackend.h"

#include <sstream>

namespace mlir::gemm_opt::backend {

IGemmBackend::~IGemmBackend() = default;

Refusals commonStaticRefusals(const GemmContract &contract) {
  Refusals out;
  if (contract.epilogue)
    out.push_back("the contract has an epilogue (" + contract.epilogue->kind +
                  "), and no semantics of an epilogue is defined: nothing is lowered with one");
  if (contract.status != "VERIFIED" && contract.status != "VERIFIED_NOT_MAPPED")
    out.push_back("the contract's status is " + (contract.status.empty() ? "unset" : contract.status) +
                  ": only a verified record is handed on");
  if (!contract.orderedFoldVerified)
    out.push_back("the contract does not verify the ordered fold");
  if (!contract.computationSymbolicVerified)
    out.push_back("the computation is not verified over the scope at the symbolic tier");
  if (contract.bindingSha256.empty() || contract.bindingScheme.empty())
    out.push_back("the contract has no binding: it is about no nest in particular");
  if (contract.update.otherWrites != 0)
    out.push_back("the nest writes memory outside the multiply-accumulate, or the contract does not say");
  return out;
}

Refusals commonRuntimeRefusals(const GemmContract &contract, const RuntimeBindings &bindings) {
  Refusals out;
  if (contract.epilogue)
    out.push_back("the contract has an epilogue, and nothing runs with one");

  auto argument = [&](unsigned number) -> std::optional<int64_t> {
    for (const RuntimeBindings::Argument &given : bindings.arguments)
      if (given.argument == number)
        return given.value;
    return std::nullopt;
  };
  auto extent = [&](unsigned root, unsigned dimension) -> std::optional<int64_t> {
    for (const RuntimeBindings::Extent &given : bindings.extents)
      if (given.root == root && given.dimension == dimension)
        return given.value;
    // An extent the root's type fixes needs no binding.
    for (const auto &[id, extents] : contract.rootExtents)
      if (id == int(root) && dimension < extents.size() && extents[dimension] >= 0)
        return extents[dimension];
    return std::nullopt;
  };
  for (const ContractScopeEntry &entry : contract.scope) {
    if (entry.isExtent) {
      const std::string name = "extent " + std::to_string(entry.dimension) + " of root " + std::to_string(entry.root);
      std::optional<int64_t> value = extent(entry.root, entry.dimension);
      if (!value)
        out.push_back(name + " has a range in the contract's scope and no value in this run");
      else if (*value < entry.lower || *value > entry.upper)
        out.push_back(name + " is " + std::to_string(*value) + ", outside the contract's scope [" +
                      std::to_string(entry.lower) + ", " + std::to_string(entry.upper) + "]");
      continue;
    }
    std::optional<int64_t> value = argument(entry.argument);
    if (!value) {
      out.push_back("argument " + std::to_string(entry.argument) +
                    " has a range in the contract's scope and no value in this run");
      continue;
    }
    if (*value < entry.lower || *value > entry.upper)
      out.push_back("argument " + std::to_string(entry.argument) + " is " + std::to_string(*value) +
                    ", outside the contract's scope [" + std::to_string(entry.lower) + ", " +
                    std::to_string(entry.upper) + "]");
  }

  // The run-time guard of a nest whose extents are symbols: each conjunct, with the run's
  // values, in 64 bits; a sum that overflows is a guard that does not hold.
  if (contract.dynamicBounds)
    for (const ContractExtentGuard &guard : contract.dynamicBounds->guards) {
      const std::string name = "extent " + std::to_string(guard.dimension) + " of root " + std::to_string(guard.root);
      std::optional<int64_t> have = extent(guard.root, guard.dimension);
      int64_t need = guard.constant;
      bool known = have.has_value(), overflow = false;
      for (const ContractGuardTerm &term : guard.terms) {
        std::optional<int64_t> value = term.isExtent ? extent(term.root, term.dimension) : argument(term.argument);
        known = known && value.has_value();
        int64_t product = 0;
        if (value)
          overflow = overflow || __builtin_mul_overflow(term.coefficient, *value, &product) ||
                     __builtin_add_overflow(need, product, &need);
      }
      if (!known)
        out.push_back("the contract's runtime guard on " + name + " reads a value this run does not give");
      else if (overflow || *have < 0 || need < 0 || *have < need)
        out.push_back("the contract's runtime guard does not hold: " + name + " is " + std::to_string(*have) +
                      (overflow ? ", and what the nest's accesses need overflows 64 bits"
                                : ", and the nest's accesses need " + std::to_string(need)));
    }

  if (contract.distinctIsPremise)
    for (const std::vector<unsigned> &group : contract.distinct) {
      std::vector<std::pair<unsigned, int64_t>> seen;
      for (unsigned number : group) {
        std::optional<int64_t> value = argument(number);
        if (!value) {
          out.push_back("argument " + std::to_string(number) +
                        " is in a group the contract assumes pairwise distinct and has no value in this run");
          continue;
        }
        for (const auto &[other, otherValue] : seen)
          if (otherValue == *value)
            out.push_back("arguments " + std::to_string(other) + " and " + std::to_string(number) +
                          " are both " + std::to_string(*value) +
                          ", and the contract assumes them distinct");
        seen.emplace_back(number, *value);
      }
    }

  auto root = [&](int id) -> const RuntimeBindings::RootSpan * {
    for (const RuntimeBindings::RootSpan &span : bindings.roots)
      if (span.root == id)
        return &span;
    return nullptr;
  };
  for (const ContractSeparation &separation : contract.separations) {
    // A proof needs no check; a pair no claim rests on needs none either.
    if (!separation.used || separation.kind == "proof")
      continue;
    std::string pair = "roots " + std::to_string(separation.first) + " and " + std::to_string(separation.second);
    if (!separation.apart || separation.kind != "assumption") {
      out.push_back("a claim of the contract rests on " + pair + " being apart, and the contract does not say why");
      continue;
    }
    const RuntimeBindings::RootSpan *first = root(separation.first), *second = root(separation.second);
    if (!first || !second) {
      out.push_back("the contract assumes " + pair + " apart, and this run does not say where both are");
      continue;
    }
    if (first->bytes != 0 && second->bytes != 0 && first->address < second->address + second->bytes &&
        second->address < first->address + first->bytes)
      out.push_back("the contract assumes " + pair + " apart, and in this run they share memory");
  }
  return out;
}

//===----------------------------------------------------------------------===//
// The contract as text.
//===----------------------------------------------------------------------===//

namespace {

std::string join(const std::vector<std::string> &items, const char *separator = ", ") {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i)
    out += (i ? separator : "") + items[i];
  return out;
}

void printView(std::ostringstream &os, const char *name, const ContractView &view) {
  os << "view " << name << ": root " << view.root.id << " ("
     << (view.root.argument ? "argument " + std::to_string(view.root.argNumber) : std::string("allocation"))
     << ", " << view.root.type << ")" << (view.affine ? ", affine" : ", not affine")
     << (view.proved ? ", proved" : ", not proved") << ": [";
  for (size_t d = 0; d < view.dimensions.size(); ++d)
    os << (d ? ", " : "") << view.dimensions[d].form;
  os << "]\n";
}

} // namespace

std::string printExtentGuard(const ContractExtentGuard &guard) {
  std::string need;
  for (const ContractGuardTerm &term : guard.terms) {
    need += need.empty() ? "" : " + ";
    if (term.coefficient != 1)
      need += std::to_string(term.coefficient) + " * ";
    need += term.isExtent ? "extent " + std::to_string(term.dimension) + " of root " + std::to_string(term.root)
                          : "argument " + std::to_string(term.argument);
  }
  if (guard.constant != 0 || need.empty())
    need += need.empty() ? std::to_string(guard.constant)
                         : (guard.constant < 0 ? " - " : " + ") +
                               std::to_string(guard.constant < 0 ? -guard.constant : guard.constant);
  return "extent " + std::to_string(guard.dimension) + " of root " + std::to_string(guard.root) + " >= " + need;
}

std::string printContract(const GemmContract &contract) {
  std::ostringstream os;
  os << "contract: " << contract.where() << " (" << contract.loop << ")\n";
  os << "binding: " << contract.bindingScheme << " sha256 " << contract.bindingSha256 << " at a "
     << contract.indexWidth << "-bit index\n";
  os << "status: " << contract.status << "; ordered fold " << (contract.orderedFoldVerified ? "verified" : "not verified")
     << "; computation " << (contract.computationSymbolicVerified ? "verified" : "not verified")
     << " at the symbolic tier; holds for " << contract.holdsFor << "\n";
  for (const std::string &refusal : contract.refusals)
    os << "not mapped: " << refusal << "\n";
  if (contract.notMappedOnlyForViews)
    os << "not mapped for views without a closed form only\n";
  if (contract.notMappedOnlyForBatch)
    os << "not mapped for its batch coordinate only\n";
  if (contract.notMappedOnlyForSplitAxes)
    os << (contract.splitAxesStepped ? "not mapped for an axis of more than one level and a loop's step only\n"
                                     : "not mapped for an axis of more than one level only\n");
  if (contract.notMappedOnlyForStrides)
    os << "not mapped for a loop's step only\n";
  if (contract.batchOutputsMayShareCells)
    os << "the outputs of two batch iterations may share a cell of C\n";
  if (contract.notMappedOnlyForSharedCells)
    os << "not mapped only because two outputs may share a cell of C\n";
  if (contract.notMappedOnlyForDynamicExtents)
    os << "not mapped only because the extents are symbols: levels that run to a value of the run\n";
  if (contract.notMappedOnlyForUnitAxes) {
    os << "not mapped for a coordinate of one value and no level only:";
    for (unsigned a = 0; a < 3; ++a)
      if (contract.unitAxes[a])
        os << " " << "IJK"[a];
    os << "\n";
  }
  for (size_t l = 0; l < contract.levels.size(); ++l) {
    const ContractLevel &level = contract.levels[l];
    os << "level " << l << ": role " << level.axis << (level.descending ? ", descending" : ", ascending") << ", ["
       << (level.lower ? std::to_string(*level.lower) : level.lowerText) << ", "
       << (level.upper ? std::to_string(*level.upper) : level.upperText) << ")";
    if (level.extent)
      os << ", extent " << *level.extent;
    if (level.stride != 1)
      os << ", stride " << level.stride;
    os << "\n";
  }
  os << "domain: " << (contract.box ? "box" : "no box") << ", guard " << contract.guard << "\n";
  if (contract.extents)
    os << "extents: M " << (*contract.extents)[0] << ", N " << (*contract.extents)[1] << ", K "
       << (*contract.extents)[2] << "\n";
  else
    os << "extents: not constant\n";
  if (contract.groupAxis) {
    os << "group axis: level " << contract.groupAxis->level;
    if (contract.groupAxis->extent)
      os << ", extent " << *contract.groupAxis->extent;
    os << "\n";
  }
  for (const ContractParametricExtent &extent : contract.parametricExtents) {
    os << "parametric extent: " << extent.symbol << " on role " << extent.axis << " (level " << extent.level << ")"
       << (extent.affine ? ", affine" : ", not affine")
       << (extent.uniformOverGroups ? ", uniform over groups" : ", not uniform over groups");
    for (const ContractBoundParameter &parameter : extent.upperParameters) {
      os << "; upper reads " << parameter.source;
      if (parameter.argument)
        os << " " << *parameter.argument;
      if (parameter.root && parameter.dimension)
        os << " " << *parameter.dimension << " of root " << *parameter.root;
      os << " * " << parameter.coefficient;
      if (parameter.scope)
        os << " in [" << parameter.scope->first << ", " << parameter.scope->second << "]";
    }
    os << "\n";
  }
  printView(os, "C", contract.c);
  printView(os, "A", contract.a);
  printView(os, "B", contract.b);
  os << "update: " << contract.update.statement << "; element " << contract.update.element << "; "
     << contract.update.reduction << " [" << join(contract.update.reductionFlags) << "] of "
     << contract.update.multiply << " [" << join(contract.update.multiplyFlags) << "]; fold "
     << contract.update.fold << "; accumulator " << (contract.update.accumulatorFirst ? "first" : "second")
     << "; other writes " << contract.update.otherWrites << "\n";
  os << "reassociation: " << (contract.reassociation.permitted ? "permitted" : "not permitted") << " (basis: "
     << contract.reassociation.basis << ")\n";
  for (const ContractScopeEntry &entry : contract.scope) {
    if (entry.isExtent)
      os << "premise: extent " << entry.dimension << " of root " << entry.root;
    else
      os << "premise: argument " << entry.argument;
    os << " in [" << entry.lower << ", " << entry.upper << "]\n";
  }
  if (contract.dynamicBounds) {
    os << "in bounds: " << contract.dynamicBounds->inBoundsStatus << " at " << contract.dynamicBounds->inBoundsTier
       << ", at every value of the extents that is at least 1, under " << contract.dynamicBounds->guards.size()
       << " guard(s); no range of the scope is a premise of it";
    if (!contract.dynamicBounds->verifiedBy.empty()) {
      os << "; verified by " << contract.dynamicBounds->verifiedBy;
      for (size_t n = 0; n < contract.dynamicBounds->verifiedRules.size(); ++n)
        os << (n ? ", " : " (") << contract.dynamicBounds->verifiedRules[n]
           << (n + 1 == contract.dynamicBounds->verifiedRules.size() ? ")" : "");
    }
    os << "\n";
    for (const ContractExtentGuard &guard : contract.dynamicBounds->guards)
      os << "runtime guard: " << printExtentGuard(guard) << "\n";
  }
  for (const std::vector<unsigned> &group : contract.distinct) {
    os << (contract.distinctIsPremise ? "premise" : "search only") << ": arguments";
    for (unsigned number : group)
      os << " " << number;
    os << " pairwise distinct\n";
  }
  for (const ContractSeparation &separation : contract.separations)
    os << (separation.kind == "assumption" ? "premise" : "separation") << ": roots " << separation.first << " and "
       << separation.second << (separation.apart ? " apart" : " not known apart") << " (" << separation.kind
       << (separation.used ? ", used" : ", not used") << ")\n";
  os << "epilogue: " << (contract.epilogue ? contract.epilogue->kind : std::string("none")) << "\n";
  return os.str();
}

//===----------------------------------------------------------------------===//
// The abstract target: the contract, and the checks every backend shares.
//===----------------------------------------------------------------------===//

namespace {

class AbstractBackend final : public IGemmBackend {
public:
  const char *name() const override { return "abstract"; }
  Refusals checkStatic(const GemmContract &contract) const override { return commonStaticRefusals(contract); }
  Refusals checkRuntime(const GemmContract &contract, const RuntimeBindings &bindings) const override {
    return commonRuntimeRefusals(contract, bindings);
  }
  Refusals handoff(const GemmContract &contract, const BackendOptions &, std::string &artifact) const override {
    artifact.clear();
    Refusals refusals = checkStatic(contract);
    if (refusals.empty())
      artifact = printContract(contract);
    return refusals;
  }
};

} // namespace

std::unique_ptr<IGemmBackend> createAbstractBackend() { return std::make_unique<AbstractBackend>(); }

std::vector<std::string> backendNames() { return {"abstract", "systolic", "triton"}; }

std::unique_ptr<IGemmBackend> createBackend(const std::string &name) {
  if (name == "abstract")
    return createAbstractBackend();
  if (name == "systolic")
    return createSystolicBackend();
  if (name == "triton")
    return createTritonBackend();
  return nullptr;
}

} // namespace mlir::gemm_opt::backend
