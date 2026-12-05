//===- ContractFromRecord.cpp - A contract from a nest's record -----------===//
#include "GemmOpt/Backend/ContractFromRecord.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::gemm_opt;
using namespace mlir::gemm_opt::backend;
namespace json = llvm::json;

namespace {

using Fields = NestRecordFields;

/// A bound of a level: an integer when it is a constant, the record's text when not.
bool readBound(const json::Object &level, StringRef key, std::optional<int64_t> &constant, std::string &text) {
  const json::Value *value = level.get(key);
  if (!value)
    return false;
  if (std::optional<int64_t> integer = value->getAsInteger()) {
    constant = *integer;
    return true;
  }
  if (std::optional<StringRef> string = value->getAsString()) {
    text = string->str();
    return true;
  }
  return false;
}

bool readNames(const json::Array &array, std::vector<std::string> &out) {
  for (const json::Value &value : array) {
    std::optional<StringRef> name = value.getAsString();
    if (!name)
      return false;
    out.push_back(name->str());
  }
  return true;
}

/// The status of gemm.reorder.<kind>, or "" when the record has none.
std::string reorderStatus(const json::Object &gemm, StringRef kind) {
  if (const json::Object *reorder = gemm.getObject("reorder"))
    if (const json::Object *one = reorder->getObject(kind))
      if (std::optional<StringRef> status = one->getString("status"))
        return status->str();
  return "";
}

bool readView(Fields &fields, const json::Object &views, StringRef name, ContractView &view) {
  const std::string where = ("gemm.views." + name).str();
  const json::Object *object = fields.object(views, name, "gemm.views");
  const json::Object *root = object ? fields.object(*object, "root", where) : nullptr;
  const json::Array *dimensions = object ? fields.array(*object, "dimensions", where) : nullptr;
  if (!root || !dimensions)
    return false;
  std::optional<int64_t> id = fields.integer(*root, "root", where + ".root");
  std::optional<StringRef> origin = fields.string(*root, "origin", where + ".root");
  std::optional<StringRef> type = fields.string(*root, "type", where + ".root");
  std::optional<bool> proposed = fields.boolean(*object, "proposed", where);
  std::optional<bool> proved = fields.boolean(*object, "proved", where);
  if (!id || !origin || !type || !proposed || !proved)
    return false;
  view.root.id = int(*id);
  view.root.type = type->str();
  view.root.argument = *origin == "argument";
  if (view.root.argument) {
    std::optional<int64_t> argument = fields.integer(*root, "argument", where + ".root");
    std::optional<bool> noalias = fields.boolean(*root, "noalias", where + ".root");
    if (!argument || !noalias)
      return false;
    view.root.argNumber = unsigned(*argument);
    view.root.noalias = *noalias;
  }
  view.proposed = *proposed;
  view.proved = *proved;
  // `affine` is null when no closed form was proposed.
  view.affine = object->getBoolean("affine").value_or(false);
  for (const json::Value &value : *dimensions) {
    const json::Object *dimension = value.getAsObject();
    if (!dimension) {
      fields.fail("the record is incomplete: a dimension of `" + where + "` is no object");
      return false;
    }
    ContractViewDimension out;
    std::optional<StringRef> form = fields.string(*dimension, "form", where + ".dimensions[]");
    std::optional<bool> affine = fields.boolean(*dimension, "affine", where + ".dimensions[]");
    const json::Array *levels = fields.array(*dimension, "levels", where + ".dimensions[]");
    const json::Array *parameters = fields.array(*dimension, "parameters", where + ".dimensions[]");
    if (!form || !affine || !levels || !parameters)
      return false;
    out.form = form->str();
    out.affine = *affine;
    out.parameters = unsigned(parameters->size());
    if (out.affine) {
      std::optional<int64_t> constant = fields.integer(*dimension, "constant", where + ".dimensions[]");
      if (!constant)
        return false;
      out.constant = *constant;
    }
    for (const json::Value &term : *levels) {
      const json::Object *one = term.getAsObject();
      std::optional<int64_t> level = one ? one->getInteger("level") : std::nullopt;
      std::optional<int64_t> coefficient = one ? one->getInteger("coefficient") : std::nullopt;
      if (!level || !coefficient || *level < 0) {
        fields.fail("the record is incomplete: a term of `" + where + ".dimensions[].levels` is ill-formed");
        return false;
      }
      out.levels.emplace_back(unsigned(*level), *coefficient);
    }
    view.dimensions.push_back(std::move(out));
  }
  return true;
}

bool readBoundParameters(Fields &fields, const json::Object &form, std::vector<ContractBoundParameter> &out) {
  const json::Array *parameters = fields.array(form, "parameters", "gemm.parametric_extents[].form");
  if (!parameters)
    return false;
  for (const json::Value &value : *parameters) {
    const json::Object *one = value.getAsObject();
    std::optional<int64_t> coefficient = one ? one->getInteger("coefficient") : std::nullopt;
    std::optional<StringRef> source = one ? one->getString("source") : std::nullopt;
    if (!coefficient || !source) {
      fields.fail("the record is incomplete: a parameter of a parametric extent is ill-formed");
      return false;
    }
    ContractBoundParameter parameter;
    parameter.coefficient = *coefficient;
    parameter.source = source->str();
    if (std::optional<int64_t> argument = one->getInteger("argument"); argument && *argument >= 0)
      parameter.argument = unsigned(*argument);
    std::optional<int64_t> root = one->getInteger("root"), dimension = one->getInteger("dimension");
    if (root && dimension && *root >= 0 && *dimension >= 0) {
      parameter.root = unsigned(*root);
      parameter.dimension = unsigned(*dimension);
    }
    if (const json::Array *scope = one->getArray("scope")) {
      std::optional<int64_t> lower = scope->size() == 2 ? (*scope)[0].getAsInteger() : std::nullopt;
      std::optional<int64_t> upper = scope->size() == 2 ? (*scope)[1].getAsInteger() : std::nullopt;
      if (!lower || !upper) {
        fields.fail("the record is incomplete: the scope of a parameter is no pair of integers");
        return false;
      }
      parameter.scope = std::make_pair(*lower, *upper);
    }
    out.push_back(std::move(parameter));
  }
  return true;
}

} // namespace

ContractAtNest mlir::gemm_opt::backend::contractFromRecord(const NestRecordFile &file, const BoundNests &bound,
                                                           Operation *anchor, unsigned indexWidth) {
  ContractAtNest out;
  std::string &why = out.why;
  Fields fields{why};
  auto refuse = [&](const llvm::Twine &text) {
    out.made = false;
    if (why.empty())
      why = text.str();
    if (why.empty())
      why = "the record is incomplete";
    return out;
  };

  // Which record: the nest as it stands in the input, by function and position.
  auto function = anchor->getParentOfType<func::FuncOp>();
  const BoundNests::Nest *nest = function ? bound.find(anchor) : nullptr;
  if (!nest)
    return refuse("the loop is not one of the outermost loops of a function of the input");
  if (!nest->binding)
    return refuse("no binding: " + nest->refusal);
  const json::Object *functionRecord = file.function(function.getSymName());
  if (!functionRecord)
    return refuse("no record of function " + function.getSymName());
  const json::Object *record = file.nest(function.getSymName(), nest->ordinal);
  if (!record)
    return refuse("the function's records have no record of this nest");

  // The function's roots, as the record names them.
  const FunctionRoots *roots = bound.roots(function);
  const json::Array *recordRoots = fields.array(*functionRecord, "roots", "function");
  if (!roots || !recordRoots)
    return refuse("");
  bool sameRoots = recordRoots->size() == roots->roots.size();
  for (size_t id = 0; sameRoots && id < recordRoots->size(); ++id) {
    const json::Object *root = (*recordRoots)[id].getAsObject();
    const FunctionRoot &mine = roots->roots[id];
    sameRoots = root && root->getInteger("root") == std::optional<int64_t>(int64_t(id)) &&
                root->getString("type") == std::optional<StringRef>(mine.type) &&
                root->getString("origin") == std::optional<StringRef>(mine.argument ? "argument" : "allocation");
    if (sameRoots && mine.argument)
      sameRoots = root->getInteger("argument") == std::optional<int64_t>(int64_t(mine.argNumber)) &&
                  root->getBoolean("noalias") == std::optional<bool>(mine.noalias);
  }
  if (!sameRoots)
    return refuse("the roots of the record's function are not the roots of " + function.getSymName() +
                  ": the record is about another version of the function");

  // About this nest, and authorizing nothing.
  std::optional<bool> functionAuthorizes = fields.boolean(*functionRecord, "authorizes_lowering", "function");
  std::optional<bool> authorizes = fields.boolean(*record, "authorizes_lowering", "nest");
  if (!functionAuthorizes || !authorizes)
    return refuse("");
  if (*functionAuthorizes || *authorizes)
    return refuse("the record claims to authorize a lowering, and no record does");
  const json::Object *binding = fields.object(*record, "binding", "nest");
  std::optional<StringRef> scheme = binding ? fields.string(*binding, "scheme", "binding") : std::nullopt;
  std::optional<int64_t> width = binding ? fields.integer(*binding, "index_width", "binding") : std::nullopt;
  if (!scheme || !width)
    return refuse("");
  if (*scheme != kNestBindingScheme)
    return refuse("the record's binding is of the scheme " + *scheme + ", and this tool computes " +
                  kNestBindingScheme);
  std::optional<StringRef> sha = binding->getString("sha256");
  if (!sha)
    return refuse("the record has no binding");
  if (*sha != nest->binding->sha256)
    return refuse("the record's binding is not this nest's: the record is about another version of the nest, "
                  "or another nest");
  if (*width != int64_t(indexWidth))
    return refuse("the record's claims are about index values of " + std::to_string(*width) +
                  " bits, and this program's index has " + std::to_string(indexWidth));

  // Verified.
  std::optional<StringRef> status = fields.string(*record, "status", "nest");
  std::optional<bool> orderedFold = fields.boolean(*record, "ordered_fold_verified", "nest");
  const json::Array *refusals = fields.array(*record, "refusals", "nest");
  const json::Array *scope = fields.array(*record, "scope", "nest");
  const json::Array *separations = fields.array(*record, "separation", "nest");
  if (!status || !orderedFold || !refusals || !scope || !separations)
    return refuse("");
  if (*status != "VERIFIED" && *status != "VERIFIED_NOT_MAPPED") {
    std::string first;
    if (!refusals->empty())
      if (std::optional<StringRef> text = (*refusals)[0].getAsString())
        first = ": " + text->str();
    return refuse("the record's status is " + *status + first);
  }
  if (!*orderedFold)
    return refuse("the record does not verify the ordered fold");
  const json::Object *gemm = fields.object(*record, "gemm", "nest");
  const json::Object *tiers = gemm ? fields.object(*gemm, "tiers", "gemm") : nullptr;
  const json::Object *theorem = tiers ? fields.object(*tiers, "theorem13", "gemm.tiers") : nullptr;
  if (!theorem)
    return refuse("");
  std::optional<StringRef> t13Status = fields.string(*theorem, "status", "gemm.tiers.theorem13");
  std::optional<StringRef> t13Tier = fields.string(*theorem, "tier", "gemm.tiers.theorem13");
  std::optional<StringRef> t13Logical = fields.string(*theorem, "logical_tier", "gemm.tiers.theorem13");
  std::optional<StringRef> holdsFor = fields.string(*theorem, "holds_for", "gemm.tiers.theorem13");
  if (!t13Status || !t13Tier || !t13Logical || !holdsFor)
    return refuse("");
  if (*t13Status != "VERIFIED" || *t13Tier != "SYMBOLIC" || *t13Logical != "SYMBOLIC")
    return refuse("the record's Theorem 13 is " + *t13Status + " at " + *t13Tier + ", logical tier " + *t13Logical +
                  ", and a contract is made only when all three are VERIFIED at SYMBOLIC");

  // The contract.
  GemmContract &c = out.contract;
  c.function = function.getSymName().str();
  c.nest = nest->ordinal;
  c.loop = record->getString("loop").value_or("").str();
  c.location = record->getString("location").value_or("").str();
  c.bindingScheme = scheme->str();
  c.bindingSha256 = sha->str();
  c.indexWidth = indexWidth;
  c.status = status->str();
  c.orderedFoldVerified = *orderedFold;
  c.holdsFor = holdsFor->str();
  if (!readNames(*refusals, c.refusals))
    return refuse("the record is incomplete: a refusal is no string");
  c.notMappedOnlyForViews =
      c.status == "VERIFIED_NOT_MAPPED" && !c.refusals.empty() &&
      llvm::all_of(c.refusals, [](const std::string &text) { return isUnmappedViewRefusal(text); });
  if (const json::Object *computation = tiers->getObject("computation"))
    if (const json::Object *symbolic = computation->getObject("symbolic"))
      c.computationSymbolicVerified = symbolic->getString("status") == std::optional<StringRef>("VERIFIED");

  // The premises.
  auto levelsOf = [&](StringRef axis) -> size_t {
    const json::Object *axes = gemm->getObject("axes");
    const json::Array *list = axes ? axes->getArray(axis) : nullptr;
    return list ? list->size() : 0;
  };
  // A batch's outputs may share a cell of C (the outputs of two batch iterations): said with
  // the batch refusals, and read with them.
  auto mayShareCells = [](const std::string &text) {
    return StringRef(text).starts_with("two logical outputs may share a cell of C");
  };
  c.notMappedOnlyForBatch =
      c.status == "VERIFIED_NOT_MAPPED" &&
      llvm::any_of(c.refusals, [](const std::string &text) { return isBatchRefusal(text); }) &&
      llvm::all_of(c.refusals,
                   [&](const std::string &text) { return isBatchRefusal(text) || mayShareCells(text); }) &&
      levelsOf("P") >= 1 && levelsOf("I") == 1 && levelsOf("J") == 1 && levelsOf("K") == 1;
  for (const json::Value &value : *scope) {
    const json::Object *entry = value.getAsObject();
    std::optional<int64_t> argument = entry ? entry->getInteger("argument") : std::nullopt;
    std::optional<int64_t> lower = entry ? entry->getInteger("lower") : std::nullopt;
    std::optional<int64_t> upper = entry ? entry->getInteger("upper") : std::nullopt;
    // A range of an extent of a root: `root` and `dimension`, and no `argument`.
    std::optional<int64_t> root = entry ? entry->getInteger("root") : std::nullopt;
    std::optional<int64_t> dimension = entry ? entry->getInteger("dimension") : std::nullopt;
    if (!argument && root && dimension && lower && upper && *root >= 0 && *dimension >= 0) {
      ContractScopeEntry one;
      one.lower = *lower;
      one.upper = *upper;
      one.isExtent = true;
      one.root = unsigned(*root);
      one.dimension = unsigned(*dimension);
      c.scope.push_back(one);
      continue;
    }
    if (!argument || !lower || !upper || *argument < 0 || root || dimension)
      return refuse("the record is incomplete: an entry of `nest.scope` is ill-formed");
    c.scope.push_back({unsigned(*argument), *lower, *upper});
  }
  if (const json::Object *distinct = record->getObject("distinct")) {
    const json::Array *groups = fields.array(*distinct, "groups", "nest.distinct");
    std::optional<bool> premise = fields.boolean(*distinct, "premise", "nest.distinct");
    if (!groups || !premise)
      return refuse("");
    c.distinctIsPremise = *premise;
    for (const json::Value &value : *groups) {
      const json::Array *group = value.getAsArray();
      if (!group)
        return refuse("the record is incomplete: a group of `nest.distinct` is no array");
      std::vector<unsigned> arguments;
      for (const json::Value &argument : *group) {
        std::optional<int64_t> number = argument.getAsInteger();
        if (!number || *number < 0)
          return refuse("the record is incomplete: a group of `nest.distinct` holds no argument numbers");
        arguments.push_back(unsigned(*number));
      }
      c.distinct.push_back(std::move(arguments));
    }
  } else if (record->get("distinct")) {
    return refuse("the record is incomplete: `nest.distinct` is no object");
  }
  for (const json::Value &value : *separations) {
    const json::Object *entry = value.getAsObject();
    const json::Array *pair = entry ? entry->getArray("roots") : nullptr;
    std::optional<bool> apart = entry ? entry->getBoolean("apart") : std::nullopt;
    std::optional<StringRef> kind = entry ? entry->getString("kind") : std::nullopt;
    std::optional<bool> used = entry ? entry->getBoolean("used") : std::nullopt;
    std::optional<int64_t> first = pair && pair->size() == 2 ? (*pair)[0].getAsInteger() : std::nullopt;
    std::optional<int64_t> second = pair && pair->size() == 2 ? (*pair)[1].getAsInteger() : std::nullopt;
    if (!first || !second || !apart || !kind || !used)
      return refuse("the record is incomplete: an entry of `nest.separation` is ill-formed");
    c.separations.push_back({int(*first), int(*second), *apart, kind->str(), *used});
  }

  // The domain.
  const json::Array *levels = fields.array(*gemm, "levels", "gemm");
  std::optional<StringRef> guard = fields.string(*gemm, "guard", "gemm");
  std::optional<bool> box = fields.boolean(*gemm, "box", "gemm");
  if (!levels || !guard || !box)
    return refuse("");
  c.guard = guard->str();
  c.box = *box;
  for (const json::Value &value : *levels) {
    const json::Object *level = value.getAsObject();
    std::optional<StringRef> axis = level ? level->getString("axis") : std::nullopt;
    std::optional<bool> descending = level ? level->getBoolean("descending") : std::nullopt;
    std::optional<bool> isSigned = level ? level->getBoolean("signed") : std::nullopt;
    ContractLevel one;
    if (!axis || axis->size() != 1 || !descending || !isSigned ||
        !readBound(*level, "lower", one.lower, one.lowerText) ||
        !readBound(*level, "upper", one.upper, one.upperText))
      return refuse("the record is incomplete: a level of `gemm.levels` is ill-formed");
    one.axis = (*axis)[0];
    one.descending = *descending;
    one.isSigned = *isSigned;
    if (std::optional<int64_t> stride = level->getInteger("stride")) {
      if (*stride < 1)
        return refuse("the record is incomplete: a level of `gemm.levels` has a stride below 1");
      one.stride = uint64_t(*stride);
    }
    if (std::optional<int64_t> extent = level->getInteger("extent"); extent && *extent >= 0)
      one.extent = uint64_t(*extent);
    c.levels.push_back(std::move(one));
  }
  if (const json::Object *extents = gemm->getObject("extents")) {
    std::optional<int64_t> m = extents->getInteger("M"), n = extents->getInteger("N"), k = extents->getInteger("K");
    if (!m || !n || !k || *m < 0 || *n < 0 || *k < 0)
      return refuse("the record is incomplete: `gemm.extents` is ill-formed");
    c.extents = std::array<uint64_t, 3>{uint64_t(*m), uint64_t(*n), uint64_t(*k)};
  }
  if (const json::Object *group = gemm->getObject("group_axis")) {
    std::optional<int64_t> level = fields.integer(*group, "level", "gemm.group_axis");
    std::optional<bool> descending = fields.boolean(*group, "descending", "gemm.group_axis");
    if (!level || !descending || *level < 0)
      return refuse("the record is incomplete: `gemm.group_axis` is ill-formed");
    ContractGroupAxis axis;
    axis.level = unsigned(*level);
    axis.descending = *descending;
    axis.lower = group->getInteger("lower");
    if (std::optional<int64_t> extent = group->getInteger("extent"); extent && *extent >= 0)
      axis.extent = uint64_t(*extent);
    c.groupAxis = axis;
  }
  if (const json::Array *extents = gemm->getArray("parametric_extents"))
    for (const json::Value &value : *extents) {
      const json::Object *extent = value.getAsObject();
      std::optional<int64_t> level = extent ? extent->getInteger("level") : std::nullopt;
      std::optional<StringRef> axis = extent ? extent->getString("axis") : std::nullopt;
      std::optional<StringRef> symbol = extent ? extent->getString("symbol") : std::nullopt;
      std::optional<bool> affine = extent ? extent->getBoolean("affine") : std::nullopt;
      std::optional<bool> uniform = extent ? extent->getBoolean("uniform_over_groups") : std::nullopt;
      if (!level || *level < 0 || !axis || axis->size() != 1 || !symbol || !affine || !uniform)
        return refuse("the record is incomplete: an entry of `gemm.parametric_extents` is ill-formed");
      ContractParametricExtent one;
      one.level = unsigned(*level);
      one.axis = (*axis)[0];
      one.symbol = symbol->str();
      one.affine = *affine;
      one.uniformOverGroups = *uniform;
      one.movesWithOuterLevels = extent->getObject("level_bounds") != nullptr;
      if (const json::Object *bounds = extent->getObject("level_bounds")) {
        // Per side, one form {constant, levels}, or {"max": [forms]} below and {"min": [forms]}
        // above.
        for (unsigned s = 0; s < 2; ++s) {
          const json::Object *side = bounds->getObject(s == 0 ? "lower" : "upper");
          std::vector<ContractParametricExtent::WindowForm> &into = s == 0 ? one.windowLower : one.windowUpper;
          if (!side)
            return refuse("the record is incomplete: a `level_bounds` of `gemm.parametric_extents` has no side");
          std::vector<const json::Object *> forms;
          if (const json::Array *list = side->getArray(s == 0 ? "max" : "min")) {
            for (const json::Value &form : *list)
              forms.push_back(form.getAsObject());
          } else {
            forms.push_back(side);
          }
          for (const json::Object *form : forms) {
            std::optional<int64_t> constant = form ? form->getInteger("constant") : std::nullopt;
            const json::Array *terms = form ? form->getArray("levels") : nullptr;
            if (!constant || !terms)
              return refuse("the record is incomplete: a form of a `level_bounds` is ill-formed");
            ContractParametricExtent::WindowForm window;
            window.constant = *constant;
            for (const json::Value &value : *terms) {
              const json::Object *term = value.getAsObject();
              std::optional<int64_t> outer = term ? term->getInteger("level") : std::nullopt;
              std::optional<int64_t> coefficient = term ? term->getInteger("coefficient") : std::nullopt;
              if (!outer || *outer < 0 || !coefficient)
                return refuse("the record is incomplete: a term of a `level_bounds` is ill-formed");
              window.levels.emplace_back(unsigned(*outer), *coefficient);
            }
            into.push_back(std::move(window));
          }
          if (into.empty())
            return refuse("the record is incomplete: a side of a `level_bounds` has no form");
        }
      }
      if (one.affine) {
        const json::Object *lower = fields.object(*extent, "lower_form", "gemm.parametric_extents[]");
        const json::Object *upper = fields.object(*extent, "upper_form", "gemm.parametric_extents[]");
        std::optional<int64_t> lowerConstant = lower ? fields.integer(*lower, "constant", "lower_form") : std::nullopt;
        std::optional<int64_t> upperConstant = upper ? fields.integer(*upper, "constant", "upper_form") : std::nullopt;
        if (!lowerConstant || !upperConstant || !readBoundParameters(fields, *lower, one.lowerParameters) ||
            !readBoundParameters(fields, *upper, one.upperParameters))
          return refuse("");
        one.lowerConstant = *lowerConstant;
        one.upperConstant = *upperConstant;
      }
      c.parametricExtents.push_back(std::move(one));
    }

  // A nest whose extents are symbols (GemmOpt/DynamicBounds.h): the claim and its guard, as
  // the record states them. Ill-formed is refused; absent is absent.
  if (const json::Object *dynamic = gemm->getObject("dynamic_bounds")) {
    const json::Object *inBounds = fields.object(*dynamic, "in_bounds", "gemm.dynamic_bounds");
    const json::Array *guards = fields.array(*dynamic, "runtime_guard", "gemm.dynamic_bounds");
    std::optional<StringRef> boundsStatus =
        inBounds ? fields.string(*inBounds, "status", "gemm.dynamic_bounds.in_bounds") : std::nullopt;
    std::optional<StringRef> boundsTier =
        inBounds ? fields.string(*inBounds, "tier", "gemm.dynamic_bounds.in_bounds") : std::nullopt;
    if (!guards || !boundsStatus || !boundsTier)
      return refuse("");
    ContractDynamicBounds bounds;
    bounds.inBoundsStatus = boundsStatus->str();
    bounds.inBoundsTier = boundsTier->str();
    for (const json::Value &value : *guards) {
      const json::Object *guard = value.getAsObject();
      std::optional<StringRef> kind = guard ? guard->getString("kind") : std::nullopt;
      std::optional<int64_t> root = guard ? guard->getInteger("root") : std::nullopt;
      std::optional<int64_t> dimension = guard ? guard->getInteger("dimension") : std::nullopt;
      std::optional<int64_t> constant = guard ? guard->getInteger("constant") : std::nullopt;
      const json::Array *parameters = guard ? guard->getArray("parameters") : nullptr;
      if (!kind || *kind != "extent_at_least" || !root || !dimension || !constant || !parameters || *root < 0 ||
          *dimension < 0)
        return refuse("the record is incomplete: a conjunct of `gemm.dynamic_bounds.runtime_guard` is ill-formed, "
                      "or of a kind this tool does not know");
      ContractExtentGuard one;
      one.root = unsigned(*root);
      one.dimension = unsigned(*dimension);
      one.constant = *constant;
      for (const json::Value &termValue : *parameters) {
        const json::Object *term = termValue.getAsObject();
        std::optional<int64_t> coefficient = term ? term->getInteger("coefficient") : std::nullopt;
        std::optional<StringRef> source = term ? term->getString("source") : std::nullopt;
        ContractGuardTerm read;
        bool good = coefficient && source;
        if (good && *source == "argument") {
          std::optional<int64_t> argument = term->getInteger("argument");
          good = argument && *argument >= 0;
          if (good)
            read.argument = unsigned(*argument);
        } else if (good && *source == "extent") {
          std::optional<int64_t> termRoot = term->getInteger("root"), termDimension = term->getInteger("dimension");
          good = termRoot && termDimension && *termRoot >= 0 && *termDimension >= 0;
          if (good) {
            read.isExtent = true;
            read.root = unsigned(*termRoot);
            read.dimension = unsigned(*termDimension);
          }
        } else {
          good = false;
        }
        if (!good)
          return refuse("the record is incomplete: a term of `gemm.dynamic_bounds.runtime_guard` is ill-formed");
        read.coefficient = *coefficient;
        one.terms.push_back(read);
      }
      bounds.guards.push_back(std::move(one));
    }
    // Additive: where the proof was made. A record that does not say is read as it was.
    if (std::optional<StringRef> by = dynamic->getString("verified_by"))
      bounds.verifiedBy = by->str();
    if (const json::Object *rule = dynamic->getObject("verified_rule"))
      if (const json::Array *ids = rule->getArray("rules"))
        if (!readNames(*ids, bounds.verifiedRules))
          return refuse("the record is incomplete: `gemm.dynamic_bounds.verified_rule.rules` holds no names");
    c.dynamicBounds = std::move(bounds);
  } else if (gemm->get("dynamic_bounds")) {
    return refuse("the record is incomplete: `gemm.dynamic_bounds` is no object");
  }
  // The extents the types of the function's roots fix, from the input (the roots are the
  // record's: checked above).
  for (const auto &[value, id] : roots->number)
    if (auto type = llvm::dyn_cast<MemRefType>(value.getType())) {
      std::vector<int64_t> extents;
      for (int64_t extent : type.getShape())
        extents.push_back(ShapedType::isDynamic(extent) ? -1 : extent);
      c.rootExtents.emplace_back(int(id), std::move(extents));
    }
  llvm::sort(c.rootExtents);

  // The operands and the update.
  const json::Object *views = fields.object(*gemm, "views", "gemm");
  if (!views || !readView(fields, *views, "C", c.c) || !readView(fields, *views, "A", c.a) ||
      !readView(fields, *views, "B", c.b))
    return refuse("");
  const json::Object *accumulation = fields.object(*gemm, "accumulation", "gemm");
  const json::Object *frame = fields.object(*gemm, "frame", "gemm");
  const json::Array *reductionFlags = fields.array(*gemm, "reduction_flags", "gemm");
  const json::Array *multiplyFlags = fields.array(*gemm, "multiply_flags", "gemm");
  if (!accumulation || !frame || !reductionFlags || !multiplyFlags)
    return refuse("");
  std::optional<StringRef> statement = fields.string(*accumulation, "statement", "gemm.accumulation");
  std::optional<StringRef> element = fields.string(*accumulation, "element", "gemm.accumulation");
  std::optional<StringRef> reduction = fields.string(*accumulation, "reduction", "gemm.accumulation");
  std::optional<StringRef> multiply = fields.string(*accumulation, "multiply", "gemm.accumulation");
  std::optional<StringRef> fold = fields.string(*accumulation, "fold", "gemm.accumulation");
  std::optional<bool> accumulatorFirst = fields.boolean(*accumulation, "accumulator_first", "gemm.accumulation");
  std::optional<bool> sitesAgree = fields.boolean(*accumulation, "sites_agree", "gemm.accumulation");
  std::optional<int64_t> otherWrites = fields.integer(*frame, "other_writes", "gemm.frame");
  if (!statement || !element || !reduction || !multiply || !fold || !accumulatorFirst || !sitesAgree || !otherWrites)
    return refuse("");
  c.update.statement = statement->str();
  c.update.element = element->str();
  c.update.reduction = reduction->str();
  c.update.multiply = multiply->str();
  c.update.fold = fold->str();
  c.update.accumulatorFirst = *accumulatorFirst;
  c.update.sitesAgree = *sitesAgree;
  c.update.otherWrites = *otherWrites;
  if (!readNames(*reductionFlags, c.update.reductionFlags) || !readNames(*multiplyFlags, c.update.multiplyFlags))
    return refuse("the record is incomplete: a flag is no string");

  // Whether the order may change: the record's two summaries must agree.
  std::optional<bool> permitted = fields.boolean(*record, "reassociation_permitted", "nest");
  const json::Object *reassociation = fields.object(*record, "reassociation", "nest");
  std::optional<bool> permittedAgain =
      reassociation ? fields.boolean(*reassociation, "permitted", "nest.reassociation") : std::nullopt;
  std::optional<StringRef> basis =
      reassociation ? fields.string(*reassociation, "basis", "nest.reassociation") : std::nullopt;
  if (!permitted || !permittedAgain || !basis)
    return refuse("");
  c.reassociation.permitted = *permitted && *permittedAgain;
  c.reassociation.basis = basis->str();
  c.reassociation.integerReorderProven = reorderStatus(*gemm, "integer") == "PROVEN";
  c.reassociation.floatReorderProven = reorderStatus(*gemm, "float") == "PROVEN";

  // After the levels are read: the strides are theirs.
  const bool strided = llvm::any_of(c.levels, [](const ContractLevel &level) { return level.stride > 1; });
  {
    // An axis of more than one level; with a level whose stride is above 1, a guard as well
    // (a tiling, or a digit that steps by more than one).
    bool only = true, any = false, guardRefusal = false;
    for (const std::string &text : c.refusals) {
      if (isSplitAxisRefusal(text))
        any = true;
      else if (StringRef(text).starts_with("the domain has a guard, so it is no box"))
        guardRefusal = true;
      else if (!StringRef(text).starts_with("two logical outputs may share a cell of C") &&
               !StringRef(text).starts_with("no constant extent: the lower bound of level ") &&
               !StringRef(text).starts_with("no constant extent: the upper bound of level "))
        only = false;
    }
    c.notMappedOnlyForSplitAxes = c.status == "VERIFIED_NOT_MAPPED" && only && any && (!guardRefusal || strided) &&
                                  levelsOf("P") == 0 && levelsOf("I") >= 1 && levelsOf("J") >= 1 &&
                                  levelsOf("K") >= 1;
    c.splitAxesStepped = c.notMappedOnlyForSplitAxes && guardRefusal;
  }
  {
    bool only = true, guardRefusal = false, batchRefusal = false;
    for (const std::string &text : c.refusals) {
      if (StringRef(text).starts_with("the domain has a guard, so it is no box"))
        guardRefusal = true;
      else if (isBatchRefusal(text))
        batchRefusal = true;
      else
        only = false;
    }
    c.notMappedOnlyForStrides =
        c.status == "VERIFIED_NOT_MAPPED" && only && guardRefusal && strided && levelsOf("I") == 1 &&
        levelsOf("J") == 1 && levelsOf("K") == 1 && (levelsOf("P") >= 1) == batchRefusal;
  }
  {
    // A coordinate with one value and no loop: its axis has no level, and a refusal says so.
    bool only = true, batchRefusal = false;
    std::array<bool, 3> said{false, false, false};
    std::string beyond, share;
    for (const std::string &text : c.refusals) {
      const int axis = unitAxisOfRefusal(text);
      if (axis >= 0) {
        said[axis] = true;
      } else if (isBatchRefusal(text)) {
        batchRefusal = true;
      } else if (mayShareCells(text)) {
        share = text;
      } else {
        only = false;
        if (beyond.empty())
          beyond = text;
      }
    }
    // Outputs that may share a cell are read with a batch only.
    if (!share.empty() && !batchRefusal) {
      only = false;
      if (beyond.empty())
        beyond = share;
    }
    if (batchRefusal || said[0] || said[1] || said[2])
      c.refusalBeyondBatchAndUnit = beyond;
    // With a batch every one of I, J and K may be without a level.
    const unsigned unit = said[0] + said[1] + said[2];
    c.notMappedOnlyForUnitAxes = c.status == "VERIFIED_NOT_MAPPED" && only && unit >= 1 &&
                                 unit <= (batchRefusal ? 3u : 2u) &&
                                 levelsOf("I") == (said[0] ? 0u : 1u) && levelsOf("J") == (said[1] ? 0u : 1u) &&
                                 levelsOf("K") == (said[2] ? 0u : 1u) && (levelsOf("P") >= 1) == batchRefusal;
    if (c.notMappedOnlyForUnitAxes)
      c.unitAxes = said;
    c.batchOutputsMayShareCells =
        !share.empty() && (c.notMappedOnlyForBatch || (c.notMappedOnlyForUnitAxes && batchRefusal));
    // A box whose extents are symbols: every refusal an upper bound that is no constant.
    c.notMappedOnlyForDynamicExtents =
        c.status == "VERIFIED_NOT_MAPPED" && !c.refusals.empty() &&
        llvm::all_of(c.refusals,
                     [](const std::string &text) {
                       return StringRef(text).starts_with("no constant extent: the upper bound of level ");
                     }) &&
        levelsOf("P") == 0 && levelsOf("I") == 1 && levelsOf("J") == 1 && levelsOf("K") == 1;
    // A box whose every refusal is that two logical outputs may share a cell of C.
    c.notMappedOnlyForSharedCells =
        c.status == "VERIFIED_NOT_MAPPED" && !c.refusals.empty() &&
        llvm::all_of(c.refusals, [&](const std::string &text) { return mayShareCells(text); }) &&
        levelsOf("P") == 0 && levelsOf("I") == 1 && levelsOf("J") == 1 && levelsOf("K") == 1;
  }
  out.made = true;
  return out;
}
