//===- BackendTest.cpp - The backend layer without a device or a record ---===//
//
// Prints one line per check, `ok: ...` or `FAILED: ...`, and exits with 1 when any failed.
// test/gemm-opt/backend_host.test runs it. The contracts here are built by hand, which is
// what lets the reserved epilogue be set: no record can set it.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/Backend/GemmBackend.h"
#include "GemmOpt/Backend/TritonHostShim.h"

#include <algorithm>
#include <iostream>

using namespace mlir::gemm_opt::backend;

namespace {

int failures = 0;

void check(bool condition, const std::string &what) {
  std::cout << (condition ? "ok: " : "FAILED: ") << what << "\n";
  failures += !condition;
}

bool mentions(const std::vector<std::string> &refusals, const std::string &text) {
  for (const std::string &refusal : refusals)
    if (refusal.find(text) != std::string::npos)
      return true;
  return false;
}

ContractView view(int root, unsigned first, unsigned second, unsigned third) {
  ContractView out;
  out.root.id = root;
  out.root.argument = true;
  out.root.argNumber = unsigned(root);
  out.root.type = "memref";
  out.proposed = out.affine = out.proved = true;
  for (unsigned level : {first, second, third}) {
    ContractViewDimension dimension;
    dimension.affine = true;
    dimension.levels = {{level, 1}};
    dimension.form = "level" + std::to_string(level);
    out.dimensions.push_back(dimension);
  }
  return out;
}

/// A grouped nest as the triton target takes it: P, I, J, K at levels 0 to 3, four groups,
/// N = 8, K = 4, and the rows of a group argument 3 in [0, 128].
GemmContract grouped() {
  GemmContract c;
  c.function = "moe";
  c.loop = "scf.for";
  c.bindingScheme = "generalized-gemm-nest-binding/1";
  c.bindingSha256 = std::string(64, 'a');
  c.indexWidth = 64;
  c.status = "VERIFIED_NOT_MAPPED";
  c.refusals = {"the family has a batch coordinate (axis P), and batches are not mapped"};
  c.orderedFoldVerified = c.computationSymbolicVerified = true;
  c.holdsFor = "runs that complete";
  auto level = [](char axis, std::optional<uint64_t> extent) {
    ContractLevel l;
    l.axis = axis;
    l.lower = 0;
    if (extent) {
      l.upper = int64_t(*extent);
      l.extent = extent;
    } else {
      l.upperText = "(param 0)";
    }
    return l;
  };
  c.levels = {level('P', 4), level('I', std::nullopt), level('J', 8), level('K', 4)};
  c.guard = "true";
  ContractGroupAxis group;
  group.lower = 0;
  group.extent = 4;
  c.groupAxis = group;
  ContractParametricExtent rows;
  rows.level = 1;
  rows.axis = 'I';
  rows.symbol = "M_p";
  rows.affine = rows.uniformOverGroups = true;
  ContractBoundParameter parameter;
  parameter.coefficient = 1;
  parameter.source = "argument";
  parameter.argument = 3;
  parameter.scope = std::make_pair<int64_t, int64_t>(0, 128);
  rows.upperParameters = {parameter};
  c.parametricExtents = {rows};
  c.a = view(0, 0, 1, 3);
  c.b = view(1, 0, 3, 2);
  c.c = view(2, 0, 1, 2);
  c.update.element = "f32";
  c.update.reduction = "fadd";
  c.update.multiply = "fmul";
  c.update.fold = "ORDERED_FLOAT";
  c.update.statement = "C[h] := C[h] + A[f] * B[g]";
  c.update.accumulatorFirst = c.update.sitesAgree = true;
  c.update.reductionFlags = {"reassoc"};
  c.update.otherWrites = 0;
  c.reassociation.permitted = true;
  c.reassociation.basis = "source flag";
  c.scope = {{3, 0, 128}};
  c.separations = {{0, 2, true, "assumption", true}, {1, 2, true, "assumption", true}};
  return c;
}

/// A dense box as the systolic target takes it: I, J, K at levels 0 to 2.
GemmContract dense() {
  GemmContract c = grouped();
  c.status = "VERIFIED";
  c.refusals.clear();
  c.levels.erase(c.levels.begin());
  c.levels[0].upper = 16;
  c.levels[0].extent = 16;
  c.levels[0].upperText.clear();
  c.box = true;
  c.extents = std::array<uint64_t, 3>{16, 8, 4};
  c.groupAxis.reset();
  c.parametricExtents.clear();
  c.scope.clear();
  return c;
}

void sha256() {
  // FIPS 180-4's examples: the empty message, "abc", and the 56-byte message of two blocks.
  check(sha256Hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 of the empty message");
  check(sha256Hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 of abc");
  check(sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "sha256 of a message of two blocks");
}

void csr() {
  // REPRODUCE.md, "Record and CSR": 8 tokens, top-2, 4 experts; every token chooses expert
  // 0, tokens 0 to 4 also expert 1 and tokens 5 to 7 expert 2.
  std::vector<int32_t> experts;
  for (int t = 0; t < 8; ++t) {
    experts.push_back(0);
    experts.push_back(t < 5 ? 1 : 2);
  }
  TwoLevelCsr out;
  std::string error;
  check(buildTwoLevelCsr(experts, 2, 4, out, error), "the two CSR layers of the documented routing");
  check(out.groupRows == std::vector<int32_t>{8, 5, 3, 0}, "group_rows = [8, 5, 3, 0]");
  check(out.groupOffsets == std::vector<int32_t>{0, 8, 13, 16}, "group_offsets = [0, 8, 13, 16]");
  check(out.sortedTokenIds == std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},
        "sorted_token_ids as documented");
  check(out.source == std::vector<int32_t>{0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15},
        "src as documented");
  check(!buildTwoLevelCsr({0, 4}, 2, 4, out, error), "an expert outside the groups is refused");
  check(!buildTwoLevelCsr({0, 1, 2}, 2, 4, out, error), "a routing that is no whole number of tokens is refused");
}

void targets() {
  const GemmContract moe = grouped(), box = dense();
  for (const std::string &name : backendNames()) {
    std::unique_ptr<IGemmBackend> backend = createBackend(name);
    check(backend && name == backend->name(), "target " + name + " exists");
    // The reserved epilogue: refused by every target, statically and at run time.
    GemmContract withEpilogue = name == "systolic" ? box : moe;
    check(!mentions(backend->checkStatic(withEpilogue), "epilogue"), name + ": no epilogue, no such refusal");
    withEpilogue.epilogue = ContractEpilogue{"J += f(x)", ""};
    std::string artifact = "stale";
    check(mentions(backend->checkStatic(withEpilogue), "epilogue"), name + ": an epilogue is refused statically");
    check(mentions(backend->checkRuntime(withEpilogue, RuntimeBindings()), "epilogue"),
          name + ": an epilogue is refused at run time");
    check(!backend->handoff(withEpilogue, BackendOptions(), artifact).empty() && artifact.empty(),
          name + ": an epilogue is handed nowhere");
    // An unverified contract.
    GemmContract unverified = moe;
    unverified.orderedFoldVerified = false;
    check(mentions(backend->checkStatic(unverified), "ordered fold"), name + ": an unverified fold is refused");
    GemmContract unbound = moe;
    unbound.bindingSha256.clear();
    check(mentions(backend->checkStatic(unbound), "binding"), name + ": a contract with no binding is refused");
  }
  check(!createBackend("fpga"), "an unknown target has no backend");

  std::unique_ptr<IGemmBackend> abstract = createBackend("abstract"), systolic = createBackend("systolic"),
                                triton = createBackend("triton");
  check(abstract->checkStatic(moe).empty() && abstract->checkStatic(box).empty(), "abstract takes both contracts");
  check(systolic->checkStatic(box).empty(), "systolic takes the dense box");
  check(mentions(systolic->checkStatic(moe), "not only for views without a closed form"),
        "systolic refuses the grouped nest");
  // A box that is not mapped only because a view has no closed form: taken, as the other
  // project's gate takes it for its tables, and the hand-off says which way the operands go.
  GemmContract tables = box;
  tables.status = "VERIFIED_NOT_MAPPED";
  tables.refusals = {"the view of A has no proposed closed form"};
  tables.notMappedOnlyForViews = true;
  check(systolic->checkStatic(tables).empty(), "systolic takes a box whose views have no closed form");
  tables.notMappedOnlyForViews = false;
  check(mentions(systolic->checkStatic(tables), "VERIFIED_NOT_MAPPED"),
        "systolic refuses a box that is not mapped for another reason");
  check(triton->checkStatic(moe).empty(), "triton takes the grouped nest");
  check(mentions(triton->checkStatic(box), "group axis"), "triton refuses the dense box");

  // A batched GEMM, not mapped only for its batch coordinate: one batch level outermost and a
  // band of three constant levels. Taken, and the hand-off says the batch loops are kept.
  GemmContract batched = moe;
  batched.refusals = {"the family has a batch coordinate (axis P), and batches are not mapped"};
  batched.notMappedOnlyForBatch = true;
  batched.levels[1].upper = 16;
  batched.levels[1].extent = 16;
  batched.levels[1].upperText.clear();
  batched.parametricExtents.clear();
  batched.scope.clear();
  check(systolic->checkStatic(batched).empty(), "systolic takes a batched GEMM of constant levels");
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(batched, named, handoff).empty() &&
              handoff.find("batch: the batch loops are kept around the tiles") != std::string::npos &&
              handoff.find("extents: M 16, N 8, K 4") != std::string::npos,
          "systolic: the hand-off of a batched GEMM says so");
  }
  // A batch level among the GEMM's levels (I, P, J, K): the lowering moves its loop around the
  // tiles, which keeps the order of every cell's sum only when no two of its iterations write
  // one cell. Taken when C reads the level in a dimension of its own, and the hand-off says the
  // loop is moved; refused when C reads it together with another level, or not at all.
  GemmContract inner = batched;
  std::swap(inner.levels[0], inner.levels[1]);
  check(systolic->checkStatic(inner).empty(),
        "systolic takes a batch level inside the band that C reads in a dimension of its own");
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(inner, named, handoff).empty() &&
              handoff.find("batch: a batch level is among the GEMM's levels") != std::string::npos,
          "systolic: the hand-off of a batch level inside the band says the loop is moved");
  }
  // C reads the level together with another level, or not at all: two of its iterations may
  // write one cell. Taken when every cell's contributions keep their order with the batch loop
  // around the tiles, upward or downward, evaluated at every point of the levels; refused when
  // neither direction keeps it (below, with a batch level inside the loop of K).
  //   C[I][P + I][J], levels I, P, J, K: I is alone in a dimension, so a cell is of one P.
  GemmContract skewed = inner;
  skewed.c.dimensions[1].levels = {{1, 1}, {0, 1}};
  check(systolic->checkStatic(skewed).empty(),
        "systolic takes a batch level inside the band whose cells are of one iteration each");
  //   C[I][I][J], levels I, P, J, K: every P writes the same cells, each cell's contributions
  //   in the order (P, K) in the nest and with P around the tiles alike.
  GemmContract unread = inner;
  unread.c.dimensions[1].levels = {{0, 1}};
  check(systolic->checkStatic(unread).empty(),
        "systolic takes a batch level inside the loop of I that C does not read: the order is the nest's");

  // A coordinate with one value and no level: C[i][j] += A[i][0] * B[0][j], whose K has none.
  // Taken, with K as one value in the extents, and the hand-off says the lowering evaluates
  // that a loop the record has no level for runs once. Not without the contract saying that
  // the missing level is the only reason, nor with a level too many, nor with one that steps.
  GemmContract unit = box;
  unit.status = "VERIFIED_NOT_MAPPED";
  unit.refusals = {"axis K has 0 levels, and a box has one"};
  unit.notMappedOnlyForUnitAxes = true;
  unit.unitAxes = {false, false, true};
  unit.levels.pop_back();
  unit.box = false;
  unit.extents.reset();
  check(systolic->checkStatic(unit).empty(), "systolic takes a GEMM whose K has one value and no level");
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(unit, named, handoff).empty() &&
              handoff.find("unit: K has one value and no level") != std::string::npos &&
              handoff.find("extents: M 16, N 8, K 1") != std::string::npos,
          "systolic: the hand-off of a GEMM whose K has no level says so, with K = 1");
  }
  GemmContract unitUnsaid = unit;
  unitUnsaid.notMappedOnlyForUnitAxes = false;
  check(mentions(systolic->checkStatic(unitUnsaid), "VERIFIED_NOT_MAPPED"),
        "systolic refuses a missing level the contract does not say is the only reason");
  GemmContract unitThree = unit;
  unitThree.levels = box.levels;
  check(mentions(systolic->checkStatic(unitThree), "one for each of its coordinates that has a level"),
        "systolic refuses a contract whose K has no level and that has three levels");
  GemmContract unitStepped = unit;
  unitStepped.levels[0].stride = 2;
  check(mentions(systolic->checkStatic(unitStepped), "one for each of its coordinates that has a level"),
        "systolic refuses a contract whose K has no level and a level of which steps");
  // The same with a batch level: C[b][i][j] += A[b][i][0] * B[b][0][j].
  GemmContract unitBatched = batched;
  unitBatched.refusals.push_back("axis K has 0 levels, and a box has one");
  unitBatched.notMappedOnlyForBatch = false;
  unitBatched.notMappedOnlyForUnitAxes = true;
  unitBatched.unitAxes = {false, false, true};
  unitBatched.levels.pop_back();
  check(systolic->checkStatic(unitBatched).empty(),
        "systolic takes a batched GEMM whose K has one value and no level");
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(unitBatched, named, handoff).empty() &&
              handoff.find("unit: K has one value and no level") != std::string::npos &&
              handoff.find("batch: the batch loops are kept around the tiles") != std::string::npos &&
              handoff.find("extents: M 16, N 8, K 1") != std::string::npos,
          "systolic: the hand-off of a batched GEMM whose K has no level says both");
  }
  GemmContract unitBatchedFour = unitBatched;
  unitBatchedFour.levels = batched.levels;
  check(mentions(systolic->checkStatic(unitBatchedFour), "one for each of its coordinates that has a level"),
        "systolic refuses a batched contract whose K has no level and that has a level of K");
  //   C[I + P][J], levels I, J, P (K has no level): a cell (r, j) gets its contributions with I
  //   ascending, so P descending. Upward is another order, downward the nest's.
  GemmContract downward = unitBatched;
  std::rotate(downward.levels.begin(), downward.levels.begin() + 1, downward.levels.end()); // I, J, P
  downward.c.dimensions = {downward.c.dimensions[0], downward.c.dimensions[1]};
  downward.c.dimensions[0].levels = {{0, 1}, {2, 1}};
  downward.c.dimensions[1].levels = {{1, 1}};
  check(systolic->checkStatic(downward).empty(),
        "systolic takes a batch level whose cells keep their order with the loop run downward");
  //   C[I][J], levels K, P, I, J: a cell gets its contributions in the order (K, P) in the nest,
  //   (P, K) with P around the tiles, upward or downward.
  GemmContract insideK = batched;
  std::rotate(insideK.levels.begin(), insideK.levels.begin() + 3, insideK.levels.end()); // K, P, I, J
  insideK.c.dimensions = {insideK.c.dimensions[0], insideK.c.dimensions[1]};
  insideK.c.dimensions[0].levels = {{2, 1}};
  insideK.c.dimensions[1].levels = {{3, 1}};
  check(mentions(systolic->checkStatic(insideK), "would come in another order"),
        "systolic refuses a batch level inside the loop of K whose iterations write the same cells");
  // Outputs of two batch iterations that may share a cell, said with the batch refusals: taken,
  // and the hand-off says that C's view is checked in each batch iteration.
  GemmContract sharing = batched;
  sharing.refusals.push_back("two logical outputs may share a cell of C: the fact is UNKNOWN at PROPOSED");
  sharing.batchOutputsMayShareCells = true;
  check(systolic->checkStatic(sharing).empty(), "systolic takes a batched GEMM whose outputs may share a cell");
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(sharing, named, handoff).empty() &&
              handoff.find("cells: the record does not prove that the outputs of two batch iterations") !=
                  std::string::npos,
          "systolic: the hand-off of a batched GEMM whose outputs may share a cell says what is checked");
  }
  // Every coordinate without a level, the levels batch levels only: one multiply-accumulate at
  // each of their points (an element-wise nest). Taken with three batch levels at most, and the
  // hand-off says that the nest's loops stay in their order.
  GemmContract allBatch = unitBatched;
  allBatch.refusals.push_back("axis I has 0 levels, and a box has one");
  allBatch.refusals.push_back("axis J has 0 levels, and a box has one");
  allBatch.unitAxes = {true, true, true};
  for (ContractLevel &level : allBatch.levels)
    level.axis = 'P';
  // Sound to lower, so the contract is not refused; handing it off is a policy that is off
  // unless asked for (BackendOptions::allowScalarElementwise), and with it the command asks
  // the lowering for the same.
  check(systolic->checkStatic(allBatch).empty(),
        "systolic does not refuse a contract whose levels are all batch levels: one multiply-accumulate each");
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff = "stale";
    check(mentions(systolic->handoff(allBatch, named, handoff), "--allow-scalar-elementwise-offload") &&
              handoff.empty(),
          "systolic hands off no element-wise nest unless asked to");
    named.allowScalarElementwise = true;
    check(systolic->handoff(allBatch, named, handoff).empty() &&
              handoff.find("batch: every level is a batch level") != std::string::npos &&
              handoff.find("extents: M 1, N 1, K 1") != std::string::npos &&
              handoff.find("nest-records=r.json scalar-elementwise=true\"") != std::string::npos,
          "systolic: asked to, the hand-off of an element-wise nest says so, with M = N = K = 1 and the "
          "lowering's option");
    // The option changes nothing of another contract's hand-off.
    std::string with, without;
    BackendOptions plain;
    plain.recordsPath = "r.json";
    plain.inputPath = "in.mlir";
    check(systolic->handoff(unitBatched, plain, without).empty() && systolic->handoff(unitBatched, named, with).empty() &&
              with == without && with.find("scalar-elementwise") == std::string::npos,
          "systolic: the element-wise option changes no other hand-off");
  }
  GemmContract allBatchFour = allBatch;
  allBatchFour.levels.push_back(allBatch.levels.back());
  check(mentions(systolic->checkStatic(allBatchFour), "one to three batch loops"),
        "systolic refuses a contract of four batch levels");
  GemmContract allBatchLevel = allBatch;
  allBatchLevel.levels.back().axis = 'K';
  check(mentions(systolic->checkStatic(allBatchLevel), "one for each of its coordinates that has a level"),
        "systolic refuses a contract that says K has no level and has a level of K");
  // A box whose only refusal is that two logical outputs may share a cell of C, C[I + J]: read
  // as ordered output batches, the outermost level's loop kept as a batch loop. Taken when the
  // outputs of one of its iterations are different cells, which is asked of the record's view
  // of C at every point of the levels; refused when they are not (C[I]: every J of one I
  // writes one cell), when the contract does not say that this is the only reason, and when a
  // level is no loop of step 1.
  GemmContract shared = box;
  shared.status = "VERIFIED_NOT_MAPPED";
  shared.refusals = {"two logical outputs may share a cell of C: the fact is UNKNOWN at PROPOSED"};
  shared.notMappedOnlyForSharedCells = true;
  shared.c.dimensions = {shared.c.dimensions[0]};
  shared.c.dimensions[0].levels = {{0, 1}, {1, 1}};
  check(systolic->checkStatic(shared).empty(),
        "systolic takes a box whose outputs may share a cell, as ordered output batches");
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(shared, named, handoff).empty() &&
              handoff.find("ordered output batches, the loop of level 0 (I) kept as a batch loop") !=
                  std::string::npos &&
              handoff.find("extents: M 16, N 8, K 4") != std::string::npos,
          "systolic: the hand-off of a box whose outputs may share a cell says how it is read");
  }
  GemmContract sharedRows = shared;
  sharedRows.c.dimensions[0].levels = {{0, 1}};
  check(mentions(systolic->checkStatic(sharedRows), "two outputs of one iteration of level 0"),
        "systolic refuses ordered output batches whose batch iteration writes a cell twice");
  GemmContract sharedUnsaid = shared;
  sharedUnsaid.notMappedOnlyForSharedCells = false;
  check(mentions(systolic->checkStatic(sharedUnsaid), "VERIFIED_NOT_MAPPED"),
        "systolic refuses outputs that may share a cell when the contract does not say it is the only reason");
  GemmContract sharedStepped = shared;
  sharedStepped.levels[0].stride = 2;
  check(mentions(systolic->checkStatic(sharedStepped), "not a box of three ascending loops"),
        "systolic refuses ordered output batches over a level that steps");
  GemmContract ranged = batched;
  ranged.scope = {{3, 0, 128}};
  check(mentions(systolic->checkStatic(ranged), "range of arguments"), "systolic refuses a batched GEMM with a scope");

  // An axis of more than one level, and nothing else: taken, with the note that the lowering
  // reads the nest. With a level that is no constant loop it is refused.
  GemmContract splitAxes = box;
  splitAxes.status = "VERIFIED_NOT_MAPPED";
  splitAxes.refusals = {"axis K has 2 levels, and a box has one"};
  splitAxes.notMappedOnlyForSplitAxes = true;
  splitAxes.box = false;
  splitAxes.extents.reset();
  splitAxes.levels.push_back(splitAxes.levels.back());
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(splitAxes, named, handoff).empty() &&
              handoff.find("levels: an axis has more than one level") != std::string::npos,
          "systolic takes an axis of more than one level and says the nest is read");
  }
  splitAxes.levels.back().extent.reset();
  check(mentions(systolic->checkStatic(splitAxes), "ascending loops of constant bounds"),
        "systolic refuses an axis of more than one level with a level that is no constant loop");
  ContractParametricExtent moving;
  moving.level = unsigned(splitAxes.levels.size() - 1);
  moving.axis = 'K';
  moving.movesWithOuterLevels = true;
  splitAxes.parametricExtents = {moving};
  check(systolic->checkStatic(splitAxes).empty(),
        "systolic takes a level whose window moves with an outer level");

  // A loop that steps by two: a guard, and a level with stride 2. Taken; the same guard with no
  // stride in any level is refused, since nothing says what the guard is.
  GemmContract stepped = box;
  stepped.status = "VERIFIED_NOT_MAPPED";
  stepped.refusals = {"the domain has a guard, so it is no box: (and ...)"};
  stepped.guard = "(and ...)";
  stepped.box = false;
  stepped.extents.reset();
  stepped.levels[0].stride = 2;
  stepped.notMappedOnlyForStrides = true;
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(stepped, named, handoff).empty() &&
              handoff.find("steps: a level has a stride above 1") != std::string::npos,
          "systolic takes a loop that steps by more than one and says the nest is read");
  }
  stepped.notMappedOnlyForStrides = false;
  check(mentions(systolic->checkStatic(stepped), "VERIFIED_NOT_MAPPED") &&
            mentions(systolic->checkStatic(stepped), "has a guard"),
        "systolic refuses a guard that no level's stride accounts for");

  // A tiling: the tile loop of I steps by 4 (a level of constant bounds and stride 4), and the
  // window of each tile, [ii, min(ii + 4, 10)), moves with it. Refused as an axis of more than
  // one level alone (the guard); taken when the contract says the guard is a level's stride,
  // with the note that the windows are read from the nest. A level with a stride and no
  // constant bounds is refused.
  GemmContract tiled = box;
  tiled.status = "VERIFIED_NOT_MAPPED";
  tiled.refusals = {"the domain has a guard, so it is no box: (and ...)", "axis I has 2 levels, and a box has one"};
  tiled.guard = "(and ...)";
  tiled.box = false;
  tiled.extents.reset();
  tiled.notMappedOnlyForSplitAxes = true;
  tiled.levels.insert(tiled.levels.begin(), tiled.levels.front());
  tiled.levels[0].lower = 0; // ii = 0, 4, 8
  tiled.levels[0].upper = 9;
  tiled.levels[0].extent = 3;
  tiled.levels[0].stride = 4;
  tiled.levels[1].lower.reset();
  tiled.levels[1].upper.reset();
  tiled.levels[1].extent.reset();
  ContractParametricExtent window;
  window.level = 1;
  window.axis = 'I';
  window.movesWithOuterLevels = true;
  window.windowLower = {{0, {{0, 1}}}};            // ii
  window.windowUpper = {{4, {{0, 1}}}, {10, {}}}; // min(ii + 4, 10)
  tiled.parametricExtents = {window};
  check(mentions(systolic->checkStatic(tiled), "has a guard"),
        "systolic refuses a split axis with a guard the contract does not put down to a stride");
  tiled.splitAxesStepped = true;
  {
    BackendOptions named;
    named.recordsPath = "r.json";
    named.inputPath = "in.mlir";
    std::string handoff;
    check(systolic->handoff(tiled, named, handoff).empty() &&
              handoff.find("tiles: a level has a stride above 1") != std::string::npos &&
              handoff.find("partition the coordinate's range") != std::string::npos,
          "systolic takes a tiling and says the windows are read from the nest");
  }
  GemmContract strayStride = tiled;
  strayStride.levels[1].stride = 2;
  check(mentions(systolic->checkStatic(strayStride), "stride above 1 and no constant bounds"),
        "systolic refuses a level with a stride and no constant bounds");
  // The record's windows at ii = 0, 4 and 8 must partition one range: min(ii + 3, 10) leaves 3
  // and 7 out, min(ii + 5, 10) puts 4 and 8 in two tiles, and [ii + 4, ii + 4) is empty.
  GemmContract gap = tiled;
  gap.parametricExtents[0].windowUpper[0].constant = 3;
  check(mentions(systolic->checkStatic(gap), "the windows of level 1 of the contract leave values out: the window "
                                             "at 4 of level 0 begins at 4, and the one before ends at 3"),
        "systolic refuses a tiling whose windows leave values out");
  GemmContract overlap = tiled;
  overlap.parametricExtents[0].windowUpper[0].constant = 5;
  check(mentions(systolic->checkStatic(overlap), "the windows of level 1 of the contract overlap: the window at 4 "
                                                 "of level 0 begins at 4, and the one before ends at 5"),
        "systolic refuses a tiling whose windows overlap");
  GemmContract empty = tiled;
  empty.parametricExtents[0].windowLower[0].constant = 4;
  check(mentions(systolic->checkStatic(empty), "are not all one range: the window at 0 of level 0 is empty"),
        "systolic refuses a tiling with an empty window");

  // The systolic hand-off names files; without them it refuses.
  std::string artifact;
  BackendOptions options;
  check(mentions(systolic->handoff(box, options, artifact), "--records"), "systolic: no records file, no hand-off");
  options.recordsPath = "r.json";
  options.inputPath = "in.mlir";
  check(systolic->handoff(box, options, artifact).empty() &&
            artifact.find("--systolic-lower-from-records=\"nest-records=r.json\"") != std::string::npos &&
            artifact.find("operands: the record's closed forms") != std::string::npos,
        "systolic: the hand-off names the records file");
  tables.notMappedOnlyForViews = true;
  check(systolic->handoff(tables, options, artifact).empty() &&
            artifact.find("operands: tables of the nest's addresses") != std::string::npos,
        "systolic: the hand-off of a tables record says so");

  // What triton refuses of a contract.
  auto refuses = [&](const char *what, const char *text, void (*change)(GemmContract &)) {
    GemmContract changed = grouped();
    change(changed);
    check(mentions(triton->checkStatic(changed), text), std::string("triton refuses ") + what);
  };
  refuses("a fold that may not be reordered", "reordered", [](GemmContract &c) { c.reassociation.permitted = false; });
  refuses("an integer element", "f32", [](GemmContract &c) { c.update.element = "bv32"; });
  refuses("a guard", "guard", [](GemmContract &c) { c.guard = "(i < j)"; });
  refuses("a view that is not proved", "view of A", [](GemmContract &c) { c.a.proved = false; });
  refuses("a view with a scaled index", "dimension 1 of the view of C",
          [](GemmContract &c) { c.c.dimensions[1].levels[0].second = 2; });
  refuses("a row count with no scope", "scoped argument",
          [](GemmContract &c) { c.parametricExtents[0].upperParameters[0].scope.reset(); });
  refuses("a scope over another argument", "scope", [](GemmContract &c) { c.scope.push_back({1, 0, 9}); });
  refuses("a premise of distinct arguments", "pairwise distinct", [](GemmContract &c) {
    c.distinct = {{0, 1}};
    c.distinctIsPremise = true;
  });
  refuses("a write outside the update", "outside the multiply-accumulate",
          [](GemmContract &c) { c.update.otherWrites = 1; });
}

void premises() {
  std::unique_ptr<IGemmBackend> abstract = createBackend("abstract");
  GemmContract c = grouped();
  RuntimeBindings run;
  run.arguments = {{3, 64}};
  run.roots = {{0, 0x1000, 0x100}, {1, 0x2000, 0x100}, {2, 0x3000, 0x100}};
  check(abstract->checkRuntime(c, run).empty(), "a run inside the premises is not refused");
  run.arguments = {{3, 129}};
  check(mentions(abstract->checkRuntime(c, run), "outside the contract's scope"), "an argument outside the scope");
  run.arguments.clear();
  check(mentions(abstract->checkRuntime(c, run), "no value in this run"), "a scoped argument with no value");
  run.arguments = {{3, 64}};
  run.roots[2].address = 0x1080;
  check(mentions(abstract->checkRuntime(c, run), "share memory"), "two roots assumed apart that overlap");
  run.roots.pop_back();
  check(mentions(abstract->checkRuntime(c, run), "does not say where"), "a root assumed apart with no span");
  c.distinct = {{3, 4}};
  c.distinctIsPremise = true;
  run.roots = {{0, 0x1000, 0x100}, {1, 0x2000, 0x100}, {2, 0x3000, 0x100}};
  run.arguments = {{3, 7}, {4, 7}};
  check(mentions(abstract->checkRuntime(c, run), "assumes them distinct"), "two arguments assumed distinct are equal");
}

void manifestAndGuards() {
  std::unique_ptr<IGemmBackend> triton = createBackend("triton");
  std::string text, error;
  check(triton->handoff(grouped(), BackendOptions(), text).empty(), "triton: a launch plan with no artifacts");
  std::cout << text;
  TritonManifest manifest;
  check(parseTritonManifest(text, manifest, error) && printTritonManifest(manifest) == text,
        "the manifest reads back as written");
  check(manifest.buckets.size() == 3 && manifest.kernels[0].file.empty(), "three buckets, no compiled kernel");
  check(!parseTritonManifest("gemm-opt-triton-manifest/0\n", manifest, error), "another format is no manifest");
  std::string truncated = text.substr(0, text.rfind("kernel "));
  check(!parseTritonManifest(truncated, manifest, error), "a manifest with a kernel missing is refused");
  check(parseTritonManifest(text, manifest, error), "the manifest again");

  BackendOptions fixed;
  fixed.fixedBlockM = 32;
  std::string one;
  check(triton->handoff(grouped(), fixed, one).empty() && one.find("bucket m1_128_bm32 ") != std::string::npos,
        "triton: one bucket with a fixed BLOCK_M");
  fixed.fixedBlockM = 48;
  check(mentions(triton->handoff(grouped(), fixed, one), "fixed BLOCK_M"), "triton: a BLOCK_M that is none of them");
  BackendOptions missing;
  missing.artifactsDir = "/nonexistent-artifacts";
  check(mentions(triton->handoff(grouped(), missing, one), "has no grouped_gemm_m1_16.ptx") && one.empty(),
        "triton: an artifacts directory without the kernels");

  // The worklists: 8 rows in the first bucket, 40 in the second (one item of 64), 100 in
  // the third (one item of 128), and an empty group.
  std::vector<TritonWorklist> lists;
  check(buildTritonWorklists(manifest, {8, 40, 100, 0}, lists).empty() && lists.size() == 3 &&
            lists[0].group == std::vector<int32_t>{0} && lists[1].group == std::vector<int32_t>{1} &&
            lists[2].group == std::vector<int32_t>{2} && lists[2].row == std::vector<int32_t>{0},
        "one item per group with rows, in its bucket");
  check(mentions(buildTritonWorklists(manifest, {8, 129, 0, 0}, lists), "outside the contract's scope") &&
            lists[0].group.empty(),
        "a row count outside the scope launches nothing");
  check(mentions(buildTritonWorklists(manifest, {8, 8}, lists), "row counts for 4 groups"), "a count per group");

  check(checkTritonGroupRows({0, 8, 48, 148}, {8, 40, 100, 0}, 148, 148).empty(), "disjoint rows inside C");
  check(mentions(checkTritonGroupRows({0, 7, 48, 0}, {8, 40, 100, 0}, 148, 148), "same rows of C"),
        "two groups on the same rows");
  check(mentions(checkTritonGroupRows({0, 8, 48, 0}, {8, 40, 100, 0}, 147, 148), "fall outside"),
        "rows past the end of C");
  check(checkTritonTokenIds({0, 1, 99, 2}, {0, 3}, {2, 1}, 3).empty(), "an id outside every group is not read");
  check(mentions(checkTritonTokenIds({0, 3, 0, 2}, {0, 3}, {2, 1}, 3), "read row 3 of X"), "an id that is no row of X");
  check(mentions(checkTritonTokenIds({0, -1, 0, 2}, {0, 3}, {2, 1}, 3), "read row -1"), "a negative id");
  check(checkTritonDisjoint({"C", 0x1000, 0x100}, {{"X", 0x1100, 0x100}}).empty(), "C next to X");
  check(mentions(checkTritonDisjoint({"C", 0x1000, 0x100}, {{"X", 0x10ff, 0x100}}), "C overlaps X"), "C over X");

  // A kernel compiled with stride_xk, stride_wn and stride_cn equal to 1, and pointers and
  // one stride that were multiples of 16.
  TritonKernel kernel;
  kernel.bucket = "m1_16";
  kernel.symbol = "grouped_gemm_m1_16";
  kernel.file = "grouped_gemm_m1_16.ptx";
  for (const char *name : {"x_ptr", "w_ptr", "c_ptr", "sorted_token_ids_ptr", "group_offsets_ptr", "work_group_ptr",
                           "work_row_ptr", "group_rows_ptr"})
    kernel.parameters.push_back({name, true, 16});
  kernel.parameters.push_back({"stride_xt", false, 1});
  kernel.parameters.push_back({"stride_we", false, 16});
  kernel.parameters.push_back({"stride_wk", false, 1});
  kernel.parameters.push_back({"stride_cr", false, 1});
  TritonLaunch launch;
  launch.x = 0x10000;
  launch.w = 0x20000;
  launch.c = 0x30000;
  launch.sortedTokenIds = 0x40000;
  launch.groupOffsets = 0x50000;
  launch.groupRows = 0x60000;
  launch.strideXt = 4;
  launch.strideWe = 32;
  launch.strideWk = 8;
  launch.strideCr = 8;
  check(checkTritonKernelAbi(kernel, launch).empty(), "a run the kernel was compiled for");
  TritonLaunch other = launch;
  other.strideXk = 2;
  check(mentions(checkTritonKernelAbi(kernel, other), "stride_xk is 2, and the kernel has no parameter for it"),
        "a stride the kernel was compiled as 1");
  other = launch;
  other.strideWe = 40;
  check(mentions(checkTritonKernelAbi(kernel, other), "stride_we is 40"), "a stride that is no multiple of 16");
  other = launch;
  other.c = 0x30004;
  check(mentions(checkTritonKernelAbi(kernel, other), "c_ptr is not aligned"), "a pointer that is not aligned");
  other = launch;
  other.w = 0;
  check(mentions(checkTritonKernelAbi(kernel, other), "w_ptr is a null pointer"), "a null pointer");
  kernel.parameters.erase(kernel.parameters.begin());
  check(mentions(checkTritonKernelAbi(kernel, launch), "no parameter x_ptr"), "a kernel without a pointer it needs");
}

} // namespace

int main() {
  sha256();
  csr();
  targets();
  premises();
  manifestAndGuards();
  std::cout << (failures ? "FAILED: " : "passed: ") << failures << " failures\n";
  return failures ? 1 : 0;
}
