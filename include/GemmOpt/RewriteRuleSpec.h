//===- RewriteRuleSpec.h - Rewrite rules, as data ---------------*- C++ -*-===//
//
// One table of rewrite rules (lib/GemmOpt/RewriteRuleTable.cpp), read by two programs:
//
//   gemm-rule-verifier   (tools/rule-verifier) translates each rule's guards and checks into
//                        Z3 queries and says VERIFIED, REFUTED or INCONCLUSIVE. The build runs
//                        it over the whole table before gemm-opt is linked.
//   gemm-opt             (lib/GemmOpt/RuleFastPathMatcher.cpp) compares a nest with each
//                        rule's pattern, instantiates the rule's guards on the nest, and, for
//                        a rule the build verified, states the rule's claim without asking
//                        the solver again.
//
// Everything here is data: this header and the table include the standard library and
// nothing else (no Z3, no LLVM), so neither reader can give a rule a meaning the other does
// not see. What a rule says is in four parts:
//
//   pattern   The structural features a nest must have (an enumeration; the matcher has one
//             test per feature and runs the ones the rule lists).
//   guards    Named predicates over the rule's symbols, as expression trees. A guard is a
//             hypothesis of the checks and a premise of the claim: the matcher either
//             evaluates it (when the nest fixes its symbols) or writes it into the contract
//             as a condition the caller checks at run time.
//   checks    The verification conditions and the counterexample searches, as expression
//             trees: hypotheses and the statement to refute. Their meaning is the verifier's
//             translation (tools/rule-verifier/SpecTranslator.cpp), one case per operator.
//   action    What the rule adds to a nest's contract when it applies.
//
// What is not data, and stays in the verifier: how a model of a search is replayed. The
// replay is a plain interpreter of the two nests that does not use Z3; it is an independent
// oracle of a counterexample, not part of what the rule states.
//
//===----------------------------------------------------------------------===//
#ifndef GEMMOPT_REWRITERULESPEC_H
#define GEMMOPT_REWRITERULESPEC_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gemm_rules {

// ---------------------------------------------------------------------------
// Expressions.
// ---------------------------------------------------------------------------

/// The sorts of the rules. `Index` is a bit-vector of the index width a rule is checked at;
/// `Element` is the element type it is checked at (a wrapping 32-bit integer, or IEEE
/// binary32); `Integer` is the mathematical integers.
enum class Sort : uint8_t { Bool, Index, Element, Integer, IndexToIndex, IndexToBool, IndexToElement };

enum class Op : uint8_t {
  // Leaves.
  Constant,       // A free symbol: name, sort.
  Variable,       // Bound by ForAll, AllOf, AnyOf or Fold: name, sort.
  Member,         // name<n>, a free symbol of a family: args[0] is an unrolling Variable.
  Literal,        // value, at an Index, Element or Integer sort.
  True,
  False,
  LeastSigned,    // The least signed value of the index width (Index).
  SearchBound,    // The bound of the search (the verifier's --bound), as an Index.
  IntegerLeast,   // The same value as an Integer; and the greatest.
  IntegerGreatest,
  // Bool.
  Not,
  And,
  Or,
  Implies,
  Ite,
  Equal,
  Distinct,       // Of two terms. The same statement as Not(Equal), and Z3's own `distinct`.
  // Arithmetic, by the sort of the operands: Index wraps, Element is + of the element type
  // (wrapping, or fp.add round-to-nearest-even), Integer is exact.
  Add,
  Subtract,
  Multiply,
  Negate,
  Remainder,      // Index: bvsrem (truncated, the sign of the dividend).
  Quotient,       // Index: bvsdiv.
  // Comparisons. Signed* is < and <= on Integer.
  SignedLess,
  SignedLessEqual,
  UnsignedLess,
  UnsignedLessEqual,
  SignedGreater,  // a > b: the statement b < a, and the term the solver is given for it.
  SignedGreaterEqual,
  // Index: the signed result is representable.
  AddFits,
  SubtractFits,
  MultiplyFits,
  // Element.
  Differs,        // Two results differ: != of integers; of floats, both finite and not fp.eq.
  Finite,         // Of a float: neither NaN nor infinite. Of an integer: true.
  // Arrays and functions.
  Select,
  Store,
  ConstantArray,  // sort, args[0] the value of every cell.
  Apply,          // An uninterpreted function: name, the result's sort.
  // Binders.
  ForAll,         // args: the Variables, then the body.
  AllOf,          // args: Variable, body. The conjunction over Variable = 0 .. count - 1.
  AnyOf,          // The disjunction.
  Fold,           // args: Variable, accumulator Variable, initial, step. count steps.
};

/// How many times a search unrolls: a number of its own, or the bound of the search
/// (the verifier's --bound), which is then at least `atLeast`.
struct Count {
  bool searchBound = false;
  unsigned atLeast = 0; // With searchBound; the number itself otherwise.
  unsigned resolve(unsigned bound) const { return searchBound ? (bound < atLeast ? atLeast : bound) : atLeast; }
};

struct Expr;
using ExprRef = std::shared_ptr<const Expr>;

struct Expr {
  Op op = Op::True;
  Sort sort = Sort::Bool;
  std::string name;
  int64_t value = 0;
  Count count;
  std::vector<ExprRef> args;
};

/// The expression as text, the same for the same tree: what the table's digest is taken of.
std::string print(const ExprRef &expression);

// ---------------------------------------------------------------------------
// A rule.
// ---------------------------------------------------------------------------

enum class Element : uint8_t { Int32, Float32 };
const char *elementName(Element element);

/// A structural feature of a nest. The matcher (RuleFastPathMatcher.cpp) has one test for
/// each; a rule's pattern is the list of the ones it requires.
enum class Feature : uint8_t {
  // Of one subscript of an access and the level it reads (dynamic-bounds).
  SubscriptIsOneLevel,          // The subscript is one level: coefficient 1, constant 0, no parameter.
  LevelAscendsFromZeroByOne,    // That level runs 0, 1, ... below its upper bound.
  LevelUpperIsConstantOrSymbol, // The upper bound is a constant, or one parameter with coefficient 1.
  LevelComparesSigned,          // The level's comparison with its upper bound is the signed one,
  LevelComparesUnsigned,        // or the unsigned one.
  // Of a whole nest (gather).
  ThreeCountedLoops,            // Three perfectly nested loops, each from 0 by 1 to a value of the run.
  UpdateIsMultiplyAccumulate,   // The body is one C[i][j] = C[i][j] + A[i][k] * B[.][j], and nothing else.
  RowOfBThroughTable,           // The row of B is read from a one-dimensional index table at k.
  TableIsReadOnly,              // The nest does not write the table.
  WrittenRootApart,             // C is apart from A, B and the table (a proof or an authorization).
  ElementIsWrappingInt32,       // The element is i32, the operations arith.muli and arith.addi.
};
const char *featureName(Feature feature);

struct Pattern {
  std::string summary;
  std::vector<Feature> features;
};

/// A named condition of a rule, over the rule's symbols.
struct Guard {
  std::string name;  // What --drop names.
  std::string label; // As the verifier prints it.
  ExprRef statement; // The guard itself.
  ExprRef integer;   // The same over the integers, for a check stated there. May be null.
  ExprRef bounded;   // An instance of it over a search's unrolled runs. May be null.
  bool quantified = false;
  /// A condition the rule is written with and its checks do not need (the verifier shows it:
  /// the rule is VERIFIED with the guard dropped). The gate checks the rule without it, so
  /// what the build verifies, and what the fast path may state, has only the other guards as
  /// premises; the matcher does not instantiate it.
  bool optional = false;
};

/// One query. The query is satisfiable when its hypotheses hold and `refute` does.
struct Check {
  enum GuardForm : uint8_t { NoGuards, Statement, Integer, Bounded };

  std::string name;
  /// A proof obligation: UNSAT means the condition holds, and the rule is VERIFIED only when
  /// every obligation is UNSAT. Otherwise a search: its models are counterexamples.
  bool obligation = true;
  GuardForm guards = NoGuards; // Which form of the rule's guards is among the hypotheses.
  bool quantified = false;     // A hypothesis is quantified (the verifier picks the solver by it).
  std::vector<ExprRef> assume;
  ExprRef refute;
  /// Asked only at index widths up to this one; 0: at every width.
  unsigned maxWidth = 0;
  /// Nonempty: a model is a run of the two nests, and this names the interpreter that replays
  /// it. The rule is REFUTED only when a replay shows the difference.
  std::string replay;
  /// A search asks this first with `small` among its hypotheses, as NAME(small), for a
  /// counterexample one can read; then without.
  ExprRef small;
  /// How many members of a family the replay reads (reassoc: the terms x0, x1, ...).
  Count witnesses;
  /// Not asked once a counterexample was found.
  bool skipAfterCounterexample = false;
  /// An abstraction of the next check: a model of it is no counterexample, and UNSAT of it
  /// settles the next check, which is then not asked.
  bool abstractsNext = false;
};

/// What a rule adds to a contract when it applies.
struct Action {
  enum Kind : uint8_t {
    None,              // The rule is checked, and no contract reads it.
    ClaimAccessInBounds, // gemm.dynamic_bounds.in_bounds: the subscript is below its extent.
    GatherThenGemm,    // The nest is a gather of rows of B, then a GEMM with affine views.
  };
  Kind kind = None;
  std::string claim;     // The key of the record the action writes.
  std::string statement; // What the claim says, as the record prints it.
};
const char *actionName(Action::Kind kind);

struct RewriteRule {
  std::string id;        // "gather.pull", "tail-split", "reassoc.pipe2", "dynamic-bounds.signed".
  std::string rule;      // The verifier's --rule.
  std::string form;      // The verifier's --form; empty when the rule has one form.
  std::string original, rewritten; // As the verifier prints them; `rewritten` may be several lines.
  std::string domainNote;          // "index width {width}, ...": printed under the guards.
  Pattern pattern;
  std::vector<Guard> guards;
  std::vector<Check> checks;
  Action action;
  /// The element types the rule is stated for. The verifier can be asked for another one
  /// (--element), as a control: reassoc over fp32 is refuted.
  std::vector<Element> elements;
  /// The index widths --verify-all-rules checks the rule at, and so the widths the fast
  /// path may use it at.
  std::vector<unsigned> widths;
  std::string proofHeading, searchHeading; // "{bound}" is the bound of the search.
  /// The note of a VERIFIED verdict; `verifiedNoteNarrow` at index widths up to
  /// `narrowWidth`, when that is set.
  std::string verifiedNote, verifiedNoteNarrow;
  unsigned narrowWidth = 0;
};

/// The table: every rule, in the order --verify-all-rules checks them. That mode checks each
/// rule without its optional guards, at each of `elements` and `widths`.
const std::vector<RewriteRule> &ruleTable();

/// The rule of an id, or null.
const RewriteRule *findRule(const std::string &id);

/// The canonical text of a rule (its pattern, guards, checks and action), and of the table.
std::string print(const RewriteRule &rule);
/// A digest of the table's canonical text: 16 hexadecimal digits (FNV-1a, 64 bits). Two
/// programs built from the same table compute the same one. It identifies a table; it is
/// not a cryptographic commitment.
std::string tableDigest(const std::vector<RewriteRule> &table);

// ---------------------------------------------------------------------------
// Building expressions (for the table, and for a reader that names a rule's symbols).
// ---------------------------------------------------------------------------
namespace build {

ExprRef constant(const std::string &name, Sort sort);
ExprRef variable(const std::string &name, Sort sort);
ExprRef member(const std::string &family, Sort sort, const ExprRef &unrollingVariable);
ExprRef literal(int64_t value, Sort sort);
ExprRef yes();
ExprRef no();
ExprRef leaf(Op op, Sort sort);
ExprRef node(Op op, Sort sort, std::vector<ExprRef> args);

ExprRef negation(const ExprRef &a);
ExprRef both(std::vector<ExprRef> args);
ExprRef either(std::vector<ExprRef> args);
ExprRef implies(const ExprRef &a, const ExprRef &b);
ExprRef ite(const ExprRef &condition, const ExprRef &then, const ExprRef &otherwise);
ExprRef equal(const ExprRef &a, const ExprRef &b);
ExprRef distinct(const ExprRef &a, const ExprRef &b);

ExprRef add(const ExprRef &a, const ExprRef &b);
ExprRef subtract(const ExprRef &a, const ExprRef &b);
ExprRef multiply(const ExprRef &a, const ExprRef &b);
ExprRef negate(const ExprRef &a);
ExprRef remainder(const ExprRef &a, const ExprRef &b);
ExprRef quotient(const ExprRef &a, const ExprRef &b);

ExprRef slt(const ExprRef &a, const ExprRef &b);
ExprRef sle(const ExprRef &a, const ExprRef &b);
ExprRef ult(const ExprRef &a, const ExprRef &b);
ExprRef ule(const ExprRef &a, const ExprRef &b);
ExprRef sgt(const ExprRef &a, const ExprRef &b);
ExprRef sge(const ExprRef &a, const ExprRef &b);
ExprRef addFits(const ExprRef &a, const ExprRef &b);
ExprRef subtractFits(const ExprRef &a, const ExprRef &b);
ExprRef multiplyFits(const ExprRef &a, const ExprRef &b);

ExprRef differs(const ExprRef &a, const ExprRef &b);
ExprRef finite(const ExprRef &a);

ExprRef select(const ExprRef &array, const ExprRef &index);
ExprRef store(const ExprRef &array, const ExprRef &index, const ExprRef &value);
ExprRef constantArray(Sort sort, const ExprRef &value);
ExprRef apply(const std::string &function, Sort result, std::vector<ExprRef> args);

ExprRef forAll(std::vector<ExprRef> variables, const ExprRef &body);
ExprRef allOf(const ExprRef &variable, Count count, const ExprRef &body);
ExprRef anyOf(const ExprRef &variable, Count count, const ExprRef &body);
ExprRef fold(const ExprRef &variable, const ExprRef &accumulator, Count count, const ExprRef &initial,
             const ExprRef &step);

} // namespace build

} // namespace gemm_rules

#endif // GEMMOPT_REWRITERULESPEC_H
