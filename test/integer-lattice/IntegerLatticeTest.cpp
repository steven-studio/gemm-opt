//===- IntegerLatticeTest.cpp - The minimal closed loop of IntegerLattice ----===//
//
// One case per public function of GemmOpt/IntegerLattice.h (L1 to L12): an entry
// with an exact result, the loop or boundary the function turns on, and the
// fallback (std::nullopt, never a wrapped value). No gtest in this repository:
// CTest runs the executable (integer-lattice-unit) and reads its exit code.
//
//===----------------------------------------------------------------------===//
#include "GemmOpt/IntegerLattice.h"

#include <cstdio>
#include <limits>

using namespace mlir::gemm_opt::lattice;

namespace {

int failures = 0, checks = 0;
#define CHECK(condition)                                                       \
  do {                                                                         \
    ++checks;                                                                  \
    if (!(condition)) {                                                        \
      ++failures;                                                              \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);     \
    }                                                                          \
  } while (false)

const int64_t kMin = std::numeric_limits<int64_t>::min();
const int64_t kMax = std::numeric_limits<int64_t>::max();

IntMatrix matrix(std::initializer_list<std::initializer_list<int64_t>> rows) {
  IntMatrix out;
  for (const auto &row : rows)
    out.push_back(IntVector(row));
  return out;
}

bool same(const IntVector &a, std::initializer_list<int64_t> b) {
  return a == IntVector(b);
}

bool same(const IntMatrix &a,
          std::initializer_list<std::initializer_list<int64_t>> b) {
  return a == matrix(b);
}

// L1: |v|, and no wrapped value for INT64_MIN.
void testCheckedAbs() {
  CHECK(checkedAbs(-1) == std::optional<int64_t>(1));
  CHECK(checkedAbs(0) == std::optional<int64_t>(0));
  CHECK(checkedAbs(kMax) == std::optional<int64_t>(kMax));
  CHECK(!checkedAbs(kMin));
}

// L2: the signs, gcd(0, 0) = 0, and INT64_MIN.
void testGcd() {
  CHECK(gcd(0, 0) == std::optional<int64_t>(0));
  CHECK(gcd(-4, 6) == std::optional<int64_t>(2));
  CHECK(gcd(0, -5) == std::optional<int64_t>(5));
  CHECK(!gcd(kMin, 1));
  CHECK(!gcd(1, kMin));
}

// L3: the Euclidean reduction re-enters (4, 6 -> 4, 2 -> 2, 0), the kernel is in
// Hermite normal form, and a ragged matrix is no matrix.
void testColumnEchelon() {
  std::optional<ColumnEchelon> wide = columnEchelon(matrix({{4, 6}}), 2);
  CHECK(wide && wide->rank == 1 && same(wide->kernel, {{3, -2}}));
  CHECK(wide && !wide->absDeterminant); // Not square.

  std::optional<ColumnEchelon> identity = columnEchelon(matrix({{1, 0}, {0, 1}}), 2);
  CHECK(identity && identity->rank == 2 && identity->kernel.empty());
  CHECK(identity && identity->absDeterminant == std::optional<int64_t>(1));

  std::optional<ColumnEchelon> singular = columnEchelon(matrix({{1, 2}, {2, 4}}), 2);
  CHECK(singular && singular->rank == 1 && same(singular->kernel, {{2, -1}}));
  CHECK(singular && singular->absDeterminant == std::optional<int64_t>(0));

  std::optional<ColumnEchelon> swapped = columnEchelon(matrix({{0, 3}, {2, 0}}), 2);
  CHECK(swapped && swapped->rank == 2 && swapped->absDeterminant == std::optional<int64_t>(6));

  std::optional<ColumnEchelon> zero = columnEchelon(matrix({{0, 0}}), 2);
  CHECK(zero && zero->rank == 0 && same(zero->kernel, {{1, 0}, {0, 1}}));

  CHECK(!columnEchelon(matrix({{1, 2}, {3}}), 2));
  CHECK(!columnEchelon(matrix({{kMin, 1}}), 2));
}

// L4: divided by the gcd, the first nonzero entry positive; zero stays zero.
void testPrimitive() {
  std::optional<IntVector> v = primitive({0, -4, 6});
  CHECK(v && same(*v, {0, 2, -3}));
  std::optional<IntVector> zero = primitive({0, 0});
  CHECK(zero && same(*zero, {0, 0}));
  CHECK(!primitive({kMin}));
}

// L5: proportional forms have one direction; two independent ones, none.
void testCommonDirection() {
  std::optional<CommonDirection> common =
      commonDirection({IntVector{2, 4}, IntVector{0, 0}, IntVector{-3, -6}});
  CHECK(common && same(common->direction, {1, 2}) && same(common->multipliers, {2, 0, -3}));
  CHECK(!commonDirection({IntVector{1, 0}, IntVector{0, 1}}));
  CHECK(!commonDirection({IntVector{0, 0}, IntVector{0, 0}}));
  CHECK(!commonDirection({IntVector{1, 2}, IntVector{1, 2, 3}}));
  // The leading entries are proportional and the others are not.
  CHECK(!commonDirection({IntVector{1, 2}, IntVector{2, 5}}));
}

// L6: Theorem 3 (S2). The magnitudes, sorted, are 1, n1, n1 n2, ...; a digit of
// extent 1 constrains nothing.
void testMixedRadixExtent() {
  CHECK(mixedRadixExtent({4, -1}, {3, 4}) == std::optional<int64_t>(12));
  CHECK(mixedRadixExtent({1, 4}, {4, 3}) == std::optional<int64_t>(12));
  CHECK(mixedRadixExtent({7}, {1}) == std::optional<int64_t>(1));
  CHECK(mixedRadixExtent({7, 1}, {1, 5}) == std::optional<int64_t>(5));
  CHECK(!mixedRadixExtent({2}, {3}));       // A gap: 0, 2, 4.
  CHECK(!mixedRadixExtent({1, 3}, {4, 3})); // The second digit is not 4.
  CHECK(!mixedRadixExtent({0}, {2}));       // A digit the map ignores.
  CHECK(!mixedRadixExtent({1}, {0}));
  CHECK(!mixedRadixExtent({}, {}));
  CHECK(!mixedRadixExtent({1, 2}, {2}));
  CHECK(!mixedRadixExtent({1, kMax}, {kMax, 2})); // The product does not fit.
}

// L7: rank 2 is injective; a zero vector needs extent 1; in rank 1 the smallest
// collision is (b/g, -a/g), inside the box or not.
void testInjectiveOnBox() {
  std::optional<BoxInjectivity> full = injectiveOnBox({1, 0}, {0, 1}, 2, 2);
  CHECK(full && full->injective());

  using Pair = std::pair<int64_t, int64_t>;
  std::optional<BoxInjectivity> inside = injectiveOnBox({2}, {3}, 4, 3);
  CHECK(inside && inside->collision == std::optional<Pair>(Pair(3, -2)));
  std::optional<BoxInjectivity> atM = injectiveOnBox({2}, {3}, 3, 3); // |dI| = 3 = M.
  CHECK(atM && atM->injective());
  std::optional<BoxInjectivity> atN = injectiveOnBox({2}, {3}, 4, 2); // |dJ| = 2 = N.
  CHECK(atN && atN->injective());

  std::optional<BoxInjectivity> zeroI = injectiveOnBox({0}, {1}, 2, 2);
  CHECK(zeroI && zeroI->collision == std::optional<Pair>(Pair(1, 0)));
  std::optional<BoxInjectivity> zeroJ = injectiveOnBox({1}, {0}, 2, 2);
  CHECK(zeroJ && zeroJ->collision == std::optional<Pair>(Pair(0, 1)));
  std::optional<BoxInjectivity> unit = injectiveOnBox({0}, {1}, 1, 2);
  CHECK(unit && unit->injective());

  CHECK(!injectiveOnBox({1}, {1}, 0, 1));
  CHECK(!injectiveOnBox({1}, {1}, 1, 0));
  CHECK(!injectiveOnBox({1, 0}, {1}, 1, 1));
}

// L8: the sign of a row exchange, and a value that does not fit.
void testDeterminant() {
  CHECK(determinant(matrix({{0, 1}, {1, 0}})) == std::optional<int64_t>(-1));
  CHECK(determinant(matrix({{2, 0}, {0, 3}})) == std::optional<int64_t>(6));
  CHECK(determinant(matrix({{1, 2}, {2, 4}})) == std::optional<int64_t>(0));
  CHECK(determinant(matrix({{-7}})) == std::optional<int64_t>(-7));
  CHECK(determinant(matrix({{0, 0, 1}, {0, 1, 0}, {1, 0, 0}})) == std::optional<int64_t>(-1));
  CHECK(!determinant(matrix({{kMax, 0}, {0, 2}})));
  CHECK(!determinant(matrix({{1, 2}})));
  CHECK(!determinant(matrix({{1, 2}, {3}})));
  CHECK(!determinant(IntMatrix()));
}

// L9: defined for a singular matrix too.
void testAdjugate() {
  std::optional<IntMatrix> singular = adjugate(matrix({{1, 2}, {2, 4}}));
  CHECK(singular && same(*singular, {{4, -2}, {-2, 1}}));
  std::optional<IntMatrix> regular = adjugate(matrix({{1, 2}, {3, 4}}));
  CHECK(regular && same(*regular, {{4, -2}, {-3, 1}}));
  std::optional<IntMatrix> one = adjugate(matrix({{5}}));
  CHECK(one && same(*one, {{1}}));
  CHECK(!adjugate(matrix({{1, 2}})));
}

// L10: only |det| = 1 has an integer inverse.
void testUnimodularInverse() {
  std::optional<IntMatrix> shear = unimodularInverse(matrix({{1, 1}, {0, 1}}));
  CHECK(shear && same(*shear, {{1, -1}, {0, 1}}));
  std::optional<IntMatrix> exchange = unimodularInverse(matrix({{0, 1}, {1, 0}})); // det -1.
  CHECK(exchange && same(*exchange, {{0, 1}, {1, 0}}));
  CHECK(!unimodularInverse(matrix({{2, 0}, {0, 1}})));
  CHECK(!unimodularInverse(matrix({{1, 2}, {2, 4}})));
  CHECK(!unimodularInverse(matrix({{1, 0}})));
}

// L11: reduced, with a positive denominator.
void testRowTimesInverse() {
  std::optional<RationalRow> half = rowTimesInverse({1, 0}, matrix({{2, 0}, {0, 2}}));
  CHECK(half && same(half->numerators, {1, 0}) && half->denominator == 2);
  std::optional<RationalRow> negative = rowTimesInverse({1}, matrix({{-2}}));
  CHECK(negative && same(negative->numerators, {-1}) && negative->denominator == 2);
  std::optional<RationalRow> whole = rowTimesInverse({2, 4}, matrix({{2, 0}, {0, 2}}));
  CHECK(whole && same(whole->numerators, {1, 2}) && whole->denominator == 1);
  CHECK(!rowTimesInverse({1, 0}, matrix({{1, 2}, {2, 4}})));
  CHECK(!rowTimesInverse({1}, matrix({{1, 0}, {0, 1}})));
  CHECK(!rowTimesInverse({1, 0}, matrix({{1, 0}})));
}

// L12: one entry of +1 or -1 in every row and every column.
void testIsSignedPermutation() {
  CHECK(isSignedPermutation(matrix({{0, -1}, {1, 0}})));
  CHECK(isSignedPermutation(matrix({{1}})));
  CHECK(!isSignedPermutation(matrix({{1, 0}, {1, 0}}))); // A column twice.
  CHECK(!isSignedPermutation(matrix({{1, 1}, {0, 1}})));
  CHECK(!isSignedPermutation(matrix({{2, 0}, {0, 1}})));
  CHECK(!isSignedPermutation(matrix({{0, 0}, {0, 1}})));
  CHECK(!isSignedPermutation(matrix({{1, 0}})));
  CHECK(!isSignedPermutation(IntMatrix()));
}

} // namespace

int main() {
  testCheckedAbs();
  testGcd();
  testColumnEchelon();
  testPrimitive();
  testCommonDirection();
  testMixedRadixExtent();
  testInjectiveOnBox();
  testDeterminant();
  testAdjugate();
  testUnimodularInverse();
  testRowTimesInverse();
  testIsSignedPermutation();
  printf("integer-lattice: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
