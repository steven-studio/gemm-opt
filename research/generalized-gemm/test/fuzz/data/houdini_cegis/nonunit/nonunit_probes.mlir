// Probes for invariants with a coefficient other than -1, 0 and 1, and a control with a
// unit coefficient beside each kind. Each has the shape of sum_stall
// (test/lit/term_linear_pairs.mlir): a branch that makes no progress (^stall), which no run
// reaches, and which is dead only under a linear invariant of the loop head. What the
// analysis says of them is not written here: it is measured by run_nonunit.py beside this
// file, and so is whether every entry returns (the exhaustive oracle at i8).
//
// In the first group the program compares the scaled quantity itself (j - i with i, y with
// x + x), so the invariant meant is a comparison of a path condition. In the second group no
// comparison of the program names it: the tests are of one variable against a bound.
//
//   function              the invariant meant                        coefficients
//   -- the relation is a comparison the program makes
//   ratio2_eq_stall       j == 2*i                                   2
//   ratio3_eq_stall       k == 3*i                                   3
//   ratio2_le_stall       y <= 2*x (and 0 <= x)                      2
//   ratio1_eq_stall       j == i                   control of ratio2_eq_stall
//   ratio1_le_stall       y <= x (and 0 <= x)      control of ratio2_le_stall
//   -- the relation is in no comparison of the program
//   scaled_budget_stall   a + 2*b == n (b >= 0), n = h + h           2
//   scaled3_budget_stall  a + 3*b == n (b >= 0), n = h + h + h       3
//   half_budget_stall     a + 2*b >= n (b >= 0), n = h + h           2, a bound
//   ratio2_gap_stall      y == 2*x (0 <= x), the test is y - x < n   2
//   unit_budget_stall     a + b == h (b >= 0)      control of the scaled budgets
//   unit_half_budget_stall a + b >= h (b >= 0)     control of half_budget_stall
//   ratio1_gap_stall      y == x (0 <= x)          control of ratio2_gap_stall

// i rises by 1 and j by 2. The stall is taken when j - i != i.
func.func @ratio2_eq_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%i: i8, %j: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %d = arith.subi %j, %i : i8
  %p = arith.cmpi eq, %d, %i : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %i1 = arith.addi %i, %c1 : i8
  %j1 = arith.addi %j, %c2 : i8
  cf.br ^h(%i1, %j1 : i8, i8)
^stall:
  cf.br ^h(%i, %j : i8, i8)
^x:
  return
}

// i rises by 1 and k by 3. The stall is taken when k - i - i != i.
func.func @ratio3_eq_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%i: i8, %k: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %d = arith.subi %k, %i : i8
  %e = arith.subi %d, %i : i8
  %p = arith.cmpi eq, %e, %i : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %i1 = arith.addi %i, %c1 : i8
  %k1 = arith.addi %k, %c3 : i8
  cf.br ^h(%i1, %k1 : i8, i8)
^stall:
  cf.br ^h(%i, %k : i8, i8)
^x:
  return
}

// x rises by 1 below n and below 60; y rises by 2 at an odd x and by 1 at an even one, so
// y - x is not bounded by a constant. The stall is taken when y > x + x.
func.func @ratio2_le_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c60 = arith.constant 60 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%x: i8, %y: i8):
  %g = arith.cmpi slt, %x, %n : i8
  cf.cond_br %g, ^h2, ^x
^h2:
  %g2 = arith.cmpi slt, %x, %c60 : i8
  cf.cond_br %g2, ^body, ^x
^body:
  %t = arith.addi %x, %x : i8
  %p = arith.cmpi sle, %y, %t : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %x1 = arith.addi %x, %c1 : i8
  %low = arith.andi %x, %c1 : i8
  %odd = arith.cmpi ne, %low, %c0 : i8
  cf.cond_br %odd, ^two, ^one
^two:
  %y2 = arith.addi %y, %c2 : i8
  cf.br ^h(%x1, %y2 : i8, i8)
^one:
  %y1 = arith.addi %y, %c1 : i8
  cf.br ^h(%x1, %y1 : i8, i8)
^stall:
  cf.br ^h(%x, %y : i8, i8)
^x:
  return
}

// a rises by 2 to n = h + h and b falls by 1 from h, for h >= 0. The stall is taken when
// b <= 0.
func.func @scaled_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  %n = arith.addi %h, %h : i8
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c2 : i8
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// Control of ratio2_eq_stall: j rises by 1, the stall is taken when j - i != 0.
func.func @ratio1_eq_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%i: i8, %j: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %d = arith.subi %j, %i : i8
  %p = arith.cmpi eq, %d, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %i1 = arith.addi %i, %c1 : i8
  %j1 = arith.addi %j, %c1 : i8
  cf.br ^h(%i1, %j1 : i8, i8)
^stall:
  cf.br ^h(%i, %j : i8, i8)
^x:
  return
}

// Control of ratio2_le_stall: y rises by 1 at an odd x and not at an even one; the stall is
// taken when y > x.
func.func @ratio1_le_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c60 = arith.constant 60 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%x: i8, %y: i8):
  %g = arith.cmpi slt, %x, %n : i8
  cf.cond_br %g, ^h2, ^x
^h2:
  %g2 = arith.cmpi slt, %x, %c60 : i8
  cf.cond_br %g2, ^body, ^x
^body:
  %p = arith.cmpi sle, %y, %x : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %x1 = arith.addi %x, %c1 : i8
  %low = arith.andi %x, %c1 : i8
  %odd = arith.cmpi ne, %low, %c0 : i8
  cf.cond_br %odd, ^two, ^one
^two:
  %y2 = arith.addi %y, %c1 : i8
  cf.br ^h(%x1, %y2 : i8, i8)
^one:
  cf.br ^h(%x1, %y : i8, i8)
^stall:
  cf.br ^h(%x, %y : i8, i8)
^x:
  return
}

// Control of scaled_budget_stall: a rises by 1 to h.
func.func @unit_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %h : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c1 : i8
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// a rises by 3 to n = h + h + h and b falls by 1 from h, for h >= 0. The stall is taken when
// b <= 0.
func.func @scaled3_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  %n2 = arith.addi %h, %h : i8
  %n = arith.addi %n2, %h : i8
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c3 : i8
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// a rises by 2 to n = h + h and b falls by 1 from h only where a & 2 is set, for h >= 0. No
// equality holds; the stall is taken when b <= 0.
func.func @half_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  %n = arith.addi %h, %h : i8
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %a1 = arith.addi %a, %c2 : i8
  %low = arith.andi %a, %c2 : i8
  %odd = arith.cmpi ne, %low, %c0 : i8
  cf.cond_br %odd, ^move, ^keep
^move:
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^keep:
  cf.br ^h(%a1, %b : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// x rises by 1 below n and y by 2. The stall is taken when y - x >= n.
func.func @ratio2_gap_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%x: i8, %y: i8):
  %g = arith.cmpi slt, %x, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %d = arith.subi %y, %x : i8
  %p = arith.cmpi slt, %d, %n : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %x1 = arith.addi %x, %c1 : i8
  %y1 = arith.addi %y, %c2 : i8
  cf.br ^h(%x1, %y1 : i8, i8)
^stall:
  cf.br ^h(%x, %y : i8, i8)
^x:
  return
}

// Control of half_budget_stall: a rises to h.
func.func @unit_half_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %h : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %a1 = arith.addi %a, %c1 : i8
  %low = arith.andi %a, %c1 : i8
  %odd = arith.cmpi ne, %low, %c0 : i8
  cf.cond_br %odd, ^move, ^keep
^move:
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^keep:
  cf.br ^h(%a1, %b : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// Control of ratio2_gap_stall: y rises by 1.
func.func @ratio1_gap_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%x: i8, %y: i8):
  %g = arith.cmpi slt, %x, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %d = arith.subi %y, %x : i8
  %p = arith.cmpi slt, %d, %n : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %x1 = arith.addi %x, %c1 : i8
  %y1 = arith.addi %y, %c1 : i8
  cf.br ^h(%x1, %y1 : i8, i8)
^stall:
  cf.br ^h(%x, %y : i8, i8)
^x:
  return
}
