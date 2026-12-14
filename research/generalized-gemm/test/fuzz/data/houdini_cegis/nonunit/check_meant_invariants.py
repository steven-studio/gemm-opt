#!/usr/bin/env python3
"""For the probes of nonunit_probes.mlir whose relation is in no comparison of the program:
is the invariant written beside each (its table) an invariant, and does it kill the stall?
Checked by enumeration at i8, over every parameter and every pair of values at the loop head
(2^24 points), on a model of the loop written here by hand (it is not read from the MLIR):

  init       the invariant holds when the head is first reached, for every parameter in scope
  inductive  from any head state under the invariant and the guard, a step that is not the
             stall gives a state under the invariant
  kills      under the invariant and the guard, the stall's condition is false

The model is held to the exhaustive oracle only by run_nonunit.py's result that every entry
returns; this file says nothing of what the analysis finds.

  python3 check_meant_invariants.py > check_meant_invariants.log
"""
import numpy as np

V = np.arange(-128, 128, dtype=np.int64)
P, A, B = np.meshgrid(V, V, V, indexing="ij")  # parameter, first and second head variable


def w(x):  # wrap to i8, signed
    return ((x + 128) % 256) - 128


def report(name, text, scope, init, inv, guard, stall, steps):
    """scope(P): entries that reach the head; init: (A, B) at the head as functions of P."""
    a0, b0 = init
    ps = V[scope(V)]
    at_init = bool(np.all(inv(ps, a0(ps), b0(ps))))
    live = inv(P, A, B) & guard(P, A, B)
    kills = not bool(np.any(live & stall(P, A, B)))
    go = live & ~stall(P, A, B)
    inductive = True
    for when, step in steps:
        m = go & when(P, A, B)
        a1, b1 = step(P, A, B)
        inductive &= bool(np.all(inv(P[m], a1[m], b1[m])))
    print(f"{name:22s} {text:34s} init={at_init} inductive={inductive} kills_stall={kills} "
          f"points_under_invariant_and_guard={int(live.sum())}")


always = lambda p, a, b: np.ones_like(a, dtype=bool)
n2 = lambda h: w(h + h)
n3 = lambda h: w(h + h + h)
nonneg = lambda h: h >= 0

# The invariants read the parameter as scaled_budget_stall does: n is h + h at i8, and the
# invariant is only claimed for h >= 0 (the entry guard), which is part of it.
for name, text, inv in [
    ("scaled_budget_stall", "a + 2*b == n (mod 256), b >= 0",
     lambda h, a, b: (h >= 0) & (w(a + 2 * b) == n2(h)) & (b >= 0)),
    ("scaled_budget_stall", "a + b == n (mod 256), b >= 0  [unit]",
     lambda h, a, b: (h >= 0) & (w(a + b) == n2(h)) & (b >= 0)),
]:
    report(name, text, nonneg, (lambda h: 0 * h, lambda h: h), inv,
           lambda h, a, b: a < n2(h), lambda h, a, b: b <= 0,
           [(always, lambda h, a, b: (w(a + 2), w(b - 1)))])

report("scaled3_budget_stall", "a + 3*b == n (mod 256), b >= 0", nonneg,
       (lambda h: 0 * h, lambda h: h),
       lambda h, a, b: (h >= 0) & (w(a + 3 * b) == n3(h)) & (b >= 0),
       lambda h, a, b: a < n3(h), lambda h, a, b: b <= 0,
       [(always, lambda h, a, b: (w(a + 3), w(b - 1)))])

half_steps = [(lambda h, a, b: (a & 2) != 0, lambda h, a, b: (w(a + 2), w(b - 1))),
              (lambda h, a, b: (a & 2) == 0, lambda h, a, b: (w(a + 2), b))]
for text, inv in [
    ("a + 2*b >= n (integers), b >= 0", lambda h, a, b: (h >= 0) & (a + 2 * b >= n2(h)) & (b >= 0)),
    ("a + b >= h (integers), b >= 0 [unit]", lambda h, a, b: (h >= 0) & (a + b >= h) & (b >= 0)),
]:
    report("half_budget_stall", text, nonneg, (lambda h: 0 * h, lambda h: h), inv,
           lambda h, a, b: a < n2(h), lambda h, a, b: b <= 0, half_steps)

for text, inv in [
    ("y == 2*x (mod 256)", lambda n, x, y: w(2 * x) == y),
    ("x <= y, 0 <= x  [unit]", lambda n, x, y: (x <= y) & (x >= 0)),
]:
    report("ratio2_gap_stall", text, lambda n: n == n, (lambda n: 0 * n, lambda n: 0 * n), inv,
           lambda n, x, y: x < n, lambda n, x, y: ~(w(y - x) < n),
           [(always, lambda n, x, y: (w(x + 1), w(y + 2)))])
