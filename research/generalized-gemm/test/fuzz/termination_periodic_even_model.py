#!/usr/bin/env python3
"""T2p with an even common step, by exhaustion at small widths (docs/GENERALIZED_GEMM_G2B_P1.md).

The loop is  i = 0; while (i <s n) i += steps[i mod m]  in w wrapping bits, m a power of two.
For the rank that TerminationProposers.cpp's evenStepDistance builds, every state (x, n) with
x <s n, x in a class the invariant allows, is stepped once and the rank compared, unsigned:
what the checker's O5 asks, with no solver. A violation count of 0 is what the checker must
find to accept; any other count is a state it rejects the rank on.

The classes allowed are either all of them ("no invariant") or the classes modulo 8 that the
run from 0 visits when the guard is ignored ("residue invariant": what residueInvariants
proposes and Houdini keeps, since the class after a class is a function of it).

  termination_periodic_even_model.py            the tables below, at 8, 6 and 5 bits
  termination_periodic_even_model.py --check    the same, and exit 1 unless c36 and c5111
                                                are as the document says
"""
import sys


def solve(w, steps):
    """The even solutions: (c, e, o, toCycle, depth, onCycle) per c = 2^e * o, e > 0."""
    M, m = 1 << w, len(steps)
    nxt = lambda r: (r + steps[r]) % m
    cycles, seen = [], set()
    for start in range(m):
        walk, r = [], start
        while r not in seen and r not in walk:
            walk.append(r)
            r = nxt(r)
        if r in walk:
            cycles.append(walk[walk.index(r):])
        seen.update(walk)
    on = {r for cycle in cycles for r in cycle}
    known, base = 0, 0
    for cycle in cycles:
        total, length = sum(steps[r] for r in cycle) % M, len(cycle)
        l = (length & -length).bit_length() - 1
        if total == 0 or total % (1 << l):
            return []
        value = ((total >> l) * pow(length >> l, -1, M)) % (1 << (w - l))
        common = min(known, w - l)
        if base % (1 << common) != value % (1 << common):
            return []
        if w - l > known:
            known, base = w - l, value
    out = []
    for c in ([base] if known == w else [base, base | (M >> 1)]):
        if c == 0 or c % 2:
            continue
        e = (c & -c).bit_length() - 1
        if e + 1 >= w:
            continue
        offset = [0] * m
        for cycle in cycles:
            for k in range(len(cycle) - 1):
                offset[cycle[k + 1]] = (offset[cycle[k]] + c - steps[cycle[k]]) % M
        to_cycle, depth = [0] * m, [0] * m
        for r in range(m):
            q, total, d = r, 0, 0
            while q not in on:
                total, q, d = total + steps[q], nxt(q), d + 1
            to_cycle[r], depth[r] = (total + offset[q]) % M, d
        out.append((c, e, c >> e, to_cycle, depth, on))
    return out


def violations(w, steps, invariant):
    """Per even solution: (c, classes allowed, number of violations, the first few)."""
    M, m = 1 << w, len(steps)
    signed = lambda v: v - M if v >= M // 2 else v
    fine = 1 << min(3, w - 1)
    if invariant:
        allowed, x = set(), 0
        while x % fine not in allowed:
            allowed.add(x % fine)
            x += steps[x % m]
    else:
        allowed = set(range(fine))
    out = []
    for c, e, o, to_cycle, depth, on in solve(w, steps):
        inverse = pow(o, -1, 1 << (w - e))
        y = lambda v: (v + to_cycle[v % m]) % M

        def target(n):
            d = 0
            while not ((n + d) % fine in allowed and (n + d) % m in on):
                d += 1
                if d > fine:
                    return None
            return y(n + d)

        def rank(x, n):
            distance = (target(n) - y(x)) % M
            quotient = ((distance + (1 << e) - 1) % M) >> e
            return ((inverse * quotient) % (1 << (w - e)) + depth[x % m]) % M

        if any(target(n) is None for n in range(fine)):
            continue
        bad = []
        for n in range(M):
            for x in range(M):
                if x % fine in allowed and signed(x) < signed(n):
                    after = (x + steps[x % m]) % M
                    if not rank(after, n) < rank(x, n):
                        bad.append((signed(x), signed(n)))
        out.append((c, sorted(allowed), len(bad), bad[:4]))
    return out


TABLES = [("c36_wrap", [3, 6]), ("c5111_wrap", [5, 1, 1, 1]), ("c3113", [3, 1, 1, 3]),
          ("b2 as classes", [2, 2]), ("c1133", [1, 1, 3, 3]), ("c44", [4, 4])]


def main():
    results = {}
    for w in (8, 6, 5):
        for name, steps in TABLES:
            for invariant in (False, True):
                rows = violations(w, steps, invariant)
                results[(w, name, invariant)] = rows
                for c, allowed, count, first in rows:
                    print(f"i{w} {name} {'residue invariant' if invariant else 'no invariant'}: "
                          f"c={c} classes mod 8 {allowed} violations={count} {first}")
    if "--check" in sys.argv:
        ok = True
        for w in (8, 6, 5):
            ok &= all(count == 0 for _, _, count, _ in results[(w, "c36_wrap", False)])
            ok &= all(count == 0 for _, _, count, _ in results[(w, "c5111_wrap", True)])
            ok &= all(count > 0 for _, _, count, _ in results[(w, "c5111_wrap", False)])
            ok &= bool(results[(w, "c36_wrap", False)]) and bool(results[(w, "c5111_wrap", True)])
        print("check:", "ok" if ok else "FAILED")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
