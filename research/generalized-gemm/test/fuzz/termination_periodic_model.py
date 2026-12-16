#!/usr/bin/env python3
"""T2p (docs/GENERALIZED_GEMM_G2B_P1.md), the general table: x' = x + a[x mod m], m a
power of two, wrapping at width 8. For each table: the cycles of the class map with their
length, step sum and its 2-adic valuation, the odd c that solve L*c = S (mod 2^w) on every
cycle (found by trying every odd c, not by the formula, so that the formula in
solvePeriodic is checked against it), the violations of strict descent of
c^-1 * (y(n) - y(x)) over every state and every n, and the n that diverge from x = 0.

A model in Python, not the project's importer, evaluator or checker. `--catalogue` prints
the truth for the T2p rows of test/lit/Inputs/gen_loops.py at i8 and i4.
"""
import sys
W=8; M=1<<W
def width(w):
    global W,M
    W=w; M=1<<w
def S(v): v&=M-1; return v-M if v>>(W-1) else v
def v2(k):
    k%=M
    return W if k==0 else (k&-k).bit_length()-1
def solve(a,m):
    """offsets d[r] and odd c with d[s(r)]-d[r]+a[r]==c (mod 2^W); list of (c,d)"""
    s=[(r+a[r])%m for r in range(m)]
    # cycles of s
    cyc=[];col=[0]*m
    for r in range(m):
        p=[];x=r
        while col[x]==0: col[x]=1;p.append(x);x=s[x]
        if x in p: cyc.append(p[p.index(x):])
    sols=[]
    for c in range(1,M,2):
        if all((len(C)*c-sum(a[r] for r in C))%M==0 for C in cyc):
            d=[None]*m
            for C in cyc:
                d[C[0]]=0
                for i in range(len(C)-1): d[C[i+1]]=(d[C[i]]+c-a[C[i]])%M
            ch=True
            while ch:
                ch=False
                for r in range(m):
                    if d[r] is None and d[s[r]] is not None: d[r]=(d[s[r]]+a[r]-c)%M; ch=True
            sols.append((c,d))
    return s,cyc,sols
def viol(a,m,c,d,le=False,scope=None):
    ic=pow(c,-1,M); y=lambda x:(x+d[x%m])%M; bad=[]
    for nn in range(-M//2,M//2):
        if scope is not None and nn>scope: continue
        t=(nn+(1 if le else 0))%M; T=y(t)
        g=(lambda x:S(x)<=nn) if le else (lambda x:S(x)<nn)
        for x in range(M):
            x2=(x+a[x%m])%M
            if g(x) and g(x2) and not ic*(T-y(x2))%M < ic*(T-y(x))%M: bad.append((S(x),nn))
    return bad
def diverges(a,m,le=False):
    out=[]
    for nn in range(-M//2,M//2):
        x=0;seen=set()
        while (S(x)<=nn if le else S(x)<nn):
            if x in seen: out.append(nn);break
            seen.add(x);x=(x+a[x%m])%M
    return out
def pos_odd_diverges():
    """c_pos_odd: +7 where i is odd and positive, else +3."""
    out=[]
    for nn in range(-M//2,M//2):
        x=0;seen=set()
        while S(x)<nn:
            if x in seen: out.append(nn);break
            seen.add(x);x=(x+(7 if x%2 and S(x)>0 else 3))%M
    return out
def catalogue():
    rows=(("c_wrap",(3,7),False),("c4_wrap",(3,3,7,7),False),("c_le_wrap",(3,7),True),("c13_wrap",(1,3),False),
          ("c17_wrap",(1,7),False),("c36_wrap",(3,6),False),("c5111_wrap",(5,1,1,1),False))
    for w in (8,4):
        width(w)
        for name,a,le in rows:
            a=tuple(k%M for k in a)
            print(f"i{w} {name}: diverging n = {diverges(a,len(a),le)}; odd c = {[c for c,_ in solve(a,len(a))[2]]}")
        print(f"i{w} c_pos_odd: diverging n = {pos_odd_diverges()}")
def tables():
    for a,m in (((3,7),2),((1,3),2),((3,6),2),((1,1,1,5),4),((1,2,3,6),4),((3,3,7,7),4),((5,1,1,1),4),((1,1,3,3),4),((2,1,3,1),4)):
        s,cyc,sols=solve(a,m)
        cond=[(len(C),sum(a[r] for r in C)%M,v2(sum(a[r] for r in C))) for C in cyc]
        line=f"a={a} m={m} class cycles (L,S,v2 S)={cond} odd-c solutions={len(sols)}"
        if sols:
            vs=[len(viol(a,m,c,d)) for c,d in sols]
            line+=f" c={[c for c,_ in sols]} d(first)={sols[0][1]} O5 violations={vs}"
        print(line, "| diverging n (from 0):", len(diverges(a,m)))
    # sle guard, target y(n+1)
    s,cyc,sols=solve((3,7),2); c,d=sols[0]
    print("sle guard: full scope violations", viol((3,7),2,c,d,le=True)[:5], "count", len(viol((3,7),2,c,d,le=True)),
          "| scope n<=126:", len(viol((3,7),2,c,d,le=True,scope=126)), "| diverging n:", diverges((3,7),2,le=True))

if __name__ == "__main__":
    catalogue() if "--catalogue" in sys.argv else tables()
