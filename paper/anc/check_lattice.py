"""Lattice part (Python standard library only).

1. The continued fractions in the paper, for all parameters below 300: fraction of each two-bridge knot, the even
   string that gives its signature, the positive definite plumbing, and the crossing changes that unknot it.
2. A brute-force check, for small parameters, that the plumbing lattices have no embedding in Z^(rank+4) whose
   orthogonal complement contains two vectors of square 2 with disjoint supports.  This is proved by hand in the paper.
   For C(4,2m) # C(3,r,2,1,2) embeddings are expected exactly when m is a triangular number plus three times a square."""
from fractions import Fraction as F
import sys
INF = 'inf'

def ncf(a):                         # [a1,...,an]^-
    x = F(a[-1])
    for b in a[-2::-1]: x = b - 1 / x
    return x
def pcf(a):                         # [a1,...,an]^+ as a pair (p, q), infinity allowed
    p, q = a[-1], 1
    for b in a[-2::-1]: p, q = b * p + q, p
    return p, q
def sig(a): return sum(1 if ncf(a[i:]) > 0 else -1 for i in range(len(a)))

# name: (range of j, Conway string, p, q with -Sigma(J) = p/q surgery, even string for p/(p-q) or p/(-q), plumbing, signature, changes in each region)
FAM = {
 'C(3,2j,1,3)': (range(1, 300), lambda j: [3, 2*j, 1, 3], lambda j: (24*j+13, 8*j+3), lambda j: [2, 2, 2*j+2, 4], lambda j: [4] + [2]*(2*j-1) + [3, 2, 2], 4, (1, 0, 0, 2)),
 'C(4,2j,1,1,2)': (range(1, 300), lambda j: [4, 2*j, 1, 1, 2], lambda j: (40*j+17, 10*j+3), lambda j: [2, 2, 2, 2*j+2, 2, -2], lambda j: [5] + [2]*(2*j-1) + [3, 3], 4, (2, 0, 0, 0, 1)),
 'C(4,3,2,2j)': (range(1, 300), lambda j: [4, 3, 2, 2*j], lambda j: (60*j+13, 14*j+3), lambda j: [2, 2, 2, 4, -2, 2*j], lambda j: [5, 2, 2, 4] + [2]*(2*j-1), 4, (1, 2, 0, 0)),
 'C(2j+1,4,1,1,1,1,2)': (range(1, 300), lambda j: [2*j+1, 4, 1, 1, 1, 1, 2], lambda j: (120*j+73, 120*j+13), None, lambda j: [2]*(2*j) + [6, 3, 3, 2], 4, None),
 'C(5,2j-1,1,1,1,2)': (range(2, 300), lambda j: [5, 2*j-1, 1, 1, 1, 2], lambda j: (80*j-7, 50*j-5), lambda j: [2, -2, -2, 2*j, 2, 2, 2, 2], lambda j: [2, 3, 3] + [2]*(2*j-2) + [6], 4, (2, 0, 0, 0, 1, 0)),
 'C(3,j,2,1,2)': (range(1, 300), lambda j: [3, j, 2, 1, 2], lambda j: (24*j+17, 8*j+3), lambda j: [2, 2, j+1, -2, 2, 2] if j % 2 else [2, 2, j+2, 2, 2, -2], lambda j: [4] + [2]*(j-1) + [4, 3], 4, (1, 0, 0, 1, 0)),
 'C(4,2j)': (range(1, 300), lambda j: [4, 2*j], lambda j: (8*j+1, 6*j+1), lambda j: [4, -2*j], lambda j: [2, 2, 2, 2*j+1], 0, (2, 0)),
 'C(4,2j+1)': (range(1, 300), lambda j: [4, 2*j+1], lambda j: (8*j+5, 2*j+1), lambda j: [2, 2, 2, 2*j+2], lambda j: [5] + [2]*(2*j), 4, (2, 0)),
 'C(j,1,1,1,2)': (range(1, 300), lambda j: [j, 1, 1, 1, 2], lambda j: (8*j+5, 8), None, lambda j: [j+1, 3, 3], 0, (0, 0, 0, 1, 0)),
}
def even(p, q):
    """even string of p/q or p/(q-p), whichever denominator is even"""
    if q % 2: q -= p
    x = F(p, q); r = []
    while True:
        a = 2 * round(x / 2)
        if abs(x - a) > 1: a += 2 if x > a else -2
        r.append(int(a)); y = a - x
        if y == 0: return r
        x = 1 / y
def changes(cf, total):
    """numbers of changes in the regions (each lowers an entry by 2), of the given total, giving p = 1"""
    from itertools import product
    for c in product(range(total + 1), repeat=len(cf)):
        if sum(c) == total and all(2*x <= a + 2 for x, a in zip(c, cf)) and abs(pcf([a - 2*x for a, x in zip(cf, c)])[0]) == 1: yield c

def embedding(chains):
    """an embedding of the orthogonal sum of linear plumbings in Z^(rank+4), with rho1 = y1-y2 and rho2 = y3-y4 orthogonal to it,
    or None.  The first two coordinates below are the common values on {y1,y2} and {y3,y4}, so they have weight 2."""
    vec = [(x, k, i) for k, ch in enumerate(chains) for i, x in enumerate(ch)]
    seq = sorted(vec, key=lambda v: (v[0] > 2, v[0] if v[0] > 2 else 0, v[1], v[2]))        # vectors of square 2 first
    n = len(seq); M = n; V = []
    def rec(i, used):
        if i == n: return [v[:] for v in V]
        t = seq[i][0]; want = [-1 if x[1] == seq[i][1] and abs(x[2] - seq[i][2]) == 1 else 0 for x in seq[:i]]
        cur = [0] * (M + 2); ends = [[] for _ in cur]     # ends[c]: earlier vectors with last nonzero coordinate c
        for j, v in enumerate(V): ends[max(c for c, z in enumerate(v) if z)].append(j)
        def new(k, rem, mx):                       # unused coordinates: positive, non-increasing
            if rem == 0:
                V.append(cur[:]); r = rec(i + 1, k - 2); V.pop(); return r
            if k == M + 2: return None
            for z in range(mx, 0, -1):
                if z*z <= rem:
                    cur[k] = z; r = new(k + 1, rem - z*z, z); cur[k] = 0
                    if r: return r
        def place(c, rem, acc):
            if c == 2 + used: return new(c, rem, int(rem ** .5)) if acc == want else None
            w = 2 if c < 2 else 1; m = int((rem / w) ** .5)
            for z in range(-m, m + 1):
                a = [x + w*z*v[c] for x, v in zip(acc, V)] if z else acc
                if any(a[j] != want[j] for j in ends[c]): continue
                cur[c] = z; r = place(c + 1, rem - w*z*z, a); cur[c] = 0
                if r: return r
        return place(0, t, [0] * i)
    return rec(0, 0)

if __name__ == '__main__':
    ok = True
    for nm, (R, cf, pq, ev, pl, s, ch) in FAM.items():
        good = True; found = None
        for j in R:
            p, q = pq(j); c = cf(j); P, Q = pcf(c)
            good &= P == p and (Q - q) * (Q + q) * (Q*q - 1) * (Q*q + 1) % p == 0 and any((x - q) % p == 0 or (x*q - 1) % p == 0 for x in (Q, -Q))
            good &= ncf(pl(j)) == F(p, q)
            e = ev(j) if ev else even(p, p - q)
            f = ncf(e); good &= all(x % 2 == 0 for x in e) and f.numerator in (p, -p) and (f.denominator * (1 if f.numerator > 0 else -1) + q) % p == 0 and sig(e) == s
            if ch: good &= abs(pcf([a - 2*x for a, x in zip(c, ch)])[0]) == 1
        if ch is None:
            sets = [set(changes(cf(j), 3)) for j in (1, 2, 3)]; found = sorted(set.intersection(*sets))
            found = [c for c in found if all(abs(pcf([a - 2*x for a, x in zip(cf(j), c)])[0]) == 1 for j in R)]; good &= bool(found)
        print('%-24s' % nm, 'even string', (ev(3) if ev else even(pq(3)[0], pq(3)[0] - pq(3)[1])), 'signature', s, 'changes', ch or found[:3], '| continued fractions ok', good, flush=True); ok &= good
    good = all(pcf([j, 2, 1, 2])[0] == 8*j + 3 and abs(pcf([j, 2, -1, 2])[0]) == 1 for j in range(300)) and pcf([1])[0] == 1
    print('C(j,2,1,2): determinant 8j+3, and one change in the third region gives the unknot', good); ok &= good
    for nm, J in (('C(3,2j,1,3)', 5), ('C(4,2j,1,1,2)', 5), ('C(5,2j-1,1,1,1,2)', 5), ('C(4,3,2,2j)', 5), ('C(2j+1,4,1,1,1,1,2)', 4)):
        r = [j for j in range(FAM[nm][0][0], J + 1) if embedding([FAM[nm][4](j)])]
        exc = {'C(4,2j,1,1,2)': [1], 'C(4,3,2,2j)': [2]}.get(nm, []); ok &= r == exc
        print('%-24s' % nm, 'j = %d..%d: embeddings exist for j in' % (FAM[nm][0][0], J), r, flush=True)
    r = [(n, m) for m in (1, 2) for n in range(1, 6) if embedding([FAM['C(3,2j,1,3)'][4](m), FAM['C(j,1,1,1,2)'][4](n)])]
    print('C(n,1,1,1,2) # C(3,2m,1,3), n = 1..5, m = 1, 2: embeddings exist for', r); ok &= not r
    T = {y * (y + 1) // 2 for y in range(50)}; rep = lambda m: any(m - 3*x*x in T for x in range(50))
    assert not any(rep(m) for m in range(2, 1200, 3))
    r = [(m, k) for m in range(2, 7) for k in (2*m - 1, 2*m) if embedding([FAM['C(4,2j)'][4](m), FAM['C(3,j,2,1,2)'][4](k)])]
    print('C(4,2m) # C(3,r,2,1,2), m = 2..6, r = 2m-1, 2m: embeddings exist for (m, r) in', r); ok &= r == [(m, k) for m in range(2, 7) if rep(m) for k in (2*m - 1, 2*m)]
    print('LATTICE CHECK PASSED' if ok else 'FAILED'); sys.exit(not ok)
