"""Twisting along the circles in the first diagram of each moves_*.json gives the connected sums stated in the paper.

For each parameter the twists are inserted in the PD code, the diagram is cut along its summing circle, and the two
pieces are compared, as diagrams on the sphere and up to mirror image, with the standard Conway diagrams.  For the pairs
with two circles the program also checks that the twists along t1 and t2 are opposite.  It computes the signatures of the
two pieces, and for A0, A1, D1 and D2 it checks which mirror images occur: definite Goeritz lattices of the same sign
have the ranks of the plumbings in the paper.
Then it proves the same for every parameter: with two crossings inserted at each circle, and these crossings marked, the
isomorphism takes each marked pair to two consecutive crossings of the twist region that is to be lengthened.  The two
marked crossings are joined by exactly two edges, so replacing the pair by a longer row on both sides extends the isomorphism.
Needs spherogram (part of SnapPy) for the standard diagrams only."""
import json, os, sys
from functools import lru_cache
from spherogram import RationalTangle, IntegerTangle, InfinityTangle
import check_moves as M
H = os.path.dirname(os.path.abspath(__file__))

def fill(D, k, n, mark=0):
    """replace the round circle k by |n| half twists of the two strands it surrounds (the sign of n is the handedness);
    the new crossings get the label mark"""
    N, adj, lab = D; tc = [c for c in {p[0] for p in adj} if k in (lab[c, 0], lab[c, 1])]; assert len(tc) == 4
    over = {c: lab[c, 1] == k for c in tc}
    out = [(c, s) for c in tc for s in range(4) if lab[c, s] != k and adj[c, s][0] not in tc]; assert len(out) == 4
    e = out[0]; order = []
    while len(order) < 4:                                   # the four outer ends in cyclic order
        order.append(e); q = adj[e[0], (e[1] + 1) % 4]; assert q[0] in tc; e = next(x for x in out if x[0] == q[0])
    i = next(i for i in range(4) if over[order[i][0]] and over[order[(i + 1) % 4][0]]); order = order[i:] + order[:i]
    assert [over[x[0]] for x in order] == [True, True, False, False]           # the circle is round
    a, b, c, d = [adj[x] for x in order]
    new = {p: q for p, q in adj.items() if p[0] not in tc and q[0] not in tc}; l = {p: v for p, v in lab.items() if p[0] not in tc}
    def join(x, y): new[x] = y; new[y] = x
    left, right = a, b
    for i in range(abs(n)):
        t = ('tw%d' % k, i); s = (0, 1, 2, 3) if n > 0 else (1, 2, 3, 0)
        for r in range(4): l[t, r] = mark
        join(left, (t, s[0])); join(right, (t, s[1])); right, left = (t, s[2]), (t, s[3])
    join(left, d); join(right, c)
    return M.rename((N - 4 + abs(n), new, l))

def split(adj, lab=None):
    """cut along a circle that meets the diagram in two edges; the crossings keep their labels lab"""
    Fs = list(M.faces(adj)); e = lambda p: frozenset((p, adj[p]))
    for i in range(len(Fs)):
        for j in range(i):
            c = {e(p) for p in Fs[i]} & {e(p) for p in Fs[j]}
            if len(c) == 2:
                (x, y), (z, w) = map(tuple, c); S, st = {x[0]}, [x[0]]
                while st:
                    u = st.pop()
                    for s in range(4):
                        if (u, s) in (x, y, z, w): continue
                        v = adj[u, s][0]
                        if v not in S: S.add(v); st.append(v)
                res = []
                for A in (S, {p[0] for p in adj} - S):
                    a2 = {p: q for p, q in adj.items() if p[0] in A and q[0] in A}
                    g = [p for p in (x, y, z, w) if p[0] in A]; a2[g[0]], a2[g[1]] = g[1], g[0]
                    if lab: assert not any(lab[p] and lab[p] == lab[adj[p]] for p in g)       # no marked pair is cut
                    res.append(M.rename((len(A), a2, {p: lab[p] if lab else 0 for p in a2})))
                return res

def mirror(D): f = lambda p: (p[0], (p[1] + 1) % 4); return D[0], {f(p): f(q) for p, q in D[1].items()}, {f(p): v for p, v in D[2].items()}
def behind(D): f = lambda p: (p[0], (1 - p[1]) % 4); return D[0], {f(p): f(q) for p, q in D[1].items()}, {f(p): v for p, v in D[2].items()}

@lru_cache(None)
def standard(cf):
    """codes of the standard diagram of C(cf), of its mirror image, and of both seen from the other side of the sphere"""
    num, den = cf[-1], 1
    for x in cf[-2::-1]: num, den = x * num + den, num
    res = set()
    for t in (RationalTangle(num, den), RationalTangle(den, num)):
        for K in (t.numerator_closure(), t.denominator_closure()):
            if len(K.crossings) == sum(cf) and len(K.link_components) == 1:
                D = M.build([list(c) for c in K.PD_code(min_strand_index=1)], [])
                for E in (D, mirror(D)): res |= M.codes(E) | M.codes(behind(E))
    assert res; return res
def is_diagram(D, cf): return D[0] == sum(cf) and M.code(D[1], D[2], (0, 0)) in standard(tuple(cf))

def goeritz_ranks(D):
    """ranks of the (positive, negative) definite Goeritz lattices of an alternating diagram"""
    n, adj, _ = D; Fs = list(M.faces(adj)); fid = {p: i for i, f in enumerate(Fs) for p in f}; col = {0: 0}; st = [0]
    while st:
        i = st.pop()
        for p in Fs[i]:
            j = fid[adj[p]]
            if j not in col: col[j] = 1 - col[i]; st.append(j)
            assert col[j] != col[i]
    r = {}
    for c in range(n):                                      # the corner between slots s, s+1 lies in the face left of (c, s)
        for s in (0, 1): assert col[fid[c, s]] == col[fid[c, s + 2]]; r.setdefault(1 if s == 0 else -1, set()).add(col[fid[c, s]])
    assert all(len(v) == 1 for v in r.values())             # alternating
    cnt = lambda sg: sum(1 for i in col if col[i] == min(r[sg])) - 1
    return cnt(1), cnt(-1)

def signature(D):
    """signature of the knot with alternating diagram D (positive knots have non-positive signature), by Traczyk's formula
    sigma = s_A - n_+ - 1, where s_A is the number of circles of the A-smoothing and n_+ the number of positive crossings"""
    n, adj, _ = D; enter = {}; p = (0, 0)
    for _ in range(2 * n): enter[p] = 1; p = adj[p[0], (p[1] + 2) % 4]
    assert p == (0, 0) and len(enter) == 2 * n                # one component
    positive = sum(1 for c in range(n) if ((c, 0) in enter) == ((c, 3) in enter))
    return goeritz_ranks(D)[0] - positive

def conway(cf, region, first):
    """the standard diagram of C(cf); crossings number first and first+1 of the given twist region are marked"""
    T = InfinityTangle()
    for i in reversed(range(len(cf))):
        J = IntegerTangle(cf[i])
        for j, c in enumerate(J.crossings): c.label = (i, j)
        T = J + T.invert()
    K = T.numerator_closure(); n, adj, lab = M.build([list(c) for c in K.PD_code(min_strand_index=1)], [])
    marked = {k for k, c in enumerate(K.crossings) if c.label in ((region, first), (region, first + 1))}
    return n, adj, {p: int(p[0] in marked) for p in lab}

def bigon(D):
    """there are two marked crossings, joined by exactly two edges"""
    v = {p[0] for p, k in D[2].items() if k}
    return len(v) == 2 and sum(p[0] in v and q[0] in v for p, q in D[1].items()) == 4

def marked_standard(cf, region):
    res = set()
    for first in range(cf[region] - 1):
        D = conway(cf, region, first); assert bigon(D)
        assert is_diagram((D[0], D[1], {p: 0 for p in D[1]}), cf)              # the same diagram as Spherogram's
        for E in (D, mirror(D)): res |= M.codes(E) | M.codes(behind(E))
    return res

def every_parameter(nm, a, b, regions, D, signs):
    """the marked comparison, with two crossings inserted at each circle"""
    E = D
    for k, s in enumerate(signs, 1): E = fill(E, k, 2 * s, mark=8 + k)
    m = BASE[nm] + 1; P = split(E[1], E[2])
    def match(x, cf, region):
        if region is None: return not any(x[2].values()) and is_diagram(x, cf)
        x = (x[0], x[1], {p: int(v > 0) for p, v in x[2].items()})
        return bigon(x) and x[0] == sum(cf) and M.code(x[1], x[2], (0, 0)) in marked_standard(cf, region)
    return any(match(x, a(m), regions[0]) and match(y, b(m), regions[1]) for x, y in (P, P[::-1]))

FAM = {  # file: (first knot, second knot, ranks of the plumbings bounded by -Sigma) as functions of the parameter m
 'A0': (lambda m: [2*m, 1, 1, 1, 2], lambda m: [3, 2*m, 1, 3], lambda m: (3, 2*m + 3), 1),
 'A1': (lambda m: [2*m + 1, 1, 1, 1, 2], lambda m: [3, 2*m, 1, 3], lambda m: (3, 2*m + 3), 1),
 'B': (lambda m: [2*m, 2, 1, 2], lambda m: [4, 2*m, 1, 1, 2], None, 1),
 'B1': (lambda m: [2*m + 1, 2, 1, 2], lambda m: [4, 2*m, 1, 1, 2], None, 1),
 'B2': (lambda m: [2*m - 1, 2, 1, 2], lambda m: [5, 2*m - 1, 1, 1, 1, 2], None, 2),
 'D0': (lambda m: [4, 2*m + 1], lambda m: [3, 2*m, 2, 1, 2], None, 1),
 'D1': (lambda m: [4, 2*m], lambda m: [3, 2*m - 1, 2, 1, 2], lambda m: (4, 2*m + 1), 2),
 'D2': (lambda m: [4, 2*m], lambda m: [3, 2*m, 2, 1, 2], lambda m: (4, 2*m + 2), 2),
 '6_2': (lambda m: [3, 1, 2], lambda m: [4, 3, 2, 2*m], None, 1),
 '7_6': (lambda m: [2, 2, 1, 2], lambda m: [2*m + 1, 4, 1, 1, 1, 1, 2], None, 1)}

def main(names=()):
    ok = True
    for nm, (a, b, rk, m0) in FAM.items():
        if names and nm not in names: continue
        f = os.path.join(H, 'moves_%s.json' % nm)
        if not os.path.exists(f): print(nm, 'missing'); ok = False; continue
        S = json.load(open(f))['stages']; d = S['I']['diagrams'][0]; D = M.build(d['pd'], d['circles']); two = len(d['circles']) == 2; res = []
        for sg in ((1, -1), (-1, 1)) if two else ((1,), (-1,)):
            good = []
            for m in range(m0, 9):
                extra = 2 * (m - BASE[nm])
                E = D
                for k, s in enumerate(sg, 1): E = fill(E, k, s * extra)
                P = split(E[1]) if M.planar_connected(E[0], E[1]) else None
                g = bool(P) and any(is_diagram(x, a(m)) and is_diagram(y, b(m)) and (rk is None or tuple(goeritz_ranks(z)[0] for z in (x, y)) == rk(m) or tuple(goeritz_ranks(z)[1] for z in (x, y)) == rk(m)) and (signature(x), signature(y)) == SIGMA[nm] for x, y in (P, P[::-1]))
                good.append(g)
            res.append((sg, all(good)))
        r = any(g for _, g in res); print('%-4s the twisted first diagrams are the standard sums, with signatures %s, m = %d..8:' % (nm, SIGMA[nm], m0), r, [s for s, g in res if g]); ok &= r
        r = [every_parameter(nm, a, b, REGION[nm], D, s) for s, g in res if g]; r = bool(r) and all(r); ok &= r
        print('     the marked crossings lie in the twist regions to be lengthened, so this holds for all m:', r)
    print('FAMILY CHECK PASSED' if ok else 'FAILED'); return ok
SIGMA = {'A0': (0, -4), 'A1': (0, -4), 'B': (-2, 4), 'B1': (-2, 4), 'B2': (-2, 4), 'D0': (-4, 4), 'D1': (0, -4), 'D2': (0, -4),
         '6_2': (-2, 4), '7_6': (-2, 4)}             # signatures of the summands in the diagrams
REGION = {'A0': (0, 1), 'A1': (0, 1), 'B': (0, 1), 'B1': (0, 1), 'B2': (0, 1), 'D0': (1, 1), 'D1': (1, 1), 'D2': (1, 1),
          '6_2': (None, 3), '7_6': (None, 0)}   # the twist regions with the circles
BASE = {'A0': 0, 'A1': 0, 'B': 0, 'B1': 1, 'B2': 1, 'D0': 0, 'D1': 1, 'D2': 1, '6_2': 1, '7_6': 0}     # value of the parameter in the first diagram

if __name__ == '__main__': sys.exit(not main(sys.argv[1:]))
