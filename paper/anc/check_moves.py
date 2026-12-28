"""Checker for the diagram sequences in moves_*.json (Python standard library only).

A diagram is a PD code: one 4-tuple of edge labels per crossing, counterclockwise from an
under-edge.  The edges of the twisting circles t (one circle) or t1, t2 (two circles) are
listed separately; all other edges belong to the knot.

Rule used for every isotopy step: delete from each of the two diagrams an open arc that is
over (resp. under) at every crossing it meets.  If the two remaining plane diagrams, with
their two loose ends and with the names of the components, agree by an orientation-preserving
isomorphism of the sphere, the links are isotopic: the deleted arcs lie above (resp. below)
the same diagram and have the same end points.

End of a sequence.  One circle: the last diagram has two crossings and t is on the same side
of the knot at both, so the link is trivial.  Two circles: in the last diagram t2 is the
blackboard parallel of the simple closed curve t1, so t1 and t2 bound an annulus disjoint
from the knot; and a further sequence ("knot") takes the knot alone to at most 2 crossings.
"""
import glob, json, os, sys

def build(pd, circles):
    where = {}
    for c, x in enumerate(pd):
        assert len(x) == 4
        for s, e in enumerate(x): where.setdefault(e, []).append((c, s))
    assert all(len(v) == 2 for v in where.values())
    adj = {}
    for p, q in where.values(): adj[p], adj[q] = q, p
    lab = {p: 0 for p in adj}
    for k, es in enumerate(circles, 1):
        for e in es:
            for p in where[e]: assert lab[p] == 0; lab[p] = k
    for (c, s), k in lab.items(): assert lab[c, (s + 2) % 4] == k      # labels follow the strands
    return len(pd), adj, lab

def planar_connected(n, adj):
    seen, st = {0}, [0]
    while st:
        c = st.pop()
        for s in range(4):
            d = adj[c, s][0]
            if d not in seen: seen.add(d); st.append(d)
    return len(seen) == n and n - 2 * n + len(list(faces(adj))) == 2

def faces(adj):
    left = set(adj)
    while left:
        F = []; p = next(iter(left))
        while p in left: left.discard(p); F.append(p); c, s = adj[p]; p = (c, (s - 1) % 4)
        yield F

def components(adj):
    left, k = set(adj), 0
    while left:
        k += 1; p = q = next(iter(left))
        while True:
            left.discard(q); r = adj[q]; left.discard(r); q = (r[0], (r[1] + 2) % 4)
            if q == p: break
    return k

def code(adj, lab, start, tips=None):
    """rooted code of a connected plane diagram; tips maps a half-edge to a loose end"""
    num, rot, order, out = {}, {}, [], []
    def meet(p):
        c, s = p
        if c not in num: num[c] = len(num); rot[c] = s - s % 2; order.append(c)   # keeps under/over
        return num[c], (s - rot[c]) % 4, lab[p]
    out.append(meet(start)); i = 0
    while i < len(order):
        c = order[i]; i += 1
        for r in range(4):
            p = (c, (rot[c] + r) % 4)
            out.append(('tip', tips[p], lab[p]) if tips and p in tips else meet(adj[p]))
    return tuple(out)

def codes(D): return {code(D[1], D[2], p) for p in D[1]}
def same(D, E): return D[0] == E[0] and code(D[1], D[2], next(iter(D[1]))) in codes(E)

def cut_codes(n, adj, lab):
    """codes of all (diagram minus an all-over or all-under arc), each with one such arc:
    the half-edge where it enters its first crossing, and the crossings it meets"""
    res = {}
    for A in adj:                               # an arc meeting no crossing: cut one edge
        B = adj[A]; a2 = {q: r for q, r in adj.items() if q not in (A, B)}
        k = code(a2, lab, A, {A: 'start', B: 'end'})
        if len(k) == 1 + 4 * n:
            for o in (0, 1): res[o, lab[A], k] = (A, ())
    for p0 in adj:                              # the arc starts on the edge at p0, enters there
        gone, p = [], p0
        while True:
            c, s = p
            if s % 2 != p0[1] % 2 or c in gone: break
            gone.append(c); last = (c, (s + 2) % 4); p = adj[last]; G = set(gone)
            def out(q):                         # follow a strand through deleted crossings
                for _ in range(4 * n):
                    if q[0] not in G: return q
                    q = adj[q[0], (q[1] + 2) % 4]
                return None
            A, B = out(adj[p0]), out(adj[last])
            if A is None or B is None or A == B: continue
            if any(out((c, s)) is None for c in G for s in range(4)): continue   # no component may disappear
            a2, bad = {}, False
            for q in adj:
                if q[0] in G or q in (A, B): continue
                r = out(adj[q])
                if r is None: bad = True; break
                a2[q] = r
            if bad: continue
            assert all(a2[a2[q]] == q for q in a2)
            k = code(a2, lab, A, {A: 'start', B: 'end'})
            if len(k) != 1 + 4 * (n - len(G)): continue     # remaining diagram not connected
            key = (p0[1] % 2, lab[p0], k)
            if key not in res or len(res[key][1]) > len(gone): res[key] = (p0, tuple(gone))
    return res

def common_arc(D, E):
    """a pair of arcs, one in D and one in E, whose removal gives the same diagram (or None)"""
    x, y = cut_codes(*D), cut_codes(*E)
    c = [(len(x[k][1]) + len(y[k][1]), x[k], y[k]) for k in x.keys() & y.keys()]
    return min(c)[1:] if c else None

def change(pd, i):
    a, b, c, d = pd[i]
    return pd[:i] + [[b, c, d, a]] + pd[i + 1:]

def layered(D):
    n, adj, lab = D
    return n == 2 and all((lab[c, 0] > 0) != (lab[c, 1] > 0) for c in range(n)) and (lab[0, 1] > 0) == (lab[1, 1] > 0)

def forget(D, k):
    """delete component k"""
    n, adj, lab = D; G = {p[0] for p in adj if lab[p] == k}
    def out(q):
        while q[0] in G: q = adj[q[0], (q[1] + 2) % 4]
        return q
    a = {p: out(q) for p, q in adj.items() if p[0] not in G}
    return n - len(G), a, {p: lab[p] for p in a}

def double(D, k, new, side):
    """add a parallel copy, called new, of the simple closed curve k, on its left (side 1) or right (side -1)"""
    n, adj, lab = D; p = p0 = next(q for q in adj if lab[q] == k); ins = {}
    while True:
        if p[0] in ins: return None                          # k crosses itself
        ins[p[0]] = p[1]; p = adj[p[0], (p[1] + 2) % 4]
        if p == p0: break
    side_slot = {c: (s - side) % 4 for c, s in ins.items()}; cp = lambda p: ((p[0], 'copy'), p[1])
    ext = lambda p: cp(p) if side_slot.get(p[0]) == p[1] else p
    a, l = {}, dict(lab)
    def join(x, y): a[x] = y; a[y] = x
    for p, q in adj.items():
        if lab[p] == k: join(p, q); join(cp(p), cp(q)); l[cp(p)] = new
        else: join(ext(p), ext(q))
    for c, s in side_slot.items():
        join((c, s), cp((c, (s + 2) % 4))); l[cp((c, s))] = l[cp((c, (s + 2) % 4))] = lab[c, s]
    return n + len(ins), a, l

def parallel(D):
    for k, new in ((1, 2), (2, 1)):
        for side in (1, -1):
            E = double(forget(D, new), k, new, side)
            if E and planar_connected(E[0], rename(E)[1]) and same(E, D): return True
    return False

def rename(D):
    ids = {c: i for i, c in enumerate(sorted({p[0] for p in D[1]}, key=str))}; f = lambda p: (ids[p[0]], p[1])
    return D[0], {f(p): f(q) for p, q in D[1].items()}, {f(p): v for p, v in D[2].items()}

def main(path):
    J = json.load(open(path)); S = J['stages']; ok = True; nc = len(S['I']['diagrams'][0]['circles']); tot = 0; B = {}
    print(os.path.basename(path), ':', J['name'])
    for name, st in S.items():
        L = B[name] = [build(d['pd'], d['circles']) for d in st['diagrams']]
        comp = 1 if name == 'knot' else 1 + nc
        good = all(planar_connected(n, a) and components(a) == comp for n, a, _ in L)
        steps = [common_arc(x, y) is not None for x, y in zip(L, L[1:])]
        print('  %-4s crossings' % name, [x[0] for x in L], '| diagrams valid', good, '|', len(steps), 'moves ok', all(steps)); ok &= good and all(steps)
    for a, b, cs in J['changes']:
        x = S[a]['diagrams'][-1]; pd = x['pd']
        for c in cs:
            assert not set(pd[c]) & {e for t in x['circles'] for e in t}   # a crossing of the knot with itself
            pd = change(pd, c); tot += 1
        r = same(build(pd, x['circles']), B[b][0]); print('  changing', len(cs), 'crossing(s) of the last diagram of', a, 'gives the first diagram of', b, ':', r); ok &= r
    ok &= tot == 3; D = B['III'][-1]
    if nc == 1: r = layered(D); print('  the last diagram of III is a trivial link:', r)
    else:
        r = parallel(D); print('  the two circles in the last diagram of III are parallel:', r)
        K = rename(forget(forget(D, 1), 2)); r &= same(K, B['knot'][0]) and B['knot'][-1][0] <= 2; print('  the knot in it is trivial:', r)
    ok &= r; print('  PASSED' if ok else '  FAILED'); return ok

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    ok = [main(f) for f in (sys.argv[1:] or sorted(glob.glob(os.path.join(here, 'moves_*.json'))))]
    print('ALL CHECKS PASSED' if all(ok) else 'FAILED'); sys.exit(not all(ok))
