"""The signs of the two twists, checked by surgery in SnapPy, for three members of each family.

First diagrams: only the coefficients (-1/m, 1/m) (files A0, A1, D1, D2) or (1/m, -1/m) (files B, B1, B2, D0) on (t1, t2) give a knot whose
cyclic covers of degrees 2, 3 and 5 have the homology of those of the connected sum in the paper.
Last diagrams: these coefficients leave an unknot (group Z); with coefficients of equal sign the determinant is not 1.
Independent of check_family.py.  Needs snappy.  Not used in any proof."""
import json, os, sys
import snappy
from spherogram import RationalTangle
H = os.path.dirname(os.path.abspath(__file__))
# here m counts the full twists inserted at each circle of the first diagram
FAM = {'A0': (lambda m: [2*m, 1, 1, 1, 2], lambda m: [3, 2*m, 1, 3], (1, -1)),
       'A1': (lambda m: [2*m + 1, 1, 1, 1, 2], lambda m: [3, 2*m, 1, 3], (1, -1)),
       'B': (lambda m: [2*m, 2, 1, 2], lambda m: [4, 2*m, 1, 1, 2], (-1, 1)),
       'B1': (lambda m: [2*m + 3, 2, 1, 2], lambda m: [4, 2*m + 2, 1, 1, 2], (-1, 1)),
       'B2': (lambda m: [2*m + 1, 2, 1, 2], lambda m: [5, 2*m + 1, 1, 1, 1, 2], (-1, 1)),
       'D0': (lambda m: [4, 2*m + 1], lambda m: [3, 2*m, 2, 1, 2], (-1, 1)),
       'D1': (lambda m: [4, 2*m + 2], lambda m: [3, 2*m + 1, 2, 1, 2], (1, -1)),
       'D2': (lambda m: [4, 2*m + 2], lambda m: [3, 2*m + 2, 2, 1, 2], (1, -1))}

def two_bridge(cf):
    p, q = cf[-1], 1
    for a in cf[-2::-1]: p, q = a * p + q, p
    return RationalTangle(p, q).numerator_closure()

def homology(T):
    return [sorted({tuple(c.homology().elementary_divisors()) for c in T.covers(n) if c.cover_info()['type'] == 'cyclic'}) for n in (2, 3, 5)]

def surgery(d, k1, k2):
    """-1/k1 surgery on t1 and -1/k2 surgery on t2"""
    L = snappy.Link([tuple(x) for x in d['pd']]); row = {c: i for i, c in enumerate(L.crossings)}
    at = [{i for i, x in enumerate(d['pd']) if set(x) & set(c)} for c in d['circles']]
    s = [(0, 0)] * 3
    for i, comp in enumerate(L.link_components):
        r = {row[e.crossing] for e in comp}
        if len(comp) == 4 and r in at: s[i] = (-1, (k1, k2)[at.index(r)])
    assert s.count((0, 0)) == 1
    T = snappy.Triangulation(L.exterior()); T.dehn_fill(s); return snappy.Triangulation(T.filled_triangulation())

def main(names=()):
    ok = True
    for nm, (a, b, sign) in FAM.items():
        if names and nm not in names: continue
        S = json.load(open(os.path.join(H, 'moves_%s.json' % nm)))['stages']; first, last = S['I']['diagrams'][0], S['III']['diagrams'][-1]
        for m in (1, 2, 3):
            target = homology(snappy.Triangulation(two_bridge(a(m)).connected_sum(two_bridge(b(m))).exterior()))
            good = [(x, y) for x in (1, -1) for y in (1, -1) if homology(surgery(first, x * m, y * m)) == target]
            G = surgery(last, sign[0] * m, sign[1] * m).fundamental_group(); unknot = G.num_generators() == 1 and G.num_relators() == 0
            det = [homology(surgery(last, x * m, x * m))[0][0] for x in (1, -1)]; knotted = all(d != (0,) for d in det)
            r = good == [sign] and unknot and knotted; ok &= r
            print(nm, 'm = %d' % m, 'signs of k that give the sum:', good, '| last diagram trivial:', unknot, '| with equal signs, H1 of the double cover:', det, 'ok' if r else 'FAILED')
    print('SIGN CHECK PASSED' if ok else 'FAILED'); return ok
if __name__ == '__main__': sys.exit(not main(sys.argv[1:]))
