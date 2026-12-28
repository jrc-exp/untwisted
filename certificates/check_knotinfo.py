"""Upper bounds for the unknotting numbers of five 13-crossing knots.

knotinfo_diagrams.json gives, for each knot, a planar diagram code (KnotInfo/SnapPy convention) and the
positions, counted from 1, of the crossings to change. For each knot this program checks that
 (a) the diagram represents the knot: its complement is isometric to that of the KnotInfo diagram
     (a knot is determined up to mirror image by its complement, by Gordon and Luecke);
 (b) after the changes, simplification by Reidemeister moves leaves no crossings, so the result is the unknot.
Needs SnapPy and the package database_knotinfo:  pip install snappy database_knotinfo"""
import json, os
import snappy
from database_knotinfo import link_list

here = os.path.dirname(os.path.abspath(__file__))
table = {k['name']: k for k in link_list()[2:]}
good = True


def codes(text):
    numbers = [int(x) for x in text.replace('[', ' ').replace(']', ' ').replace(',', ' ').replace(';', ' ').split()]
    return [numbers[i:i + 4] for i in range(0, len(numbers), 4)]


def is_same(diagram, name):
    M, N = snappy.Link(diagram).exterior(), snappy.Link(codes(table[name]['pd_notation'])).exterior()
    for _ in range(50):
        try:
            if M.is_isometric_to(N):
                return True
        except RuntimeError:
            pass
        M.randomize(), N.randomize()
    return False


def is_unknot(diagram):
    for _ in range(200):
        L = snappy.Link(diagram)
        L.simplify('global')
        if len(L.crossings) == 0:
            return True
    return False


for name, d in json.load(open(os.path.join(here, 'knotinfo_diagrams.json'))).items():
    pd, change = d['diagram'], d['change']
    # changing a crossing [a, b, c, d]: the over-strand becomes the under-strand
    L = snappy.Link(pd)
    new = [list(c) for c in pd]
    for i in change:
        a, b, c, e = new[i - 1]
        # the new under-strand runs from b to e or from e to b, according to the orientation
        n = 2 * len(pd)
        new[i - 1] = [b, c, e, a] if e == b % n + 1 else [e, a, b, c]
    same, trivial, still = is_same(pd, name), is_unknot(new), is_unknot(pd)
    ok = same and trivial and not still and len(L.link_components) == 1
    good &= ok
    print('%-9s %d crossings, %d changes %s: the diagram is the knot: %s; the result is the unknot: %s   (KnotInfo lists u = %s)'
          % (name, len(pd), len(change), change, same, trivial, table[name]['unknotting_number']))
print('ALL CHECKS PASSED' if good else 'FAILED')
