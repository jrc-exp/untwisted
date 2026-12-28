"""Prime knots through 10 crossings with a symbiont (Section 4).  Needs snappy and database_knotinfo (pip install database_knotinfo).

For every prime knot K with at most 10 crossings whose unknotting number is listed by KnotInfo as an exact value u >= 2, every
crossing of minimal diagrams is changed, and the resulting knots are identified.  For alternating K the standard diagram is used
(all minimal diagrams of a prime alternating knot are related by flypes, which do not change the set of knots obtained, up to mirror
image); for the others, the KnotInfo diagram and minimal diagrams found by random Reidemeister moves.  A knot is identified by its
volume and knot Floer homology; these keys are checked to be distinct for all 249 knots.  Then symbionts are propagated from the
starting knots along crossing changes that lower the unknotting number by one.  As a control, the program reproduces the count of 92
of Brittenham and Hermiller from their starting knots, and their list of knots adjacent to 4_1."""
import re, random, warnings, sys
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')
import snappy, spherogram as sg
from database_knotinfo import link_list

BH = ['3_1', '4_1', '5_1', '7_5', '8_2', '9_10', '7_1']                       # known before this paper
OURS = ['6_2', '7_6', '7_7', '8_11', '8_13', '9_12', '9_14', '10_7', '10_10',   # unknotting number one
        '7_3', '8_3', '9_4', '10_3']                                          # unknotting number two
SHOW = ['9_3', '10_49', '10_142']

def key(L):
    h = L.knot_floer_homology(); v = float(L.exterior().volume())
    return (round(v, 6) if v > .5 else 0, h['total_rank'], h['seifert_genus'], abs(h['tau']), h['fibered'])
def table():
    return {x['name']: (x['unknotting_number'], eval(x['pd_notation'])) for x in link_list() if re.match(r'^\d+_\d+$', x['name']) and x['name'] != '0_1'}
def name_key(a): return a[0], key(sg.Link(a[1]))
def neighbours(a):
    """keys of the knots one crossing change away in the diagrams examined, with one diagram and crossing for each"""
    n, pd = a; random.seed(n); D = [pd]
    if not sg.Link(pd).is_alternating():
        for _ in range(25):
            L = sg.Link(pd); L.backtrack(random.choice((10, 20, 30))); L.simplify('global')
            if len(L.crossings) == len(pd): D.append([list(q) for q in L.PD_code(min_strand_index=1)])
    s = {}
    for P in D:
        for i in range(len(P)):
            q = [list(x) for x in P]; a, b, c, d = q[i]; q[i] = [b, c, d, a]; L = sg.Link(q)
            for _ in range(4):
                L.simplify('global')
                if not L.crossings: break
            if not L.crossings or len(L.deconnect_sum()) > 1: continue
            s.setdefault(key(L), (P, i))
    return n, s

def main():
    K = table(); assert len(K) == 249; srt = lambda S: sorted(S, key=lambda x: tuple(map(int, x.split('_'))))
    u = {n: int(v) for n, (v, _) in K.items() if v.isdigit()}
    with ProcessPoolExecutor(12) as pool:
        T = {k: n for n, k in pool.map(name_key, [(n, pd) for n, (_, pd) in K.items()], chunksize=4)}
        assert len(T) == 249, 'keys are not distinct'
        adj = {n: {T[k]: w for k, w in s.items() if k in T} for n, s in pool.map(neighbours, [(n, K[n][1]) for n in u if u[n] >= 2], chunksize=1)}
    def closure(base):
        S = set(base)
        for v in (2, 3, 4): S |= {n for n in adj if u[n] == v and any(m in S and u.get(m) == v - 1 for m in adj[n])}
        return S
    BH41 = set('8_4 8_12 8_16 9_8 9_15 9_17 9_32 9_40 10_19 10_35 10_36 10_41 10_45 10_86 10_89 10_94 10_105 10_115 10_121 10_140 10_144 10_155 10_158 10_163'.split())
    ok = {n for n in adj if u[n] == 2 and '4_1' in adj[n]} == BH41; print('control: the knots adjacent to 4_1 agree with Brittenham-Hermiller:', ok)
    old = closure(BH); new = closure(BH + OURS); ok &= len(old) == 92
    print('control: from 3_1, 4_1, 5_1, 7_5, 8_2, 9_10, 7_1 alone:', len(old))
    print('with the knots of this paper:', len(new), 'of 249')
    for v in (1, 2, 3, 4):
        A = [n for n in u if u[n] == v]; print('u = %d: %d knots, %d with a symbiont; new here: %s' % (v, len(A), len(set(A) & new), ', '.join(srt((new - old) & set(A)))))
        print('       without:', ', '.join(srt(set(A) - new)) if v > 1 else '%d knots, the first are ' % len(set(A) - new) + ', '.join(srt(set(A) - new)[:4]))
    print('unknotting number not known:', ', '.join(srt(set(K) - set(u))))
    for n in SHOW: print(n, 'to 7_3: change crossing', adj[n]['7_3'][1] + 1, 'of', adj[n]['7_3'][0])
    return ok
if __name__ == '__main__': sys.exit(not main())
