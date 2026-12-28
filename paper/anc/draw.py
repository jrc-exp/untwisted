"""Draw diagrams of moves_*.json as TikZ pictures (needs spherogram).  Every picture is read
back: at each crossing the four drawn directions must be in the counterclockwise order of
the PD code, with the over strand drawn on top.  The strand moved next is shaded orange,
the strand moved last is shaded green; both come from check_moves.common_arc."""
import json, os, sys, random
from concurrent.futures import ProcessPoolExecutor
from check_moves import build, change, common_arc
from check_moves import faces
from check_family import fill, split
from spherogram import Crossing, Link
from spherogram.links.orthogonal import OrthogonalLinkDiagram
H = os.path.dirname(os.path.abspath(__file__)); STYLE = {0: 'knot', 1: 'circ', 2: 'circb'}

def layout(pd, seed):
    rnd = random.Random(seed); idx = list(range(len(pd))); rnd.shuffle(idx)
    cr = {i: Crossing(i) for i in idx}; at = {}
    for i in idx:
        for s, e in enumerate(pd[i]):
            if e in at: j, r = at[e]; cr[i][s] = cr[j][r]
            else: at[e] = (i, s)
    O = OrthogonalLinkDiagram(Link([cr[i] for i in idx]))
    emb = O.orthogonal_rep().basic_grid_embedding()
    return O.link, emb

def part(P, a, b):
    """the part of the polyline P between the fractions a and b of its length"""
    L = [abs(x[0] - y[0]) + abs(x[1] - y[1]) for x, y in zip(P, P[1:])]; tot = sum(L); a *= tot; b *= tot; out = []; s = 0
    at = lambda x, y, l, r: (x[0] + (y[0] - x[0]) * r / l, x[1] + (y[1] - x[1]) * r / l)
    for x, y, l in zip(P, P[1:], L):
        if s <= a < s + l: out.append(at(x, y, l, a - s))
        if a < s + l < b: out.append(y)
        if s < b <= s + l + 1e-9: out.append(at(x, y, l, min(b - s, l))); break
        s += l
    return out

def best_layout(pd, tries):
    best = None
    for seed in range(tries):
        try: L, emb = layout(pd, seed)
        except Exception: continue
        xs = [p[0] for p in emb.values()]; ys = [p[1] for p in emb.values()]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        ln = 0
        for v in emb:
            for s in range(len(v.adjacent)):
                u = v.adjacent[s][0]; ln += abs(emb[u][0] - emb[v][0]) + abs(emb[u][1] - emb[v][1])
        k = (ln + 8 * max(0, h - w), seed)
        if best is None or k < best[0]: best = (k, L, emb)
    return best[2]

def picture(pd, circles, marks=(), size=(3.5, 3.5), tries=60, shade=(), flip=(), emb=None, cap=.4):
    """TikZ code, at most size (in cm) and at most cap cm per unit; the crossings in flip are drawn changed"""
    emb = emb or best_layout(pd, tries)
    pos = {v: emb[v] for v in emb}
    X = [v for v in pos if len(v.adjacent) == 4]; assert len(X) == len(pd)
    def ccw(f):
        r = []
        for v in X:
            d = []
            for s in range(4):
                u = v.adjacent[s][0]; a, b = f(*pos[u]), f(*pos[v])
                d.append(((a[0] > b[0]) - (a[0] < b[0]), (a[1] > b[1]) - (a[1] < b[1])))
            assert all(abs(x) + abs(y) == 1 for x, y in d)
            r.append(all(d[(s + 1) % 4] == (-d[s][1], d[s][0]) for s in range(4)))
        return r
    f = lambda x, y: (x, y)
    if not all(ccw(f)): f = lambda x, y: (-x, y)
    assert all(ccw(f))                                       # orientation of the plane is right
    p = {v: f(*pos[v]) for v in pos}
    x0 = min(x for x, _ in p.values()); y0 = min(y for _, y in p.values())
    p = {v: (x - x0, y - y0) for v, (x, y) in p.items()}
    W, Ht = (max(q[i] for q in p.values()) for i in (0, 1))
    T = {e: k for k, es in enumerate(circles, 1) for e in es}; out = [r'\begin{tikzpicture}[scale=%.3g]' % min(cap, size[0] / W, size[1] / Ht)]
    is_t = lambda v, s: T.get(pd[v.label][s], 0)
    at = {v.label: v for v in X}
    def edge(v, s):                                          # polyline of the edge leaving v at slot s
        P = [p[v]]
        while True:
            v, s = v.adjacent[s]; P.append(p[v])
            if len(v.adjacent) == 4: return P
            s = (s + 1) % 2
    def end(v, s):                                           # other end of that edge
        while True:
            v, s = v.adjacent[s]
            if len(v.adjacent) == 4: return v, s
            s = (s + 1) % 2
    where = {}
    for c, x in enumerate(pd):
        for s, e in enumerate(x): where.setdefault(e, []).append((c, s))
    adj = {a: b for x in where.values() for a, b in (x, x[::-1])}
    def rotation():                                          # Link may turn a crossing by 180 degrees
        for r0 in (0, 2):
            rot = {0: r0}; todo = [0]; ok = True
            while todo and ok:
                c = todo.pop()
                for s in range(4):
                    d, r = adj[c, s]; u, q = end(at[c], (s + rot[c]) % 4); k = (q - r) % 4
                    if u.label != d or k % 2 or rot.setdefault(d, k) != k: ok = False; break
                    if d not in todo and d not in done: todo.append(d)
                done.add(c)
            if ok and len(rot) == len(pd): return rot
            done.clear()
        raise AssertionError('layout does not match the PD code')
    done = set(); rot = rotation()
    for style, ((c, s), gone) in shade:
        s = (s + rot[c]) % 4; E = edge(at[c], s)
        if gone:
            P = part(E, 0, .5)[::-1]; r = (s + 2) % 4
            for i, g in enumerate(gone):
                E = edge(at[g], r); P += part(E, 0, .5)[1:] if i == len(gone) - 1 else E[1:]
                if i < len(gone) - 1:
                    u, q = end(at[g], r); assert u.label == gone[i + 1]; r = (q + 2) % 4
        else: P = part(E, .2, .8)
        out.append(r'\draw[%s] %s;' % (style, ' -- '.join('(%g,%g)' % q for q in P)))
    seen = set()
    for v in X:
        for s in range(4):
            if (v, s) in seen: continue
            path = []; a = (v, s); circ = is_t(v, s)
            while a not in seen:
                seen.add(a); path.append(p[a[0]]); u, r = a[0].adjacent[a[1]]
                seen.add((u, r)); a = (u, (r + len(u.adjacent) // 2) % len(u.adjacent))
            # start in the middle of the first segment so that the closing corner is rounded
            m = ((path[0][0] + path[1][0]) / 2, (path[0][1] + path[1][1]) / 2)
            pts = [m] + path[1:] + [path[0], m]
            keep = [pts[0]] + [q for o, q, n in zip(pts, pts[1:], pts[2:]) if not ((o[0] == q[0] == n[0]) or (o[1] == q[1] == n[1]))] + [pts[-1]]
            out.append(r'\draw[%s] %s;' % (STYLE[circ], ' -- '.join('(%g,%g)' % q for q in keep)))
    for v in X:
        o = 0 if v.label in flip else 1                       # slot of the strand drawn on top
        x, y = p[v]; q = p[v.adjacent[o][0]]; dx, dy = (.3, 0) if q[1] == y else (0, .3)
        c = STYLE[is_t(v, o)]
        out.append(r'\draw[gap] (%g,%g) -- (%g,%g); \draw[%s] (%g,%g) -- (%g,%g);' % (x - dx, y - dy, x + dx, y + dy, c, x - 1.15 * dx, y - 1.15 * dy, x + 1.15 * dx, y + 1.15 * dy))
        if v.label in marks: out.append(r'\draw[chg] (%g,%g) circle (.5);' % (x, y))
    return '\n'.join(out + [r'\end{tikzpicture}'])

def flow(name, out, big=(4.3, 4.6), tries=150, sizes=None):
    """first and last diagram of each stage; the diagram after a change has the layout of the one before"""
    J = json.load(open(os.path.join(H, 'moves_%s.json' % name))); S = J['stages']; k = 1
    def save(x): nonlocal k; open(os.path.join(out, 'flow_%s_%d.tex' % (name, k)), 'w').write(x); k += 1
    d = S['I']['diagrams'][0]; save(picture(d['pd'], d['circles'], (), big, tries))
    for (s, _, m) in J['changes']:
        d = S[s]['diagrams'][-1]; emb = best_layout(d['pd'], tries)
        save(picture(d['pd'], d['circles'], m, big, emb=emb)); save(picture(d['pd'], d['circles'], (), big, emb=emb, flip=m))
    d = S['III']['diagrams'][-1]; save(picture(d['pd'], d['circles'], (), big, tries))

def sheet(name, out, cols=5, per=1, size=(2.85, 2.95), tries=60, stages=('I', 'II', 'III', 'knot')):
    """every diagram of the sequences, one file for each row; the strand moved next is shaded orange, the strand moved last green"""
    J = json.load(open(os.path.join(H, 'moves_%s.json' % name))); ch = {a: c for a, b, c in J['changes']}; args = []
    for s in stages:
        if s not in J['stages']: continue
        D = J['stages'][s]['diagrams']; B = [build(d['pd'], d['circles']) for d in D]; arcs = [common_arc(x, y) for x, y in zip(B, B[1:])]
        for i, d in enumerate(D):
            m = ch.get(s, ()) if i == len(D) - 1 else ()
            sh = ([('prv', arcs[i - 1][1])] if i else []) + ([('nxt', arcs[i][0])] if i < len(arcs) else [])
            if s == 'knot' and i == 0: continue                # drawn as the last diagram of III
            args.append((s, i, (d['pd'], d['circles'], m, size, tries, sh)))
    with ProcessPoolExecutor() as pool: pics = list(pool.map(picture, *zip(*[a[2] for a in args])))
    cells = ['\\cell{%s_{%d}}{%%\n%s}' % ({'knot': 'IV'}.get(s, s), i, p) for (s, i, _), p in zip(args, pics)]
    rows = [' &\n'.join(cells[k:k + cols]) for k in range(0, len(cells), cols)]; n = 0
    for a in range(0, len(rows), per):
        n += 1; open(os.path.join(out, 'all_%s_%d.tex' % (name, n)), 'w').write('\\begin{tabular}{%s}\n' % ('c' * cols) + ' \\\\[5pt]\n'.join(rows[a:a + per]) + '\n\\end{tabular}\n')
    return n

if __name__ == '__main__':
    out = sys.argv[1]
    for name in sys.argv[2:] or ['A0', 'A1', 'B', 'B1', 'B2', 'D0', 'D1', 'D2']:
        if name in ('A0', 'D0'): flow(name, out)                # the two outline figures
        print(name, sheet(name, out))
