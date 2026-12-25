"""Greedy pruned mesh. Nodes: peaks + dense cells. Start from a Delaunay mesh, then remove the
longest track first while the network stays within safe limits on coverage, detour and redundancy."""
import json, sys, math
import numpy as np
import networkx as nx
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

COVER, DETOUR = 0.78, 1.35
ORDER = 0
import os
TOP, NIMP = int(os.environ.get('TOP', 6)), int(os.environ.get('NIMP', 150))
SWEEPS = int(os.environ.get('SWEEPS', 2))


def nodes(people, peaks, EXTRA, SPACING):
    X, F = np.array(people, float), np.array(peaks, float)
    for x in X[np.argsort(-X[:, 2], kind="stable")]:
        if len(F) >= len(peaks) + EXTRA:
            break
        if np.hypot(*(F - x[:2]).T).min() > SPACING:
            F = np.vstack([F, x[:2]])
    return F


def build(city, EXTRA, SPACING, IMPROVE=0):
    people, peaks = city["people"], city["peaks"]
    P = np.array(people, float); pop = P[:, 2]; tot = pop.sum()
    X = nodes(people, peaks, EXTRA, SPACING); n = len(X); k = len(peaks)
    E = sorted({(min(a, b), max(a, b)) for t in Delaunay(X).simplices for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))})
    E = np.array(E); L = np.hypot(*(X[E[:, 0]] - X[E[:, 1]]).T)
    pass
    m = len(E)
    tree = cKDTree(P[:, :2])
    cells = []
    for (a, b), l in zip(E, L):
        s = max(2, int(l / 0.25) + 1)
        pts = X[a] + (X[b] - X[a]) * np.linspace(0, 1, s)[:, None]
        hit = set()
        for lst in tree.query_ball_point(pts, 0.98):
            hit.update(lst)
        cells.append(np.fromiter(hit, int, len(hit)))
    cnt = np.zeros(len(P), int)
    for c in cells:
        cnt[c] += 1
    alive = np.ones(m, bool)
    straight = np.hypot(*(X[:k, None, :] - X[None, :k, :]).transpose(2, 0, 1))
    iu = np.triu_indices(k, 1)

    def detour(mask):
        g = csr_matrix((np.r_[L[mask], L[mask]], (np.r_[E[mask, 0], E[mask, 1]], np.r_[E[mask, 1], E[mask, 0]])), shape=(n, n))
        d = dijkstra(g, indices=np.arange(k))[:, :k]
        r = d[iu] / np.maximum(straight[iu], 1e-9)
        return float(np.mean(r)) if np.all(np.isfinite(r)) else 9.0

    def robust(mask):
        G = nx.Graph(); G.add_edges_from(map(tuple, E[mask]))
        if any(q not in G for q in range(k)) or not nx.is_connected(G):
            return False
        G.remove_edges_from(list(nx.bridges(G)))
        comp = nx.node_connected_component(G, 0)
        return all(q in comp for q in range(1, k))

    covered = pop[cnt > 0].sum()
    if covered / tot < COVER:
        pass  # mesh can't reach target; keep all
    for rnd in range(4):
        uniq = np.array([pop[c[cnt[c] == 1]].sum() for c in cells])
        order = np.lexsort((-L, uniq / L)) if ORDER else np.argsort(-L, kind="stable")
        for e in order:
            if not alive[e]:
                continue
            c = cells[e]
            loss = pop[c[cnt[c] == 1]].sum()
            if (covered - loss) / tot < COVER:
                continue
            alive[e] = False
            if detour(alive) > DETOUR or not robust(alive):
                alive[e] = True
                continue
            cnt[c] -= 1; covered -= loss
    def prune_pass(skip):
        nonlocal covered
        for e in np.argsort(-L, kind="stable"):
            if not alive[e] or e == skip:
                continue
            c = cells[e]
            loss = pop[c[cnt[c] == 1]].sum()
            if (covered - loss) / tot < COVER:
                continue
            alive[e] = False
            if detour(alive) > DETOUR or not robust(alive):
                alive[e] = True
                continue
            cnt[c] -= 1; covered -= loss

    if IMPROVE:
        for sweep in range(SWEEPS):
            dead = np.where(~alive)[0]
            gain = np.array([pop[cells[e][cnt[cells[e]] == 0]].sum() for e in dead])
            cand = dead[np.lexsort((L[dead], -gain / L[dead]))][:IMPROVE]
            imp = False
            for e in cand:
                if alive[e]:
                    continue
                sa, sc, scov, slen = alive.copy(), cnt.copy(), covered, L[alive].sum()
                alive[e] = True; cnt[cells[e]] += 1; covered = pop[cnt > 0].sum()
                prune_pass(e)
                if L[alive].sum() < slen - 1e-6 and detour(alive) <= DETOUR and robust(alive):
                    imp = True
                else:
                    alive[:], cnt[:], covered = sa, sc, scov
            if not imp:
                break
    # prune dangling non-peak spurs that are not needed for coverage
    changed = True
    while changed:
        changed = False
        deg = np.bincount(E[alive].ravel(), minlength=n)
        for e in np.where(alive)[0]:
            a, b = E[e]
            if (deg[a] == 1 and a >= k) or (deg[b] == 1 and b >= k):
                c = cells[e]; loss = pop[c[cnt[c] == 1]].sum()
                if (covered - loss) / tot >= COVER:
                    alive[e] = False; cnt[c] -= 1; covered -= loss; changed = True
                    deg = np.bincount(E[alive].ravel(), minlength=n)
    # straighten: a filler node with 2 links becomes 1 straight link, when the limits still hold
    for rnd in range(3):
        did = False
        for x in range(k, n):
            inc = np.where(alive & ((E[:, 0] == x) | (E[:, 1] == x)))[0]
            if len(inc) != 2:
                continue
            a = [int(v) for v in E[inc[0]] if v != x][0]; b = [int(v) for v in E[inc[1]] if v != x][0]
            if a == b:
                continue
            l = math.dist(X[a], X[b]); s = max(2, int(l / 0.25) + 1)
            pts = X[a] + (X[b] - X[a]) * np.linspace(0, 1, s)[:, None]
            hit = set()
            for lst in tree.query_ball_point(pts, 0.98):
                hit.update(lst)
            nc = np.fromiter(hit, int, len(hit))
            c2 = cnt.copy()
            for e in inc:
                c2[cells[e]] -= 1
            c2[nc] += 1
            cov2 = pop[c2 > 0].sum()
            if cov2 / tot < COVER:
                continue
            E2 = np.vstack([E, [min(a, b), max(a, b)]]); L2 = np.r_[L, l]; al2 = np.r_[alive, True]; al2[inc] = False
            E0, L0 = E, L
            E, L = E2, L2
            if detour(al2) > DETOUR or not robust(al2):
                E, L = E0, L0
                continue
            alive = al2; cells.append(nc); cnt = c2; covered = cov2; did = True
        if not did:
            break
    ok = covered / tot >= COVER and detour(alive) <= DETOUR and robust(alive)
    return ok, float(L[alive].sum()), {"nodes": X.tolist(), "links": E[alive].tolist(), "peaks": list(range(k))}


CONFIGS = [(e, s) for e in (50, 70, 90, 110, 130, 150) for s in (1.3, 1.5, 1.7, 1.9, 2.1, 2.3)]


def main(cin, cout):
    city = json.load(open(cin))
    global COVER
    p = np.sort(np.array(city["people"], float)[:, 2])[::-1]
    COVER = max(float(os.environ.get('CMIN', 0.78)), min(0.95, float(p[:500].sum() / p.sum()) - 0.04))  # very concentrated cities (HK-like) have dense real rail
    if float(p[:1000].sum() / p.sum()) < 0.57: COVER = max(COVER, 0.82)  # spread-out megacity (London-like): dense suburban rail
    res = [build(city, e, s) for e, s in CONFIGS]
    top = sorted([i for i in range(len(res)) if res[i][0]], key=lambda i: res[i][1])[:TOP]
    for i in top:
        r = build(city, *CONFIGS[i], IMPROVE=NIMP)
        if r[0] and r[1] < res[i][1]:
            res[i] = r
    good = [r for r in res if r[0]] or res
    json.dump(min(good, key=lambda r: r[1])[2], open(cout, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
