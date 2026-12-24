"""Greedy pruned mesh. Nodes: peaks + dense cells. Start from a Delaunay mesh, then remove the
longest track first while the network stays within safe limits on coverage, detour and redundancy."""
import json, sys, math
import numpy as np
import networkx as nx
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

COVER, DETOUR, EXTRA, SPACING = 0.78, 1.35, 120, 1.6


def nodes(people, peaks):
    X, F = np.array(people, float), np.array(peaks, float)
    for x in X[np.argsort(-X[:, 2], kind="stable")]:
        if len(F) >= len(peaks) + EXTRA:
            break
        if np.hypot(*(F - x[:2]).T).min() > SPACING:
            F = np.vstack([F, x[:2]])
    return F


def main(cin, cout):
    city = json.load(open(cin))
    people, peaks = city["people"], city["peaks"]
    P = np.array(people, float); pop = P[:, 2]; tot = pop.sum()
    X = nodes(people, peaks); n = len(X); k = len(peaks)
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
        if any(q not in G for q in range(k)):
            return False
        G.remove_edges_from(list(nx.bridges(G)))
        comp = nx.node_connected_component(G, 0)
        return all(q in comp for q in range(1, k))

    covered = pop[cnt > 0].sum()
    if covered / tot < COVER:
        pass  # mesh can't reach target; keep all
    order = np.argsort(-L, kind="stable")
    for rnd in range(2):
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
    json.dump({"nodes": X.tolist(), "links": E[alive].tolist(), "peaks": list(range(k))}, open(cout, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
