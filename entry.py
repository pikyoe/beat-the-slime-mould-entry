"""Graph-greedy railway designer.

Candidate nodes = peaks + spaced dense population cells.
Candidate edges = Delaunay + kNN + peak-peak.
Start from an approximate Steiner tree joining all peaks (MST over peak
shortest paths in the candidate graph), then greedily add the frontier /
internal edge with the best benefit per km, where benefit is in
km-equivalents: LC*dCoverage + LD*dDetour + LK*dCutOff, with the weights
scaled by (total_pop/5e6)^0.7 so denser/bigger cities (where a real
railway serves more people and is more meshed) get more coverage and
redundancy, and sparser cities stop earlier. Stop when the best edge
buys <= 1 km-equivalent per km, then prune redundant edges.

Only people + peaks from the input are used. Deterministic.
"""
import json, os, sys, math
sys.setrecursionlimit(100000)
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

def P(name, default):
    return float(os.environ.get("EXP_" + name, default))

# ---- parameters (defaults = chosen recipe; env only for tuning sweeps) ----
SPACING   = P("SPACING", 1.0)     # min distance between candidate nodes
MAX_NODES = int(P("MAX_NODES", 900))
KNN       = int(P("KNN", 10))
KNN_MAX   = P("KNN_MAX", 4.0)
PEAK_LINK = P("PEAK_LINK", 22.0)  # peak-peak candidate edges up to this km
T_COV     = P("T_COV", 0.75)      # internal people-near target
T_DET     = P("T_DET", 1.26)      # internal detour target
T_CUT     = P("T_CUT", 0.025)     # internal cut-off target
W_COV     = P("W_COV", 1.0)
W_DET     = P("W_DET", 1.0)
W_CUT     = P("W_CUT", 1.0)
PRUNE     = int(P("PRUNE", 1))
MAX_LEN   = P("MAX_LEN", 1400.0)
MODE      = os.environ.get("EXP_MODE", "lagr")   # "target" | "lagr"
LC        = P("LC", 700.0)   # km-equivalent value of coverage share 1.0
LD        = P("LD", 300.0)    # km-equivalent value of detour 1.0
LK        = P("LK", 350.0)    # km-equivalent value of cut-off share 1.0
STOP      = P("STOP", 1.0)    # add edge while benefit/km > STOP
LC_ALPHA  = P("LC_ALPHA", 0.7)  # LC scales with (total_pop/5e6)^alpha
LD_ALPHA  = P("LD_ALPHA", 0.7)
LK_ALPHA  = P("LK_ALPHA", 0.7)


def candidate_nodes(people, peaks):
    X = np.array(people, float)
    nodes = [tuple(p) for p in peaks]
    # grid hash for spacing checks
    cell = SPACING
    grid = {}
    def far_enough(x, y):
        gx, gy = int(math.floor(x / cell)), int(math.floor(y / cell))
        for i in (gx - 1, gx, gx + 1):
            for j in (gy - 1, gy, gy + 1):
                for (px, py) in grid.get((i, j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < SPACING ** 2:
                        return False
        return True
    def add(x, y):
        nodes.append((x, y))
        grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append((x, y))
    for (x, y) in nodes:
        grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append((x, y))
    order = np.argsort(-X[:, 2], kind="stable")
    for idx in order:
        if len(nodes) >= MAX_NODES:
            break
        x, y = float(X[idx, 0]), float(X[idx, 1])
        if far_enough(x, y):
            add(x, y)
    return np.array(nodes, float), X


def candidate_edges(nodes, n_peaks):
    n = len(nodes)
    edges = set()
    tri = Delaunay(nodes)
    for t in tri.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            edges.add((min(a, b), max(a, b)))
    tree = cKDTree(nodes)
    d, idx = tree.query(nodes, k=min(KNN + 1, n))
    for a in range(n):
        for dist, b in zip(d[a], idx[a]):
            if b != a and dist <= KNN_MAX:
                edges.add((min(a, int(b)), max(a, int(b))))
    # peak-peak straight candidates
    for a in range(n_peaks):
        for b in range(a + 1, n_peaks):
            if math.dist(nodes[a], nodes[b]) <= PEAK_LINK:
                edges.add((a, b))
    E = np.array(sorted(edges), dtype=np.int64)
    W = np.hypot(*(nodes[E[:, 0]] - nodes[E[:, 1]]).T)
    keep = W > 1e-9
    return E[keep], W[keep]


def coverage_incidence(nodes, E, X):
    """Sparse E x cells: cell centre within 1 km of segment."""
    tree = cKDTree(X[:, :2])
    rows, cols = [], []
    for ei, (a, b) in enumerate(E):
        p, q = nodes[a], nodes[b]
        mid = (p + q) / 2
        cand = tree.query_ball_point(mid, math.dist(p, q) / 2 + 1.0)
        if not cand:
            continue
        cand = np.array(cand)
        pts = X[cand, :2]
        v = q - p
        L2 = float(v @ v)
        t = np.clip(((pts - p) @ v) / L2, 0, 1) if L2 > 0 else np.zeros(len(cand))
        proj = p + t[:, None] * v
        ok = cand[np.hypot(*(pts - proj).T) <= 1.0]
        rows.extend([ei] * len(ok)); cols.extend(ok.tolist())
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(E), len(X)))


class Net:
    def __init__(self, nodes, E, W, n_peaks, A, pop):
        self.nodes, self.E, self.W = nodes, E, W
        self.n, self.k = len(nodes), n_peaks
        self.A, self.pop, self.total_pop = A, pop, pop.sum()
        self.sel = np.zeros(len(E), bool)
        self.active = np.zeros(self.n, bool); self.active[:n_peaks] = True
        self.cover_count = np.zeros(len(pop), dtype=np.int32)
        self.length = 0.0
        P = nodes[:n_peaks]
        self.straight = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        iu = np.triu_indices(n_peaks, 1)
        self.iu = iu
        self.inv_straight = np.zeros_like(self.straight)
        self.inv_straight[iu] = 1.0 / self.straight[iu]
        self.inv_straight[(iu[1], iu[0])] = self.inv_straight[iu]
        self.npairs = len(iu[0])

    def add(self, ei):
        self.sel[ei] = True
        a, b = self.E[ei]
        self.active[a] = self.active[b] = True
        self.length += self.W[ei]
        s, e = self.A.indptr[ei], self.A.indptr[ei + 1]
        self.cover_count[self.A.indices[s:e]] += 1

    def remove(self, ei):
        self.sel[ei] = False
        self.length -= self.W[ei]
        s, e = self.A.indptr[ei], self.A.indptr[ei + 1]
        self.cover_count[self.A.indices[s:e]] -= 1

    @property
    def cov(self):
        return float(self.pop[self.cover_count > 0].sum() / self.total_pop)

    def adjacency(self):
        adj = [[] for _ in range(self.n)]
        for ei in np.flatnonzero(self.sel):
            a, b = self.E[ei]
            adj[a].append((int(b), int(ei))); adj[b].append((int(a), int(ei)))
        return adj

    def metrics(self):
        """(detour, cut_share, bridge_info) for current selection."""
        sel = np.flatnonzero(self.sel)
        a, b, w = self.E[sel, 0], self.E[sel, 1], self.W[sel]
        G = csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(self.n, self.n))
        Dp = dijkstra(G, indices=list(range(self.k)))          # k x n
        D = Dp[:, :self.k]
        if not np.isfinite(D).all():
            return math.inf, 1.0, None, Dp
        detour = float((D[self.iu] * self.inv_straight[self.iu]).mean())
        # bridges via iterative DFS lowlink on the active component
        adj = self.adjacency()
        disc = np.full(self.n, -1); low = np.zeros(self.n, dtype=np.int64)
        parent_edge = np.full(self.n, -1); timer = [0]; bridges = set()
        sys.setrecursionlimit(100000)
        def dfs(u):
            disc[u] = low[u] = timer[0]; timer[0] += 1
            for v, ei in adj[u]:
                if ei == parent_edge[u]:
                    continue
                if disc[v] == -1:
                    parent_edge[v] = ei; dfs(v)
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.add(ei)
                else:
                    low[u] = min(low[u], disc[v])
        dfs(0)
        # 2-edge-connected components
        comp = np.full(self.n, -1); nc = 0
        for s in range(self.n):
            if not self.active[s] or comp[s] != -1:
                continue
            stack = [s]; comp[s] = nc
            while stack:
                u = stack.pop()
                for v, ei in adj[u]:
                    if ei not in bridges and comp[v] == -1:
                        comp[v] = nc; stack.append(v)
            nc += 1
        held = np.zeros(nc, dtype=np.int64)
        for p in range(self.k):
            if comp[p] >= 0:
                held[comp[p]] += 1
        # bridge tree
        tree = [[] for _ in range(nc)]
        for ei in bridges:
            u, v = self.E[ei]
            tree[comp[u]].append((comp[v], ei)); tree[comp[v]].append((comp[u], ei))
        root = comp[0]
        parent = np.full(nc, -1); depth = np.zeros(nc, dtype=np.int64)
        order = [root]; parent[root] = root
        for u in order:
            for v, ei in tree[u]:
                if parent[v] == -1:
                    parent[v] = u; depth[v] = depth[u] + 1; order.append(v)
        below = held.copy()
        for u in reversed(order):
            if parent[u] != u:
                below[parent[u]] += below[u]
        total_held = held.sum()
        sep_km_of_edge = {}
        prefix = np.zeros(nc)  # separating bridge km on path root->node
        for u in order:
            for v, ei in tree[u]:
                if parent[v] == u:
                    sep = self.W[ei] if 0 < below[v] < total_held else 0.0
                    sep_km_of_edge[ei] = sep
                    prefix[v] = prefix[u] + sep
        sep_total = float(sum(sep_km_of_edge.values()))
        cut = sep_total / self.length if self.length > 0 else 1.0
        info = dict(comp=comp, parent=parent, depth=depth, prefix=prefix,
                    sep_total=sep_total, bridges=bridges, nc=nc)
        return detour, cut, info, Dp


def path_sep_sums(info, cu, cv):
    """Separating-bridge km on bridge-tree path between comp arrays cu, cv."""
    parent, depth, prefix = info["parent"], info["depth"], info["prefix"]
    a, b = cu.copy(), cv.copy()
    # lift deeper to same depth (vectorised, depth diff bounded by tree height)
    for _ in range(int(depth.max()) + 1):
        da, db = depth[a], depth[b]
        if (da == db).all():
            break
        ma = da > db; mb = db > da
        a = np.where(ma, parent[a], a); b = np.where(mb, parent[b], b)
    for _ in range(int(depth.max()) + 1):
        m = a != b
        if not m.any():
            break
        a = np.where(m, parent[a], a); b = np.where(m, parent[b], b)
    return prefix[cu] + prefix[cv] - 2 * prefix[a]


def initial_tree(net):
    """MST over peak shortest paths in the candidate graph, expanded."""
    E, W, k = net.E, net.W, net.k
    G = csr_matrix((np.r_[W, W], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                   shape=(net.n, net.n))
    D, pred = dijkstra(G, indices=list(range(k)), return_predecessors=True)
    M = minimum_spanning_tree(D[:, :k]).tocoo()
    edge_id = {(int(a), int(b)): i for i, (a, b) in enumerate(E)}
    for a, b in zip(M.row, M.col):
        cur = int(b)
        while cur != int(a) and cur != -9999:
            p = int(pred[a, cur])
            if p == -9999:
                break
            ei = edge_id[(min(p, cur), max(p, cur))]
            if not net.sel[ei]:
                net.add(ei)
            cur = p
    # prune leaf non-peak nodes
    changed = True
    while changed:
        changed = False
        deg = np.zeros(net.n, dtype=np.int64)
        for ei in np.flatnonzero(net.sel):
            deg[net.E[ei, 0]] += 1; deg[net.E[ei, 1]] += 1
        for ei in np.flatnonzero(net.sel):
            a, b = net.E[ei]
            if (deg[a] == 1 and a >= k) or (deg[b] == 1 and b >= k):
                net.remove(int(ei)); changed = True
    # refresh active
    net.active[:] = False; net.active[:k] = True
    for ei in np.flatnonzero(net.sel):
        net.active[net.E[ei, 0]] = net.active[net.E[ei, 1]] = True


def greedy(net):
    E, W = net.E, net.W
    while net.length < MAX_LEN:
        detour, cut, info, Dp = net.metrics()
        cov = net.cov
        cov_def = max(0.0, T_COV - cov)
        det_def = max(0.0, detour - T_DET)
        cut_def = max(0.0, cut - T_CUT)
        if MODE != "lagr" and cov_def <= 0 and det_def <= 0 and cut_def <= 0:
            break
        elig = ~net.sel & (net.active[E[:, 0]] | net.active[E[:, 1]])
        if not elig.any():
            break
        benefit = np.zeros(len(E))
        dcov_all = np.zeros(len(E)); dcut_all = np.zeros(len(E)); ddet_all = np.zeros(len(E))
        if cov_def > 0 or MODE == "lagr":
            uncovered = np.where(net.cover_count == 0, net.pop, 0.0)
            dcov_all = (net.A @ uncovered) / net.total_pop
            if MODE != "lagr":
                benefit += W_COV * np.minimum(dcov_all, cov_def) / cov_def
        internal = elig & net.active[E[:, 0]] & net.active[E[:, 1]]
        if (cut_def > 0 or MODE == "lagr") and internal.any():
            cu = info["comp"][E[internal, 0]]; cv = info["comp"][E[internal, 1]]
            ok = (cu >= 0) & (cv >= 0)
            sep = np.zeros(int(internal.sum()))
            if ok.any():
                sep[ok] = path_sep_sums(info, cu[ok], cv[ok])
            dcut = sep / max(net.length, 1.0)
            dcut_all[internal] = dcut
            if MODE != "lagr":
                benefit[internal] += W_CUT * np.minimum(dcut, cut_def) / cut_def
        if (det_def > 0 or MODE == "lagr") and internal.any():
            idx = np.flatnonzero(internal)
            D = Dp[:, :net.k]
            ddet = np.zeros(len(idx))
            for s in range(0, len(idx), 256):
                chunk = idx[s:s + 256]
                A_ = Dp[:, E[chunk, 0]].T   # chunk x k
                B_ = Dp[:, E[chunk, 1]].T
                w = W[chunk][:, None, None]
                cand = np.minimum(A_[:, :, None] + w + B_[:, None, :],
                                  B_[:, :, None] + w + A_[:, None, :])
                imp = np.maximum(0.0, D[None, :, :] - cand) * net.inv_straight[None, :, :]
                ddet[s:s + 256] = imp[:, net.iu[0], net.iu[1]].sum(axis=1) / net.npairs
            ddet_all[idx] = ddet
            if MODE != "lagr":
                benefit[idx] += W_DET * np.minimum(ddet, det_def) / det_def
        if MODE == "lagr":
            pf = net.total_pop / 5e6
            benefit = (LC * pf ** LC_ALPHA * dcov_all + LD * pf ** LD_ALPHA * ddet_all
                       + LK * pf ** LK_ALPHA * dcut_all)
        score = np.where(elig, benefit / W, -1.0)
        best = int(np.argmax(score))
        if score[best] <= (STOP if MODE == "lagr" else 0):
            break
        net.add(best)


def prune(net):
    """Remove edges that are not needed for (slightly relaxed) targets."""
    cov_floor = T_COV - P("PRUNE_COV_SLACK", 0.004)
    det_ceil = T_DET + P("PRUNE_DET_SLACK", 0.01)
    cut_ceil = T_CUT + P("PRUNE_CUT_SLACK", 0.004)
    if MODE == "lagr":
        cov_floor = net.cov - P("PRUNE_COV_SLACK", 0.004)
    # order: longest first, but re-evaluate each time we remove something
    det0, cut0, _, _ = net.metrics()
    det_ceil = max(det_ceil, det0 + 0.002)
    cut_ceil = max(cut_ceil, cut0 + 0.002)
    for _pass in range(2):
        removed = 0
        order = sorted(np.flatnonzero(net.sel).tolist(), key=lambda ei: -net.W[ei])
        for ei in order:
            if not net.sel[ei]:
                continue
            s, e = net.A.indptr[ei], net.A.indptr[ei + 1]
            cells = net.A.indices[s:e]
            unique_pop = net.pop[cells[net.cover_count[cells] == 1]].sum()
            if net.cov - unique_pop / net.total_pop < cov_floor:
                continue
            net.remove(ei)
            # every remaining selected edge must stay in the peak component,
            # otherwise its length/coverage would not be scored at all
            adj = net.adjacency()
            seen = {0}; stack = [0]
            while stack:
                u = stack.pop()
                for v, _ei in adj[u]:
                    if v not in seen:
                        seen.add(v); stack.append(v)
            connected = all(int(net.E[j, 0]) in seen and int(net.E[j, 1]) in seen
                            for j in np.flatnonzero(net.sel))
            detour, cut, info, _ = net.metrics() if connected else (math.inf, 1.0, None, None)
            if connected and detour <= det_ceil and cut <= cut_ceil:
                removed += 1
            else:
                net.add(ei)
        if not removed:
            break
    # drop now-inactive non-peak nodes from active set
    net.active[:] = False; net.active[:net.k] = True
    for ei in np.flatnonzero(net.sel):
        net.active[net.E[ei, 0]] = net.active[net.E[ei, 1]] = True


def main():
    city = json.load(open(sys.argv[1]))
    peaks = city["peaks"]
    nodes, X = candidate_nodes(city["people"], peaks)
    E, W = candidate_edges(nodes, len(peaks))
    A = coverage_incidence(nodes, E, X)
    net = Net(nodes, E, W, len(peaks), A, X[:, 2])
    initial_tree(net)
    greedy(net)
    if PRUNE:
        prune(net)
    # safety: drop any selected edge outside the peak component (unscored)
    adj = net.adjacency(); seen = {0}; stack = [0]
    while stack:
        u = stack.pop()
        for v, _ei in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    for ei in np.flatnonzero(net.sel):
        if int(net.E[ei, 0]) not in seen or int(net.E[ei, 1]) not in seen:
            net.remove(int(ei))
    # output only used nodes (peaks always kept, exact coords)
    used = sorted(set(range(len(peaks))) |
                  {int(v) for ei in np.flatnonzero(net.sel) for v in net.E[ei]})
    remap = {old: i for i, old in enumerate(used)}
    out_nodes = [nodes[i].tolist() for i in used]
    for i, p in enumerate(peaks):
        out_nodes[remap[i]] = [float(p[0]), float(p[1])]
    links = [[remap[int(net.E[ei, 0])], remap[int(net.E[ei, 1])]]
             for ei in np.flatnonzero(net.sel)]
    json.dump({"nodes": out_nodes, "links": links,
               "peaks": [remap[i] for i in range(len(peaks))]},
              open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
