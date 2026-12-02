"""LACI core computations (mirror of R/05–06): attention graphs with igraph and the
14 FRAGSTATS landscape-level metrics as defined in landscapemetrics (8-neighbour
patches; 4-neighbour adjacencies; edges exclude the landscape boundary)."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]   # repository root
import numpy as np, igraph as ig
from scipy import ndimage

# ----------------------------------------------------------------- graphs ------
def attn_graph(A, k=8):
    A = A[1:, 1:].astype(np.float64).copy(); np.fill_diagonal(A, 0)
    n = A.shape[0]; M = np.zeros_like(A)
    idx = np.argsort(-A, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k); M[rows, idx.ravel()] = A[rows, idx.ravel()]
    W = (M + M.T) / 2; np.fill_diagonal(W, 0)
    iu = np.triu_indices(n, 1); m = W[iu] > 0
    g = ig.Graph(n=n, edges=list(zip(iu[0][m], iu[1][m])), directed=False)
    g.es["weight"] = W[iu][m]
    return g, W

def spectral_gap(W):
    d = W.sum(1); dinv = np.where(d > 0, 1 / np.sqrt(d), 0)
    L = np.eye(len(d)) - dinv[:, None] * W * dinv[None, :]
    return np.sort(np.linalg.eigvalsh(L))[1]

def descriptors(A, k=8):
    g, W = attn_graph(A, k); w = np.array(g.es["weight"]); n = g.vcount()
    com = g.community_fastgreedy(weights=w).as_clustering()
    dist = 1 / w
    eb = np.array(g.edge_betweenness(directed=False, weights=dist)) / (n * (n - 1) / 2)
    return dict(strength_mean=float(np.mean(g.strength(weights=w))),
                link_density=g.density(),
                clustering_w=float(np.nan_to_num(g.transitivity_local_undirected(weights=w, mode="zero")).mean()),
                transitivity=g.transitivity_undirected(),
                assortativity=g.assortativity_degree(directed=False),
                spectral_gap=spectral_gap(W),
                modularity=g.modularity(com.membership, weights=w),
                n_communities=len(com),
                edge_betweenness=float(eb.mean()),
                closeness=float(np.mean(g.closeness(weights=dist, normalized=True))))

# --------------------------------------------------------- landscape metrics --
def _adjacency(c, K):
    """4-neighbour adjacency counts (double counted), internal only."""
    G = np.zeros((K, K))
    for a, b in ((c[:, :-1], c[:, 1:]), (c[:-1, :], c[1:, :])):
        np.add.at(G, (a.ravel(), b.ravel()), 1); np.add.at(G, (b.ravel(), a.ravel()), 1)
    return G

def _ai_max(A):
    n = np.floor(np.sqrt(A)); m = A - n ** 2
    return np.where(m == 0, 2 * n * (n - 1), np.where(m <= n, 2 * n * (n - 1) + 2 * m - 1, 2 * n * (n - 1) + 2 * m - 2))

def landscape_metrics(cls, res=10.0):
    """cls: 2-D int array of classes 0..K-1 (no NA)."""
    K = int(cls.max()) + 1; Z = cls.size; cell_ha = res * res / 1e4
    TA = Z * cell_ha
    areas, perims, pcls = [], [], []
    st8 = np.ones((3, 3), int)
    for k in range(K):
        lab, n = ndimage.label(cls == k, structure=st8)
        if n == 0: continue
        a = np.bincount(lab.ravel())[1:]
        pad = np.pad(lab, 1)
        per = np.zeros(n + 1)
        for sh in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb = np.roll(pad, sh, axis=(0, 1))
            edge = (pad > 0) & (nb != pad)
            np.add.at(per, pad[edge], 1)
        areas += list(a); perims += list(per[1:]); pcls += [k] * n
    areas = np.array(areas, float); perims = np.array(perims, float); pcls = np.array(pcls)
    NP = len(areas)
    P = np.bincount(cls.ravel(), minlength=K) / Z; present = P > 0; m = present.sum()
    G = _adjacency(cls, K)
    E_unlike = (G.sum() - np.trace(G)) / 2                       # unlike adjacencies (single)
    ED = E_unlike * res / TA
    SHDI = -np.sum(P[present] * np.log(P[present]))
    SHEI = SHDI / np.log(m) if m > 1 else 0.0
    gi = G[present][:, present]; Pp = P[present]
    q = Pp[:, None] * gi / gi.sum(1, keepdims=True)
    q = q[q > 0]
    CONTAG = (1 + np.sum(q * np.log(q)) / (2 * np.log(m))) * 100 if m > 1 else np.nan
    e = np.triu(G, 1)[present][:, present]; e = e[e > 0]; E = e.sum()
    IJI = (-np.sum((e / E) * np.log(e / E)) / np.log(0.5 * m * (m - 1))) * 100 if m > 2 else np.nan
    gii = np.diag(G) / 2; Acls = np.bincount(cls.ravel(), minlength=K).astype(float)
    mx = _ai_max(Acls); ok = mx > 0
    AI = np.sum(np.where(ok, gii / np.where(ok, mx, 1), 0) * P) * 100
    COH = (1 - perims.sum() / np.sum(perims * np.sqrt(areas))) / (1 - 1 / np.sqrt(Z)) * 100
    DIV = 1 - np.sum((areas / Z) ** 2)
    MESH = np.sum((areas * cell_ha) ** 2) / TA
    return dict(TA=TA, NP=NP, PD=NP / TA * 100, LPI=areas.max() / Z * 100, ED=ED,
                AREA_MN=np.mean(areas * cell_ha), SHDI=SHDI, SHEI=SHEI, CONTAG=CONTAG,
                IJI=IJI, AI=AI, COHESION=COH, DIVISION=DIV, MESH=MESH)

def z01(x):
    x = np.asarray(x, float); lo, hi = np.nanmin(x), np.nanmax(x)
    return np.zeros_like(x) if hi <= lo else (x - lo) / (hi - lo)


# ------------------------------------------------- compact attention archive --
_ATT = {}
def load_attention(slot, root=None):
    """Rebuild the 197 x 197 mean-attention matrix of a window from the compact
    archive in data/attention/ (20 strongest off-diagonal entries per token row).
    attn_graph/descriptors give identical results for any k <= 20."""
    from pathlib import Path
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    if not _ATT:
        for f in sorted((root / "data/attention").glob("attention_top20_part*.npz")):
            z = np.load(f); sl, ok, ix, va = z["slot"], z["ok"], z["idx"], z["val"]
            for j, s in enumerate(sl):
                if ok[j]: _ATT[int(s)] = (ix[j], va[j])
    idx, val = _ATT[int(slot)]
    A = np.zeros((197, 197)); r = np.repeat(np.arange(196), idx.shape[1])
    A[1 + r, 1 + idx.ravel().astype(int)] = val.ravel()
    return A
