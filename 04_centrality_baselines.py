"""04_centrality_baselines.py -- PDF Project 3, Task 2: Degree / PageRank / Eigenvector / Betweenness.
For each rolling cutoff c (same as script 02), build the HISTORICAL graph of each activity layer from
events in [c-24h, c), compute 4 centralities on candidate users (in-edge direction = being retweeted /
replied to / mentioned), and use each as a ranking score for each future target y_RT / y_RE / y_MT.
Follow layer is static: degree / PageRank / eigenvector computed once (betweenness skipped: 14.9M edges).
Outputs: centrality_out/centrality_metrics.csv (per cutoff x score x target) and printed regime tables.
"""
import os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    import igraph as ig
except ImportError:
    os.system("pip install -q python-igraph"); import igraph as ig

# ---- config ----
RAW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-activity_time.txt"
CLEAN = "audit_out/activity_clean.csv.gz"
FOLLOW_NPZ = "layers_out/layer_follow.npz"      # produced by 03
FOLLOW_RAW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-social_network.edgelist"
OUT = "centrality_out"
HIST_H, HORIZON_H, STEP_H, K = 24, 12, 6, 100
BURST = (76, 96)
SPLIT_TEST = (120, 156)
BETW_CUTOFF = 3          # betweenness counts only shortest paths up to this length (approximation)
RELS = ["RT", "RE", "MT"]
# ----------------
os.makedirs(OUT, exist_ok=True)

if os.path.exists(CLEAN):
    ev = pd.read_csv(CLEAN)
else:
    ev = pd.read_csv(RAW, sep=r"\s+", header=None, names=["actor_id", "target_id", "timestamp", "relation"], on_bad_lines="error")
    ev = ev[ev.relation.isin(RELS)]
ev = ev[ev.actor_id != ev.target_id].sort_values("timestamp").reset_index(drop=True)
t0 = int(ev.timestamp.min()); t1 = int(ev.timestamp.max())
ev["t"] = (ev.timestamp - t0) / 3600.0


def pagerank(A, d=0.85, iters=100, tol=1e-9):
    n = A.shape[0]
    out = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, out, out=np.zeros(n), where=out > 0)
    P = sp.diags(inv) @ A                      # row-stochastic
    x = np.full(n, 1.0 / n)
    for _ in range(iters):
        dangling = x[out == 0].sum()
        xn = d * (P.T @ x + dangling / n) + (1 - d) / n
        if np.abs(xn - x).sum() < tol:
            x = xn; break
        x = xn
    return x


def eigenvector(A, iters=200, tol=1e-9):
    """in-edge eigenvector centrality via shifted power iteration on A^T + I (stable on near-DAGs)."""
    n = A.shape[0]
    x = np.full(n, 1.0 / np.sqrt(n)); AT = A.T.tocsr()
    for _ in range(iters):
        xn = AT @ x + x
        xn /= np.linalg.norm(xn)
        if np.abs(xn - x).sum() < tol:
            x = xn; break
        x = xn
    return x


def betweenness(src, dst, n):
    g = ig.Graph(n=n, edges=list(zip(src.tolist(), dst.tolist())), directed=True)
    return np.array(g.betweenness(directed=True, cutoff=BETW_CUTOFF))


def ndcg_recall(score, truth, k):
    order = np.lexsort((np.arange(len(score)), -score))
    top = order[:k]
    disc = 1.0 / np.log2(np.arange(2, len(top) + 2))
    ideal = np.sort(truth)[::-1][:k]
    ndcg = (truth[top] * disc).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12)
    npos = int((truth > 0).sum()); kk = min(k, npos)
    rec = len(set(np.argsort(-truth, kind="stable")[:kk]) & set(top.tolist())) / kk if kk else np.nan
    return ndcg, rec


# ---- static follow layer (i follows j: edge i->j, in-degree = followers)
follow = {}
if os.path.exists(FOLLOW_NPZ) or os.path.exists(FOLLOW_RAW):
    if os.path.exists(FOLLOW_NPZ):
        z = np.load(FOLLOW_NPZ); fs, fd = z["src"], z["dst"]
    else:
        f = pd.read_csv(FOLLOW_RAW, sep=r"\s+", header=None, names=["s", "d"]); f = f[f.s != f.d].drop_duplicates()
        fs, fd = f.s.values.astype("int64"), f.d.values.astype("int64")
    ids = np.unique(np.concatenate([fs, fd])); n = len(ids)
    s, d = np.searchsorted(ids, fs), np.searchsorted(ids, fd)
    A = sp.csr_matrix((np.ones(len(s)), (s, d)), shape=(n, n))
    t = time.time()
    follow = {"follow_degree": pd.Series(np.asarray(A.sum(axis=0)).ravel(), index=ids),
              "follow_pagerank": pd.Series(pagerank(A), index=ids),
              "follow_eigenvector": pd.Series(eigenvector(A), index=ids)}
    print(f"follow centralities done in {time.time()-t:.0f}s (n={n})")
else:
    print("[follow layer not found: follow_* scores skipped]")

rows = []
for c in range(HIST_H, int((t1 - t0) / 3600) - HORIZON_H + 1, STEP_H):
    tc = time.time()
    h = ev[(ev.t >= c - HIST_H) & (ev.t < c)]
    f = ev[(ev.t >= c) & (ev.t < c + HORIZON_H)]
    el = np.union1d(h.actor_id.values, h.target_id.values); n = len(el)
    scores = {}
    for r in RELS:
        g = h[h.relation == r].groupby(["actor_id", "target_id"]).size().reset_index(name="w")
        s, d = np.searchsorted(el, g.actor_id.values), np.searchsorted(el, g.target_id.values)
        A = sp.csr_matrix((g.w.values.astype(float), (s, d)), shape=(n, n))
        B = A.copy(); B.data[:] = 1.0
        scores[f"{r}_degree"] = np.asarray(B.sum(axis=0)).ravel()           # unique in-neighbours
        scores[f"{r}_strength"] = np.asarray(A.sum(axis=0)).ravel()         # historical count received
        scores[f"{r}_pagerank"] = pagerank(A)
        scores[f"{r}_eigenvector"] = eigenvector(B)
        scores[f"{r}_betweenness"] = betweenness(s, d, n)
    for nm, ser in follow.items():
        scores[nm] = ser.reindex(el, fill_value=0).values
    regime = "pre_burst" if c + HORIZON_H <= BURST[0] else ("burst" if c < BURST[1] else "post_burst")
    split = "test" if SPLIT_TEST[0] <= c <= SPLIT_TEST[1] else "other"
    for tr in RELS:
        fr = f[f.relation == tr]
        truth = fr.groupby("target_id").size().reindex(el, fill_value=0).values.astype(float)
        for nm, sc in scores.items():
            nd, rc = ndcg_recall(sc.astype(float), truth, K)
            rows.append(dict(cutoff_h=c, regime=regime, split=split, score=nm, target=tr, ndcg=nd, recall=rc))
    print(f"cutoff {c:>3}h  n={n:>6}  {time.time()-tc:.0f}s", flush=True)

M = pd.DataFrame(rows); M.to_csv(f"{OUT}/centrality_metrics.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
order = [f"{r}_{m}" for r in RELS for m in ["degree", "strength", "pagerank", "eigenvector", "betweenness"]] + list(follow)
for name, sub in [("ALL cutoffs by regime", M), ("TEST split only", M[M.split == "test"])]:
    p = sub.groupby(["score", "regime", "target"]).ndcg.mean().unstack(["regime", "target"]).reindex(order).round(3)
    print(f"\n== NDCG@{K}: {name} (rows=score, cols=regime/target) ==\n", p.to_string())
best = M.groupby(["regime", "target", "score"]).ndcg.mean().reset_index().sort_values("ndcg", ascending=False).groupby(["regime", "target"]).head(1)
print("\n== best single score per regime/target ==\n", best.sort_values(["regime", "target"]).to_string(index=False))
