"""09_lgbm_rank.py -- strong non-graph baseline for the Higgs relation-wise influence forecast.
Purpose: set the bar TR-GAT must beat. Same candidates, targets, cutoffs, protocols and metrics as 08.
Variants (one LightGBM model per target relation RT / RE / MT):
  LGBM-reg base        regression on log1p(target), 21 history features + follow features
  LGBM-rank base       LambdaRank (graded relevance, one query per cutoff), same features
  LGBM-rank rich       LambdaRank + richer features (recency, 6h trend, neighbour/second-order reach, follower reach)
  LGBM-rank rich -fol  same as above without static follow features
Hyper-parameters (num_leaves, number of rounds) are chosen on the 'main' validation cutoffs only (NDCG@100) and then
reused unchanged in pre->burst and burst->post. Test cutoffs are never used for selection.
Outputs: lgbm_out/lgbm_cutoff_metrics.csv (same columns as emerging_out/emerging_cutoff_metrics.csv),
         lgbm_out/lgbm_params.csv, lgbm_out/lgbm_feature_importance.csv
"""
import os, time, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score
try:
    import lightgbm as lgb
except ImportError:
    os.system("pip install -q lightgbm"); import lightgbm as lgb
warnings.filterwarnings("ignore")

# ---- config ----
CLEAN = "audit_out/activity_clean.csv.gz"
TABLE = "forecast_out/forecast_table.csv.gz"
FOLLOW_NPZ = "layers_out/layer_follow.npz"
OUT = "lgbm_out"
RELS, HIST_H, K, K_EXCL = ["RT", "RE", "MT"], 24, 100, 100
QUICK = os.environ.get("QUICK") == "1"
SEEDS = [0] if QUICK else [0, 1, 2]
LEAVES = [15, 63]
MAX_ROUNDS, CHECK_EVERY, LR = (150 if QUICK else 600), 50, 0.05
N_JOBS = int(os.environ.get("NJOBS", "-1"))
# ----------------
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(TABLE)
assert (df.groupby("cutoff_h").user_id.apply(lambda s: bool(np.all(np.diff(s.values) > 0)))).all(), "users must be sorted within cutoff"

# ---- static follow features (identical to 08) ----
z = np.load(FOLLOW_NPZ); fs, fd = z["src"], z["dst"]
ids = np.unique(np.concatenate([fs, fd])); nn_ = len(ids)
A = sp.csr_matrix((np.ones(len(fs), np.float32), (np.searchsorted(ids, fs), np.searchsorted(ids, fd))), shape=(nn_, nn_))
fout = np.asarray(A.sum(axis=1)).ravel(); fin = np.asarray(A.sum(axis=0)).ravel()
inv = np.divide(1.0, fout, out=np.zeros(nn_), where=fout > 0); P = sp.diags(inv) @ A; x = np.full(nn_, 1.0 / nn_)
for _ in range(100):
    xn = 0.85 * (P.T @ x + x[fout == 0].sum() / nn_) + 0.15 / nn_
    if np.abs(xn - x).sum() < 1e-9: x = xn; break
    x = xn
del A, P
fdf = pd.DataFrame({"user_id": ids, "follow_in_degree": fin, "follow_out_degree": fout, "follow_pagerank": x * nn_})
df = df.merge(fdf, on="user_id", how="left").fillna(0)
FOLLOW_COLS = ["follow_in_degree", "follow_out_degree", "follow_pagerank"]

ev = pd.read_csv(CLEAN)
ev = ev[ev.actor_id != ev.target_id]
ev["t"] = (ev.timestamp - ev.timestamp.min()) / 3600.0
hist_cols = [c for r in RELS for c in df.columns if c.startswith(f"{r}_") and not c.startswith("y_")]

# ---- richer features computed from the same history window [c-24, c) ----
RICH = []
for r in RELS:
    RICH += [f"{r}_age_last", f"{r}_recv_12_18h", f"{r}_recv_18_24h", f"{r}_perf_0_6h", f"{r}_trend", f"{r}_share",
             f"{r}_reach_in", f"{r}_reach_out", f"{r}_two_hop", f"{r}_fol_reach_in", f"{r}_fol_reach_mean"]
RICH += ["recv_total", "perf_total", "glob_6h", "glob_24h", "glob_ratio"]
Xr = np.zeros((len(df), len(RICH)), np.float32)
df_idx = {c: np.where(df.cutoff_h.values == c)[0] for c in sorted(df.cutoff_h.unique())}
t0 = time.time()
for c, ix in df_idx.items():
    el = df.user_id.values[ix]; n = len(el)
    h = ev[(ev.t >= c - HIST_H) & (ev.t < c)]
    fol = np.log1p(df.follow_in_degree.values[ix])
    mats, rcv, prf, feats = {}, {}, {}, {}
    for r in RELS:
        hr = h[h.relation == r]
        a = np.searchsorted(el, hr.actor_id.values); b = np.searchsorted(el, hr.target_id.values)
        W = sp.csr_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n)); W.sum_duplicates()
        B = W.copy(); B.data[:] = 1
        mats[r] = B
        rcv[r] = np.asarray(W.sum(axis=0)).ravel(); prf[r] = np.asarray(W.sum(axis=1)).ravel()
        tb = hr.t.values
        age = np.full(n, float(HIST_H)); np.minimum.at(age, b, c - tb)
        feats[(r, "age_last")] = age
        feats[(r, "recv_12_18h")] = np.bincount(b[(tb >= c - 18) & (tb < c - 12)], minlength=n)
        feats[(r, "recv_18_24h")] = np.bincount(b[(tb < c - 18)], minlength=n)
        feats[(r, "perf_0_6h")] = np.bincount(a[(tb >= c - 6)], minlength=n)
    rtot = sum(rcv.values()); ptot = sum(prf.values()); lr_ = np.log1p(rtot)
    for r in RELS:
        B = mats[r]; ua = np.asarray(B.sum(axis=0)).ravel(); colsum_out = np.asarray(B.sum(axis=1)).ravel()
        r6 = df[f"{r}_recv_0_6h"].values[ix]; r12 = df[f"{r}_recv_6_12h"].values[ix]
        feats[(r, "trend")] = np.log1p(r6) - np.log1p(r12)
        feats[(r, "share")] = rcv[r] / (rtot + 1.0)
        feats[(r, "reach_in")] = B.T @ lr_                       # quality of the users who engaged with u
        feats[(r, "reach_out")] = B @ lr_                        # hubs that u itself engaged with
        feats[(r, "two_hop")] = B.T @ ua                         # engagers' own distinct engagers (2nd-order cascade)
        fr = B.T @ fol
        feats[(r, "fol_reach_in")] = fr; feats[(r, "fol_reach_mean")] = fr / np.maximum(ua, 1)
    M = np.zeros((n, len(RICH)), np.float32)
    for j, name in enumerate(RICH):
        for r in RELS:
            if name.startswith(r + "_"):
                M[:, j] = feats[(r, name[len(r) + 1:])]
    n6, n24 = int((h.t >= c - 6).sum()), len(h)
    M[:, RICH.index("recv_total")] = rtot; M[:, RICH.index("perf_total")] = ptot
    M[:, RICH.index("glob_6h")] = np.log1p(n6); M[:, RICH.index("glob_24h")] = np.log1p(n24); M[:, RICH.index("glob_ratio")] = n6 / max(n24, 1)
    Xr[ix] = M
print(f"rich features built in {time.time()-t0:.0f}s: {len(hist_cols)} history + {len(FOLLOW_COLS)} follow + {len(RICH)} new", flush=True)

FEATS = {"base": hist_cols + FOLLOW_COLS, "rich": hist_cols + FOLLOW_COLS + RICH, "rich_nofol": hist_cols + RICH}
X = {"base": df[FEATS["base"]].values.astype(np.float32)}
X["rich"] = np.hstack([df[hist_cols + FOLLOW_COLS].values.astype(np.float32), Xr])
X["rich_nofol"] = np.hstack([df[hist_cols].values.astype(np.float32), Xr])
VARIANTS = {"LGBM-reg base": ("reg", "base"), "LGBM-rank base": ("rank", "base"),
            "LGBM-rank rich": ("rank", "rich"), "LGBM-rank rich -fol": ("rank", "rich_nofol")}
if QUICK:
    df_idx = {c: v for c, v in df_idx.items() if c <= 78 or c >= 120}
cut = {s: sorted(c for c in df_idx if df.split.values[df_idx[c][0]] == s) for s in ["train", "val", "test"]}
hours = lambda a, b: [c for c in df_idx if a <= c <= b]
PROTOCOLS = {"main": dict(train=cut["train"], test=cut["test"]),
             "pre->burst": dict(train=hours(24, 54), test=hours(66, 90)),
             "burst->post": dict(train=hours(66, 84), test=hours(96, 150))}
if QUICK:
    PROTOCOLS = {"main": dict(train=[c for c in df_idx if c <= 78], test=[c for c in df_idx if c >= 132])}
    cut["val"] = [c for c in df_idx if 120 <= c <= 126]


def ndcg_recall(score, truth, k):
    order = np.lexsort((np.arange(len(score)), -score)); top = order[:k]
    disc = 1.0 / np.log2(np.arange(2, len(top) + 2)); ideal = np.sort(truth)[::-1][:k]
    ndcg = (truth[top] * disc).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12)
    kk = min(k, int((truth > 0).sum()))
    rec = len(set(np.argsort(-truth, kind="stable")[:kk]) & set(top.tolist())) / kk if kk else np.nan
    return ndcg, rec


def metric_row(c, j, sc, protocol, model, seed):
    ix = df_idx[c]; r = RELS[j]; truth = df[f"y_{r}"].values[ix].astype(float); hist = df[f"{r}_received"].values[ix].astype(float)
    nd, rc = ndcg_recall(sc, truth, K); ap = average_precision_score(truth > 0, sc) if (truth > 0).any() else np.nan
    top = np.lexsort((np.arange(len(sc)), -hist))[:K_EXCL]; keep = np.ones(len(sc), bool); keep[top] = False
    nde, rce = ndcg_recall(sc[keep], truth[keep], K)
    return dict(cutoff_h=c, regime=df.regime.values[ix[0]], target=r, ndcg=nd, recall=rc, ap=ap, emg_ndcg=nde, emg_recall=rce,
                protocol=protocol, model=model, seed=seed)


def grade(y):   # graded relevance for LambdaRank: 0, 1 (y=1), 2 (2-3), 3 (4-7), ... capped at 10
    g = np.zeros(len(y), np.int32); m = y > 0
    g[m] = np.minimum(1 + np.floor(np.log2(y[m])).astype(np.int32), 10); return g


def query_rows(c, j, seed=0):
    """Training rows of one cutoff-query. LightGBM limits a query to 10k rows, so each query keeps all users with future events
    (capped at 4000, highest first) + 3000 hardest negatives (largest own-relation history) + 3000 random negatives.
    Same subset for regression and ranking variants; evaluation always uses the full candidate set."""
    ix = df_idx[c]; y = df[f"y_{RELS[j]}"].values[ix]; hist = df[f"{RELS[j]}_received"].values[ix]
    pos = np.where(y > 0)[0]
    if len(pos) > 4000: pos = pos[np.argsort(-y[pos], kind="stable")[:4000]]
    neg = np.where(y == 0)[0]
    hard = neg[np.argsort(-hist[neg], kind="stable")[:3000]]
    rest = np.setdiff1d(neg, hard); rng = np.random.default_rng(seed + int(c))
    rnd = rng.choice(rest, min(3000, len(rest)), replace=False) if len(rest) else rest
    return ix[np.sort(np.concatenate([pos, hard, rnd]))]


def dataset(kind, fkey, cuts, j):
    parts = [query_rows(c, j) for c in cuts]; ix = np.concatenate(parts)
    y = df[f"y_{RELS[j]}"].values[ix].astype(np.float64)
    lab = grade(y) if kind == "rank" else np.log1p(y)
    return X[fkey][ix], lab, [len(p) for p in parts]


def params(kind, leaves, seed):
    p = dict(learning_rate=LR, num_leaves=leaves, min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=1.0, seed=seed, feature_fraction_seed=seed, bagging_seed=seed, verbose=-1, num_threads=N_JOBS)
    if kind == "rank":
        p.update(objective="lambdarank", lambdarank_truncation_level=K, eval_at=[K], metric="ndcg")
    else:
        p.update(objective="regression", metric="l2")
    return p


def val_ndcg(model, fkey, j, n_iter):
    v = []
    for c in cut["val"]:
        ix = df_idx[c]; truth = df[f"y_{RELS[j]}"].values[ix].astype(float)
        v.append(ndcg_recall(model.predict(X[fkey][ix], num_iteration=n_iter), truth, K)[0])
    return float(np.mean(v))


# ---- 1) hyper-parameter selection on main validation cutoffs ----
chosen, prm_rows = {}, []
for name, (kind, fkey) in VARIANTS.items():
    for j, r in enumerate(RELS):
        t = time.time(); best = (-1, None, None)
        Xtr, ytr, gtr = dataset(kind, fkey, PROTOCOLS["main"]["train"], j)
        for leaves in LEAVES:
            ds = lgb.Dataset(Xtr, ytr, group=gtr if kind == "rank" else None)
            m = lgb.train(params(kind, leaves, 0), ds, num_boost_round=MAX_ROUNDS)
            for it in range(CHECK_EVERY, MAX_ROUNDS + 1, CHECK_EVERY):
                v = val_ndcg(m, fkey, j, it)
                if v > best[0]: best = (v, leaves, it)
        chosen[(name, r)] = best[1:]; prm_rows.append(dict(model=name, target=r, val_ndcg=best[0], leaves=best[1], rounds=best[2]))
        print(f"[select] {name:20s} {r}: val NDCG {best[0]:.3f} leaves={best[1]} rounds={best[2]} ({time.time()-t:.0f}s)", flush=True)
pd.DataFrame(prm_rows).to_csv(f"{OUT}/lgbm_params.csv", index=False)

# ---- 2) final fits per protocol / seed (hyper-parameters fixed from step 1) ----
rows, imps = [], []
for p, d in PROTOCOLS.items():
    for name, (kind, fkey) in VARIANTS.items():
        scores = {s: {c: np.zeros((len(df_idx[c]), 3)) for c in d["test"]} for s in SEEDS}
        for j, r in enumerate(RELS):
            leaves, rounds = chosen[(name, r)]
            Xtr, ytr, gtr = dataset(kind, fkey, d["train"], j)
            for s in SEEDS:
                m = lgb.train(params(kind, leaves, s), lgb.Dataset(Xtr, ytr, group=gtr if kind == "rank" else None), num_boost_round=rounds)
                for c in d["test"]:
                    scores[s][c][:, j] = m.predict(X[fkey][df_idx[c]])
                if p == "main" and s == 0 and name == "LGBM-rank rich":
                    imps.append(pd.DataFrame(dict(target=r, feature=FEATS[fkey], gain=m.feature_importance("gain"))))
        for s in SEEDS:
            res = [metric_row(c, j, scores[s][c][:, j], p, name, s) for c in d["test"] for j in range(3)]
            rows += res; R = pd.DataFrame(res)
            print(f"[{p}] {name:20s} seed {s}: test NDCG {R.ndcg.mean():.3f} | emerging NDCG {R.emg_ndcg.mean():.3f}", flush=True)

M = pd.DataFrame(rows); M.to_csv(f"{OUT}/lgbm_cutoff_metrics.csv", index=False)
if imps:
    I = pd.concat(imps); I["gain_share"] = I.gain / I.groupby("target").gain.transform("sum"); I.to_csv(f"{OUT}/lgbm_feature_importance.csv", index=False)
    print("\n== top-8 features by gain share (LGBM-rank rich, main) ==")
    for r in RELS:
        print(r, I[I.target == r].sort_values("gain_share", ascending=False).head(8)[["feature", "gain_share"]].round(3).to_string(index=False, header=False).replace("\n", " | "))
pd.set_option("display.width", 220)
for p in PROTOCOLS:
    for col in ["ndcg", "emg_ndcg"]:
        t = M[M.protocol == p].groupby(["model", "seed", "target"])[col].mean().reset_index().groupby(["model", "target"])[col].mean().unstack()
        t["mean"] = t.mean(axis=1); print(f"\n== {p}: {col} ==\n", t.round(3).to_string())
