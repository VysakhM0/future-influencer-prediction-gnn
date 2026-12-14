"""05_traditional_ml.py -- PDF Project 3 comparison chain: Traditional ML (LogReg / Random Forest / XGBoost).
One model per target relation (future RT / RE / MT received). Inputs: historical features from script 02
(+ optional static follow features). Chronological splits from 02: train / val / test cutoffs.
Ranking metrics per cutoff (NDCG@100, Recall@100, AP for 'any future event'), averaged over cutoffs.
Also runs a feature-group ablation (own relation / other relations / all / all+follow) -> which relations matter per target.
Outputs: ml_out/ml_metrics.csv + printed tables.
"""
import os, time, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
try:
    from xgboost import XGBRegressor
except ImportError:
    os.system("pip install -q xgboost"); from xgboost import XGBRegressor
warnings.filterwarnings("ignore")

# ---- config ----
TABLE = "forecast_out/forecast_table.csv.gz"      # from 02
FOLLOW_NPZ = "layers_out/layer_follow.npz"        # from 03
OUT = "ml_out"
K, SEEDS, TRAIN_SAMPLE = 100, [0, 1, 2], 250_000
RELS = ["RT", "RE", "MT"]
# ----------------
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(TABLE)

# ---- static follow features (followers count, PageRank) for candidate users
FOLLOW_FEATS = []
if os.path.exists(FOLLOW_NPZ):
    z = np.load(FOLLOW_NPZ); fs, fd = z["src"], z["dst"]
    ids = np.unique(np.concatenate([fs, fd])); n = len(ids)
    A = sp.csr_matrix((np.ones(len(fs)), (np.searchsorted(ids, fs), np.searchsorted(ids, fd))), shape=(n, n))
    out = np.asarray(A.sum(axis=1)).ravel(); inv = np.divide(1.0, out, out=np.zeros(n), where=out > 0)
    P = sp.diags(inv) @ A; x = np.full(n, 1.0 / n)
    for _ in range(100):
        xn = 0.85 * (P.T @ x + x[out == 0].sum() / n) + 0.15 / n
        if np.abs(xn - x).sum() < 1e-9: x = xn; break
        x = xn
    fdf = pd.DataFrame({"user_id": ids, "follow_in_degree": np.asarray(A.sum(axis=0)).ravel(),
                        "follow_out_degree": out, "follow_pagerank": x * n})
    df = df.merge(fdf, on="user_id", how="left").fillna({"follow_in_degree": 0, "follow_out_degree": 0, "follow_pagerank": 0})
    FOLLOW_FEATS = ["follow_in_degree", "follow_out_degree", "follow_pagerank"]

rel_feats = {r: [c for c in df.columns if c.startswith(f"{r}_")] for r in RELS}
FEATSETS = {}
for r in RELS:
    own = rel_feats[r]; other = [c for q in RELS if q != r for c in rel_feats[q]]
    FEATSETS[r] = {"own_relation": own, "other_relations": other, "all_relations": own + other}
    if FOLLOW_FEATS:
        FEATSETS[r]["all+follow"] = own + other + FOLLOW_FEATS

tr_df = df[df.split == "train"]
tr_df = tr_df.sample(min(TRAIN_SAMPLE, len(tr_df)), random_state=0)     # subsample rows for speed
eval_sets = {s: df[df.split == s] for s in ["val", "test"]}


def ndcg_recall(score, truth, k):
    order = np.lexsort((np.arange(len(score)), -score)); top = order[:k]
    disc = 1.0 / np.log2(np.arange(2, len(top) + 2)); ideal = np.sort(truth)[::-1][:k]
    ndcg = (truth[top] * disc).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12)
    kk = min(k, int((truth > 0).sum()))
    rec = len(set(np.argsort(-truth, kind="stable")[:kk]) & set(top.tolist())) / kk if kk else np.nan
    return ndcg, rec


def evaluate(split, target, pred_fn, feats):
    res = []
    for c, g in eval_sets[split].groupby("cutoff_h"):
        truth = g[f"y_{target}"].values.astype(float)
        s = pred_fn(g[feats].values.astype(float))
        nd, rc = ndcg_recall(s, truth, K)
        ap = average_precision_score(truth > 0, s) if (truth > 0).any() else np.nan
        res.append((nd, rc, ap))
    return np.nanmean(np.array(res), axis=0)


rows = []
def log(split, target, model, fset, seed, m):
    rows.append(dict(split=split, target=target, model=model, featset=fset, seed=seed, ndcg=m[0], recall=m[1], ap=m[2]))

for tgt in RELS:
    ytr = tr_df[f"y_{tgt}"].values.astype(float)
    for fset, feats in FEATSETS[tgt].items():
        Xtr = tr_df[feats].values.astype(float)
        models = [("XGBoost", lambda sd: XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                                                      colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=sd))]
        if fset == "all_relations":     # heavier baselines only on the main feature set
            models += [("RandomForest", lambda sd: RandomForestRegressor(n_estimators=60, max_depth=14, min_samples_leaf=5,
                                                                         max_samples=0.5, n_jobs=-1, random_state=sd))]
        t = time.time()
        for name, mk in models:
            for sd in SEEDS:
                m = mk(sd).fit(Xtr, np.log1p(ytr))
                for sp_ in eval_sets:
                    log(sp_, tgt, name, fset, sd, evaluate(sp_, tgt, m.predict, feats))
        if fset == "all_relations":     # logistic regression on log1p features, label = any future event
            sc = StandardScaler().fit(np.log1p(Xtr))
            lr = LogisticRegression(max_iter=300).fit(sc.transform(np.log1p(Xtr)), ytr > 0)
            for sp_ in eval_sets:
                log(sp_, tgt, "LogReg", fset, 0, evaluate(sp_, tgt, lambda X: lr.decision_function(sc.transform(np.log1p(X))), feats))
            # reference scorers (no learning): historical count received, followers
            own_recv = feats.index(f"{tgt}_received")
            for sp_ in eval_sets:
                log(sp_, tgt, "HistCount", "own_relation", 0, evaluate(sp_, tgt, lambda X: X[:, own_recv], feats))
        print(f"{tgt} / {fset} done ({time.time()-t:.0f}s)", flush=True)
    if FOLLOW_FEATS:
        for sp_ in eval_sets:
            f0 = ["follow_in_degree"]
            log(sp_, tgt, "FollowerCount", "follow", 0, evaluate(sp_, tgt, lambda X: X[:, 0], f0))

M = pd.DataFrame(rows); M.to_csv(f"{OUT}/ml_metrics.csv", index=False)
pd.set_option("display.width", 220)
for split in ["test", "val"]:
    s = M[(M.split == split) & (M.featset.isin(["all_relations", "own_relation", "follow"]))]
    s = s[((s.featset == "all_relations")) | (s.model.isin(["HistCount", "FollowerCount"]))]
    g = s.groupby(["model", "target"]).ndcg.agg(["mean", "std"]).round(3)
    print(f"\n== {split.upper()}  NDCG@{K}  mean (std over seeds) ==\n", g["mean"].unstack().assign().to_string())
    print("   (std over seeds)\n", g["std"].unstack().fillna(0).to_string())
a = M[(M.split == "test") & (M.model == "XGBoost")].groupby(["featset", "target"]).ndcg.mean().unstack().round(3)
print("\n== TEST feature-group ablation (XGBoost NDCG@%d): rows=feature set, cols=target ==\n" % K, a.to_string())
r_ = M[(M.split == "test")].groupby(["model", "target"])[["recall", "ap"]].mean().round(3)
print("\n== TEST Recall@%d and AP ==\n" % K, r_.to_string())
