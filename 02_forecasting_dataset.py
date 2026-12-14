"""02_forecasting_dataset.py
Rolling forecasting dataset for relation- and time-dependent influence (Higgs).
Per cutoff c: history [c-24h, c), future [c, c+12h) (half-open).
Candidates = users seen (either role) in history. Self-interactions removed.
Targets (one per relation) = non-self RT / RE / MT events RECEIVED in the future window.
Outputs (OUT dir): forecast_table.csv.gz, cutoff_diagnostics.csv, baseline_metrics.csv
"""
import os
import numpy as np
import pandas as pd

# ---- config ----
OUT = os.environ.get("OUT_DIR", "forecast_out")
HIST_H, HORIZON_H = 24, 12
STEP_H = int(os.environ.get("STEP_H", 6))
K = 100
RELS = ["RT", "RE", "MT"]
BURST = (76, 96)            # hours since first event; announcement burst (see audit)
SPLITS = {"train": (24, 84), "val": (96, 108), "test": (120, 156)}  # cutoff hour ranges, inclusive
# label intervals never overlap across splits: 84+12=96 <= 96, 108+12=120 <= 120
# -----------------------------------------

RAW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-activity_time.txt"
CLEAN = "audit_out/activity_clean.csv.gz"     # produced by 01; if missing, RAW is parsed directly


def load_events():
    if os.path.exists(CLEAN):
        return pd.read_csv(CLEAN, dtype={"actor_id": "int64", "target_id": "int64", "timestamp": "int64", "relation": "string"})
    d = pd.read_csv(RAW, sep=r"\s+", header=None, names=["actor_id", "target_id", "timestamp", "relation"], on_bad_lines="error")
    d = d[d.relation.isin(["RT", "RE", "MT"])]
    return d.astype({"actor_id": "int64", "target_id": "int64", "timestamp": "int64"})

os.makedirs(OUT, exist_ok=True)

ev = load_events()
ev = ev[ev.actor_id != ev.target_id].sort_values("timestamp").reset_index(drop=True)
t0 = int(ev.timestamp.min()); t1 = int(ev.timestamp.max())
ev["t"] = (ev.timestamp - t0) / 3600.0   # hours since start


def split_of(h):
    for name, (a, b) in SPLITS.items():
        if a <= h <= b:
            return name
    return "gap"


def regime_of(h):  # by the FUTURE window [h, h+12)
    if h + HORIZON_H <= BURST[0]:
        return "pre_burst"
    if h < BURST[1]:
        return "burst"
    return "post_burst"


def cnt(df, col, idx):
    return df.groupby(col).size().reindex(idx, fill_value=0).astype("int32")


def ndcg_recall(score, truth, k):
    order = np.lexsort((np.arange(len(score)), -score))      # deterministic ties
    top = order[:k]
    gains = truth[top]
    disc = 1.0 / np.log2(np.arange(2, len(top) + 2))
    ideal = np.sort(truth)[::-1][:k]
    ndcg = (gains * disc).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12)
    npos = int((truth > 0).sum())
    kk = min(k, npos)
    true_top = set(np.argsort(-truth, kind="stable")[:kk]) if kk else set()
    rec = len(true_top & set(top.tolist())) / kk if kk else np.nan
    return ndcg, rec


tables, diags, metrics = [], [], []
cut_hours = range(HIST_H, int((t1 - t0) / 3600) - HORIZON_H + 1, STEP_H)
for c in cut_hours:
    h = ev[(ev.t >= c - HIST_H) & (ev.t < c)]
    f = ev[(ev.t >= c) & (ev.t < c + HORIZON_H)]
    el = pd.Index(np.union1d(h.actor_id.values, h.target_id.values), name="user_id")
    tab = pd.DataFrame(index=el)
    for r in RELS:
        hr, fr = h[h.relation == r], f[f.relation == r]
        tab[f"{r}_received"] = cnt(hr, "target_id", el)
        for a, b in [(0, 6), (6, 12), (12, 24)]:
            w = hr[(hr.t >= c - b) & (hr.t < c - a)]
            tab[f"{r}_recv_{a}_{b}h"] = cnt(w, "target_id", el)
        tab[f"{r}_performed"] = cnt(hr, "actor_id", el)
        tab[f"{r}_uniq_actors"] = hr.groupby("target_id").actor_id.nunique().reindex(el, fill_value=0).astype("int32")
        tab[f"{r}_uniq_targets"] = hr.groupby("actor_id").target_id.nunique().reindex(el, fill_value=0).astype("int32")
        tab[f"y_{r}"] = cnt(fr, "target_id", el)
    sp, rg = split_of(c), regime_of(c)
    tab.insert(0, "cutoff_h", c); tab.insert(1, "split", sp); tab.insert(2, "regime", rg)
    tables.append(tab.reset_index())

    # --- diagnostics: relation dependence and unseen targets
    d = dict(cutoff_h=c, split=sp, regime=rg, eligible=len(el))
    for r in RELS:
        fr = f[f.relation == r]
        d[f"y_{r}_users_pos"] = int((tab[f"y_{r}"] > 0).sum())
        d[f"y_{r}_unseen_share"] = round(float((~fr.target_id.isin(el)).mean()), 4) if len(fr) else np.nan
    for a, b in [("RT", "RE"), ("RT", "MT"), ("RE", "MT")]:
        m = (tab[f"y_{a}"] > 0) | (tab[f"y_{b}"] > 0)
        d[f"spearman_{a}_{b}"] = round(tab.loc[m, f"y_{a}"].corr(tab.loc[m, f"y_{b}"], method="spearman"), 4) if m.sum() > 2 else np.nan
        ta = set(tab[f"y_{a}"].nlargest(K).index); tb = set(tab[f"y_{b}"].nlargest(K).index)
        d[f"top{K}_overlap_{a}_{b}"] = len(ta & tb)
    diags.append(d)

    # --- baselines: score = historical count of relation s, truth = future relation r
    for r in RELS:
        truth = tab[f"y_{r}"].values.astype(float)
        for s in RELS:
            nd, rc = ndcg_recall(tab[f"{s}_received"].values.astype(float), truth, K)
            metrics.append(dict(cutoff_h=c, split=sp, regime=rg, target=r, score_from=s, ndcg=nd, recall=rc))

full = pd.concat(tables, ignore_index=True)
full.to_csv(f"{OUT}/forecast_table.csv.gz", index=False)
D = pd.DataFrame(diags); D.to_csv(f"{OUT}/cutoff_diagnostics.csv", index=False)
M = pd.DataFrame(metrics); M.to_csv(f"{OUT}/baseline_metrics.csv", index=False)

# --- leakage / sanity checks
assert full[[c for c in full.columns if c.startswith("y_")]].ge(0).all().all()
tr_max = max(b for n, (a, b) in SPLITS.items() if n == "train") + HORIZON_H
assert tr_max <= SPLITS["val"][0] and SPLITS["val"][1] + HORIZON_H <= SPLITS["test"][0]

pd.set_option("display.width", 220)
print("rows:", len(full), "| cutoffs:", full.cutoff_h.nunique())
print("\n== per-cutoff diagnostics ==")
print(D[["cutoff_h", "split", "regime", "eligible", "y_RT_users_pos", "y_RE_users_pos", "y_MT_users_pos",
         "spearman_RT_RE", "spearman_RT_MT", f"top{K}_overlap_RT_RE", f"top{K}_overlap_RT_MT"]].to_string(index=False))
print("\n== baseline (NDCG@%d), mean by regime: rows=target, cols=score_from ==" % K)
print(M.groupby(["regime", "target", "score_from"]).ndcg.mean().unstack().round(3).to_string())
print("\n== unseen-target share (mean over cutoffs) ==")
print(D[[f"y_{r}_unseen_share" for r in RELS]].mean().round(3).to_string())
