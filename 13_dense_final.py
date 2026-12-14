"""13_dense_final.py -- step 5: final, denser evaluation (cutoffs every 3h instead of 6h) with 5 seeds and multiplicity control.
Needs the 3-hourly forecasting table: run once  STEP_H=3 OUT_DIR=forecast_out_3h python 02_forecasting_dataset.py  (cells 01 and 03 first).
Protocols (same hour ranges as 08): main (train 24-84 / val 96-108 / test 120+), pre->burst (train 24-54, test 66-90), burst->post (train 66-84, test 96+).
Models: HistCount, LGBM-reg (tuned on the 6h main validation; leaves/rounds fixed from lgbm_params.csv), MLP+follow, TR-GAT +follow, TR-GAT-TS +follow.
All neural models use MSE, 80-epoch early stopping on validation (main) or 30 fixed epochs (shift protocols), NSEEDS seeds (default 5).
Statistics: per-cutoff paired differences (seed-averaged). Neighbouring 3h cutoffs share history/horizon windows, so cutoffs are autocorrelated:
  p_eff uses an effective sample size n_eff = n(1-rho)/(1+rho) from the lag-1 autocorrelation of the differences (rho clipped at >= 0);
  p_holm = Holm correction of p_eff within each (protocol, metric) family over all targets and comparisons.
Outputs: dense_out/dense_cutoff_metrics.csv, dense_out/dense_summary.csv.   Env QUICK=1 -> smoke test, NSEEDS=3 -> faster.
"""

import os, time, copy, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import average_precision_score
warnings.filterwarnings("ignore")

# ---- config ----
RAW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-activity_time.txt"
CLEAN = "audit_out/activity_clean.csv.gz"
TABLE = os.environ.get("TABLE", "forecast_out_3h/forecast_table.csv.gz")   # produced by: STEP_H=3 OUT_DIR=forecast_out_3h python 02_forecasting_dataset.py
FOLLOW_NPZ = "layers_out/layer_follow.npz"
OUT = "dense_out"
K_EXCL = 100     # historical top-K users per relation are excluded in the emerging-influencer metrics
FIXED_EPOCHS = 6 if os.environ.get("QUICK") == "1" else 30
RELS, HIST_H, K = ["RT", "RE", "MT"], 24, 100
TYPES = [f"{r}_{d}" for r in RELS for d in ("in", "out")]      # in: engager -> target ; out: target -> engaged user
HID, DROPOUT, LR, WD = 64, 0.2, 3e-3, 1e-5
QUICK = os.environ.get("QUICK") == "1"
EPOCHS, EVAL_EVERY, PATIENCE = (8 if QUICK else 80), 4, 5
SEEDS = [0] if QUICK else list(range(int(os.environ.get("NSEEDS", 5))))
VARIANTS = {
    "MLP+follow":        dict(kind="mlp", follow=True),
    "TR-GAT +follow":    dict(kind="tr", S=4, attn=True, gate=True, ts=False, follow=True),
    "TR-GAT-TS +follow": dict(kind="tr", S=4, attn=True, gate=True, ts=True, follow=True),
}
if QUICK:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in ("MLP+follow", "TR-GAT-TS +follow")}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(TABLE)

# ---- static follow features per candidate user
FOLLOW_COLS = []
if os.path.exists(FOLLOW_NPZ):
    z = np.load(FOLLOW_NPZ); fs, fd = z["src"], z["dst"]
    ids = np.unique(np.concatenate([fs, fd])); nn_ = len(ids)
    A = sp.csr_matrix((np.ones(len(fs)), (np.searchsorted(ids, fs), np.searchsorted(ids, fd))), shape=(nn_, nn_))
    out = np.asarray(A.sum(axis=1)).ravel(); inv = np.divide(1.0, out, out=np.zeros(nn_), where=out > 0)
    P = sp.diags(inv) @ A; x = np.full(nn_, 1.0 / nn_)
    for _ in range(100):
        xn = 0.85 * (P.T @ x + x[out == 0].sum() / nn_) + 0.15 / nn_
        if np.abs(xn - x).sum() < 1e-9: x = xn; break
        x = xn
    fdf = pd.DataFrame({"user_id": ids, "follow_in_degree": np.asarray(A.sum(axis=0)).ravel(),
                        "follow_out_degree": out, "follow_pagerank": x * nn_})
    df = df.merge(fdf, on="user_id", how="left").fillna(0)
    FOLLOW_COLS = ["follow_in_degree", "follow_out_degree", "follow_pagerank"]
    del A, P
else:
    VARIANTS = {k: v for k, v in VARIANTS.items() if not v["follow"]}
    print("[no follow file: follow variants skipped]")

if os.path.exists(CLEAN):
    ev = pd.read_csv(CLEAN)
else:
    ev = pd.read_csv(RAW, sep=r"\s+", header=None, names=["actor_id", "target_id", "timestamp", "relation"], on_bad_lines="error")
    ev = ev[ev.relation.isin(RELS)]
ev = ev[ev.actor_id != ev.target_id]
ev["t"] = (ev.timestamp - ev.timestamp.min()) / 3600.0

hist_cols = [c for r in RELS for c in df.columns if c.startswith(f"{r}_") and not c.startswith("y_")]
all_cols = hist_cols + FOLLOW_COLS
Xall = np.log1p(df[all_cols].values.astype(np.float32))
trm = (df.split == "train").values
mu, sd = Xall[trm].mean(0), Xall[trm].std(0) + 1e-6
Xall = (Xall - mu) / sd
col_ix = {False: list(range(len(hist_cols))), True: list(range(len(all_cols)))}
df_idx = {c: np.where(df.cutoff_h.values == c)[0] for c in df.cutoff_h.unique()}
if QUICK:   # smoke test on small graphs only (memory)
    df_idx = {c: v for c, v in df_idx.items() if (c <= 60 and c % 6 == 0) or c in (66, 72, 126, 132, 138, 144)}


def make_snaps(h, el, n, c, S):
    nb = np.minimum(((h.t.values - (c - HIST_H)) / (HIST_H / S)).astype(int), S - 1)
    snaps = []
    for s in range(S):
        hs = h[nb == s]; local = np.zeros((n, 2 * len(RELS)), np.float32); edges = []
        for j, r in enumerate(RELS):
            gp = hs[hs.relation == r].groupby(["actor_id", "target_id"]).size().reset_index(name="w")
            a = torch.from_numpy(np.searchsorted(el, gp.actor_id.values)).long()
            b = torch.from_numpy(np.searchsorted(el, gp.target_id.values)).long()
            w = gp.w.values.astype(np.float64)
            local[:, 2 * j] = np.log1p(np.bincount(b.numpy(), weights=w, minlength=n))
            local[:, 2 * j + 1] = np.log1p(np.bincount(a.numpy(), weights=w, minlength=n))
            ef = torch.log1p(torch.from_numpy(w)).float()
            edges += [(a.to(dev), b.to(dev), ef.to(dev)), (b.to(dev), a.to(dev), ef.to(dev))]
        snaps.append(dict(edges=edges, local=torch.from_numpy(local).to(dev)))
    return snaps


def build(c):
    ix = df_idx[c]; g = df.iloc[ix]; el = g.user_id.values
    assert np.all(np.diff(el) > 0)
    n = len(el); h = ev[(ev.t >= c - HIST_H) & (ev.t < c)]
    return dict(n=n, x=torch.from_numpy(Xall[ix]).to(dev),
                y=torch.from_numpy(np.log1p(g[[f"y_{r}" for r in RELS]].values.astype(np.float32))).to(dev),
                raw=g[[f"y_{r}" for r in RELS]].values.astype(float), hist=g[[f"{r}_received" for r in RELS]].values.astype(float), split=g.split.iloc[0], regime=g.regime.iloc[0],
                snaps={4: make_snaps(h, el, n, c, 4)})   # only S=4 is used: halves GPU memory with ~2x more cutoffs


t0 = time.time()
G = {c: build(c) for c in sorted(df_idx)}
print(f"built {len(G)} graphs in {time.time()-t0:.0f}s on {dev}; hist feats={len(hist_cols)} follow feats={len(FOLLOW_COLS)}", flush=True)
cut = {s: [c for c in G if G[c]["split"] == s] for s in ["train", "val", "test"]}
if QUICK:
    cut = {"train": [c for c in G if c <= 72], "val": [126], "test": [132, 138, 144]}


# ---------------- model ----------------
def seg_softmax(e, dst, n):
    with torch.no_grad():
        m = torch.full((n,), -1e9, device=e.device).scatter_reduce(0, dst, e, "amax", include_self=True)
    w = torch.exp(e - m[dst])
    den = torch.zeros(n, device=e.device).index_add(0, dst, w)
    return w / (den[dst] + 1e-16)


class TRLayer(nn.Module):
    """6 relation types, per-type attention; gate -> J gate sets (J=1 shared, J=3 target-specific)."""
    def __init__(s, i, o, attn, gate, J):
        super().__init__()
        nt = len(TYPES); s.attn, s.gate, s.o, s.J = attn, gate, o, J
        s.Ws = nn.Linear(i, o)
        s.Wk = nn.ModuleList([nn.Linear(i, o, bias=False) for _ in range(nt)])
        s.a_src = nn.Parameter(torch.randn(nt, o) * 0.1); s.a_dst = nn.Parameter(torch.randn(nt, o) * 0.1)
        s.we = nn.Parameter(torch.zeros(nt))
        s.g_self, s.g_msg, s.g_out = nn.Linear(o, o // 2), nn.Linear(o, o // 2, bias=False), nn.Linear(o // 2, J)

    def forward(s, x, edges):
        n = x.shape[0]; selfh = s.Ws(x); ms, has = [], []
        for k, (src, dst, ef) in enumerate(edges):
            if src.numel() == 0:
                ms.append(torch.zeros(n, s.o, device=x.device)); has.append(torch.zeros(n, dtype=torch.bool, device=x.device)); continue
            hk = s.Wk[k](x)
            if s.attn:
                e = F.leaky_relu((hk * s.a_src[k]).sum(-1)[src] + (hk * s.a_dst[k]).sum(-1)[dst] + s.we[k] * ef, 0.2)
                a = F.dropout(seg_softmax(e, dst, n), DROPOUT, s.training)
            else:
                deg = torch.bincount(dst, minlength=n).float(); a = 1.0 / deg[dst]
            ms.append(torch.zeros(n, s.o, device=x.device).index_add(0, dst, hk[src] * a[:, None]))
            has.append(torch.bincount(dst, minlength=n) > 0)
        M, H = torch.stack(ms, 1), torch.stack(has, 1)                      # [n,T,o], [n,T]
        sc = s.g_out(torch.tanh(s.g_self(selfh)[:, None, :] + s.g_msg(M)))  # [n,T,J]
        beta = torch.softmax(sc.masked_fill(~H[:, :, None], -1e9), 1) * H.any(1)[:, None, None]
        hj = F.relu(selfh[:, None, :] + torch.einsum("ntj,nto->njo", beta, M))   # [n,J,o]
        return hj, beta


class Net(nn.Module):
    def __init__(s, cfg, i):
        super().__init__()
        s.cfg = cfg; s.i = i; s.J = len(RELS) if cfg.get("ts") else 1
        if cfg["kind"] == "mlp":
            s.enc = nn.Sequential(nn.Linear(i, HID), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HID, HID), nn.ReLU(), nn.Dropout(DROPOUT))
            s.heads = nn.ModuleList([nn.Sequential(nn.Linear(HID + i, HID), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HID, len(RELS)))])
        else:
            s.layer = TRLayer(i + 2 * len(RELS), HID, cfg["attn"], cfg["gate"], s.J)
            if cfg["S"] > 1: s.gru = nn.GRU(HID, HID, batch_first=True)
            s.heads = nn.ModuleList([nn.Sequential(nn.Linear(HID + i, HID), nn.ReLU(), nn.Dropout(DROPOUT),
                                                   nn.Linear(HID, 1 if s.J > 1 else len(RELS))) for _ in range(s.J)])
        s.last_beta = None

    def forward(s, g):
        x = g["x"][:, col_ix[s.cfg["follow"]]]
        if s.cfg["kind"] == "mlp":
            return s.heads[0](torch.cat([s.enc(x), x], 1))
        n = x.shape[0]; hs, bs = [], []
        for sn in g["snaps"][s.cfg["S"]]:
            xin = torch.cat([x, sn["local"]], 1)
            hh, b = checkpoint(s.layer, xin, sn["edges"], use_reentrant=False) if s.training else s.layer(xin, sn["edges"])
            hs.append(F.dropout(hh, DROPOUT, s.training)); bs.append(b)
        s.last_beta = torch.stack(bs, 0).mean(0).detach()                   # [n,T,J]
        if s.cfg["S"] > 1:
            seq = torch.stack(hs, 1).permute(0, 2, 1, 3).reshape(n * s.J, len(hs), HID)   # [n*J,S,o]
            h = s.gru(seq)[1][0].reshape(n, s.J, HID)
        else:
            h = hs[0]
        outs = [s.heads[j](torch.cat([h[:, j], x], 1)) for j in range(s.J)]
        return torch.cat(outs, 1)




def ndcg_recall(score, truth, k):
    order = np.lexsort((np.arange(len(score)), -score)); top = order[:k]
    disc = 1.0 / np.log2(np.arange(2, len(top) + 2)); ideal = np.sort(truth)[::-1][:k]
    ndcg = (truth[top] * disc).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12)
    kk = min(k, int((truth > 0).sum()))
    rec = len(set(np.argsort(-truth, kind="stable")[:kk]) & set(top.tolist())) / kk if kk else np.nan
    return ndcg, rec


def metrics_rows(c, g, P, name_extra):
    res = []
    for j, r in enumerate(RELS):
        truth, sc = g["raw"][:, j], P[:, j].astype(float)
        nd, rc = ndcg_recall(sc, truth, K)
        ap = average_precision_score(truth > 0, sc) if (truth > 0).any() else np.nan
        top = np.lexsort((np.arange(len(sc)), -g["hist"][:, j]))[:K_EXCL]
        keep = np.ones(len(sc), bool); keep[top] = False
        nde, rce = ndcg_recall(sc[keep], truth[keep], K)
        res.append(dict(cutoff_h=c, regime=g["regime"], target=r, ndcg=nd, recall=rc, ap=ap, emg_ndcg=nde, emg_recall=rce, **name_extra))
    return res


@torch.no_grad()
def evaluate(model, cuts):
    model.eval(); rows = []
    for c in cuts: rows += metrics_rows(c, G[c], model(G[c]).cpu().numpy(), {})
    return pd.DataFrame(rows)


def histcount_rows(cuts):
    rows = []
    for c in cuts: rows += metrics_rows(c, G[c], G[c]["hist"], {})
    return pd.DataFrame(rows)


# ---- LightGBM regression baseline (hyper-parameters from the 6h validation in 09) ----
import lightgbm as lgb
LGB_PRM = {"RT": (15, 50), "RE": (15, 150), "MT": (15, 100)}
if os.path.exists("lgbm_out/lgbm_params.csv"):
    pp = pd.read_csv("lgbm_out/lgbm_params.csv"); pp = pp[pp.model == "LGBM-reg base"]
    LGB_PRM = {r.target: (int(r.leaves), int(r.rounds)) for r in pp.itertuples()}
Xnp = Xall   # log1p-standardised; monotone per column, so trees are unaffected


def query_rows(c, j, seed=0):
    ix = df_idx[c]; y = df[f"y_{RELS[j]}"].values[ix]; hist = df[f"{RELS[j]}_received"].values[ix]
    pos = np.where(y > 0)[0]
    if len(pos) > 4000: pos = pos[np.argsort(-y[pos], kind="stable")[:4000]]
    neg = np.where(y == 0)[0]; hard = neg[np.argsort(-hist[neg], kind="stable")[:3000]]
    rest = np.setdiff1d(neg, hard); rng = np.random.default_rng(seed + int(c))
    rnd = rng.choice(rest, min(3000, len(rest)), replace=False) if len(rest) else rest
    return ix[np.sort(np.concatenate([pos, hard, rnd]))]


def lgbm_rows(train, test, seed):
    P = {c: np.zeros((len(df_idx[c]), 3)) for c in test}
    for j, r in enumerate(RELS):
        ix = np.concatenate([query_rows(c, j) for c in train]); leaves, rounds = LGB_PRM[r]
        prm = dict(objective="regression", learning_rate=0.05, num_leaves=leaves, min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, seed=seed, feature_fraction_seed=seed, bagging_seed=seed, verbose=-1, num_threads=4)
        m = lgb.train(prm, lgb.Dataset(Xnp[ix], np.log1p(df[f"y_{r}"].values[ix].astype(np.float64))), num_boost_round=rounds)
        for c in test: P[c][:, j] = m.predict(Xnp[df_idx[c]])
    rows = []
    for c in test: rows += metrics_rows(c, G[c], P[c], {})
    return pd.DataFrame(rows)


def hours(a, b): return [c for c in sorted(G) if a <= c <= b]
PROTOCOLS = {
    "main":        dict(train=cut["train"], val=cut["val"], test=cut["test"]),
    "pre->burst":  dict(train=hours(24, 54), val=None, test=hours(66, 90)),
    "burst->post": dict(train=hours(66, 84), val=None, test=hours(96, 999)),
}
for p, d in PROTOCOLS.items():
    assert d["val"] is None or max(d["train"]) + 12 <= min(d["val"]), p
    assert p == "main" or max(d["train"]) + 12 <= min(d["test"]), p
    print(f"protocol {p}: {len(d['train'])} train / {len(d['test'])} test cutoffs ({min(d['test'])}..{max(d['test'])}h)", flush=True)

LGB_OK = True
rows = []
for p, d in PROTOCOLS.items():
    h = histcount_rows(d["test"]); h["protocol"] = p; h["model"] = "HistCount"; h["seed"] = 0; rows.append(h)
    for seed in SEEDS:
        t = time.time(); r = lgbm_rows(d["train"], d["test"], seed); r["protocol"] = p; r["model"] = "LGBM-reg"; r["seed"] = seed; rows.append(r)
        print(f"[{p}] LGBM-reg           seed {seed}: test NDCG {r.ndcg.mean():.3f} | emerging {r.emg_ndcg.mean():.3f} ({time.time()-t:.0f}s)", flush=True)
    for name, cfg in VARIANTS.items():
        i = len(col_ix[cfg["follow"]])
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = Net(cfg, i).to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
            t = time.time(); best, best_state, bad = -1, None, 0
            n_ep = EPOCHS if d["val"] is not None else FIXED_EPOCHS
            for ep in range(1, n_ep + 1):
                model.train()
                for c in np.random.permutation(d["train"]):
                    g = G[c]; opt.zero_grad(); F.mse_loss(model(g), g["y"]).backward(); opt.step()
                if d["val"] is not None and (ep % EVAL_EVERY == 0 or ep == n_ep):
                    v = evaluate(model, d["val"]).ndcg.mean()
                    if v > best: best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
                    else:
                        bad += 1
                        if bad >= PATIENCE: break
            if best_state is not None: model.load_state_dict(best_state)
            r = evaluate(model, d["test"]); r["protocol"] = p; r["model"] = name; r["seed"] = seed; rows.append(r)
            print(f"[{p}] {name:18s} seed {seed}: test NDCG {r.ndcg.mean():.3f} | emerging {r.emg_ndcg.mean():.3f} ({time.time()-t:.0f}s)", flush=True)
    pd.concat(rows).to_csv(f"{OUT}/dense_cutoff_metrics.csv", index=False)       # checkpoint after each protocol

M = pd.concat(rows); M.to_csv(f"{OUT}/dense_cutoff_metrics.csv", index=False)
pd.set_option("display.width", 240)
order = ["HistCount", "LGBM-reg"] + list(VARIANTS)
for p in PROTOCOLS:
    sub = M[M.protocol == p]
    for col in ["ndcg", "emg_ndcg"]:
        ps = sub.groupby(["model", "seed", "target"])[col].mean().reset_index().groupby(["model", "target"])[col].mean().unstack().reindex(order)
        ps["ALL"] = ps.mean(1)
        print(f"\n== protocol {p}: {col} (mean over {sub.cutoff_h.nunique()} test cutoffs and seeds) ==\n", ps.round(3).to_string())

# ---- paired statistics ----
from scipy import stats


def series(model, p, metric, T):
    m = M[(M.protocol == p) & (M.model == model)]
    if T != "ALL": m = m[m.target == T]
    return m.groupby("cutoff_h")[metric].mean()


def paired(d):
    d = d.dropna().sort_index(); n = len(d)
    if n < 4 or d.std() == 0: return dict(diff=d.mean() if n else np.nan, p_naive=np.nan, p_eff=np.nan, wins=int((d > 0).sum()), n=n, n_eff=np.nan)
    rho = max(float(np.corrcoef(d.values[:-1], d.values[1:])[0, 1]), 0.0)
    neff = float(np.clip(n * (1 - rho) / (1 + rho), 2.0, n))
    t = d.mean() / (d.std(ddof=1) / np.sqrt(neff))
    return dict(diff=d.mean(), p_naive=stats.ttest_1samp(d, 0).pvalue, p_eff=2 * stats.t.sf(abs(t), neff - 1), wins=int((d > 0).sum()), n=n, n_eff=neff)


def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p); idx = np.where(ok)[0][np.argsort(p[ok])]
    run = 0.0
    for r_, i in enumerate(idx):
        run = max(run, (len(idx) - r_) * p[i]); out[i] = min(1.0, run)
    return out


NN = list(VARIANTS)
PAIRS = [(a, "HistCount") for a in ["LGBM-reg"] + NN] + [(a, "LGBM-reg") for a in NN] + [(a, "MLP+follow") for a in NN[1:]] + \
        ([("TR-GAT-TS +follow", "TR-GAT +follow")] if len(NN) > 2 else [])
summ = []
for p in PROTOCOLS:
    for metric in ["ndcg", "emg_ndcg"]:
        fam = []
        for a, b in PAIRS:
            for T in RELS + ["ALL"]:
                fam.append(dict(protocol=p, metric=metric, A=a, B=b, target=T, **paired(series(a, p, metric, T) - series(b, p, metric, T))))
        f = pd.DataFrame(fam); f["p_holm"] = holm(f.p_eff.values); summ.append(f)
S = pd.concat(summ); S.to_csv(f"{OUT}/dense_summary.csv", index=False)
print("\n== paired tests, target=ALL (diff = A - B; p_eff = autocorrelation-adjusted; p_holm within protocol x metric over all rows) ==")
print(S[S.target == "ALL"].round(4).to_string(index=False))
print("\nper-target rows: dense_out/dense_summary.csv.  Read p_holm < 0.05 as significant; p_naive treats overlapping cutoffs as independent and is optimistic.")
