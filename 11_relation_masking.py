"""11_relation_masking.py -- step 4: is influence prediction CAUSALLY relation-dependent?
Trains MLP+follow, TR-GAT +follow and TR-GAT-TS +follow (MSE loss, 'main' protocol, 3 seeds, early stopping on validation cutoffs),
then evaluates the SAME trained models on the test cutoffs after REMOVING one relation at a time:
  graph:R   -> all edges of relation R (in and out) and R's local snapshot features are deleted (graph models only)
  full:R    -> graph:R plus R's static history features (R_received, R_recv_*, ...) set to the training mean
  randedge  -> control: a random 1/3 of the edges of EVERY type is dropped (same order of perturbation, relation-agnostic)
Output per (model, condition, target): NDCG@100 and emerging NDCG@100 drop relative to the unmasked model.
Relation-dependence test: for target T, is the drop from masking T larger than the mean drop from masking the other two relations?
(paired over test cutoffs, seed-averaged). A MLP with the same 'full' masking shows how much of the pattern lives in static features alone.
Outputs: masking_out/relation_masking_metrics.csv, masking_out/relation_masking_summary.csv.  Env QUICK=1 -> smoke test.
Derived from 08 (docstring below).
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
TABLE = "forecast_out/forecast_table.csv.gz"
FOLLOW_NPZ = "layers_out/layer_follow.npz"
OUT = "masking_out"
K_EXCL = 100     # historical top-K users per relation are excluded in the emerging-influencer metrics
FIXED_EPOCHS = 6 if os.environ.get("QUICK") == "1" else 30
RELS, HIST_H, K = ["RT", "RE", "MT"], 24, 100
TYPES = [f"{r}_{d}" for r in RELS for d in ("in", "out")]      # in: engager -> target ; out: target -> engaged user
HID, DROPOUT, LR, WD = 64, 0.2, 3e-3, 1e-5
QUICK = os.environ.get("QUICK") == "1"
EPOCHS, EVAL_EVERY, PATIENCE = (8 if QUICK else 80), 4, 5
SEEDS = [0] if QUICK else [0, 1, 2]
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
if QUICK:   # smoke test on small graphs only (memory); splits are re-assigned below
    df_idx = {c: v for c, v in df_idx.items() if c <= 78 or c >= 120}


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
                snaps={1: make_snaps(h, el, n, c, 1), 4: make_snaps(h, el, n, c, 4)})


t0 = time.time()
G = {c: build(c) for c in sorted(df_idx)}
print(f"built {len(G)} graphs in {time.time()-t0:.0f}s on {dev}; hist feats={len(hist_cols)} follow feats={len(FOLLOW_COLS)}", flush=True)
cut = {s: [c for c in G if G[c]["split"] == s] for s in ["train", "val", "test"]}
if QUICK:
    cut = {"train": [c for c in G if c <= 78], "val": [120, 126], "test": [c for c in G if c >= 132]}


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
    """P: [n,3] scores. Returns rows with overall + emerging (historical top-K_EXCL of the relation removed) metrics."""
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
def predict(model, c):
    model.eval(); return model(G[c]).cpu().numpy()


def evaluate(model, cuts):
    rows = []
    for c in cuts: rows += metrics_rows(c, G[c], predict(model, c), {})
    return pd.DataFrame(rows)


def histcount_rows(cuts):
    rows = []
    for c in cuts: rows += metrics_rows(c, G[c], G[c]["hist"], {})
    return pd.DataFrame(rows)


@torch.no_grad()
def beta_analysis(model, seed):
    """mean relation gate among each target's true top-100 users, per cutoff regime (all 22 cutoffs)."""
    model.eval(); rows = []
    for c, g in G.items():
        model(g); b = model.last_beta.cpu().numpy()                          # [n,T,J]
        for j, r in enumerate(RELS):
            top = np.argsort(-g["raw"][:, j], kind="stable")[:K]
            top = top[g["raw"][top, j] > 0]
            if len(top) == 0: continue
            bj = b[:, :, j if b.shape[2] > 1 else 0]
            rows.append(dict(seed=seed, cutoff_h=c, regime=g["regime"], target=r, **{t: bj[top, k].mean() for k, t in enumerate(TYPES)}))
    return pd.DataFrame(rows)


def mask_snaps(snaps, rel_idx=None, keep=None, gen=None):
    out = []
    for sn in snaps:
        edges = []
        for k, (a, b, ef) in enumerate(sn["edges"]):          # edge list order: (RT_in, RT_out, RE_in, RE_out, MT_in, MT_out)
            if rel_idx is not None and k // 2 == rel_idx:
                edges.append((a[:0], b[:0], ef[:0]))
            elif keep is not None:
                m = torch.rand(a.shape[0], generator=gen, device=dev) < keep
                edges.append((a[m], b[m], ef[m]))
            else:
                edges.append((a, b, ef))
        local = sn["local"].clone()
        if rel_idx is not None: local[:, 2 * rel_idx:2 * rel_idx + 2] = 0
        out.append(dict(edges=edges, local=local))
    return out


def masked_graph(g, cond, seed):
    if cond == "none": return g
    g2 = dict(g)
    if cond == "randedge":
        gen = torch.Generator(device=dev); gen.manual_seed(1000 + seed)
        g2["snaps"] = {k: mask_snaps(v, keep=2.0 / 3.0, gen=gen) for k, v in g["snaps"].items()}
        return g2
    kind, r = cond.split(":"); j = RELS.index(r)
    g2["snaps"] = {k: mask_snaps(v, rel_idx=j) for k, v in g["snaps"].items()} if kind in ("graph", "full") else g["snaps"]
    if kind == "full":
        cols = [i for i, nm in enumerate(all_cols) if nm.startswith(r + "_")]
        x2 = g["x"].clone(); x2[:, cols] = 0.0                 # standardized features: 0 == training mean
        g2["x"] = x2
    return g2


@torch.no_grad()
def eval_cond(model, cuts, cond, seed):
    model.eval(); rows = []
    for c in cuts:
        g2 = masked_graph(G[c], cond, seed)
        rows += metrics_rows(c, G[c], model(g2).cpu().numpy(), dict(condition=cond))
    return rows


CONDS_G = ["none"] + [f"{k}:{r}" for k in ("graph", "full") for r in RELS] + ["randedge"]
CONDS_M = ["none"] + [f"full:{r}" for r in RELS]
d = dict(train=cut["train"], val=cut["val"], test=cut["test"])
print(f"main protocol: train {[int(c) for c in d['train']]} | val {[int(c) for c in d['val']]} | test {[int(c) for c in d['test']]}")
rows = []
for name, cfg in VARIANTS.items():
    i = len(col_ix[cfg["follow"]])
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = Net(cfg, i).to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
        t = time.time(); best, best_state, bad = -1, None, 0
        for ep in range(1, EPOCHS + 1):
            model.train()
            for c in np.random.permutation(d["train"]):
                g = G[c]; opt.zero_grad(); loss = F.mse_loss(model(g), g["y"]); loss.backward(); opt.step()
            if ep % EVAL_EVERY == 0 or ep == EPOCHS:
                v = evaluate(model, d["val"]).ndcg.mean()
                if v > best: best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= PATIENCE: break
        model.load_state_dict(best_state)
        for cond in (CONDS_M if cfg["kind"] == "mlp" else CONDS_G):
            r = pd.DataFrame(eval_cond(model, d["test"], cond, seed)); r["model"] = name; r["seed"] = seed; rows.append(r)
        base = pd.concat(rows[-len(CONDS_M if cfg["kind"] == "mlp" else CONDS_G):])
        b0 = base[base.condition == "none"].ndcg.mean()
        print(f"{name:18s} seed {seed}: test NDCG {b0:.3f} | " + " ".join(f"{c}={base[base.condition==c].ndcg.mean()-b0:+.3f}" for c in base.condition.unique() if c != "none") + f" ({time.time()-t:.0f}s)", flush=True)

M = pd.concat(rows); M.to_csv(f"{OUT}/relation_masking_metrics.csv", index=False)
from scipy import stats
pd.set_option("display.width", 240)
summ = []
for name in VARIANTS:
    m = M[M.model == name]
    ps = m.groupby(["condition", "target", "cutoff_h"])[["ndcg", "emg_ndcg"]].mean().reset_index()      # seed-average
    for metric in ["ndcg", "emg_ndcg"]:
        base = ps[ps.condition == "none"].set_index(["target", "cutoff_h"])[metric]
        drop = {c: (base - ps[ps.condition == c].set_index(["target", "cutoff_h"])[metric]) for c in ps.condition.unique() if c != "none"}
        tab = pd.DataFrame({c: v.groupby("target").mean() for c, v in drop.items()}).T[RELS].round(4)
        print(f"\n== {name}: mean DROP in {metric} after masking (rows) per target (cols); positive = worse ==\n", tab.to_string())
        for kind in ("graph", "full"):
            if not all(f"{kind}:{r}" in drop for r in RELS): continue
            diffs = []
            for T in RELS:
                own = drop[f"{kind}:{T}"].xs(T, level="target")
                oth = sum(drop[f"{kind}:{R}"].xs(T, level="target") for R in RELS if R != T) / 2.0
                df_ = (own - oth).dropna(); diffs.append(df_)
                summ.append(dict(model=name, metric=metric, mask=kind, target=T, own_minus_other=df_.mean(),
                                 p=stats.ttest_1samp(df_, 0).pvalue if len(df_) > 2 else np.nan, wins=int((df_ > 0).sum()), n=len(df_)))
            allc = sum(diffs) / len(diffs)
            summ.append(dict(model=name, metric=metric, mask=kind, target="ALL", own_minus_other=allc.mean(),
                             p=stats.ttest_1samp(allc, 0).pvalue if len(allc) > 2 else np.nan, wins=int((allc > 0).sum()), n=len(allc)))
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/relation_masking_summary.csv", index=False)
print("\n== relation-dependence test: drop from masking the TARGET's own relation minus mean drop from masking the other two ==")
print(S.round(4).to_string(index=False))
