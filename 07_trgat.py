"""07_trgat.py -- PDF Project 3, Task 4: Temporal Relation-Aware Graph Attention Network (TR-GAT) + ablations.
Idea ("influence is relation-dependent and time-dependent"):
  * history window [c-24h, c) split into S=4 six-hour SNAPSHOTS; in each snapshot, edges per relation type
    (RT/RE/MT x in/out = 6 types) carry log-count edge features
  * per relation type: its own weights + its own attention over neighbours (GAT-style, edge-feature aware)
  * node-specific RELATION GATE beta_k(u): learned softmax over relation types -> how much each relation matters for user u
  * GRU over the 4 snapshot embeddings -> temporal dynamics; head on [GRU state || static features] -> predicts
    log1p(future RT / RE / MT received) (multi-task)
  * optional static follow features (followers, following, PageRank): neighbours' audience becomes visible to attention
Variants (ablations required by the PDF): MLP, MLP+follow, TR-GAT, -gate, -temporal (S=1), -attention (mean agg), +follow.
Also saves mean relation weights beta among each target's true top-100 users, by time regime.
Env QUICK=1: 1 seed, 8 epochs, fewer variants (smoke test).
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
OUT = "trgat_out"
RELS, HIST_H, K = ["RT", "RE", "MT"], 24, 100
TYPES = [f"{r}_{d}" for r in RELS for d in ("in", "out")]      # in: engager -> target ; out: target -> engaged user
HID, DROPOUT, LR, WD = 64, 0.2, 3e-3, 1e-5
QUICK = os.environ.get("QUICK") == "1"
EPOCHS, EVAL_EVERY, PATIENCE = (8 if QUICK else 80), 4, 5
SEEDS = [0] if QUICK else [0, 1, 2]
VARIANTS = {
    "MLP":               dict(kind="mlp", follow=False),
    "MLP+follow":        dict(kind="mlp", follow=True),
    "TR-GAT":            dict(kind="tr", S=4, attn=True, gate=True, follow=False),
    "TR-GAT -gate":      dict(kind="tr", S=4, attn=True, gate=False, follow=False),
    "TR-GAT -temporal":  dict(kind="tr", S=1, attn=True, gate=True, follow=False),
    "TR-GAT -attention": dict(kind="tr", S=4, attn=False, gate=True, follow=False),
    "TR-GAT +follow":    dict(kind="tr", S=4, attn=True, gate=True, follow=True),
}
if QUICK:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in ("MLP", "TR-GAT", "TR-GAT +follow")}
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
                raw=g[[f"y_{r}" for r in RELS]].values.astype(float), split=g.split.iloc[0], regime=g.regime.iloc[0],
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
    def __init__(s, i, o, attn, gate):
        super().__init__()
        nt = len(TYPES); s.attn, s.gate, s.o = attn, gate, o
        s.Ws = nn.Linear(i, o)
        s.Wk = nn.ModuleList([nn.Linear(i, o, bias=False) for _ in range(nt)])
        s.a_src = nn.Parameter(torch.randn(nt, o) * 0.1); s.a_dst = nn.Parameter(torch.randn(nt, o) * 0.1)
        s.we = nn.Parameter(torch.zeros(nt))
        s.g_self, s.g_msg, s.g_out = nn.Linear(o, o // 2), nn.Linear(o, o // 2, bias=False), nn.Linear(o // 2, 1)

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
                deg = torch.bincount(dst, minlength=n).float()
                a = 1.0 / deg[dst]
            ms.append(torch.zeros(n, s.o, device=x.device).index_add(0, dst, hk[src] * a[:, None]))
            has.append(torch.bincount(dst, minlength=n) > 0)
        M, H = torch.stack(ms, 1), torch.stack(has, 1)                      # [n,T,o], [n,T]
        if s.gate:
            sc = s.g_out(torch.tanh(s.g_self(selfh)[:, None, :] + s.g_msg(M))).squeeze(-1)
            beta = torch.softmax(sc.masked_fill(~H, -1e9), 1) * H.any(1, keepdim=True)
        else:
            beta = H.float() / H.sum(1, keepdim=True).clamp(min=1)
        return F.relu(selfh + (beta[:, :, None] * M).sum(1)), beta


class Net(nn.Module):
    def __init__(s, cfg, i):
        super().__init__()
        s.cfg = cfg; s.i = i
        if cfg["kind"] == "mlp":
            s.enc = nn.Sequential(nn.Linear(i, HID), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HID, HID), nn.ReLU(), nn.Dropout(DROPOUT))
        else:
            s.layer = TRLayer(i + 2 * len(RELS), HID, cfg["attn"], cfg["gate"])
            if cfg["S"] > 1: s.gru = nn.GRU(HID, HID, batch_first=True)
        s.head = nn.Sequential(nn.Linear(HID + i, HID), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HID, len(RELS)))
        s.last_beta = None

    def forward(s, g):
        x = g["x"][:, col_ix[s.cfg["follow"]]]
        if s.cfg["kind"] == "mlp":
            h = s.enc(x)
        else:
            hs, bs = [], []
            for sn in g["snaps"][s.cfg["S"]]:
                xin = torch.cat([x, sn["local"]], 1)
                hh, b = checkpoint(s.layer, xin, sn["edges"], use_reentrant=False) if s.training else s.layer(xin, sn["edges"]); hs.append(F.dropout(hh, DROPOUT, s.training)); bs.append(b)
            s.last_beta = torch.stack(bs, 0).mean(0).detach()
            h = s.gru(torch.stack(hs, 1))[1][0] if s.cfg["S"] > 1 else hs[0]
        return s.head(torch.cat([h, x], 1))


def ndcg_recall(score, truth, k):
    order = np.lexsort((np.arange(len(score)), -score)); top = order[:k]
    disc = 1.0 / np.log2(np.arange(2, len(top) + 2)); ideal = np.sort(truth)[::-1][:k]
    ndcg = (truth[top] * disc).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12)
    kk = min(k, int((truth > 0).sum()))
    rec = len(set(np.argsort(-truth, kind="stable")[:kk]) & set(top.tolist())) / kk if kk else np.nan
    return ndcg, rec


@torch.no_grad()
def evaluate(model, split):
    model.eval(); res = []
    for c in cut[split]:
        g = G[c]; p = model(g).cpu().numpy()
        for j, r in enumerate(RELS):
            truth = g["raw"][:, j]; nd, rc = ndcg_recall(p[:, j].astype(float), truth, K)
            ap = average_precision_score(truth > 0, p[:, j]) if (truth > 0).any() else np.nan
            res.append(dict(cutoff_h=c, split=split, regime=g["regime"], target=r, ndcg=nd, recall=rc, ap=ap))
    return pd.DataFrame(res)


@torch.no_grad()
def beta_analysis(model, seed):
    """mean relation gate among each target's true top-100 users, per cutoff regime (all 22 cutoffs)."""
    model.eval(); rows = []
    for c, g in G.items():
        model(g); b = model.last_beta.cpu().numpy()
        for j, r in enumerate(RELS):
            top = np.argsort(-g["raw"][:, j], kind="stable")[:K]
            top = top[g["raw"][top, j] > 0]
            if len(top) == 0: continue
            rows.append(dict(seed=seed, cutoff_h=c, regime=g["regime"], target=r, **{t: b[top, k].mean() for k, t in enumerate(TYPES)}))
    return pd.DataFrame(rows)


rows, curves, betas = [], [], []
for name, cfg in VARIANTS.items():
    i = len(col_ix[cfg["follow"]])
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = Net(cfg, i).to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
        best, best_state, bad, t = -1, None, 0, time.time()
        for ep in range(1, EPOCHS + 1):
            model.train()
            for c in np.random.permutation(cut["train"]):
                g = G[c]; opt.zero_grad(); loss = F.mse_loss(model(g), g["y"]); loss.backward(); opt.step()
            if ep % EVAL_EVERY == 0 or ep == EPOCHS:
                v = evaluate(model, "val").ndcg.mean()
                curves.append(dict(model=name, seed=seed, epoch=ep, val_ndcg=v, train_loss=float(loss)))
                if v > best: best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= PATIENCE: break
        model.load_state_dict(best_state)
        for sp_ in ["val", "test"]:
            r = evaluate(model, sp_); r["model"] = name; r["seed"] = seed; rows.append(r)
        if name in ("TR-GAT", "TR-GAT +follow"):
            b = beta_analysis(model, seed); b["model"] = name; betas.append(b)
        print(f"{name:18s} seed {seed}: best val {best:.3f} ({time.time()-t:.0f}s, params={sum(p.numel() for p in model.parameters())})", flush=True)

M = pd.concat(rows); M.to_csv(f"{OUT}/trgat_cutoff_metrics.csv", index=False)
pd.DataFrame(curves).to_csv(f"{OUT}/trgat_training_curves.csv", index=False)
pd.set_option("display.width", 240)
ps = M[M.split == "test"].groupby(["model", "seed", "target"]).ndcg.mean().reset_index()
agg = ps.groupby(["model", "target"]).ndcg.agg(["mean", "std"]).round(3)
order = [v for v in VARIANTS]
print("\n== TEST NDCG@%d mean over seeds ==\n" % K, agg["mean"].unstack().reindex(order).to_string())
print("\n== TEST NDCG@%d std over seeds ==\n" % K, agg["std"].unstack().fillna(0).reindex(order).to_string())
print("\n== TEST Recall@%d / AP ==\n" % K, M[M.split == "test"].groupby(["model", "target"])[["recall", "ap"]].mean().round(3).to_string())
if betas:
    B = pd.concat(betas); B.to_csv(f"{OUT}/relation_gates.csv", index=False)
    for nm in B.model.unique():
        p = B[B.model == nm].groupby(["regime", "target"])[TYPES].mean().round(3)
        print(f"\n== {nm}: mean relation gate beta among each target's true top-{K} users ==\n", p.to_string())
