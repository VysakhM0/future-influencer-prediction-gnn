"""06_gnn_baselines.py -- PDF Project 3, Task 3: GCN, GAT, R-GCN (+ MLP no-graph control), pure PyTorch.
Per cutoff c: nodes = candidate users (seen in history [c-24h, c)); node features = historical features (script 02);
edges = historical RT / RE / MT interactions (actor -> target). Multi-task output: predicts log1p(future RT/RE/MT received).
 - MLP  : same features, no graph (isolates the value of graph structure)
 - GCN  : merged symmetric graph (RT+RE+MT), symmetric normalisation + self-loops
 - GAT  : same merged graph, 4-head attention
 - RGCN : 6 relation types (RT/RE/MT x in/out), per-relation weights, mean aggregation + self weight
All models: 2 layers, hidden 64, same head [h || x] (skip) so differences come from the graph encoder.
Selection: best validation mean NDCG@100; report test. Per-cutoff test metrics saved for paired significance tests.
Env: QUICK=1 -> 1 seed, 12 epochs (smoke test).
"""
import os, time, copy, warnings
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import average_precision_score
warnings.filterwarnings("ignore")

# ---- config ----
RAW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-activity_time.txt"
CLEAN = "audit_out/activity_clean.csv.gz"
TABLE = "forecast_out/forecast_table.csv.gz"
OUT = "gnn_out"
RELS, HIST_H, K = ["RT", "RE", "MT"], 24, 100
HID, DROPOUT, LR, WD = 64, 0.2, 3e-3, 1e-5
QUICK = os.environ.get("QUICK") == "1"
EPOCHS, EVAL_EVERY, PATIENCE = (12 if QUICK else 80), 4, 5
SEEDS = [0] if QUICK else [0, 1, 2]
MODELS = ["MLP", "GCN", "GAT", "RGCN"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(TABLE)
if os.path.exists(CLEAN):
    ev = pd.read_csv(CLEAN)
else:
    ev = pd.read_csv(RAW, sep=r"\s+", header=None, names=["actor_id", "target_id", "timestamp", "relation"], on_bad_lines="error")
    ev = ev[ev.relation.isin(RELS)]
ev = ev[ev.actor_id != ev.target_id]
ev["t"] = (ev.timestamp - ev.timestamp.min()) / 3600.0

feat_cols = [c for r in RELS for c in df.columns if c.startswith(f"{r}_") and not c.startswith("y_")]
# standardisation statistics from TRAIN rows only
Xall = np.log1p(df[feat_cols].values.astype(np.float32))
trm = (df.split == "train").values
mu, sd = Xall[trm].mean(0), Xall[trm].std(0) + 1e-6
df_idx = {c: np.where(df.cutoff_h.values == c)[0] for c in df.cutoff_h.unique()}


def pair_idx(el, a, b):
    return torch.from_numpy(np.searchsorted(el, a)).long(), torch.from_numpy(np.searchsorted(el, b)).long()


def build(c):
    ix = df_idx[c]; g = df.iloc[ix]; el = g.user_id.values
    assert np.all(np.diff(el) > 0)
    n = len(el)
    h = ev[(ev.t >= c - HIST_H) & (ev.t < c)]
    rel_edges, merged = [], []
    for r in RELS:
        hr = h[h.relation == r][["actor_id", "target_id"]].drop_duplicates()
        s, d = pair_idx(el, hr.actor_id.values, hr.target_id.values)
        for (a, b) in [(s, d), (d, s)]:                    # "in": actor->target ; "out": target->actor
            deg = torch.bincount(b, minlength=n).float()
            w = 1.0 / deg[b].clamp(min=1)
            rel_edges.append((a.to(dev), b.to(dev), w.to(dev)))
        merged += [(s, d), (d, s)]
    ms = torch.cat([m[0] for m in merged] + [torch.arange(n)]); md = torch.cat([m[1] for m in merged] + [torch.arange(n)])
    key = torch.unique(ms * n + md); ms, md = key // n, key % n           # dedupe, includes self loops
    deg = torch.bincount(md, minlength=n).float()
    gcn_w = (deg[ms] * deg[md]).pow(-0.5)
    x = torch.from_numpy((Xall[ix] - mu) / sd)
    y = torch.from_numpy(np.log1p(g[[f"y_{r}" for r in RELS]].values.astype(np.float32)))
    return dict(n=n, x=x.to(dev), y=y.to(dev), rel=rel_edges, ms=ms.to(dev), md=md.to(dev), gcn_w=gcn_w.to(dev),
                raw=g[[f"y_{r}" for r in RELS]].values.astype(float), split=g.split.iloc[0], regime=g.regime.iloc[0])


t0 = time.time()
G = {c: build(c) for c in sorted(df_idx)}
print(f"built {len(G)} graphs in {time.time()-t0:.0f}s on {dev}; features={len(feat_cols)}", flush=True)
cut = {s: [c for c in G if G[c]["split"] == s] for s in ["train", "val", "test"]}


# ---------------- models ----------------
class Encoder(nn.Module):
    def __init__(s, kind, i):
        super().__init__()
        s.kind = kind
        if kind == "MLP":
            s.l = nn.ModuleList([nn.Linear(i, HID), nn.Linear(HID, HID)])
        elif kind == "GCN":
            s.l = nn.ModuleList([nn.Linear(i, HID), nn.Linear(HID, HID)])
        elif kind == "GAT":
            s.heads = 4; s.hd = HID // s.heads
            s.W = nn.ModuleList([nn.Linear(i, HID, bias=False), nn.Linear(HID, HID, bias=False)])
            s.asrc = nn.ParameterList([nn.Parameter(torch.randn(s.heads, s.hd) * 0.1) for _ in range(2)])
            s.adst = nn.ParameterList([nn.Parameter(torch.randn(s.heads, s.hd) * 0.1) for _ in range(2)])
        elif kind == "RGCN":
            nr = 2 * len(RELS)
            s.W0 = nn.ModuleList([nn.Linear(i, HID), nn.Linear(HID, HID)])
            s.Wr = nn.ModuleList([nn.ModuleList([nn.Linear(d, HID, bias=False) for _ in range(nr)]) for d in (i, HID)])

    def gat(s, k, x, g):
        n = x.shape[0]; H, D = s.heads, s.hd
        h = s.W[k](x).view(n, H, D)
        e = F.leaky_relu((h * s.asrc[k]).sum(-1)[g["ms"]] + (h * s.adst[k]).sum(-1)[g["md"]], 0.2)
        with torch.no_grad():
            m = torch.full((n, H), -1e9, device=x.device).scatter_reduce(0, g["md"][:, None].expand(-1, H), e, "amax", include_self=True)
        w = torch.exp(e - m[g["md"]])
        den = torch.zeros(n, H, device=x.device).index_add(0, g["md"], w)
        a = F.dropout(w / (den[g["md"]] + 1e-16), DROPOUT, s.training)
        return torch.zeros(n, H, D, device=x.device).index_add(0, g["md"], h[g["ms"]] * a[:, :, None]).reshape(n, -1)

    def forward(s, x, g):
        n = x.shape[0]
        for k in range(2):
            if s.kind == "MLP":
                x = F.relu(s.l[k](x))
            elif s.kind == "GCN":
                hx = s.l[k](x)
                x = F.relu(torch.zeros_like(hx).index_add(0, g["md"], hx[g["ms"]] * g["gcn_w"][:, None]))
            elif s.kind == "GAT":
                x = F.elu(s.gat(k, x, g))
            else:
                out = s.W0[k](x)
                for r, (a, b, w) in enumerate(g["rel"]):
                    out = out.index_add(0, b, s.Wr[k][r](x)[a] * w[:, None])
                x = F.relu(out)
            x = F.dropout(x, DROPOUT, s.training)
        return x


class Net(nn.Module):
    def __init__(s, kind, i):
        super().__init__()
        s.enc = Encoder(kind, i)
        s.head = nn.Sequential(nn.Linear(HID + i, HID), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HID, len(RELS)))

    def forward(s, g):
        return s.head(torch.cat([s.enc(g["x"], g), g["x"]], 1))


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
            truth = g["raw"][:, j]
            nd, rc = ndcg_recall(p[:, j].astype(float), truth, K)
            ap = average_precision_score(truth > 0, p[:, j]) if (truth > 0).any() else np.nan
            res.append(dict(cutoff_h=c, split=split, regime=g["regime"], target=r, ndcg=nd, recall=rc, ap=ap))
    return pd.DataFrame(res)


rows, curves = [], []
for kind in MODELS:
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = Net(kind, len(feat_cols)).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
        best, best_state, bad, t = -1, None, 0, time.time()
        for ep in range(1, EPOCHS + 1):
            model.train()
            for c in np.random.permutation(cut["train"]):
                g = G[c]; opt.zero_grad()
                loss = F.mse_loss(model(g), g["y"]); loss.backward(); opt.step()
            if ep % EVAL_EVERY == 0 or ep == EPOCHS:
                v = evaluate(model, "val").ndcg.mean()
                curves.append(dict(model=kind, seed=seed, epoch=ep, val_ndcg=v, train_loss=float(loss)))
                if v > best: best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= PATIENCE: break
        model.load_state_dict(best_state)
        for sp_ in ["val", "test"]:
            r = evaluate(model, sp_); r["model"] = kind; r["seed"] = seed; rows.append(r)
        print(f"{kind:5s} seed {seed}: best val NDCG {best:.3f}  ({time.time()-t:.0f}s, "
              f"params={sum(p.numel() for p in model.parameters())})", flush=True)

M = pd.concat(rows); M.to_csv(f"{OUT}/gnn_cutoff_metrics.csv", index=False)
pd.DataFrame(curves).to_csv(f"{OUT}/gnn_training_curves.csv", index=False)
pd.set_option("display.width", 220)
per_seed = M[M.split == "test"].groupby(["model", "seed", "target"]).ndcg.mean().reset_index()
agg = per_seed.groupby(["model", "target"]).ndcg.agg(["mean", "std"]).round(3)
print("\n== TEST NDCG@%d (mean over seeds) ==\n" % K, agg["mean"].unstack().to_string())
print("\n== TEST NDCG@%d (std over seeds) ==\n" % K, agg["std"].unstack().fillna(0).to_string())
print("\n== TEST Recall@%d / AP ==\n" % K, M[M.split == "test"].groupby(["model", "target"])[["recall", "ap"]].mean().round(3).to_string())
ref = "ml_out/ml_metrics.csv"
if os.path.exists(ref):
    R = pd.read_csv(ref); R = R[(R.split == "test") & (R.model.isin(["HistCount", "RandomForest", "XGBoost"]))]
    R = R[(R.featset == "all_relations") | (R.model == "HistCount")]
    print("\n== reference (script 05) TEST NDCG@%d ==\n" % K, R.groupby(["model", "target"]).ndcg.mean().unstack().round(3).to_string())
