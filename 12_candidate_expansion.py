"""12_candidate_expansion.py -- step 3: does the follow graph help for users NOT seen in the history window?
Problem: 32-51% of future events go to users with no activity in [c-24h, c), so the original candidate set cannot reach them.
Two candidate sets, same models, same features, same training protocol ('main', MSE, 3 seeds, early stopping on validation):
  orig : users seen in history (as in 08-11)
  exp  : orig + the top EXTRA (default 20000) UNSEEN users who are followed by the most history-active actors
         (rule uses only history + the static follow graph; no future information)
Extra features for ALL candidates in BOTH sets (so the sets differ only in who is a candidate):
  {R}_fa  = number of users who performed relation R in history and follow this user (follow edge: actor -> user)
  {R}_wfa = sum over those followers of log1p(# of R events they performed)
Metrics: ndcg/emg_ndcg (ideal = best candidate, as before) AND global gndcg/emg_gndcg (ideal = best of ALL users, so both sets are comparable).
Models: HistCount, FolActive baselines, MLP+follow, TR-GAT +follow, TR-GAT-TS +follow.
Conditions at test time: none, graph:R, full:R, randedge (as in 11) and nofollow (follow_* and fa/wfa features zeroed).
Outputs: cand_out/cand_metrics.csv, cand_summary.csv (paired tests), cand_masking_summary.csv, cand_coverage.csv.  Env QUICK=1 -> smoke test.
Derived from 11 (docstring there).
"""

import os, time, copy, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import average_precision_score
from scipy import stats
warnings.filterwarnings("ignore")

# ---- config ----
RAW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-activity_time.txt"
CLEAN = "audit_out/activity_clean.csv.gz"
TABLE = "forecast_out/forecast_table.csv.gz"
FOLLOW_NPZ = "layers_out/layer_follow.npz"
OUT = "cand_out"
QUICK = os.environ.get("QUICK") == "1"
EXTRA = int(os.environ.get("EXTRA", 3000 if QUICK else 20000))   # unseen users added per cutoff
K_EXCL = 100
RELS, HIST_H, HORIZON_H, K = ["RT", "RE", "MT"], 24, 12, 100
TYPES = [f"{r}_{d}" for r in RELS for d in ("in", "out")]
HID, DROPOUT, LR, WD = 64, 0.2, 3e-3, 1e-5
EPOCHS, EVAL_EVERY, PATIENCE = (8 if QUICK else 80), 4, 5
SEEDS = [0] if QUICK else [0, 1, 2]
VARIANTS = {
    "MLP+follow":        dict(kind="mlp", follow=True),
    "TR-GAT +follow":    dict(kind="tr", S=4, attn=True, gate=True, ts=False, follow=True),
    "TR-GAT-TS +follow": dict(kind="tr", S=4, attn=True, gate=True, ts=True, follow=True),
}
if QUICK:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in ("MLP+follow", "TR-GAT-TS +follow")}
SETS = ["orig", "exp"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(TABLE)
hist_cols = [c for r in RELS for c in df.columns if c.startswith(f"{r}_") and not c.startswith("y_")]
FOLLOW_COLS = ["follow_in_degree", "follow_out_degree", "follow_pagerank"]
FA_COLS = [f"{r}_fa" for r in RELS] + [f"{r}_wfa" for r in RELS]
all_cols = hist_cols + FOLLOW_COLS + FA_COLS
NH, NF = len(hist_cols), len(FOLLOW_COLS)

# ---- follow graph (edge i->j : i follows j) ----
z = np.load(FOLLOW_NPZ); fs, fd = z["src"], z["dst"]
fids = np.unique(np.concatenate([fs, fd])); nF = len(fids)
A = sp.csr_matrix((np.ones(len(fs), np.float32), (np.searchsorted(fids, fs), np.searchsorted(fids, fd))), shape=(nF, nF))
AT = A.T.tocsr()                                   # AT.dot(v)[j] = sum_i A[i,j] v[i]  = sum over followers i of j
fout = np.asarray(A.sum(axis=1)).ravel(); fin = np.asarray(A.sum(axis=0)).ravel()
inv = np.divide(1.0, fout, out=np.zeros(nF), where=fout > 0); P = sp.diags(inv) @ A; xp = np.full(nF, 1.0 / nF)
for _ in range(100):
    xn = 0.85 * (P.T @ xp + xp[fout == 0].sum() / nF) + 0.15 / nF
    if np.abs(xn - xp).sum() < 1e-9: xp = xn; break
    xp = xn
FSTAT = np.stack([fin, fout, xp * nF], 1).astype(np.float32)
del P, z, fs, fd


def fpos(users):
    p = np.searchsorted(fids, users); p = np.minimum(p, nF - 1)
    return p, fids[p] == users


if os.path.exists(CLEAN):
    ev = pd.read_csv(CLEAN)
else:
    ev = pd.read_csv(RAW, sep=r"\s+", header=None, names=["actor_id", "target_id", "timestamp", "relation"], on_bad_lines="error")
    ev = ev[ev.relation.isin(RELS)]
ev = ev[ev.actor_id != ev.target_id]
ev["t"] = (ev.timestamp - ev.timestamp.min()) / 3600.0

df_idx = {c: np.where(df.cutoff_h.values == c)[0] for c in df.cutoff_h.unique()}
if QUICK:
    df_idx = {c: v for c, v in df_idx.items() if c <= 78 or c >= 120}
DISC = 1.0 / np.log2(np.arange(2, K + 2))


def dcg_ideal(vals):
    v = np.sort(vals)[::-1][:K]; return float((v * DISC[:len(v)]).sum())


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
    """returns {set: graph dict with raw log1p features (numpy, standardised later)}, coverage rows"""
    gs = df.iloc[df_idx[c]]; seen = gs.user_id.values
    h = ev[(ev.t >= c - HIST_H) & (ev.t < c)]; f = ev[(ev.t >= c) & (ev.t < c + HORIZON_H)]
    fa = np.zeros((nF, 3), np.float32); wfa = np.zeros((nF, 3), np.float32)
    for j, r in enumerate(RELS):
        perf = h[h.relation == r].groupby("actor_id").size()
        p, ok = fpos(perf.index.values); ind = np.zeros(nF, np.float32); w = np.zeros(nF, np.float32)
        ind[p[ok]] = 1.0; w[p[ok]] = np.log1p(perf.values[ok])
        fa[:, j] = AT.dot(ind); wfa[:, j] = AT.dot(w)
    pa, oka = fpos(np.unique(h.actor_id.values)); ind = np.zeros(nF, np.float32); ind[pa[oka]] = 1.0
    cnt = AT.dot(ind)
    ps, oks = fpos(seen); cnt[ps[oks]] = 0.0                       # extras must be UNSEEN
    top = np.argsort(-cnt)[:EXTRA]; top = top[cnt[top] > 0]
    extras = fids[top]
    gy = {r: f[f.relation == r].target_id.value_counts() for r in RELS}
    out, cov = {}, []
    for sname in SETS:
        el = np.union1d(seen, extras) if sname == "exp" else seen
        n = len(el); raw = np.zeros((n, len(all_cols)), np.float32)
        pos = np.searchsorted(el, seen); raw[pos, :NH] = gs[hist_cols].values.astype(np.float32)
        pf, okf = fpos(el)
        raw[okf, NH:NH + NF] = FSTAT[pf[okf]]
        raw[okf, NH + NF:NH + NF + 3] = fa[pf[okf]]; raw[okf, NH + NF + 3:] = wfa[pf[okf]]
        y = np.stack([gy[r].reindex(el, fill_value=0).values for r in RELS], 1).astype(np.float32)
        hist = np.zeros((n, 3)); hist[pos] = gs[[f"{r}_received" for r in RELS]].values.astype(float)
        excl = [np.lexsort((np.arange(n), -hist[:, j]))[:K_EXCL] for j in range(3)]
        gi, gie = [], []
        for j, r in enumerate(RELS):
            gi.append(dcg_ideal(gy[r].values.astype(float)))
            gie.append(dcg_ideal(gy[r].drop(el[excl[j]], errors="ignore").values.astype(float)))
            cov.append(dict(cutoff_h=c, set=sname, target=r, n_cand=n, covered=float(gy[r].reindex(el, fill_value=0).sum() / max(gy[r].sum(), 1))))
        out[sname] = dict(n=n, xraw=np.log1p(raw), y=y, raw=y.astype(float), hist=hist, excl=excl, gi=gi, gie=gie,
                          split=gs.split.iloc[0], regime=gs.regime.iloc[0], el=el, h=h)
    return out, cov


t0 = time.time(); Gb, covrows = {}, []
for c in sorted(df_idx):
    o, cv = build(c); Gb[c] = o; covrows += cv
COV = pd.DataFrame(covrows); COV.to_csv(f"{OUT}/cand_coverage.csv", index=False)
print(f"built features in {time.time()-t0:.0f}s | EXTRA={EXTRA}", flush=True)
trc = [c for c in Gb if Gb[c]["orig"]["split"] == "train"]
Xtr = np.concatenate([Gb[c]["orig"]["xraw"] for c in trc]); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; del Xtr
G = {s: {} for s in SETS}
for c in sorted(Gb):
    for s in SETS:
        g = Gb[c][s]
        G[s][c] = dict(n=g["n"], x=torch.from_numpy((g["xraw"] - mu) / sd).float().to(dev), y=torch.from_numpy(np.log1p(g["y"])).to(dev),
                       raw=g["raw"], hist=g["hist"], excl=g["excl"], gi=g["gi"], gie=g["gie"], split=g["split"], regime=g["regime"],
                       fa=g["xraw"][:, NH + NF:NH + NF + 3],
                       snaps={1: make_snaps(g["h"], g["el"], g["n"], c, 1), 4: make_snaps(g["h"], g["el"], g["n"], c, 4)})
    del Gb[c]
print(f"built graphs in {time.time()-t0:.0f}s on {dev}; features={len(all_cols)}", flush=True)
print(COV.groupby(["set", "target"]).covered.mean().unstack().round(3).to_string(), flush=True)
cut = {s: [c for c in G["orig"] if G["orig"][c]["split"] == s] for s in ["train", "val", "test"]}
if QUICK:
    cut = {"train": [c for c in G["orig"] if c <= 78], "val": [120, 126], "test": [c for c in G["orig"] if c >= 132]}
col_ix = list(range(len(all_cols)))
NOFOL = list(range(NH, len(all_cols)))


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
        x = g["x"]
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
    disc = DISC[:len(top)]; ideal = np.sort(truth)[::-1][:k]
    ndcg = (truth[top] * disc).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12)
    kk = min(k, int((truth > 0).sum()))
    rec = len(set(np.argsort(-truth, kind="stable")[:kk]) & set(top.tolist())) / kk if kk else np.nan
    return ndcg, rec


def dcg_top(sc, truth):
    top = np.lexsort((np.arange(len(sc)), -sc))[:K]
    return float((truth[top] * DISC[:len(top)]).sum())


def metrics_rows(c, g, P, extra):
    res = []
    for j, r in enumerate(RELS):
        truth, sc = g["raw"][:, j], P[:, j].astype(float)
        nd, rc = ndcg_recall(sc, truth, K)
        ap = average_precision_score(truth > 0, sc) if (truth > 0).any() else np.nan
        keep = np.ones(len(sc), bool); keep[g["excl"][j]] = False
        nde, rce = ndcg_recall(sc[keep], truth[keep], K)
        res.append(dict(cutoff_h=c, regime=g["regime"], target=r, ndcg=nd, recall=rc, ap=ap, emg_ndcg=nde, emg_recall=rce,
                        gndcg=dcg_top(sc, truth) / max(g["gi"][j], 1e-12),
                        emg_gndcg=dcg_top(sc[keep], truth[keep]) / max(g["gie"][j], 1e-12), **extra))
    return res


@torch.no_grad()
def evaluate(model, S, cuts):
    model.eval(); rows = []
    for c in cuts: rows += metrics_rows(c, G[S][c], model(G[S][c]).cpu().numpy(), {})
    return pd.DataFrame(rows)


def mask_snaps(snaps, rel_idx=None, keep=None, gen=None):
    out = []
    for sn in snaps:
        edges = []
        for k, (a, b, ef) in enumerate(sn["edges"]):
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
    if cond == "nofollow":
        x2 = g["x"].clone(); x2[:, NOFOL] = ((0.0 - torch.from_numpy(mu[NOFOL]).to(dev)) / torch.from_numpy(sd[NOFOL]).to(dev))   # raw 0 -> standardised
        g2["x"] = x2; return g2
    kind, r = cond.split(":"); j = RELS.index(r)
    g2["snaps"] = {k: mask_snaps(v, rel_idx=j) for k, v in g["snaps"].items()}
    if kind == "full":
        cols = [i for i, nm in enumerate(all_cols) if nm.startswith(r + "_")]
        x2 = g["x"].clone(); x2[:, cols] = 0.0
        g2["x"] = x2
    return g2


@torch.no_grad()
def eval_cond(model, S, cuts, cond, seed):
    model.eval(); rows = []
    for c in cuts:
        rows += metrics_rows(c, G[S][c], model(masked_graph(G[S][c], cond, seed)).cpu().numpy(), dict(condition=cond))
    return rows


# ---- baselines (test cutoffs) ----
rows = []
for S in SETS:
    for c in cut["test"]:
        g = G[S][c]
        for nm, P in [("HistCount", g["hist"]), ("FolActive", g["fa"]),
                      ("Hist|FolActive", g["hist"] * 1e4 + g["fa"])]:     # history first, follow-activity as tiebreak (unseen users ranked by followers)
            r = pd.DataFrame(metrics_rows(c, g, np.asarray(P, float), dict(condition="none"))); r["model"] = nm; r["set"] = S; r["seed"] = 0; rows.append(r)

CONDS_G = ["none"] + [f"{k}:{r}" for k in ("graph", "full") for r in RELS] + ["randedge", "nofollow"]
CONDS_M = ["none"] + [f"full:{r}" for r in RELS] + ["nofollow"]
print(f"train {[int(c) for c in cut['train']]} | val {[int(c) for c in cut['val']]} | test {[int(c) for c in cut['test']]}")
for S in SETS:
    for name, cfg in VARIANTS.items():
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = Net(cfg, len(col_ix)).to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
            t = time.time(); best, best_state, bad = -1, None, 0
            for ep in range(1, EPOCHS + 1):
                model.train()
                for c in np.random.permutation(cut["train"]):
                    g = G[S][c]; opt.zero_grad(); F.mse_loss(model(g), g["y"]).backward(); opt.step()
                if ep % EVAL_EVERY == 0 or ep == EPOCHS:
                    v = evaluate(model, S, cut["val"]).gndcg.mean()
                    if v > best: best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
                    else:
                        bad += 1
                        if bad >= PATIENCE: break
            model.load_state_dict(best_state)
            conds = CONDS_M if cfg["kind"] == "mlp" else CONDS_G
            new = []
            for cond in conds:
                r = pd.DataFrame(eval_cond(model, S, cut["test"], cond, seed)); r["model"] = name; r["set"] = S; r["seed"] = seed; new.append(r)
            rows += new; b = pd.concat(new); b0 = b[b.condition == "none"]
            print(f"[{S:4s}] {name:18s} seed {seed}: test NDCG {b0.ndcg.mean():.3f} gNDCG {b0.gndcg.mean():.3f} emg_gNDCG {b0.emg_gndcg.mean():.3f} "
                  f"| nofollow gNDCG {b[b.condition=='nofollow'].gndcg.mean()-b0.gndcg.mean():+.3f} ({time.time()-t:.0f}s)", flush=True)

M = pd.concat(rows); M.to_csv(f"{OUT}/cand_metrics.csv", index=False)
pd.set_option("display.width", 240)
base = M[M.condition == "none"]
print("\n== TEST means (condition=none), mean over targets, cutoffs, seeds ==")
print(base.groupby(["set", "model"])[["ndcg", "emg_ndcg", "gndcg", "emg_gndcg"]].mean().round(3).to_string())
print("\n== gNDCG / emerging gNDCG per target ==")
print(base.groupby(["set", "model", "target"])[["gndcg", "emg_gndcg"]].mean().round(3).unstack().to_string())


def paired(a, b):
    d = (a - b).dropna()
    if len(d) < 3: return dict(diff=np.nan, p_t=np.nan, p_w=np.nan, wins=0, n=len(d))
    pw = stats.wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
    return dict(diff=d.mean(), p_t=stats.ttest_1samp(d, 0).pvalue, p_w=pw, wins=int((d > 0).sum()), n=len(d))


def series(model, S, cond, metric, target):
    m = M[(M.model == model) & (M.set == S) & (M.condition == cond)]
    if target != "ALL": m = m[m.target == target]
    return m.groupby("cutoff_h")[metric].mean()      # mean over seeds (and targets for ALL)


summ = []
def add(kind, a, b, metric):
    for T in RELS + ["ALL"]:
        sa, sb = series(*a, metric, T), series(*b, metric, T)
        summ.append(dict(test=kind, A=f"{a[0]}|{a[1]}|{a[2]}", B=f"{b[0]}|{b[1]}|{b[2]}", metric=metric, target=T, **paired(sa, sb)))


NN = list(VARIANTS)
for metric in ["gndcg", "emg_gndcg"]:
    for mname in NN:
        add("exp_vs_orig", (mname, "exp", "none"), (mname, "orig", "none"), metric)
        add("nofollow_drop", (mname, "exp", "none"), (mname, "exp", "nofollow"), metric)
        add("nofollow_drop", (mname, "orig", "none"), (mname, "orig", "nofollow"), metric)
        for S in SETS:
            add("vs_Hist|FolActive", (mname, S, "none"), ("Hist|FolActive", S, "none"), metric)
            add("vs_HistCount", (mname, S, "none"), ("HistCount", S, "none"), metric)
    for S in SETS:
        for mname in NN[1:]:
            add("graph_vs_MLP", (mname, S, "none"), ("MLP+follow", S, "none"), metric)
    add("Hist|FolActive_exp_vs_orig", ("Hist|FolActive", "exp", "none"), ("HistCount", "orig", "none"), metric)
SUM = pd.DataFrame(summ); SUM.to_csv(f"{OUT}/cand_summary.csv", index=False)
print("\n== paired tests over test cutoffs (seed-averaged); diff = A - B (nofollow_drop: none - nofollow) ==")
print(SUM[SUM.target == "ALL"].round(4).to_string(index=False))
print("\n(per-target rows are in cand_summary.csv; no multiplicity correction -- treat p>0.01 as exploratory)")

# ---- relation-masking (own minus other), per set ----
ms = []
for S in SETS:
    for name in NN:
        m = M[(M.model == name) & (M.set == S)]
        ps = m.groupby(["condition", "target", "cutoff_h"])[["gndcg", "emg_gndcg"]].mean().reset_index()
        for metric in ["gndcg", "emg_gndcg"]:
            b0 = ps[ps.condition == "none"].set_index(["target", "cutoff_h"])[metric]
            drop = {c: b0 - ps[ps.condition == c].set_index(["target", "cutoff_h"])[metric] for c in ps.condition.unique() if c != "none"}
            for kind in ("graph", "full"):
                if not all(f"{kind}:{r}" in drop for r in RELS): continue
                diffs = []
                for T in RELS:
                    own = drop[f"{kind}:{T}"].xs(T, level="target")
                    oth = sum(drop[f"{kind}:{R}"].xs(T, level="target") for R in RELS if R != T) / 2.0
                    d_ = (own - oth).dropna(); diffs.append(d_)
                    ms.append(dict(set=S, model=name, metric=metric, mask=kind, target=T, own_minus_other=d_.mean(),
                                   p=stats.ttest_1samp(d_, 0).pvalue if len(d_) > 2 else np.nan, wins=int((d_ > 0).sum()), n=len(d_)))
                allc = sum(diffs) / len(diffs)
                ms.append(dict(set=S, model=name, metric=metric, mask=kind, target="ALL", own_minus_other=allc.mean(),
                               p=stats.ttest_1samp(allc, 0).pvalue if len(allc) > 2 else np.nan, wins=int((allc > 0).sum()), n=len(allc)))
            if "randedge" in drop:
                print(f"[{S}] {name} {metric}: mean drop randedge {drop['randedge'].mean():+.4f} | graph:* "
                      f"{np.mean([drop[f'graph:{r}'].mean() for r in RELS]):+.4f} | nofollow {drop['nofollow'].mean():+.4f}")
MS = pd.DataFrame(ms); MS.to_csv(f"{OUT}/cand_masking_summary.csv", index=False)
print("\n== relation-masking own-minus-other (ALL targets) ==")
print(MS[MS.target == "ALL"].round(4).to_string(index=False))
