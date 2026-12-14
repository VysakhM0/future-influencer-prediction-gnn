"""03_graph_layers.py  -- PDF Project 3, Task 1: separate graph layers (follow, retweet, reply, mention).
RT/RE/MT layers are built from higgs-activity_time (keeps timestamps -> no future leakage later).
Edge i->j: i retweeted / replied to / mentioned j. Follow layer: i follows j (static, no timestamps).
Outputs: layers_out/layer_{REL}.csv.gz (src,dst,weight,first_ts,last_ts), layer_stats.csv, overlap_*.csv, degree_dist.png
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- config ----
RAW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-activity_time.txt"
CLEAN = "audit_out/activity_clean.csv.gz"     # produced by 01; if missing, RAW is parsed directly
FOLLOW = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-social_network.edgelist"   # skipped if missing
OUT = "layers_out"
# ----------------
os.makedirs(OUT, exist_ok=True)

if os.path.exists(CLEAN):
    ev = pd.read_csv(CLEAN)
else:
    ev = pd.read_csv(RAW, sep=r"\s+", header=None, names=["actor_id", "target_id", "timestamp", "relation"], on_bad_lines="error")
    ev = ev[ev.relation.isin(["RT", "RE", "MT"])]
ev = ev[ev.actor_id != ev.target_id]                      # drop self-loops (all are RE/MT)
names = {"RT": "retweet", "RE": "reply", "MT": "mention"}
layers = {}
for r, nm in names.items():
    g = (ev[ev.relation == r].groupby(["actor_id", "target_id"])
         .agg(weight=("timestamp", "size"), first_ts=("timestamp", "min"), last_ts=("timestamp", "max"))
         .reset_index().rename(columns={"actor_id": "src", "target_id": "dst"}))
    layers[nm] = g

if os.path.exists(FOLLOW):
    f = pd.read_csv(FOLLOW, sep=r"\s+", header=None, names=["src", "dst"], dtype="int64")
    f = f[f.src != f.dst].drop_duplicates()
    f["weight"] = 1
    layers["follow"] = f

for nm, g in layers.items():
    if nm == "follow":   # 14.9M edges: compact binary instead of csv
        np.savez_compressed(f"{OUT}/layer_follow.npz", src=g.src.values.astype("int64"), dst=g.dst.values.astype("int64"))
    else:
        g.to_csv(f"{OUT}/layer_{nm}.csv.gz", index=False)

all_nodes = np.unique(np.concatenate([np.concatenate([g.src.values, g.dst.values]) for g in layers.values()]))
nid = pd.Series(np.arange(len(all_nodes)), index=all_nodes)


def stats(g):
    s, d = nid[g.src.values].values, nid[g.dst.values].values
    n = len(all_nodes)
    A = sp.csr_matrix((np.ones(len(s)), (s, d)), shape=(n, n))
    active = np.unique(np.concatenate([s, d]))
    ncc, lab = connected_components(A, directed=False)
    big = np.bincount(lab[active]).max()
    recip = A.multiply(A.T).nnz / A.nnz            # fraction of edges whose reverse also exists
    indeg, outdeg = np.bincount(d, minlength=n), np.bincount(s, minlength=n)
    return dict(nodes=len(active), edges=len(g), total_weight=int(g.weight.sum()),
                density=len(g) / (len(active) * (len(active) - 1)),
                max_in_deg=int(indeg.max()), max_out_deg=int(outdeg.max()),
                nodes_with_in=int((indeg > 0).sum()), nodes_with_out=int((outdeg > 0).sum()),
                reciprocity=round(recip, 4), largest_wcc_frac=round(big / len(active), 4)), indeg, outdeg


rows, degs = {}, {}
for nm, g in layers.items():
    st, i, o = stats(g); rows[nm] = st; degs[nm] = (i, o)
S = pd.DataFrame(rows).T
S.to_csv(f"{OUT}/layer_stats.csv")

# node / edge overlap between layers
nodesets = {nm: np.unique(np.concatenate([g.src.values, g.dst.values])) for nm, g in layers.items()}
N = int(all_nodes.max()) + 1
edgekeys = {nm: np.unique(g.src.values.astype("int64") * N + g.dst.values.astype("int64")) for nm, g in layers.items()}
ks = list(layers)
inter = lambda x, y: len(np.intersect1d(x, y, assume_unique=True))
jn = pd.DataFrame([[inter(nodesets[a], nodesets[b]) / (len(nodesets[a]) + len(nodesets[b]) - inter(nodesets[a], nodesets[b])) for b in ks] for a in ks], ks, ks).round(4)
ec = pd.DataFrame([[inter(edgekeys[a], edgekeys[b]) for b in ks] for a in ks], ks, ks)
jn.to_csv(f"{OUT}/overlap_nodes_jaccard.csv"); ec.to_csv(f"{OUT}/overlap_edges_count.csv")

# degree distributions (in-degree) per layer
fig, ax = plt.subplots(figsize=(6, 4))
for nm in ks:
    d = degs[nm][0]; d = d[d > 0]
    vc = pd.Series(d).value_counts().sort_index()
    ax.loglog(vc.index, vc.values, ".", label=nm)
ax.set_xlabel("in-degree"); ax.set_ylabel("nodes"); ax.legend(); ax.set_title("In-degree distribution per layer")
plt.tight_layout(); plt.savefig(f"{OUT}/degree_dist.png", dpi=150); plt.close()

pd.set_option("display.width", 200)
print(S.to_string()); print("\nNode Jaccard:\n", jn); print("\nShared edges:\n", ec)
if "follow" not in layers:
    print("\n[follow layer skipped: file not found at FOLLOW]")
