"""01_higgs_data_audit.py
Audit of higgs-activity_time.txt.gz (userA userB timestamp interaction).
Convention: actor_id = userA, target_id = userB. For RT, actor retweets target.
Set `path` below, then run (works in Kaggle/Jupyter or as a script).
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- config: edit for your environment (notebook-safe, no sys.argv) ----
path = "/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/higgs-activity_time.txt"
out = "audit_out"
# -------------------------------------------------------------------------
os.makedirs(out, exist_ok=True)

raw = pd.read_csv(path, sep=r"\s+", header=None, dtype=str, engine="python",
                  names=["actor_id", "target_id", "timestamp", "relation"],
                  on_bad_lines="skip")
n_raw = len(raw)
df = raw.copy()
df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
bad = df.isna().any(axis=1) | ~df["relation"].isin(["RT", "RE", "MT"])
n_bad = int(bad.sum())
df = df[~bad].copy()
df["actor_id"] = df["actor_id"].astype("int64")
df["target_id"] = df["target_id"].astype("int64")
df["timestamp"] = df["timestamp"].astype("int64")
df = df.sort_values("timestamp").reset_index(drop=True)

t0, t1 = df["timestamp"].min(), df["timestamp"].max()
df["hour"] = (df["timestamp"] - t0) // 3600
df["day"] = (df["timestamp"] - t0) // 86400

actors, targets = set(df.actor_id), set(df.target_id)
rt = df[df.relation == "RT"]
rt_recv = rt.groupby("target_id").size().sort_values(ascending=False)
share = lambda p: rt_recv.head(max(1, int(len(rt_recv) * p))).sum() / rt_recv.sum()

summary = {
    "rows_raw": n_raw,
    "rows_malformed_dropped": n_bad,
    "rows_valid": len(df),
    "unique_actors": len(actors),
    "unique_targets": len(targets),
    "unique_users_any_role": len(actors | targets),
    "t_min": t0, "t_max": t1,
    "span_hours": round((t1 - t0) / 3600, 2),
    "RT": int((df.relation == "RT").sum()),
    "RE": int((df.relation == "RE").sum()),
    "MT": int((df.relation == "MT").sum()),
    "self_interactions": int((df.actor_id == df.target_id).sum()),
    "exact_duplicate_rows": int(df.duplicated(["actor_id", "target_id", "timestamp", "relation"]).sum()),
    "users_receiving_RT": len(rt_recv),
    "top1pct_share_of_RT_received": round(share(0.01), 4),
    "top10pct_share_of_RT_received": round(share(0.10), 4),
    "max_RT_received_single_user": int(rt_recv.iloc[0]) if len(rt_recv) else 0,
}
pd.Series(summary).to_csv(f"{out}/dataset_summary.csv", header=["value"])
print(pd.Series(summary).to_string())

hourly = df.groupby(["hour", "relation"]).size().unstack(fill_value=0)
hourly.to_csv(f"{out}/events_per_hour.csv")
df.groupby(["day", "relation"]).size().unstack(fill_value=0).to_csv(f"{out}/events_per_day.csv")

ax = hourly.plot(figsize=(10, 4))
ax.set_xlabel("hours since first event"); ax.set_ylabel("events"); ax.set_title("Interaction volume per hour")
plt.tight_layout(); plt.savefig(f"{out}/volume_over_time.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
vc = rt_recv.value_counts().sort_index()
ax.loglog(vc.index, vc.values, ".")
ax.set_xlabel("retweets received"); ax.set_ylabel("number of users")
ax.set_title("Distribution of retweets received")
plt.tight_layout(); plt.savefig(f"{out}/rt_received_distribution.png", dpi=150); plt.close()

df.drop(columns=["hour", "day"]).to_csv(f"{out}/activity_clean.csv.gz", index=False)
print("Saved to", out)
