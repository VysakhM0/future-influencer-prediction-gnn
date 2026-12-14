# Future Influencer Prediction (Higgs Twitter): source code

Final scripts, taken from the Kaggle notebook that produced the reported results. Run them in this order.

| No. | Script | Output folder | Purpose |
|---|---|---|---|
| 01 | 01_higgs_data_audit.py | audit_out | Parse the log, count events, flag self-interactions, regimes, concentration |
| 02 | 02_forecasting_dataset.py | forecast_out | Rolling-origin table: candidates, 21 history + 3 follow features, targets, splits |
| 03 | 03_graph_layers.py | layers_out | Follow, RT, RE, MT layers; layer statistics; node overlap |
| 04 | 04_centrality_baselines.py | centrality_out | Degree, strength, PageRank, eigenvector, betweenness as rankers |
| 05 | 05_traditional_ml.py | ml_out | LogReg, random forest, XGBoost, feature-group ablation |
| 06 | 06_gnn_baselines.py | gnn_out | MLP, GCN, GAT, R-GCN in PyTorch |
| 07 | 07_trgat.py | trgat_out | TR-GAT and ablations |
| 08 | 08_emerging_regime_targetgate.py | emerging_out | Emerging metric, transfer protocols, TR-GAT-TS |
| 09 | 09_lgbm_rank.py | lgbm_out | LightGBM regression and LambdaRank |
| 10 | 10_rank_loss_neural.py | rankloss_out | ListNet and hybrid losses |
| 11 | 11_relation_masking.py | masking_out | full:R, graph:R, randedge masking |
| 12 | 12_candidate_expansion.py | cand_out | Follow-graph candidate expansion, global NDCG |
| 13 | 13_dense_final.py | dense_out | 3-hour cutoffs, 5 seeds, paired tests with n_eff and Holm |

## Setup
- Python 3 with pandas, numpy, scipy, scikit-learn, xgboost, lightgbm, torch, matplotlib (`requirements.txt`).
- Data: `higgs-activity_time.txt` and `higgs-social_network.edgelist` from SNAP (https://snap.stanford.edu/data/higgs-twitter.html).
- **Paths:** the scripts point to Kaggle paths such as `/kaggle/input/datasets/vysakhm009/higgs-activity-time-txt/`. Edit the `RAW`, `FOLLOW` and `path` lines at the top of each script for your machine.

## Environment variables
- `QUICK=1`: smoke test (few cutoffs, few seeds, small graphs). Do not use for reported results.
- `STEP_H`, `OUT_DIR` (script 02): cutoff spacing and output folder.
- `TABLE` (script 13): path to the 3-hour table.
- `NSEEDS` (script 13): number of seeds (default 5).
- `EXTRA` (script 12): unseen users added per cutoff (default 20000).
- `NJOBS` (script 09): LightGBM threads.

## Run order for the final results
```
python 01_higgs_data_audit.py
python 02_forecasting_dataset.py                                   # 6-hour table, used by 04-12
STEP_H=3 OUT_DIR=forecast_out_3h python 02_forecasting_dataset.py   # 3-hour table, used by 13
python 03_graph_layers.py ... python 12_candidate_expansion.py
python 13_dense_final.py
```
Scripts 04-12 read `forecast_out/`. Script 13 reads `forecast_out_3h/forecast_table.csv.gz`.
