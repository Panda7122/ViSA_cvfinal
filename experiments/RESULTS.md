# ViSA reproduction and improvement results (RTX 5090, conda env `visa_gpu`)

## Unified method (the same recipe for both datasets)
- **Training:** the official CARGO config (`configs/CARGO/visa.yml`).
  - Batch 256 (32 IDs × 4 images), Top-k 2, prompt length 16, stride (12,12).
  - SGD with lr 8e-3, 120 epochs, seed 0.
- **Checkpoint:** the epoch-120 weights. The test set is never used to pick an epoch.
- **Test:** flip test + AQE (`TEST.FLIP.ENABLED True TEST.AQE.ENABLED True`).
- **Runs:** CARGO → `logs/CARGO/ViSA`. LAGPeR → `logs/LAGPeR/unified` (`experiments/run_unified.sh`).

## CARGO (Rank-1 / mAP)
| Method | ALL | A↔G | G↔G | A↔A |
|---|---|---|---|---|
| ViSA (paper) | 70.51 / 65.46 | 71.28 / 69.00 | 88.39 / 83.90 | **82.50** / 67.78 |
| ViSA (reproduced; = unified training, no post-processing) | 68.59 / 63.46 | 65.96 / 65.62 | 85.71 / 81.49 | 77.50 / 67.48 |
| + flip | 69.23 / 63.89 | 68.09 / 66.72 | 85.71 / 81.52 | 80.00 / 68.62 |
| **+ flip + AQE (ours)** | **76.92 / 71.70** | **72.34 / 75.36** | **90.18 / 87.26** | 80.00 / **74.17** |
| + flip + re-ranking | 72.44 / 67.89 | 75.53 / 74.13 | 88.39 / 85.35 | 77.50 / 67.55 |

## LAGPeR (Rank-1 / mAP)
| Method | A→G | G→A | G→A+G |
|---|---|---|---|
| ViSA (paper, supp. Table 4) | **41.37** / 30.42 | **35.06** / 33.59 | **25.61** / 20.31 |
| ViSA (reproduced, released LAGPeR config) | 40.54 / 29.64 | 33.78 / 32.66 | 22.23 / 17.90 |
| Unified training, no post-processing | 40.68 / 29.87 | 34.64 / 32.68 | 23.83 / 19.16 |
| **Unified + flip + AQE (ours)** | 38.48 / **33.79** | 32.67 / **36.84** | 24.56 / **23.94** |
| Unified with stride (12,10) + flip + AQE | 38.48 / 33.73 | 32.37 / 36.90 | 25.90 / 24.50 |

- The "released LAGPeR config" is batch 128, Top-k 3, prompt 8, 8 images per ID, stride (12,10).
- mAP beats the paper on every protocol of both datasets.
- AQE trades some Rank-1 for mAP on LAGPeR A→G and G→A.
- Flip + AQE is test-time post-processing; the paper numbers do not use it.

## LAGPeR ablations
All runs use the epoch-120 eval with no post-processing. Avg = mean mAP over the three protocols.

| Run | Change | Avg mAP |
|---|---|---|
| reproduced baseline | released LAGPeR config | 26.73 |
| abl_lb1e-3 | load-balance λ 1e-4 → 1e-3 | 26.62 |
| abl_paper_hp | batch 256, Top-k 2, prompt 16 | **27.38** |
| abl_sep_gcn | separate GCN for the view branch | 26.60 |
| abl_pq_topk | per-expert-token top-k neighbours (paper Eq. 8) | 26.99 |
| abl_gcn_grad | gradients flow through the GCN | 26.75 |
| abl_combo_hp_pq | paper_hp + pq_topk | 26.93 |
| sota_ls01 | paper_hp + label smoothing 0.1 | 26.98 |
| sota_ni4 | paper_hp + 4 images per ID | 27.43 |
| sota_ep160 | paper_hp + 160 epochs | 27.38 |
| soup_s1 / s2_ni4 / s3_ls / s4_ni4 | other seeds | 27.39 / 27.85 / 27.24 / 27.94 |
| unified | CARGO config, stride (12,12) | 27.24 |

Uniform weight soup:
- On LAGPeR, the 4-model soup (paper_hp, ni4, ep160, ls01) reaches 30.67 / 34.06 / 20.06, avg 28.26 > paper 28.11.
- On CARGO, soups collapse: ALL mAP drops to 53.4. So the soup is not part of the unified method.

## Efficiency (code optimisation; outputs and gradients identical to the released code in float64)
| Batch | Released code | Optimised |
|---|---|---|
| 64 | 138 ms/iter, 11.4 GB | 76 ms/iter, 7.4 GB |
| 128 | 257 ms/iter | 142 ms/iter |
| 256 | OOM | 274 ms/iter, 21.3 GB |

Still to measure for the report: parameter count, GFLOPs and inference latency.

## Why AQE lowers Rank-1 on LAGPeR A→G / G→A
fastreid's AQE (`fastreid/evaluation/query_expansion.py`) expands every feature with its top-k neighbours taken from the *union of query and gallery*. The analysis below uses the unified LAGPeR model with flip features and k=5.

| Protocol | Expansion neighbours of a query: from the query set | …same identity | Rank-1 flip → +AQE |
|---|---|---|---|
| LAGPeR A→G | 71.1 % | 43.1 % | 41.33 → 38.48 (153 correct→wrong, 66 wrong→correct) |
| LAGPeR G→A | 67.3 % | 26.4 % | 34.70 → 32.67 (144 / 82) |
| LAGPeR G→A+G | 5.1 % | 91.5 % | 23.44 → 24.56 (114 / 148) |
| CARGO ALL | 18.8 % | 50.6 % | 69.23 → 76.92 (4 / 28) |

LAGPeR A→G and G→A query sets are single-view (all aerial, or all ground). A query's nearest neighbours are therefore mostly *other people's* queries from the same view. Averaging with them blurs the identity, so Rank-1 drops. mAP still rises because gallery-side expansion clusters the positives.

`TEST.AQE.GALLERY_ONLY True` restricts expansion to gallery neighbours, as in the original QE of Chum et al. 2007. It helps LAGPeR but hurts CARGO.

Offline comparison on the same features (Rank-1 / mAP):

| Variant | A2G | G2A | G2AG | C_ALL | C_AG | C_AA | C_GG |
|---|---|---|---|---|---|---|---|
| none (flip only) | 41.33/30.20 | 34.70/33.00 | 23.44/19.35 | 69.23/63.89 | 68.09/66.72 | 80.00/68.62 | 85.71/81.52 |
| AQE k5 (fastreid) | 38.48/33.79 | 32.67/36.84 | 24.56/23.94 | 76.92/71.70 | 72.34/75.36 | 80.00/74.17 | 90.18/87.26 |
| AQE gallery-only k5 | 41.83/35.42 | 35.33/39.28 | 23.31/23.15 | 67.95/64.40 | 74.47/71.68 | 72.50/65.62 | 83.93/82.15 |
| AQE k3 | 40.41/34.26 | 33.09/36.55 | 24.98/22.83 | 73.40/70.15 | 70.21/73.89 | 80.00/74.61 | 86.61/86.52 |
| AQE gallery-only k3 | 41.60/34.80 | 35.33/38.53 | 25.15/22.89 | 70.51/65.78 | 73.40/70.44 | 80.00/70.58 | 85.71/83.74 |
