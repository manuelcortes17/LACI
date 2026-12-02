# Scripts used for the results reported in the manuscript

These are the exact scripts that produced the published numbers (Python 3.10, NumPy, SciPy,
python-igraph, scikit-learn). The R/Quarto pipeline in `R/` implements the same steps.

| Script | Step |
|---|---|
| `prithvi_np.py` | NumPy re-implementation of the Prithvi-EO-2.0 encoder; reads the released `.pt` directly (validated: stored positional embedding = analytical 3-D sin–cos to 6e-7) |
| `laci_core.py` | attention → k-NN graph (igraph) descriptors; FRAGSTATS landscape-level metrics |
| `step_a_bundle.py` | per-window processing of the Sentinel-2 chips exported from Earth Engine |
| `step_b_eval.py` | LACI, Spearman, ROC (DeLong CI), PR, random forest, random vs spatial-block CV, Moran's I, Ward modes, sensitivity, bootstrap |
| `step_c_incremental.py` | host-matched pseudo-absences and incremental value beyond host density (LRT, spatial-block CV) |
| `sens_k.py` | k-NN threshold sensitivity |

Windows: 1,612 occurrences, 1,612 random and 573 host-matched pseudo-absences (3,784 complete), 224 × 224 px at 10 m
(EPSG:32618), Sentinel-2 L2A median 2021-01-01–2026-08-01 (cloud probability > 40 % and SCL 3, 8, 9, 10, 11 masked).
Inputs are read from `../../data/` and outputs written to `../../results/` (paths are relative to the repository root). Attention matrices are read from the compact archive in `data/attention/` with `laci_core.load_attention()`, which reproduces the graph descriptors exactly for any k ≤ 20.
