<div align="center">

# LACI — Landscape Attention Connectivity Index

**Coupling Sentinel-2, terrain and the Prithvi-EO-2.0 geospatial foundation model for smart phytosanitary surveillance of *Bactericera cockerelli* (Hemiptera: Triozidae) in Colombia**

[![R](https://img.shields.io/badge/R-%E2%89%A54.3-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)
[![Quarto](https://img.shields.io/badge/site-Quarto-75AADB?logo=quarto&logoColor=white)](https://quarto.org/)
[![Python](https://img.shields.io/badge/Python-Prithvi%20%26%20figures-3776AB?logo=python&logoColor=white)](python/)
[![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-Sentinel--2-34A853?logo=google&logoColor=white)](gee/)
[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)

</div>

<p align="center"><img src="figures/Figure_1.png" width="85%" alt="LACI pipeline"></p>

LACI reads landscape connectivity from the **attention structure of a geospatial foundation model** rather than from a hand-classified land-cover map. Each 2.24 × 2.24 km Sentinel-2 window around an occurrence is passed through Prithvi-EO-2.0; the attention among its 14 × 14 spatial tokens becomes a weighted graph, and three descriptors with an explicit ecological reading are combined, with weights fixed *a priori*, into a host-weighted index:

$$\mathrm{LACI}=0.4\,z\big(\lambda_2\ln(1+h)\big)-0.3\,z\big(Q\ln(1+h)\big)+0.3\,z\big(B\ln(1+h)\big)$$

$\lambda_2$ spectral gap of the normalized Laplacian (global connectivity) · $Q$ greedy modularity (compartmentalization) · $B$ mean edge betweenness · $h$ Solanaceae host density · $z$ min–max scaling.

> LACI is a model-derived **structural** connectivity indicator, not a measurement of vector movement.

## Key results

| Evaluation (1,612 occurrences vs 1,605 random / 567 host-matched pseudo-absences) | AUC |
|---|---|
| LACI vs random pseudo-absences | **0.98** (95 % CI 0.97–0.98) |
| LACI, 1° spatial-block cross-validation | 0.95 ± 0.02 |
| Best classical landscape metric | 0.82 |
| Host density alone | 0.99 |
| Host-matched: LACI / host / attention-only / effective mesh size | 0.74 / 0.74 / 0.69 / 0.78 |

The attention-derived structure adds significant information beyond host density (likelihood-ratio p < 10⁻¹⁴), comparable to the best classical configuration metrics.

<table>
<tr>
<td width="50%"><img src="figures/Figure_4.png"><br><sub><b>Figure 4.</b> Prithvi embeddings and attention over agricultural mosaics.</sub></td>
<td width="50%"><img src="figures/Figure_5.png"><br><sub><b>Figure 5.</b> Attention-graph structure: spectral gap vs modularity, coloured by LACI.</sub></td>
</tr>
<tr>
<td><img src="figures/Figure_7.png"><br><sub><b>Figure 7.</b> From index to operational risk maps.</sub></td>
<td><img src="figures/Figure_9.png"><br><sub><b>Figure 9.</b> Discrimination of occurrence windows.</sub></td>
</tr>
</table>

All figures (main 1–9 and Supplementary S1–S5) are in [`figures/`](figures/) and in the [Quarto site](https://manuelcortes17.github.io/LACI/).

## Reproducible site (Quarto)

Every pipeline step is a page that shows the code chunk followed by the figure it produces:

| Step | Page | Code | Figures |
|---|---|---|---|
| 1 | Occurrences and study area | [`R/01_occurrences.R`](R/01_occurrences.R) | 2 |
| 2 | Pseudo-absences, Sentinel-2 composite | [`R/02_pseudoabsences.R`](R/02_pseudoabsences.R), [`gee/`](gee/01_s2_terrain_composite.js) | S3 |
| 3 | 2.24-km landscape windows | [`R/03_extract_patches.R`](R/03_extract_patches.R) | 3 |
| 4 | Prithvi-EO-2.0 embeddings and attention | [`python/analysis_run/prithvi_np.py`](python/analysis_run/prithvi_np.py) | 4 |
| 5 | Attention graphs and LACI | [`R/05_attention_graphs_laci.R`](R/05_attention_graphs_laci.R) | 5, S1 |
| 6 | 14 classical landscape metrics | [`R/06_landscape_metrics.R`](R/06_landscape_metrics.R) | 6, S2 |
| 7 | Discrimination, incremental value, spatial-block CV | [`R/07_evaluation.R`](R/07_evaluation.R) | 9, S4, S5 |
| 8 | Surveillance maps | [`R/08_national_host_surface.R`](R/08_national_host_surface.R) | 7, 8 |
| 9 | Figure code | [`python/figures/make_figures.py`](python/figures/make_figures.py) | all |

R implements the pipeline; Python is used where required (Prithvi-EO-2.0 inference, weights from [Hugging Face](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL)) and for the reported run and figures ([`python/analysis_run/`](python/analysis_run/)).

```bash
quarto render          # builds the site into docs/ (GitHub Pages: main branch, /docs)
```

## Data — all included

| File | Content |
|---|---|
| [`data/occurrences/…consolidated.csv`](data/occurrences/) | 1,612 confirmed records with coordinates |
| [`data/derived/LACI_windows_master.csv`](data/derived/) | **Master data frame**: every window with coordinates, type, graph descriptors, landscape metrics, reflectances, host density and LACI |
| `data/derived/window_features_embeddings.csv.gz` | Prithvi embeddings of every window |
| `data/attention/*.npz` | Attention of every window (exact for graph analyses with k ≤ 20) |
| `data/chips/` | **All 3,796 Sentinel-2 windows** (224 × 224 px, 6 bands, GeoTIFF bundles < 95 MB, 1.8 GB) + `chips_index.csv` |
| `data/host/`, `data/boundaries/` | CROPGRIDS Solanaceae host layers; national and departmental polygons |
| [`results/`](results/) | All reported statistics (JSON/CSV) |

The Prithvi-EO-2.0-tiny-TL weights (129 MB, Apache-2.0) are downloaded from Hugging Face: **<https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL>** ([direct download](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/resolve/main/Prithvi_EO_V2_tiny_TL.pt?download=true)) into `data/prithvi/`. See [`data/README.md`](data/README.md).

## Quick start

```bash
git clone https://github.com/manuelcortes17/LACI.git && cd LACI
Rscript install_packages.R                  # R >= 4.3
pip install -r python/requirements.txt      # Prithvi inference, reported run, figures
curl -L -o data/prithvi/Prithvi_EO_V2_tiny_TL.pt "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/resolve/main/Prithvi_EO_V2_tiny_TL.pt?download=true"
python python/analysis_run/step_a_bundle.py data/chips/chips_00.bin   # Prithvi on the chips (repeat per bundle)
python python/analysis_run/step_b_eval.py   # LACI + evaluation from data/ -> results/
python python/analysis_run/step_c_incremental.py
python python/figures/make_figures.py       # figures -> figures/tiff/
quarto render                               # website -> docs/
```

## Repository structure

```
LACI/
├── index.qmd · _quarto.yml · styles.css · analysis/   Quarto site (code chunk + figure per step)
├── R/                      R pipeline (00–09)
├── python/analysis_run/    scripts of the reported run (Prithvi NumPy encoder, graphs, evaluation)
├── python/figures/         manuscript figures
├── python/prithvi_embeddings.py   PyTorch loader
├── gee/                    Earth Engine composite
├── data/                   occurrences, master table, embeddings, attention, host, boundaries
├── results/                reported statistics
├── figures/                Figures 1–9 and S1–S5 (PNG)
└── config.yml · run_all.R · install_packages.R · LICENSE
```

## Citation

If you use LACI, please cite the article *A Landscape Attention Connectivity Index (LACI) for smart phytosanitary surveillance of* Bactericera cockerelli *in Colombia* (under review), together with Prithvi-EO-2.0 (Szwarcman et al., 2024), landscapemetrics (Hesselbarth et al., 2019) and CROPGRIDS (Tang et al., 2024).

## License

Code: MIT ([`LICENSE`](LICENSE)). Data: see [`data/README.md`](data/README.md).
