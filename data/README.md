# Data

Everything needed to reproduce the manuscript is in this repository, including the 3,796 Sentinel-2 chips (1.8 GB). Only the Prithvi-EO-2.0 checkpoint is downloaded from its official source: [https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL).

| Path | Content | Rows / size |
|---|---|---|
| `occurrences/Bactericera_cockerelli_Colombia_consolidated.csv` | Confirmed *B. cockerelli* records: `record_id`, `longitude`, `latitude` (WGS84), `source` | 1,612 |
| `derived/LACI_windows_master.csv` | **Master data frame** — one row per 2.24 × 2.24 km window (occurrences, random and host-matched pseudo-absences): id, coordinates, type, UTM grid position, slot, 10 attention-graph descriptors, 14 landscape metrics, median Sentinel-2 reflectances, host density (total and per crop), LACI | 3,784 |
| `derived/window_features_embeddings.csv.gz` | Per-window Prithvi-EO-2.0 embeddings (192-d mean token) and graph/landscape features, keyed by `slot` | 3,796 |
| `derived/windows_points.csv`, `derived/windows_utm18_slots.csv` | Centres and UTM 18N grid slots of the occurrence and random pseudo-absence windows (host-matched ones: `results/matched_pa.csv`) | 3,224 + 573 |
| `derived/phase1_source_breakdown.csv` | Provenance of the consolidated records | — |
| `attention/attention_top20_part{1,2}.npz` | Mean attention of every window (196 spatial tokens): the 20 strongest off-diagonal entries per row (`idx`, `val`); exact for all graph analyses with k ≤ 20 | 3,771 windows |
| `attention/attention_token_maps.npz` | Mean attention received by each of the 14 × 14 tokens (attention overlays in Figures 3, 4 and 8) | 3,771 windows |
| `host/solanaceae_host_total.tif`, `host/solanaceae_hosts_stack.tif` | Solanaceae harvested area (potato, tomato, pepper, chili, eggplant, tobacco), ha per 0.05° cell, EPSG:4326 | — |
| `boundaries/` | National and departmental polygons | — |
| `chips/chips_00.bin … chips_19.bin` + `chips_index.csv` | **All Sentinel-2 windows** (224 × 224 px, 10 m, EPSG:32618; bands B2 B3 B4 B8 B11 B12; int16, nodata −9999; median composite 2021-01-01 to 2026-08-01), stored as GeoTIFFs packed in < 95 MB bundles: `[int32 slot][int32 length][GeoTIFF bytes]`; `chips_index.csv` gives file, offset and length of each slot | 3,796 chips, 1.8 GB |
| `prithvi/` | Place here `Prithvi_EO_V2_tiny_TL.pt` (129 MB, Apache-2.0) and `config.json` downloaded from [Hugging Face](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL) — [direct link](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/resolve/main/Prithvi_EO_V2_tiny_TL.pt?download=true) | not in git |

Analysis outputs (`results/`): `results.json`, `incremental.json`, `spatial_block_results.json`, `windows_results.csv` (= master table), `matched_pa.csv`, `embeddings_presence.csv`, `bootstrap_envelope.csv`, `desc_k{4,6,12,16,20}.csv` (k sensitivity), `scene_cloudy.csv`, `window_nobs.csv`.

## Sources and terms

* **Occurrences** — official phytosanitary surveillance of the Instituto Colombiano Agropecuario (ICA). Provenance: 1,677 raw records → 61 exact or near-duplicates removed at six-decimal precision → 4 outside the national polygon removed → 1,612. The raw source files contain producer identification data and are not distributed; only coordinates and provenance are released.
* **Host layer** — derived from CROPGRIDS v1.08 (Tang et al., 2024; CC BY 4.0).
* **Sentinel-2 L2A** — Copernicus, accessed through Google Earth Engine (median composite 2021-01-01 to 2026-08-01).
* **Boundaries** — official cartography (DANE/IGAC).

## Reading a chip

```python
import pandas as pd, rasterio
idx = pd.read_csv("data/chips/chips_index.csv").set_index("slot")
r = idx.loc[0]                                   # slot = column `slot` of the master table
with open(f"data/chips/{r.file}", "rb") as f:
    f.seek(r.offset); b = f.read(r.length)
with rasterio.MemoryFile(b) as m, m.open() as src:
    x = src.read()                               # (6, 224, 224) int16, georeferenced
```

```r
idx <- read.csv("data/chips/chips_index.csv"); r <- idx[idx$slot == 0, ]
con <- file(file.path("data/chips", r$file), "rb"); seek(con, r$offset)
tmp <- tempfile(fileext = ".tif"); writeBin(readBin(con, "raw", r$length), tmp); close(con)
x <- terra::rast(tmp)                            # 6-band SpatRaster
```

## Prithvi-EO-2.0 weights

Model card and files: <https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL>. Download into `data/prithvi/`:

```bash
curl -L -o data/prithvi/Prithvi_EO_V2_tiny_TL.pt "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/resolve/main/Prithvi_EO_V2_tiny_TL.pt?download=true"
curl -L -o data/prithvi/config.json "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/resolve/main/config.json?download=true"
```
