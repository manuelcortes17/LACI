# =============================================================================
# Step 6 — Classical benchmark: 14 landscape-level metrics (landscapemetrics)
# Per window, a fixed-seed six-cluster k-means of the six Sentinel-2 bands gives a
# categorical 10-m map (clusters interpreted post hoc); metrics follow FRAGSTATS.
# TA is near-constant by construction (identical window extent): consistency check.
# =============================================================================
source(here::here("R/00_setup.R"))
library(landscapemetrics)

meta <- readr::read_csv(file.path(P$derived, "windows_meta.csv"), show_col_types = FALSE) |>
  filter(retained)
METRICS <- c(TA = "lsm_l_ta", NP = "lsm_l_np", PD = "lsm_l_pd", LPI = "lsm_l_lpi", ED = "lsm_l_ed",
             AREA_MN = "lsm_l_area_mn", SHDI = "lsm_l_shdi", SHEI = "lsm_l_shei",
             CONTAG = "lsm_l_contag", IJI = "lsm_l_iji", AI = "lsm_l_ai",
             COHESION = "lsm_l_cohesion", DIVISION = "lsm_l_division", MESH = "lsm_l_mesh")

classify <- function(r, k = CFG$landscapemetrics$k_classes) {
  v <- terra::values(r)                     # reflectance bands, unscaled (as in the original script)
  set.seed(CFG$landscapemetrics$kmeans_seed)
  km <- stats::kmeans(v, centers = k, nstart = CFG$landscapemetrics$kmeans_nstart, iter.max = 50)
  out <- terra::rast(r, nlyrs = 1); terra::values(out) <- km$cluster
  out
}

lm_tab <- purrr::map_dfr(seq_len(nrow(meta)), function(i) {
  if (i %% 200 == 0) message(i, " / ", nrow(meta))
  r  <- terra::rast(file.path(P$patch_s2, paste0(meta$window_id[i], ".tif")))
  cl <- classify(r)
  m  <- landscapemetrics::calculate_lsm(cl, what = unname(METRICS), progress = FALSE)
  m |> mutate(metric = names(METRICS)[match(paste0("lsm_l_", metric), METRICS)]) |>
    select(metric, value) |> pivot_wider(names_from = metric, values_from = value) |>
    mutate(window_id = meta$window_id[i], .before = 1)
})
readr::write_csv(lm_tab, file.path(P$derived, "landscape_metrics.csv"))
summary(lm_tab$TA)   # should be ~502 ha for every window
