# =============================================================================
# Step 1 — Occurrence records: departments, provenance and spatial clustering
# Reproduces the occurrence numbers reported in the manuscript (Sections 2.2, 3.1,
# 3.2 and Supplementary S1.1–S1.2).
# Input : data/occurrences/Bactericera_cockerelli_Colombia_consolidated.csv
#         (1,612 records; public output of the consolidation of the ICA sources,
#          see R/01a_consolidate_from_raw.R — raw sources are not redistributed
#          because they contain producer identification data)
# =============================================================================
source(here::here("R/00_setup.R"))

occ   <- read_occ()
depts <- read_depts()
col   <- sf::st_read(P$colombia, quiet = TRUE) |> sf::st_transform(4326)

# ---- department membership: point-in-polygon on the official 2010 layer -----
idx <- sf::st_within(occ, depts)
dep <- vapply(idx, function(i) if (length(i)) as.character(depts$DEPARTAMEN[i[1]]) else NA_character_, "")
if (anyNA(dep)) {                       # points on a boundary line: nearest polygon
  nn <- sf::st_nearest_feature(occ[is.na(dep), ], depts)
  dep[is.na(dep)] <- as.character(depts$DEPARTAMEN[nn])
}
occ$department <- dep
tab_dep <- occ |> sf::st_drop_geometry() |> count(department, name = "n") |>
  mutate(share_pct = round(100 * n / sum(n), 1)) |> arrange(desc(n))
save_tab(tab_dep, "occurrences_by_department.csv")

# ---- provenance ---------------------------------------------------------------
tab_src <- occ |> sf::st_drop_geometry() |> count(source, name = "n") |> arrange(desc(n))
save_tab(tab_src, "occurrences_by_source.csv")

# ---- spatial clustering / window overlap (pseudo-replication diagnostics) ------
om  <- sf::st_transform(occ, CFG$crs_metric)
xy  <- sf::st_coordinates(om)
D   <- as.matrix(stats::dist(xy)); diag(D) <- Inf
nn  <- apply(D, 1, min)
W   <- CFG$occurrences$window_m
cells <- unique(paste(floor(xy[, 1] / W), floor(xy[, 2] / W)))
win <- sf::st_buffer(om, dist = W / 2, endCapStyle = "SQUARE")   # 2.24-km squares
roi_area <- function(b) {
  u <- sf::st_union(sf::st_buffer(om, b))
  as.numeric(sf::st_area(sf::st_intersection(u, sf::st_union(sf::st_transform(col, CFG$crs_metric))))) / 1e6
}
diag_tab <- tibble::tribble(
  ~metric,                                   ~value,
  "n_records",                               nrow(occ),
  "nn_distance_median_m",                    median(nn),
  "nn_distance_p25_m",                       unname(quantile(nn, .25)),
  "nn_distance_p75_m",                       unname(quantile(nn, .75)),
  "share_nn_lt_window_pct",                  100 * mean(nn < W),
  "share_nn_lt_half_window_pct",             100 * mean(nn < W / 2),
  "distinct_window_cells",                   length(cells),
  "union_of_windows_km2",                    as.numeric(sf::st_area(sf::st_union(win))) / 1e6,
  "sum_of_windows_km2",                      nrow(occ) * (W / 1000)^2,
  "roi_area_1500m_km2",                      roi_area(1500),
  "roi_area_gee_buffer_km2",                 roi_area(CFG$gee$buffer_m)
)
save_tab(diag_tab, "occurrence_diagnostics.csv")
sf::st_write(occ, file.path(P$derived, "occurrences.gpkg"), delete_dsn = TRUE, quiet = TRUE)
print(tab_dep); print(diag_tab, n = Inf)
# Expected with the deposited data: Nariño 1,602 / Boyacá 8 / Cauca 2; median NN
# distance ≈ 94 m; 98.2 % within 2.24 km; 239 distinct 2.24-km cells.
