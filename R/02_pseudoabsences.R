# =============================================================================
# Step 2 — Pseudo-absence windows and the list of windows sent to Earth Engine
# Pseudo-absences are drawn from Solanaceae-host cells (CROPGRIDS) located at least
# `min_dist_km` from any confirmed occurrence, so that negatives are not trivially
# easy (they share the host context of the presences).
# Output: data/derived/windows_points.csv  (upload to GEE as users/<USER>/laci_windows)
# =============================================================================
source(here::here("R/00_setup.R"))

occ  <- sf::st_read(file.path(P$derived, "occurrences.gpkg"), quiet = TRUE)
host <- terra::rast(P$host_total)

cand <- terra::as.points(host > CFG$pseudoabsences$host_min_ha, values = TRUE) |>
  sf::st_as_sf()
names(cand)[1] <- "is_host"
cand <- cand[cand$is_host == 1, ] |> sf::st_set_crs(4326)

# distance to the nearest occurrence (metric CRS)
cm  <- sf::st_transform(cand, CFG$crs_metric)
om  <- sf::st_transform(occ,  CFG$crs_metric)
nn  <- sf::st_nearest_feature(cm, om)
d   <- as.numeric(sf::st_distance(cm, om[nn, ], by_element = TRUE)) / 1000
pool <- cand[d >= CFG$pseudoabsences$min_dist_km, ]
message("host cells eligible as pseudo-absences: ", nrow(pool))

set.seed(CFG$seed)
pa <- pool[sample(nrow(pool), min(CFG$pseudoabsences$n, nrow(pool))), ]
pa_xy <- sf::st_coordinates(pa)

windows <- bind_rows(
  tibble(window_id = occ$record_id, longitude = occ$longitude, latitude = occ$latitude,
         type = "presence"),
  tibble(window_id = sprintf("PA%04d", seq_len(nrow(pa))),
         longitude = pa_xy[, 1], latitude = pa_xy[, 2], type = "pseudo_absence")
)
readr::write_csv(windows, file.path(P$derived, "windows_points.csv"))
message("windows: ", sum(windows$type == "presence"), " presences + ",
        sum(windows$type == "pseudo_absence"), " pseudo-absences")
