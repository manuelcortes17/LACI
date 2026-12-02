# =============================================================================
# Step 3 — 224 x 224 patches (2.24 km, 10-m pixels) around every window
# For each window the local UTM zone is used; the GEE exports (EPSG:4326) are
# resampled bilinearly onto a fixed 224 x 224 grid. Two co-registered GeoTIFFs per
# window: a 6-band Sentinel-2 patch (the only Prithvi input) and a 7-band terrain
# patch. Only windows with finite values in both stacks are retained. Host density
# is sampled at the window centre.
# =============================================================================
source(here::here("R/00_setup.R"))

stopifnot(file.exists(P$s2), file.exists(P$topo))
s2   <- terra::rast(P$s2)
topo <- terra::rast(P$topo)
host <- terra::rast(P$host_total)
win  <- readr::read_csv(file.path(P$derived, "windows_points.csv"), show_col_types = FALSE)

W  <- CFG$occurrences$window_m
NP <- CFG$occurrences$window_px
half <- W / 2

cut_patch <- function(src, lon, lat, epsg, method = "bilinear") {
  ctr  <- terra::project(terra::vect(cbind(lon, lat), crs = "EPSG:4326"), paste0("EPSG:", epsg))
  xy   <- terra::crds(ctr)
  tmpl <- terra::rast(xmin = xy[1] - half, xmax = xy[1] + half,
                      ymin = xy[2] - half, ymax = xy[2] + half,
                      nrows = NP, ncols = NP, crs = paste0("EPSG:", epsg), nlyrs = terra::nlyr(src))
  # crop the source to the window footprint (+ margin) before reprojecting
  fp <- terra::project(terra::as.polygons(terra::ext(tmpl), crs = paste0("EPSG:", epsg)), "EPSG:4326")
  sub <- terra::crop(src, terra::ext(fp) + 0.005, snap = "out")
  out <- terra::project(sub, tmpl, method = method)
  names(out) <- names(src)
  out
}

meta <- vector("list", nrow(win))
for (i in seq_len(nrow(win))) {
  w <- win[i, ]
  epsg <- utm_epsg(w$longitude, w$latitude)
  p_s2 <- file.path(P$patch_s2,   paste0(w$window_id, ".tif"))
  p_tp <- file.path(P$patch_topo, paste0(w$window_id, ".tif"))
  ok_s2 <- ok_tp <- FALSE
  res <- try({
    a <- cut_patch(s2, w$longitude, w$latitude, epsg)
    b <- cut_patch(topo, w$longitude, w$latitude, epsg)
    ok_s2 <- !anyNA(terra::values(a)); ok_tp <- !anyNA(terra::values(b))
    if (ok_s2 && ok_tp) {
      terra::writeRaster(a, p_s2, datatype = "FLT4S", overwrite = TRUE)
      terra::writeRaster(b, p_tp, datatype = "FLT4S", overwrite = TRUE)
    }
  }, silent = TRUE)
  h <- terra::extract(host, terra::vect(cbind(w$longitude, w$latitude), crs = "EPSG:4326"))[1, 2]
  meta[[i]] <- tibble(window_id = w$window_id, type = w$type, longitude = w$longitude,
                      latitude = w$latitude, utm_epsg = epsg, host_ha = max(h, 0, na.rm = TRUE),
                      retained = ok_s2 && ok_tp && !inherits(res, "try-error"))
  if (i %% 100 == 0) message(i, " / ", nrow(win))
}
meta <- bind_rows(meta)
readr::write_csv(meta, file.path(P$derived, "windows_meta.csv"))
message("retained windows: ", sum(meta$retained), " / ", nrow(meta))
