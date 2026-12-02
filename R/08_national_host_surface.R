# =============================================================================
# Step 8 — Departmental / national host-connectivity surface (Section 2.9, Fig. 7–8A,
# Table 3). Derived from the CROPGRIDS host template ONLY (no occurrences, no
# attention graphs): it is an upscaling device for surveillance prioritization and
# is interpreted separately from the patch-level LACI.
#   fragmentation = 100 x (contiguous host patches) / (department cells)
#   score = z01( 0.55 z01(ln(1 + host area)) + 0.45 z01(ln(1 + fragmentation)) )
#   corridor between adjacent departments if both host areas > 40th percentile and
#   min(score) > 0.25
# =============================================================================
source(here::here("R/00_setup.R"))

host  <- terra::rast(P$host_total)
depts <- read_depts() |> mutate(dep_id = row_number())
dr    <- terra::rasterize(terra::vect(depts), host, field = "dep_id")
hpos  <- terra::ifel(host > 0, host, 0)

stats <- purrr::map_dfr(depts$dep_id, function(i) {
  m     <- dr == i
  cells <- as.numeric(terra::global(m, "sum", na.rm = TRUE))
  area  <- as.numeric(terra::global(terra::mask(hpos, m, maskvalues = c(0, NA)), "sum", na.rm = TRUE))
  hb    <- terra::ifel(m & host > 0, 1, NA)
  np    <- if (all(is.na(terra::values(hb)))) 0 else
             length(unique(na.omit(terra::values(terra::patches(hb, directions = 4)))))
  tibble(dep_id = i, cells = cells, host_area_ha = area, n_host_patches = np)
})
NS <- CFG$national_surface
surf <- depts |> sf::st_drop_geometry() |> select(dep_id, DEPARTAMEN) |> left_join(stats, by = "dep_id") |>
  mutate(frag_raw = 100 * n_host_patches / pmax(cells, 1),
         frag     = z01(log1p(frag_raw)),
         score    = z01(NS$w_area * z01(log1p(host_area_ha)) + NS$w_frag * frag))

# corridors between adjacent departments
simp <- sf::st_buffer(sf::st_simplify(depts, dTolerance = 0.03), 0.02)
adj  <- sf::st_intersects(simp, sparse = TRUE)
thr  <- quantile(surf$host_area_ha, NS$corridor_area_pct / 100, na.rm = TRUE)
cor_tab <- purrr::map_dfr(seq_along(adj), function(i) {
  j <- adj[[i]][adj[[i]] > i]
  if (!length(j)) return(NULL)
  tibble(a = i, b = j)
}) |>
  mutate(strength = pmin(surf$score[a], surf$score[b])) |>
  filter(surf$host_area_ha[a] > thr, surf$host_area_ha[b] > thr, strength > NS$corridor_min_score) |>
  mutate(from = surf$DEPARTAMEN[a], to = surf$DEPARTAMEN[b])
deg <- table(c(cor_tab$from, cor_tab$to))
surf$corridor_degree <- as.integer(deg[surf$DEPARTAMEN]); surf$corridor_degree[is.na(surf$corridor_degree)] <- 0L

save_tab(surf, "national_host_surface.csv"); save_tab(cor_tab, "corridors.csv")
sf::st_write(left_join(depts, surf, by = c("dep_id", "DEPARTAMEN")),
             file.path(P$derived, "national_host_surface.gpkg"), delete_dsn = TRUE, quiet = TRUE)

# Table 3
occ <- sf::st_read(file.path(P$derived, "occurrences.gpkg"), quiet = TRUE)
n_occ <- table(occ$department)
t3 <- surf |> filter(DEPARTAMEN %in% names(n_occ)) |>
  transmute(department = DEPARTAMEN, occurrences = as.integer(n_occ[DEPARTAMEN]),
            score = round(score, 2), fragmentation = round(frag, 2), corridor_degree) |>
  bind_rows(tibble(department = "National (32 depts.)", occurrences = nrow(occ),
                   score = round(median(surf$score), 2), fragmentation = NA,
                   corridor_degree = round(mean(surf$corridor_degree), 1)))
save_tab(t3, "table3_departments.csv"); print(t3)
# Expected: NARIÑO 0.82 / BOYACA 0.75 / CAUCA 0.69; national median 0.75.
