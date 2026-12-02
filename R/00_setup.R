# =============================================================================
# LACI — shared setup: packages, configuration, paths, helpers, map theme
# =============================================================================
suppressPackageStartupMessages({
  library(here); library(yaml)
  library(sf); library(terra)
  library(dplyr); library(tidyr); library(readr); library(purrr); library(tibble)
  library(ggplot2)
})
sf::sf_use_s2(FALSE)

CFG <- yaml::read_yaml(here::here("config.yml"))
set.seed(CFG$seed)

.mk <- function(...) { p <- here::here(...); dir.create(p, recursive = TRUE, showWarnings = FALSE); p }

P <- list(
  occ        = here::here("data/occurrences/Bactericera_cockerelli_Colombia_consolidated.csv"),
  depts      = here::here("data/boundaries/Departamentos2010WGS84.shp"),
  colombia   = here::here("data/boundaries/Colombia.shp"),
  host_total = here::here("data/host/solanaceae_host_total.tif"),
  host_stack = here::here("data/host/solanaceae_hosts_stack.tif"),
  s2         = here::here("data/gee_exports/S2_L2A_SR_composite_BC_LACI_2021_2026.tif"),
  topo       = here::here("data/gee_exports/Topo_stack_30m_BC_LACI_2021_2026.tif"),
  derived    = .mk("data/derived"),
  patch_s2   = .mk("data/derived/patches/S2"),
  patch_topo = .mk("data/derived/patches/TOPO"),
  prithvi    = .mk("data/derived/prithvi"),
  tables     = .mk("tables"),
  figures    = .mk("figures")
)

# ---- helpers ---------------------------------------------------------------
z01 <- function(x) {                      # min-max rescaling to [0, 1]
  r <- range(x, na.rm = TRUE)
  if (!is.finite(diff(r)) || diff(r) == 0) return(rep(0, length(x)))
  (x - r[1]) / diff(r)
}
utm_epsg <- function(lon, lat) {          # WGS84 / UTM zone of a point
  zone <- floor((lon + 180) / 6) + 1
  ifelse(lat >= 0, 32600 + zone, 32700 + zone)
}
read_occ <- function() {
  readr::read_csv(P$occ, show_col_types = FALSE) |>
    sf::st_as_sf(coords = c("longitude", "latitude"), crs = 4326, remove = FALSE)
}
read_depts <- function() {
  sf::st_read(P$depts, quiet = TRUE) |> sf::st_transform(4326) |> sf::st_make_valid()
}
save_tab <- function(x, name) readr::write_csv(x, file.path(P$tables, name))

# ---- cartographic identity of the project ------------------------------------
PANEL_BG <- "#E5E5E5"; TERRITORY <- "#9E9E9E"; ICA_RED <- "#B33A1E"
theme_laci <- function(base = 8) {
  ggplot2::theme_gray(base_size = base) +
    ggplot2::theme(panel.background = ggplot2::element_rect(fill = PANEL_BG, colour = NA),
                   panel.grid.major = ggplot2::element_line(colour = "white", linewidth = 0.3),
                   panel.grid.minor = ggplot2::element_blank(),
                   plot.tag = ggplot2::element_text(face = "bold"),
                   legend.key.size = grid::unit(3, "mm"))
}
save_fig <- function(p, name, w = 183, h = 160) {
  ggplot2::ggsave(file.path(P$figures, name), p, width = w, height = h, units = "mm",
                  dpi = 570, compression = "lzw")
}
message("LACI setup loaded | seed = ", CFG$seed)
