# =============================================================================
# Step 9 — Data-driven figures (ggplot2 + tidyterra; TIFF LZW, 570 dpi)
# Fig. 2 study area | Fig. 6 LACI vs classical | Fig. 7 national surface |
# Fig. 9 discrimination incl. spatial-block CV | Fig. S5 spatial blocks
# Project cartographic identity: grey90 panel, white grid,
# grey territory, thin black departmental lines.
# =============================================================================
source(here::here("R/00_setup.R"))
library(patchwork); library(tidyterra); library(scales)

depts <- read_depts()
occ   <- sf::st_read(file.path(P$derived, "occurrences.gpkg"), quiet = TRUE)
base  <- list(geom_sf(data = depts, fill = TERRITORY, colour = NA),
              geom_sf(data = depts, fill = NA, colour = "black", linewidth = 0.15),
              coord_sf(xlim = c(-80, -66), ylim = c(-4.5, 13.2), expand = FALSE),
              labs(x = "Lon", y = "Lat"), theme_laci())
AMERICA <- c("#3E7B4F","#6DA361","#9BC079","#C9D98F","#E4E0A3","#E2C77E","#CBA25C","#A97C45","#835B34","#F2ECE3")
CROP_COL <- c(potato = "#7B4B23", tomato = "#E0A030", pepper = "#E8C84B",
              chilleetc = "#8A6BB0", eggplant = "#3F6FA3", tobacco = "#5F8D4E")

# ---------------------------------------------------------------- Figure 2 ----
stk <- terra::rast(P$host_stack); names(stk) <- c("potato","tomato","pepper","chilleetc","eggplant","tobacco")
dom <- terra::which.max(terra::ifel(stk > 0, stk, NA)); names(dom) <- "crop"
domdf <- as.data.frame(dom, xy = TRUE, na.rm = TRUE) |> mutate(crop = names(stk)[crop])
fA <- ggplot() + base + geom_sf(data = occ, colour = ICA_RED, size = 0.4) + labs(tag = "A")
fB <- ggplot() + base[1:2] + geom_tile(data = domdf, aes(x, y, fill = crop)) + base[3:5] +
  scale_fill_manual(values = CROP_COL, name = "Solanaceae host") + labs(tag = "B")
dep_n <- occ |> sf::st_drop_geometry() |> count(department)
fC <- ggplot(dep_n, aes(log10(1 + n), reorder(department, n))) + geom_col(fill = ICA_RED) +
  geom_text(aes(label = n), hjust = -0.2, size = 2.2) + labs(x = "log10(1 + occurrences)", y = NULL, tag = "C") +
  theme_laci()
src <- occ |> sf::st_drop_geometry() |> count(source)
fD <- ggplot(src, aes(reorder(source, -n), n)) + geom_col(fill = "#A1C1A1", colour = "#5C706A") +
  geom_text(aes(label = comma(n)), vjust = -0.3, size = 2.2) + labs(x = "Record source", y = "Number of occurrences", tag = "D") +
  theme_laci() + theme(axis.text.x = element_text(angle = 20, hjust = 1))
save_fig((fA | fB) / (fC | fD), "Fig2_study_area.tif", h = 170)

# ------------------------------------------------------- Figures 6 and 9 ------
ev  <- readRDS(file.path(P$derived, "evaluation.rds")); D <- ev$D
sp  <- readr::read_csv(file.path(P$tables, "spearman_LACI_vs_classical.csv"), show_col_types = FALSE)
CL  <- c("TA","NP","PD","LPI","ED","AREA_MN","SHDI","SHEI","CONTAG","IJI","AI","COHESION","DIVISION","MESH")
Pz  <- filter(D, presence == 1)
cm  <- cor(Pz[, c("LACI", CL)], method = "spearman", use = "pairwise")
cmd <- as.data.frame(as.table(cm))
g6a <- ggplot(cmd, aes(Var1, Var2, fill = Freq)) + geom_tile() +
  scale_fill_gradient2(low = "#4C6A92", mid = "white", high = "#B33A1E", limits = c(-1, 1), name = "ρ") +
  labs(x = NULL, y = NULL, tag = "A") + theme_laci() + theme(axis.text.x = element_text(angle = 90, hjust = 1))
g6b <- ggplot(Pz, aes(SHDI, LACI)) + geom_point(size = 0.4, alpha = 0.4, colour = "#5C706A") +
  geom_smooth(method = "lm", se = FALSE, colour = ICA_RED, linewidth = 0.6) + labs(tag = "B") + theme_laci()
g6c <- Pz |> mutate(Q = factor(ntile(LACI, 4))) |> select(Q, SHDI, CONTAG, ED) |>
  pivot_longer(-Q) |> group_by(name) |> mutate(value = as.numeric(scale(value))) |>
  ggplot(aes(Q, value, fill = name)) + geom_boxplot(outlier.size = 0.2, linewidth = 0.2) +
  labs(x = "LACI quartile", y = "Standardized value", fill = NULL, tag = "C") + theme_laci()
g6d <- ggplot(sp, aes(abs_rho, reorder(metric, abs_rho), fill = abs_rho > 0.4)) + geom_col() +
  geom_vline(xintercept = 0.4, linetype = 2, linewidth = 0.3) +
  scale_fill_manual(values = c(`TRUE` = ICA_RED, `FALSE` = "#7B90A4"), guide = "none") +
  labs(x = "|Spearman ρ| with LACI", y = NULL, tag = "D") + theme_laci()
save_fig((g6a | g6b) / (g6c | g6d), "Fig6_LACI_stats.tif", h = 170)

curves <- purrr::map_dfr(c("LACI","SHDI","CONTAG"), function(m) {
  r <- pROC::roc(D$y, D[[m]], direction = "auto", quiet = TRUE)
  tibble(metric = m, fpr = 1 - r$specificities, tpr = r$sensitivities, AUC = as.numeric(r$auc))
}) |> mutate(lab = sprintf("%s AUC = %.2f", metric, AUC))
g9a <- ggplot(curves, aes(fpr, tpr, colour = lab)) + geom_path(linewidth = 0.6) +
  geom_abline(linetype = 2, linewidth = 0.3) + scale_colour_manual(values = c(ICA_RED, "#A1C1A1", "#5F86A7")) +
  labs(x = "False positive rate", y = "True positive rate", colour = NULL, tag = "A") + theme_laci() +
  theme(legend.position = c(0.7, 0.2))
prc <- purrr::map_dfr(c("LACI","SHDI"), function(m) {
  r <- pROC::roc(D$y, D[[m]], direction = "auto", quiet = TRUE); s <- if (r$direction == "<") D[[m]] else -D[[m]]
  pr <- PRROC::pr.curve(scores.class0 = s[D$y == 1], scores.class1 = s[D$y == 0], curve = TRUE)
  tibble(metric = m, recall = pr$curve[, 1], precision = pr$curve[, 2])
})
g9b <- ggplot(prc, aes(recall, precision, colour = metric)) + geom_path(linewidth = 0.6) +
  scale_colour_manual(values = c(LACI = ICA_RED, SHDI = "#5F86A7")) + labs(colour = NULL, tag = "B") + theme_laci()
g9c <- ev$imp |> slice_head(n = 9) |> ggplot(aes(importance, reorder(metric, importance), fill = metric == "LACI")) +
  geom_col() + scale_fill_manual(values = c(`TRUE` = ICA_RED, `FALSE` = "#A1C1A1"), guide = "none") +
  labs(x = "Random forest importance", y = NULL, tag = "C") + theme_laci()
q <- readr::read_csv(file.path(P$tables, "laci_quintiles.csv"), show_col_types = FALSE)
g9d <- ggplot(q, aes(factor(q), prop_occurrence)) + geom_col(fill = "#7B90A4") +
  labs(x = "LACI quintile", y = "Proportion of occurrence windows", tag = "D") + theme_laci()
cvl <- ev$cv |> select(metric, random_mean, random_sd, block_mean, block_sd) |>
  pivot_longer(-metric, names_to = c("scheme", ".value"), names_pattern = "(random|block)_(mean|sd)") |>
  mutate(metric = factor(metric, levels = ev$cv$metric),
         scheme = factor(scheme, c("random","block"), c("Random 5-fold CV","Spatial-block CV")))
g9e <- ggplot(cvl, aes(metric, mean, fill = scheme)) +
  geom_col(position = position_dodge(0.8), width = 0.75, colour = "#3B3B3B", linewidth = 0.2) +
  geom_errorbar(aes(ymin = mean - sd, ymax = mean + sd), position = position_dodge(0.8), width = 0.2, linewidth = 0.3) +
  geom_hline(yintercept = 0.5, linetype = 2, linewidth = 0.3) + coord_cartesian(ylim = c(0.45, 1.05)) +
  scale_fill_manual(values = c("#BFC9D6", ICA_RED)) +
  labs(x = "Landscape metric", y = "AUC (occurrence-density\ndiscrimination)", fill = NULL, tag = "E") +
  theme_laci() + theme(legend.position = "top")
save_fig((g9a | g9b) / (g9c | g9d) / g9e + plot_layout(heights = c(1, 1, 1.4)), "Fig9_validation.tif", h = 215)

# ---------------------------------------------------------------- Figure 7 ----
ns  <- sf::st_read(file.path(P$derived, "national_host_surface.gpkg"), quiet = TRUE)
ctr <- sf::st_point_on_surface(ns)
cr  <- readr::read_csv(file.path(P$tables, "corridors.csv"), show_col_types = FALSE)
xy  <- sf::st_coordinates(ctr); rownames(xy) <- ns$DEPARTAMEN
seg <- cr |> mutate(x = xy[from, 1], y = xy[from, 2], xend = xy[to, 1], yend = xy[to, 2])
grid <- terra::rast(xmin = -80, xmax = -66, ymin = -4.5, ymax = 13.2, resolution = 0.05, crs = "EPSG:4326")
pv  <- terra::vect(data.frame(x = xy[, 1], y = xy[, 2], frag = ns$frag), geom = c("x", "y"), crs = "EPSG:4326")
fr  <- terra::mask(terra::interpIDW(grid, pv, field = "frag", radius = 6, power = 2), terra::vect(depts))
g7a <- ggplot() + base[1] + geom_spatraster(data = fr) + base[2:5] +
  scale_fill_whitebox_c(palette = "deep", na.value = NA, name = "Fragmentation") + labs(tag = "A")
g7b <- ggplot() + geom_sf(data = ns, aes(fill = score), colour = "black", linewidth = 0.15) + base[3:5] +
  scale_fill_gradientn(colours = AMERICA, limits = c(0, 1), name = "LACI scale") + labs(tag = "B")
g7c <- ggplot() + base[1:2] + geom_segment(data = seg, aes(x, y, xend = xend, yend = yend), colour = "#26304A", linewidth = 0.5) +
  geom_point(data = cbind(as.data.frame(xy), score = ns$score), aes(X, Y, size = score, colour = score)) +
  geom_sf(data = occ, colour = ICA_RED, size = 0.3) + base[3:5] +
  scale_colour_gradientn(colours = AMERICA, guide = "none") + scale_size(range = c(0.5, 3), guide = "none") + labs(tag = "C")
g7d <- g7b + geom_segment(data = seg, aes(x, y, xend = xend, yend = yend), colour = "#26304A", linewidth = 0.5) +
  geom_sf(data = occ, colour = ICA_RED, size = 0.3) + base[3] + labs(tag = "D")
save_fig((g7a | g7b) / (g7c | g7d), "Fig7_LACI_maps.tif", h = 215)

# ---------------------------------------------------------------- Figure S5 ---
blk <- sf::st_make_grid(sf::st_as_sfc(sf::st_bbox(c(xmin = -80, xmax = -66, ymin = -5, ymax = 14), crs = 4326)),
                        cellsize = CFG$evaluation$block_deg)
s5a <- ggplot() + base[1:2] + geom_sf(data = blk, fill = NA, colour = "#5F86A7", linewidth = 0.15) +
  geom_point(data = D, aes(longitude, latitude, colour = type), size = 0.3) + base[3:5] +
  scale_colour_manual(values = c(presence = ICA_RED, pseudo_absence = "#26304A"), name = NULL) +
  labs(tag = "A", subtitle = sprintf("%d spatial blocks (%g°)", ev$cv$n_blocks[1], CFG$evaluation$block_deg))
s5b <- ggplot(ev$cv, aes(factor(metric, metric))) +
  geom_point(aes(y = random_mean), colour = "#8A97A8") + geom_line(aes(y = random_mean, group = 1), colour = "#8A97A8") +
  geom_pointrange(aes(y = block_mean, ymin = block_lo, ymax = block_hi), colour = ICA_RED, shape = 15) +
  geom_hline(yintercept = 0.5, linetype = 2, linewidth = 0.3) + labs(x = "Landscape metric", y = "AUC", tag = "B") + theme_laci()
save_fig(s5a | s5b, "FigS5_spatial_block.tif", h = 90)
message("figures written to ", P$figures)
