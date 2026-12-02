# =============================================================================
# Step 7 — Complementarity and discrimination (Sections 2.10, 3.5, 3.6b, 3.7, 3.9)
#   * Spearman LACI vs 14 metrics, Bonferroni-adjusted (presence windows)
#   * Occurrence-density target: records within 5 km of each window centre,
#     standardized; dichotomized at zero for ROC/PR (occurrence vs pseudo-absence)
#   * ROC (pROC, DeLong 95 % CI) and precision–recall (PRROC) per metric
#   * Random forest (ranger, permutation importance): presence vs pseudo-absence
#   * Repeated random 5-fold vs spatial-block CV (1° blocks), sign fixed on training
#   * Moran's I (inverse distance within 20 km), Ward clusters of embeddings
# The same occurrence set defines the target and the evaluation: results are a
# retrospective, within-sample discrimination, not independent prediction.
# =============================================================================
source(here::here("R/00_setup.R"))
library(pROC); library(PRROC); library(ranger); library(spdep)

meta <- readr::read_csv(file.path(P$derived, "windows_meta.csv"), show_col_types = FALSE) |> filter(retained)
net  <- readr::read_csv(file.path(P$derived, "network_descriptors_laci.csv"), show_col_types = FALSE)
lmx  <- readr::read_csv(file.path(P$derived, "landscape_metrics.csv"), show_col_types = FALSE)
occ  <- sf::st_read(file.path(P$derived, "occurrences.gpkg"), quiet = TRUE)
CLASSIC <- c("TA","NP","PD","LPI","ED","AREA_MN","SHDI","SHEI","CONTAG","IJI","AI","COHESION","DIVISION","MESH")
LEAD    <- c("LACI","SHDI","ED","CONTAG","MESH","AI")

D <- meta |> inner_join(select(net, window_id, LACI), by = "window_id") |>
  inner_join(lmx, by = "window_id")
pts <- sf::st_as_sf(D, coords = c("longitude","latitude"), crs = 4326) |> sf::st_transform(CFG$crs_metric)
om  <- sf::st_transform(occ, CFG$crs_metric)

# ---- occurrence-density target ------------------------------------------------
D$density   <- lengths(sf::st_is_within_distance(pts, om, dist = CFG$evaluation$density_radius_km * 1000))
D$density_z <- as.numeric(scale(D$density))
# Pseudo-absences lie >= 5 km from any record, so their 5-km density is 0 by construction:
# the proxy is dichotomized at zero (occurrence vs pseudo-absence windows); its continuous
# standardized value is used for the rank correlation with the target.
D$y <- switch(CFG$evaluation$target_threshold,
              zero   = as.integer(D$density > 0),
              median = as.integer(D$density_z > median(D$density_z)),
              as.integer(D$density_z > as.numeric(CFG$evaluation$target_threshold)))
stopifnot(length(unique(D$y)) == 2)
D$presence <- as.integer(D$type == "presence")

# ---- 1. Spearman complementarity (presence windows) ----------------------------
Pz <- filter(D, presence == 1)
sp <- purrr::map_dfr(CLASSIC, function(m) {
  ct <- suppressWarnings(cor.test(Pz$LACI, Pz[[m]], method = "spearman", exact = FALSE))
  tibble(metric = m, rho = unname(ct$estimate), p = ct$p.value)
}) |> mutate(p_bonferroni = p.adjust(p, "bonferroni"), abs_rho = abs(rho)) |> arrange(desc(abs_rho))
save_tab(sp, "spearman_LACI_vs_classical.csv")

# within-department robustness (only departments with >= 30 windows are estimated)
dep_rho <- Pz |> left_join(sf::st_drop_geometry(occ)[, c("record_id","department")],
                           by = c("window_id" = "record_id")) |>
  group_by(department) |> summarise(n = n(),
    rho_SHDI = if (n() >= 30) cor(LACI, SHDI, method = "spearman") else NA_real_)
save_tab(dep_rho, "spearman_by_department.csv")

# ---- 2. ROC / PR against the density target -----------------------------------
roc_tab <- purrr::map_dfr(c("LACI", CLASSIC), function(m) {
  r  <- pROC::roc(D$y, D[[m]], direction = "auto", quiet = TRUE)
  ci <- as.numeric(pROC::ci.auc(r, method = "delong"))
  s  <- if (r$direction == "<") D[[m]] else -D[[m]]
  pr <- PRROC::pr.curve(scores.class0 = s[D$y == 1], scores.class1 = s[D$y == 0])
  tibble(metric = m, AUC = as.numeric(r$auc), AUC_lo = ci[1], AUC_hi = ci[3],
         AP = pr$auc.davis.goadrich,
         abs_rho_target = abs(cor(D[[m]], D$density_z, method = "spearman")))
}) |> arrange(desc(AUC))
# paired DeLong test LACI vs the best classical metric (superiority is not claimed from points)
best <- roc_tab$metric[roc_tab$metric != "LACI"][1]
dl <- pROC::roc.test(pROC::roc(D$y, D$LACI, direction = "auto", quiet = TRUE),
                     pROC::roc(D$y, D[[best]], direction = "auto", quiet = TRUE), method = "delong")
roc_tab$delong_p_vs_best <- ifelse(roc_tab$metric == "LACI", dl$p.value, NA)
save_tab(roc_tab, "table2_discrimination.csv")

# quintiles of LACI
q <- D |> mutate(q = dplyr::ntile(LACI, 5)) |> group_by(q) |> summarise(prop_occurrence = mean(y), n = n())
save_tab(q, "laci_quintiles.csv")

# ---- 3. Random forest: presence vs pseudo-absence -------------------------------
set.seed(CFG$seed)
rf <- ranger::ranger(x = as.data.frame(D[, c("LACI", CLASSIC)]), y = factor(D$presence),
                     num.trees = CFG$evaluation$rf_trees, importance = "permutation",
                     probability = TRUE, seed = CFG$seed)
imp <- tibble(metric = names(rf$variable.importance), importance = pmax(rf$variable.importance, 0)) |>
  mutate(importance = importance / sum(importance)) |> arrange(desc(importance))
save_tab(imp, "rf_importance.csv")

# ---- 4. Random vs spatial-block cross-validation --------------------------------
auc_fold <- function(s, y, tr, te) {
  if (length(unique(y[te])) < 2 || length(unique(y[tr])) < 2) return(NA_real_)
  a_tr <- as.numeric(pROC::auc(pROC::roc(y[tr], s[tr], direction = "<", quiet = TRUE)))
  s <- if (a_tr >= 0.5) s else -s                          # sign fixed on training only
  as.numeric(pROC::auc(pROC::roc(y[te], s[te], direction = "<", quiet = TRUE)))
}
K <- CFG$evaluation$cv_folds; R <- CFG$evaluation$cv_repeats; B <- CFG$evaluation$block_deg
D$block <- paste(floor(D$longitude / B), floor(D$latitude / B))
blocks  <- unique(D$block)
pfrac   <- tapply(D$y, D$block, mean)[blocks]
order0  <- blocks[order(pfrac)]

cv <- purrr::map_dfr(seq_len(R), function(rep) {
  set.seed(200 + rep); fr <- sample(rep_len(seq_len(K), nrow(D)))           # random folds
  set.seed(100 + rep); ord <- order0
  for (i in seq(1, length(ord) - 1, by = 2)) if (runif(1) < 0.5) ord[c(i, i + 1)] <- ord[c(i + 1, i)]
  fb <- setNames(((seq_along(ord) - 1) %% K) + 1, ord)[D$block]             # block folds
  purrr::map_dfr(seq_len(K), function(k) purrr::map_dfr(LEAD, function(m) tibble(
    rep = rep, fold = k, metric = m,
    random = auc_fold(D[[m]], D$y, fr != k, fr == k),
    block  = auc_fold(D[[m]], D$y, fb != k, fb == k))))
})
cv_sum <- cv |> group_by(metric) |>
  summarise(random_mean = mean(random, na.rm = TRUE), random_sd = sd(random, na.rm = TRUE),
            block_mean = mean(block, na.rm = TRUE), block_sd = sd(block, na.rm = TRUE),
            block_lo = quantile(block, .025, na.rm = TRUE), block_hi = quantile(block, .975, na.rm = TRUE),
            n_block_folds = sum(!is.na(block))) |>
  mutate(n_blocks = length(blocks)) |> arrange(match(metric, LEAD))
readr::write_csv(cv, file.path(P$derived, "cv_folds.csv")); save_tab(cv_sum, "spatial_block_cv.csv")

# ---- 5. Moran's I (presence windows) -------------------------------------------
pp  <- sf::st_coordinates(sf::st_transform(sf::st_as_sf(Pz, coords = c("longitude","latitude"), crs = 4326), CFG$crs_metric))
nb  <- spdep::dnearneigh(pp, 0, CFG$evaluation$moran_dist_km * 1000)
lw  <- spdep::nb2listw(nb, glist = lapply(spdep::nbdists(nb, pp), function(d) 1 / pmax(d, 1)),
                       style = "W", zero.policy = TRUE)
mor <- purrr::map_dfr(LEAD, function(m) {
  mt <- spdep::moran.test(Pz[[m]], lw, zero.policy = TRUE)
  tibble(metric = m, moran_I = unname(mt$estimate[1]), p = mt$p.value)
})
save_tab(mor, "moran.csv")

# ---- 6. Ward landscape modes from the Prithvi embeddings -----------------------
E  <- readr::read_csv(file.path(P$prithvi, "embeddings.csv"), show_col_types = FALSE) |>
  semi_join(Pz, by = "window_id")
hc <- stats::hclust(stats::dist(scale(as.matrix(E[, -1]))), method = "ward.D2")
E$mode <- factor(stats::cutree(hc, k = CFG$evaluation$ward_k))
E <- left_join(E[, c("window_id","mode")], Pz[, c("window_id","LACI")], by = "window_id")
kw <- kruskal.test(LACI ~ mode, data = E)
save_tab(E |> group_by(mode) |> summarise(n = n(), median_LACI = median(LACI)) |>
           mutate(kruskal_p = kw$p.value), "ward_modes.csv")
pca <- prcomp(as.matrix(readr::read_csv(file.path(P$prithvi, "embeddings.csv"), show_col_types = FALSE)[, -1]), scale. = TRUE)
saveRDS(list(D = D, roc = roc_tab, cv = cv_sum, imp = imp, pca = pca$x[, 1:2]), file.path(P$derived, "evaluation.rds"))
print(roc_tab); print(cv_sum); print(mor)
