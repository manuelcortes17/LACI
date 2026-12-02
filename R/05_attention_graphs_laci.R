# =============================================================================
# Step 5 — Attention graphs (igraph) and the Landscape Attention Connectivity Index
#   1. drop the class-token row/column           -> 196 x 196 spatial-token matrix
#   2. keep the k = 8 strongest entries per row   (diagonal excluded)
#   3. symmetrize W = (A + t(A)) / 2, zero diagonal
#   4. descriptors; path-based ones use distances d = 1 / w
#   5. LACI = 0.4 z(λ2·ln(1+h)) − 0.3 z(Q·ln(1+h)) + 0.3 z(B·ln(1+h)),
#      z = min–max over all windows; final affine rescaling to [0, 1]
# =============================================================================
source(here::here("R/00_setup.R"))
library(igraph)

meta <- readr::read_csv(file.path(P$derived, "windows_meta.csv"), show_col_types = FALSE) |>
  filter(retained)
info <- jsonlite::read_json(file.path(P$prithvi, "run_info.json"))
N <- info$tokens                                    # 197 = CLS + 14 x 14

read_attn <- function(id, which = CFG$graph$attention) {
  f <- file.path(P$prithvi, "attn", paste0(id, "_", which, ".f32"))
  v <- readBin(f, what = "numeric", size = 4, endian = "little", n = file.size(f) / 4)
  if (which == "last") {                            # H x N x N -> mean over heads
    H <- length(v) / (N * N)
    a <- array(v, dim = c(N, N, H))                 # column-major view of row-major data
    v <- as.vector(apply(a, c(1, 2), mean))
  }
  t(matrix(v, N, N))                                # row-major -> R matrix
}

attn_graph <- function(A, k = CFG$graph$k_nn) {
  A <- A[-1, -1]; diag(A) <- 0
  n <- nrow(A); M <- matrix(0, n, n)
  for (i in seq_len(n)) { j <- order(A[i, ], decreasing = TRUE)[seq_len(k)]; M[i, j] <- A[i, j] }
  Wm <- (M + t(M)) / 2; diag(Wm) <- 0
  igraph::graph_from_adjacency_matrix(Wm, mode = "undirected", weighted = TRUE, diag = FALSE)
}

spectral_gap <- function(g) {
  Wm <- as.matrix(igraph::as_adjacency_matrix(g, attr = "weight"))
  d  <- rowSums(Wm); dinv <- ifelse(d > 0, 1 / sqrt(d), 0)
  L  <- diag(length(d)) - (dinv * Wm) * rep(dinv, each = length(d))
  ev <- sort(eigen(L, symmetric = TRUE, only.values = TRUE)$values)
  ev[2]
}

descriptors <- function(g) {
  w <- igraph::E(g)$weight; n <- igraph::vcount(g)
  com <- igraph::cluster_fast_greedy(g, weights = w)
  tibble(
    strength_mean   = mean(igraph::strength(g, weights = w)),
    link_density    = igraph::edge_density(g),
    clustering_w    = mean(igraph::transitivity(g, type = "barrat", weights = w, isolates = "zero")),
    transitivity    = igraph::transitivity(g, type = "global"),
    assortativity   = igraph::assortativity_degree(g, directed = FALSE),
    spectral_gap    = spectral_gap(g),
    modularity      = igraph::modularity(com),
    n_communities   = length(com),
    edge_betweenness = mean(igraph::edge_betweenness(g, weights = 1 / w, directed = FALSE)) /
                       (n * (n - 1) / 2),
    closeness       = mean(igraph::closeness(g, weights = 1 / w, normalized = TRUE))
  )
}

net <- purrr::map_dfr(seq_len(nrow(meta)), function(i) {
  if (i %% 200 == 0) message(i, " / ", nrow(meta))
  descriptors(attn_graph(read_attn(meta$window_id[i]))) |>
    mutate(window_id = meta$window_id[i], .before = 1)
})

hw <- log1p(meta$host_ha[match(net$window_id, meta$window_id)])
L  <- CFG$laci
net <- net |>
  mutate(host_w   = hw,
         z_gap    = z01(spectral_gap * host_w),
         z_mod    = z01(modularity * host_w),
         z_betw   = z01(edge_betweenness * host_w),
         LACI_raw = L$w_spectral * z_gap + L$w_modularity * z_mod + L$w_betweenness * z_betw,
         LACI     = z01(LACI_raw))                  # affine: ranks/AUC unchanged
readr::write_csv(net, file.path(P$derived, "network_descriptors_laci.csv"))

# Table S3 — distribution of the descriptors (presence windows)
pres <- net |> semi_join(filter(meta, type == "presence"), by = "window_id")
tabS3 <- pres |>
  summarise(across(c(spectral_gap, modularity, edge_betweenness, strength_mean, clustering_w, n_communities),
                   list(median = median, min = min, max = max))) |>
  pivot_longer(everything(), names_to = c("descriptor", ".value"), names_pattern = "(.*)_(median|min|max)")
save_tab(tabS3, "tableS3_network_descriptors.csv")
print(tabS3)
