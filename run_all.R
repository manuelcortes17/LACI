# =============================================================================
# LACI — run the full pipeline from R (Python is called once, for Prithvi only)
#   Rscript run_all.R
# =============================================================================
source(here::here("R/00_setup.R"))
step <- function(f) { message("\n==== ", f, " ===="); source(here::here("R", f), local = new.env()) }

step("01_occurrences.R")
step("02_pseudoabsences.R")

if (!file.exists(P$s2) || !file.exists(P$topo)) {
  message("\nGEE exports not found in data/gee_exports/.",
          "\n  1) upload data/derived/windows_points.csv as users/<USER>/laci_windows",
          "\n  2) run gee/01_s2_terrain_composite.js and download both GeoTIFFs",
          "\n  3) re-run this script.")
  step("08_national_host_surface.R")            # needs only the host template
  quit(save = "no")
}

step("03_extract_patches.R")

# ---- Step 4: Prithvi-EO-2.0 inference (the only Python step) -----------------
st <- system2(CFG$prithvi$python,
              c(shQuote(here::here("python/prithvi_embeddings.py")), "--root", shQuote(here::here()),
                "--checkpoint", CFG$prithvi$checkpoint, "--config", CFG$prithvi$config_json,
                "--hf-repo", CFG$prithvi$hf_repo))
if (st != 0) stop("Prithvi inference failed (see python/requirements.txt)")

step("05_attention_graphs_laci.R")
step("06_landscape_metrics.R")
step("07_evaluation.R")
step("08_national_host_surface.R")
step("09_figures.R")
message("\nDone. Tables in tables/, figures in figures/. Render the report with: quarto render")
