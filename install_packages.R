# R >= 4.3.3. Run once: Rscript install_packages.R
pkgs <- c("here", "yaml", "sf", "terra", "dplyr", "tidyr", "readr", "purrr", "tibble",
          "stringr", "readxl", "pdftools", "jsonlite",
          "igraph", "landscapemetrics", "pROC", "PRROC", "ranger", "spdep",
          "ggplot2", "tidyterra", "patchwork", "scales", "knitr", "rmarkdown")
new <- setdiff(pkgs, rownames(installed.packages()))
if (length(new)) install.packages(new)
# Optional, for an exact lockfile: install.packages("renv"); renv::init(); renv::snapshot()
message("R packages ready. For Step 4 (Prithvi) also run: pip install -r python/requirements.txt")
