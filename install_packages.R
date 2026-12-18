# install_packages.R
# Installs every R package used by the scripts in r_tidyverse/.
#
# Run once from the repository root:
#   Rscript install_packages.R
#
# Tested with R 4.6.1 (2026-06-24). All packages below are on CRAN
# (checked 2026-12-18); none requires installation from GitHub or R-Forge.
#
# Package versions in the tested environment:
#   Amelia 1.8.3          broom 1.0.13          conflicted 1.2.0
#   countrycode 1.9.0     cshapes 2.0           dfidx 0.2.0
#   dplyr 1.2.1           eha 2.12.0            ggplot2 4.0.3
#   ggtern 4.0.0          glmx 0.2.3            haven 2.5.5
#   lmtest 0.9.40         MASS 7.3.66           mlogit 2.0.0
#   modelsummary 2.6.0    nnet 7.3.21           patchwork 1.3.2
#   plot3D 1.4.2          pROC 1.19.1           ProfileLikelihood 1.3
#   pscl 1.5.9            RColorBrewer 1.1.3    readxl 1.6.0
#   rms 8.3.0             sandwich 3.1.3        sbgcop 1.0
#   separationplot 1.4    sf 1.1.2              spduration 0.17.3
#   survival 3.8.12       tibble 3.3.1          tidyverse 2.0.0
#   vcd 1.4.14            VIM 7.5.1             wbstats 1.2
#   WhatIf 1.5.11
#
# MASS, nnet and survival ship with R as "recommended" packages; they are
# listed so that an outdated copy is reported.
#
# Notes:
#   - Chapter 12 downloads World Bank data (wbstats) and so needs an internet
#     connection when it runs.
#   - mlogit 2.0 changed how it stores log-likelihoods; the Chapter 9 script
#     works with both 1.1-x and 2.0.

pkgs <- c(
  "Amelia", "broom", "conflicted", "countrycode", "cshapes", "dfidx",
  "dplyr", "eha", "ggplot2", "ggtern", "glmx", "haven", "lmtest", "MASS",
  "mlogit", "modelsummary", "nnet", "patchwork", "plot3D", "pROC",
  "ProfileLikelihood", "pscl", "RColorBrewer", "readxl", "rms", "sandwich",
  "sbgcop", "separationplot", "sf", "spduration", "survival", "tibble",
  "tidyverse", "vcd", "VIM", "wbstats", "WhatIf"
)

missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing) > 0) {
  message("Installing: ", paste(missing, collapse = ", "))
  install.packages(missing, repos = "https://cloud.r-project.org")
} else {
  message("All required packages are already installed.")
}

still_missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(still_missing) > 0) {
  stop("Could not install: ", paste(still_missing, collapse = ", "))
}
message("Done.")
