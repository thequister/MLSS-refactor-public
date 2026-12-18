# Chapter 5: Model Fit, Selection, and Validation — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of Chapter_5-13.R using the tidyverse ecosystem.
# Chapter 5 covers model fit diagnostics, in-sample vs. out-of-sample evaluation,
# and model selection via cross-validation using two running examples:
#   (a) Fearon & Laitin (2003) civil war onset logit
#   (b) Rose (2004) / Tomz, Goldstein & Rivers (2007) trade gravity OLS
#
# Modernizations applied:
#   foreign::read.dta()              -> haven::read_dta()
#   texreg() / stargazer()           -> modelsummary()
#   rms::ols() + rms::robcov()       -> lm() + sandwich::vcovCL()
#   crossval::crossval()             -> manual kfold_mse() helper (base R)
#   pROC::plot.roc() (base)          -> pROC::roc() + ggplot2::ggroc()
#   attach() / detach()              -> explicit dplyr / data= arguments
#   All base R plots                 -> ggplot2
#
# Bug fixed from original:
#   Lines 222-239 in original used X/y from the full TGR dataset (via attach)
#   for the "early" period CV, producing incorrect MSEs.  This rewrite performs
#   the early-period CV on the correct data.early subset.
#
# Data setup:
#   flmdw.csv and TGR2007.dta are extracted from data/ch5data-13.zip on first run.
#   Run this script from the project root directory.

rm(list = ls()); gc()
set.seed(123)

# ── Libraries ─────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(tidyverse)      # dplyr, ggplot2, tidyr, readr, purrr
  library(haven)          # read_dta()        replaces foreign
  library(modelsummary)   # tables            replaces texreg / stargazer
  library(sandwich)       # vcovCL()          replaces rms::robcov()
  library(pROC)           # roc(), ggroc()
})

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")

# ── Data setup ─────────────────────────────────────────────────────────────────
zip_path  <- file.path("data", "ch5data-13.zip")
csv_path  <- file.path("data", "ch5data", "flmdw.csv")
dta_path  <- file.path("data", "ch5data", "TGR2007.dta")

if (!file.exists(csv_path)) {
  if (!file.exists(zip_path)) stop("data/ch5data-13.zip not found.")
  unzip(zip_path, exdir = "data")
  message("Extracted ch5data-13.zip to data/ch5data/")
}

# ── Table 5.1: Fearon & Laitin (2003) Civil War Onset ─────────────────────────
# Logit model for civil war onset. onset is binary (1=civil war onset).
# The original read.csv() adds a row-number column at position 1; remove it.
flmdw <- read_csv(csv_path, show_col_types = FALSE) |>
  dplyr::select(-1)   # drop the spurious index column (position 1)

fl_mod <- glm(
  as.factor(onset) ~ warl + gdpenl + lpopl1 + lmtnest + ncontig +
    Oil + nwstate + instab + polity2l + ethfrac + relfrac,
  family = binomial(link = "logit"),
  data   = flmdw
)

coef_labels_fl <- c(
  warl     = "Prior war",
  gdpenl   = "GDP per capita",
  lpopl1   = "Population (log)",
  lmtnest  = "% Mountainous",
  ncontig  = "Noncontiguous state",
  Oil      = "Oil exporter",
  nwstate  = "New state",
  instab   = "Instability",
  polity2l = "Democracy",
  ethfrac  = "Ethnic fractionalization",
  relfrac  = "Religious fractionalization"
)

cat("\n### Table 5.1: Fearon & Laitin Civil War Onset ###\n")
# gof_omit uses "RMSE" only so that AIC and BIC are preserved in the table.
# The book's Table 5.1 (p. 87) explicitly reports log L = -483, AIC = 990,
# BIC = 1071.  An earlier "IC|RMSE" regex erroneously dropped both via
# substring matching on "IC" within "AIC"/"BIC".
modelsummary(
  fl_mod,
  coef_rename = coef_labels_fl,
  stars       = FALSE,
  digits      = 3,
  gof_omit    = "RMSE",
  title       = "Table 5.1: Logit of Civil War Onset (Fearon & Laitin 2003)"
)

# ── Figure 5.2: In-sample vs Out-of-sample ROC ────────────────────────────────
# 50/50 random split: model fit on half, predict on the other, then swap.
# This gives every row both an in-sample (is) and out-of-sample (oos) prediction.
set.seed(123)
n_fl      <- nrow(flmdw)
train_idx <- sample(n_fl, size = floor(n_fl / 2))
test_idx  <- setdiff(seq_len(n_fl), train_idx)

fl_train <- flmdw[train_idx, ]
fl_test  <- flmdw[test_idx,  ]

fl_formula <- as.factor(onset) ~ warl + gdpenl + lpopl1 + lmtnest + ncontig +
  Oil + nwstate + instab + polity2l + ethfrac + relfrac

# Fit on training set; predict on both halves
fit1         <- glm(fl_formula, family = binomial("logit"), data = fl_train)
pi_is_train  <- predict(fit1, type = "response")                   # in-sample
pi_oos_test  <- predict(fit1, type = "response", newdata = fl_test) # OOS

# Fit on test set; predict on both halves (swapped roles)
fit2         <- glm(fl_formula, family = binomial("logit"), data = fl_test)
pi_is_test   <- predict(fit2, type = "response")
pi_oos_train <- predict(fit2, type = "response", newdata = fl_train)

# Assemble full-sample IS and OOS vectors in original row order
pi_is  <- numeric(n_fl)
pi_oos <- numeric(n_fl)
pi_is[train_idx]  <- pi_is_train;  pi_is[test_idx]  <- pi_is_test
pi_oos[train_idx] <- pi_oos_train; pi_oos[test_idx] <- pi_oos_test

roc_is  <- roc(flmdw$onset, pi_is,  quiet = TRUE)
roc_oos <- roc(flmdw$onset, pi_oos, quiet = TRUE)

# ggroc() with a named list maps curve identity to the "name" aesthetic.
# We pass aes(colour = name, linetype = name) so that both scale_colour_manual()
# and scale_linetype_manual() have an active aesthetic to act on.
# The book's Figure 5.2 (p. 89) shows the in-sample curve as solid and the
# out-of-sample curve as dotted — essential for grayscale reproduction.
fig5_2 <- ggroc(
  list(`In-sample` = roc_is, `Out-of-sample` = roc_oos),
  mapping   = aes(colour = name, linetype = name),
  linewidth = 1.2
) +
  geom_abline(slope = 1, intercept = 1, linetype = "dashed", colour = "grey50") +
  scale_colour_manual(values = c("In-sample" = "black", "Out-of-sample" = "grey55")) +
  scale_linetype_manual(values = c("In-sample" = "solid",  "Out-of-sample" = "dotted")) +
  labs(
    x      = "False positive rate (1 − Specificity)",
    y      = "True positive rate (Sensitivity)",
    title  = "Figure 5.2: In-sample vs Out-of-sample ROC — Civil War",
    colour = NULL, linetype = NULL
  ) +
  theme_classic() +
  theme(legend.position = c(0.8, 0.25))
print(fig5_2)
ggsave(file.path("output", "fig5_2_r.pdf"), plot = fig5_2, width = 5, height = 5)

# ── Trade / gravity model data (Tomz, Goldstein & Rivers 2007) ────────────────
# 234,597 dyad-year observations, 1948–1999.
# Only the columns needed for the four models are loaded.
message("Loading TGR2007.dta — this may take a moment…")
tgr_dat <- read_dta(dta_path) |>
  mutate(year_f = as.factor(year))   # year fixed effects as a factor

cat(sprintf("TGR data: %d rows, years %d–%d\n",
            nrow(tgr_dat), min(tgr_dat$year), max(tgr_dat$year)))

# ── K-fold Cross-Validation Helper ────────────────────────────────────────────
# Replicates crossval::crossval() using lsfit() (OLS).
# X: design matrix WITHOUT intercept; lsfit() prepends its own.
# Returns list(cv_fit = fitted values, mse = CV MSE, mse_se = SE of fold MSEs).
kfold_mse <- function(X, y, k = 5, seed = 123) {
  set.seed(seed)
  n     <- length(y)
  folds <- sample(rep_len(seq_len(k), n))
  preds <- numeric(n)
  fold_mse <- numeric(k)
  for (i in seq_len(k)) {
    test_i        <- folds == i
    fit_i         <- lsfit(X[!test_i, ], y[!test_i])
    preds[test_i] <- cbind(1, X[test_i, ]) %*% fit_i$coef
    fold_mse[i]   <- mean((preds[test_i] - y[test_i])^2)
  }
  list(cv_fit = preds,
       mse    = mean((preds - y)^2),
       mse_se = sqrt(var(fold_mse) / k))
}

# ── Gravity Model Formulas ─────────────────────────────────────────────────────
# basic: simple gravity (distance + GDP + GDPpc + year FE)
f_basic     <- ltrade ~ ldist + lrgdp + lrgdppc + year_f
# basic_wto:  adds GATT/WTO membership indicators
f_basic_wto <- update(f_basic, . ~ . + gattff + gattfn + gattnn + gattfo + gattno)
# default:    full gravity controls, no WTO
f_default   <- ltrade ~ gsp + ldist + lrgdp + lrgdppc +
  regional + custrict + comlang + border + landl + island +
  lareap + comcol + curcol + colony + comctry + year_f
# TGR3:       full gravity + WTO (corrected Rose; main TGR model)
f_TGR3      <- ltrade ~ gattff + gattfn + gattnn + gattfo + gattno + gsp +
  ldist + lrgdp + lrgdppc + regional + custrict + comlang +
  border + landl + island + lareap + comcol + curcol + colony +
  comctry + year_f

# ── Fit the four models for Table 5.2 ─────────────────────────────────────────
message("Fitting gravity models…")
lm_basic     <- lm(f_basic,     data = tgr_dat)
lm_basic_wto <- lm(f_basic_wto, data = tgr_dat)
lm_default   <- lm(f_default,   data = tgr_dat)
lm_TGR3      <- lm(f_TGR3,      data = tgr_dat)

# Clustered variance-covariance matrices (cluster by dyad — same as rms::robcov)
vcov_basic     <- vcovCL(lm_basic,     cluster = ~dyad)
vcov_basic_wto <- vcovCL(lm_basic_wto, cluster = ~dyad)
vcov_default   <- vcovCL(lm_default,   cluster = ~dyad)
vcov_TGR3      <- vcovCL(lm_TGR3,      cluster = ~dyad)

# ── Table 5.2: Trade Gravity Model Replications ───────────────────────────────
coef_labels_tgr <- c(
  gsp       = "GSP",
  ldist     = "Distance",
  lrgdp     = "GDP",
  lrgdppc   = "GDPpc",
  regional  = "Regional FTA",
  custrict  = "Currency union",
  comlang   = "Common language",
  border    = "Shared border",
  landl     = "Num. landlocked",
  island    = "Num. island",
  lareap    = "Land area",
  comcol    = "Common colonizer",
  curcol    = "Currently colonized",
  colony    = "Ever had colonial rel.",
  comctry   = "Common country",
  gattff    = "GATT/WTO-FF",
  gattfn    = "GATT/WTO-FN",
  gattnn    = "GATT/WTO-NN",
  gattfo    = "GATT/WTO-FO",
  gattno    = "GATT/WTO-NO"
)

cat("\n### Table 5.2: Trade Gravity Model Replications ###\n")
modelsummary(
  list(
    "Basic"       = lm_basic,
    "Basic+WTO"   = lm_basic_wto,
    "Default"     = lm_default,
    "TGR3"        = lm_TGR3
  ),
  vcov        = list(vcov_basic, vcov_basic_wto, vcov_default, vcov_TGR3),
  coef_rename = coef_labels_tgr,
  coef_omit   = "year_f|Intercept",
  stars       = FALSE,
  digits      = 3,
  gof_map     = c("nobs", "r.squared", "adj.r.squared"),
  title       = "Table 5.2: Trade Gravity Models (OLS, dyad-clustered SEs)"
)

# Print fit statistics to console
fit_stats <- tribble(
  ~Model,         ~R2,                                ~AIC,              ~BIC,
  "Basic",        summary(lm_basic)$r.squared,        AIC(lm_basic),     BIC(lm_basic),
  "Basic+WTO",    summary(lm_basic_wto)$r.squared,    AIC(lm_basic_wto), BIC(lm_basic_wto),
  "Default",      summary(lm_default)$r.squared,      AIC(lm_default),   BIC(lm_default),
  "TGR3",         summary(lm_TGR3)$r.squared,         AIC(lm_TGR3),      BIC(lm_TGR3)
)
cat("\n### Model fit statistics ###\n"); print(round(fit_stats[,-1], 2))

# ── Table 5.3: 5-Fold Cross-Validation MSEs ───────────────────────────────────
# Full data CV on four key model specifications.
# crossval::crossval() is replaced by kfold_mse() which uses the same lsfit()
# estimator and returns per-fold MSEs for SE estimation.
#
# NOTE on original code bug:
#   The original's "early period" CV (lines 222-239 of Chapter_5-13.R) reused
#   X/y from the full dataset (via attach), not the year<1967 subset.  This
#   rewrite fixes that and clearly separates the two CV analyses.
message("Running 5-fold cross-validation on full data…")

# Build model matrices (without intercept — lsfit adds its own)
mm_simple     <- model.matrix(~ ldist + lrgdp + lrgdppc + year_f, data=tgr_dat)[,-1]
mm_simple_wto <- model.matrix(~ ldist + lrgdp + lrgdppc + year_f +
                                gattff + gattfn + gattnn + gattfo + gattno,
                              data = tgr_dat)[,-1]
mm_base       <- model.matrix(f_default, data = tgr_dat)[,-1]
mm_TGR3       <- model.matrix(f_TGR3,   data = tgr_dat)[,-1]
y_trade       <- tgr_dat$ltrade

cv_simple     <- kfold_mse(mm_simple,     y_trade, seed = 123)
cv_simple_wto <- kfold_mse(mm_simple_wto, y_trade, seed = 123)
cv_base       <- kfold_mse(mm_base,       y_trade, seed = 123)
cv_TGR3       <- kfold_mse(mm_TGR3,       y_trade, seed = 123)

tbl5_3 <- tibble(
  Model              = c("Simple gravity", "Simple gravity + WTO",
                         "Full gravity (no WTO)", "TGR3 (full)"),
  `CV MSE`           = c(cv_simple$mse, cv_simple_wto$mse,
                          cv_base$mse,   cv_TGR3$mse),
  `SE(CV MSE)`       = c(cv_simple$mse_se, cv_simple_wto$mse_se,
                          cv_base$mse_se,   cv_TGR3$mse_se),
  `In-sample RMSE`   = c(sqrt(mean(resid(lm_basic)^2)),
                          sqrt(mean(resid(lm_basic_wto)^2)),
                          sqrt(mean(resid(lm_default)^2)),
                          sqrt(mean(resid(lm_TGR3)^2)))
)

cat("\n### Table 5.3: 5-Fold CV — Full Data (1948–1999) ###\n")
print(tbl5_3 |> mutate(across(where(is.numeric), \(x) round(x, 4))))

# Early period CV (year < 1967) — correctly restricted to early-period data
message("Running 5-fold CV on early period (year < 1967)…")
tgr_early <- tgr_dat |> filter(year < 1967)
y_early   <- tgr_early$ltrade

mm_simple_e     <- model.matrix(~ ldist + lrgdp + lrgdppc + year_f,
                                data = tgr_early)[,-1]
mm_simple_wto_e <- model.matrix(~ ldist + lrgdp + lrgdppc + year_f +
                                  gattff + gattfn + gattnn + gattfo + gattno,
                                data = tgr_early)[,-1]
mm_base_e       <- model.matrix(f_default, data = tgr_early)[,-1]
mm_TGR3_e       <- model.matrix(f_TGR3,   data = tgr_early)[,-1]

cv_simple_e     <- kfold_mse(mm_simple_e,     y_early, seed = 123)
cv_simple_wto_e <- kfold_mse(mm_simple_wto_e, y_early, seed = 123)
cv_base_e       <- kfold_mse(mm_base_e,       y_early, seed = 123)
cv_TGR3_e       <- kfold_mse(mm_TGR3_e,       y_early, seed = 123)

tbl5_3_early <- tibble(
  Model        = c("Simple gravity", "Simple gravity + WTO",
                   "Full gravity (no WTO)", "TGR3 (full)"),
  `CV MSE`     = c(cv_simple_e$mse, cv_simple_wto_e$mse,
                   cv_base_e$mse,   cv_TGR3_e$mse),
  `SE(CV MSE)` = c(cv_simple_e$mse_se, cv_simple_wto_e$mse_se,
                   cv_base_e$mse_se,   cv_TGR3_e$mse_se)
)

cat("\n### Table 5.3: 5-Fold CV — Early Period (1948–1966) ###\n")
print(tbl5_3_early |> mutate(across(where(is.numeric), \(x) round(x, 4))))


cat("\nChapter 5 (tidyverse) complete.\n")
