# Chapter 6: Counterfactual Analysis and Model Comparison — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of chapter_6-13.R using the tidyverse ecosystem.
# Chapter 6 covers probit regression of democratic transitions, counterfactual
# predicted-probability plots with simulation-based uncertainty, and model
# comparison via 10-fold cross-validation and ROC curves.  The running example
# is Ahlquist & Wibbels (2012), estimating the effect of factor endowments and
# international trade openness on democratic transitions 1875–2001.
#
# Modernizations applied:
#   read.csv()                    -> readr::read_csv()
#   subset() / base R wrangling   -> dplyr::filter() / mutate()
#   stargazer()                   -> modelsummary()
#   vcovHC()                      -> unchanged (sandwich package)
#   ROCR::prediction/performance  -> pROC::roc() + ggplot2::ggroc()
#   base R convex hull plot       -> ggplot2 + base chull()
#   manual cbind() design matrix  -> model.matrix(delete.response(terms(fit)), newdata)
#   base R prediction plot        -> ggplot2 geom_ribbon()
#
# Data:
#   AhlquistWibbelsRidingTheWaveAJPSdata.csv, extracted from data/ch6data-13.zip
#   Run from the project root directory.

rm(list = ls()); gc()

# ── Libraries ─────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(tidyverse)      # dplyr, ggplot2, tidyr, readr, purrr
  library(broom)          # tidy(), glance()
  library(modelsummary)   # regression tables   replaces stargazer
  library(sandwich)       # vcovHC()            HC-robust sandwich SEs
  library(lmtest)         # coeftest()
  library(pROC)           # roc(), ggroc()      replaces ROCR
  library(MASS)           # mvrnorm()           simulation draws
  library(WhatIf)         # whatif()            convex-hull model dependence (Table 6.2)
})

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")

# ── Data setup ─────────────────────────────────────────────────────────────────
zip_path <- file.path("data", "ch6data-13.zip")
csv_path <- file.path("data", "ch6data",
                      "AhlquistWibbelsRidingTheWaveAJPSdata.csv")

if (!file.exists(csv_path)) {
  if (!file.exists(zip_path)) stop("data/ch6data-13.zip not found.")
  unzip(zip_path, exdir = "data")
  message("Extracted ch6data-13.zip to data/ch6data/")
}

# ── Data preparation ───────────────────────────────────────────────────────────
# prop.dem.svolik (global share of democracies) is rescaled to percentage units.
# xr.reg (exchange rate regime) is treated as a categorical variable.
# NbTrans flags whether any neighboring country had a democratic transition in
# the prior period (used in subset queries; the formula uses the raw count).
md <- read_csv(csv_path, show_col_types = FALSE) |>
  mutate(
    prop.dem.svolik = 100 * prop.dem.svolik,
    xr.reg          = as.factor(xr.reg)
  )

# Analysis sample: country-years where country existed, post-1874.
# ZAR (Democratic Republic of Congo) is excluded because its labor endowment
# values cause numerical instability in the probit estimation.
is.rs <- md |>
  filter(country.existence == 1, year > 1874, WB.code != "ZAR")

cat(sprintf("Analysis sample: %d country-year observations\n", nrow(is.rs)))

# ── Table 6.1: Probit models of democratic transitions ─────────────────────────
# DV: svolik.dem (1 = democratic, per Svolik 2008; 0 = otherwise).
# Two nested specifications from Ahlquist & Wibbels (2012):
#
#   Model 0 — includes labor endowment (log) and world trade as separate
#     main effects plus their separate interactions with lagged democracy.
#     No interaction between the two structural variables themselves.
#
#   Model 1 — adds a full labor endowment × trade interaction (and its
#     lagged counterpart), capturing how globalization moderates the structural
#     effect of factor endowments on democratization.
#
# Both models use HC-consistent (HC3) sandwich standard errors.
# glm.control() matches the original convergence tolerances.

f_m0 <- svolik.dem ~
  I(svolik.dem.m1) +
  log(labor.endow) + world.trade.gdp.interp +
  I(svolik.dem.m1 * log(labor.endow)) +
  I(svolik.dem.m1 * world.trade.gdp.interp) +
  prop.dem.svolik + I(svolik.dem.m1 * prop.dem.svolik) +
  nb.dem.prop.sv  + I(svolik.dem.m1 * nb.dem.prop.sv)  +
  prev.dem.death.sv + I(svolik.dem.m1 * prev.dem.death.sv) +
  communist + xr.reg + I(nb.demtrans.sv.m1 > 0) +
  I(svolik.dem.m1 * gdppc.growth)

f_m1 <- svolik.dem ~
  I(svolik.dem.m1) +
  log(labor.endow) * world.trade.gdp.interp +
  I(svolik.dem.m1 * log(labor.endow)) * I(svolik.dem.m1 * world.trade.gdp.interp) +
  prop.dem.svolik + I(svolik.dem.m1 * prop.dem.svolik) +
  nb.dem.prop.sv  + I(svolik.dem.m1 * nb.dem.prop.sv)  +
  prev.dem.death.sv + I(svolik.dem.m1 * prev.dem.death.sv) +
  communist + xr.reg + I(nb.demtrans.sv.m1 > 0) +
  I(svolik.dem.m1 * gdppc.growth)

sv.ni.rle <- glm(f_m0, family = binomial(link = "probit"), data = is.rs,
                 control = glm.control(epsilon = 0.0001, maxit = 100))

sv.i.rle  <- glm(f_m1, family = binomial(link = "probit"), data = is.rs,
                 control = glm.control(epsilon = 0.0001, maxit = 100))

# HC-robust variance-covariance matrices (HC3 is vcovHC default)
s2.sv.ni.rle <- vcovHC(sv.ni.rle)
s2.sv.rle    <- vcovHC(sv.i.rle)

# BIC for model comparison (AIC with k = log(n) penalty)
bic_m0 <- AIC(sv.ni.rle, k = log(length(sv.ni.rle$residuals)))
bic_m1 <- AIC(sv.i.rle,  k = log(length(sv.i.rle$residuals)))
cat(sprintf("BIC  Model 0 (no RLE×Trade interaction): %.1f\n", bic_m0))
cat(sprintf("BIC  Model 1 (with RLE×Trade interaction): %.1f\n", bic_m1))

cat("\n### Table 6.1: Probit models of democratic transitions 1875–2001 ###\n")
modelsummary(
  list("Model 0" = sv.ni.rle, "Model 1" = sv.i.rle),
  vcov    = list(s2.sv.ni.rle, s2.sv.rle),
  stars   = FALSE,
  digits  = 3,
  gof_omit = "IC|RMSE|F",
  title   = paste("Table 6.1: Probit of democratic transitions 1875–2001,",
                  "re-estimation of Ahlquist & Wibbels (2012); HC-robust SEs")
)

# ── Figure 6.1: Convex hull illustration ──────────────────────────────────────
# The convex hull is the smallest convex polygon enclosing all data points.
# The book uses this to illustrate the concept of the support of the covariate
# distribution — counterfactuals inside the hull are more credible than those
# outside.  Here: 15 draws from a bivariate normal distribution.
set.seed(98765)
hull_dat <- as_tibble(
  MASS::mvrnorm(n = 15, mu = c(4, 0),
                Sigma = matrix(c(1, -0.1, -0.1, 2), ncol = 2)),
  .name_repair = ~ c("x", "y")
)

hull_idx  <- chull(hull_dat$x, hull_dat$y)
hull_poly <- hull_dat[c(hull_idx, hull_idx[1]), ]  # close the polygon

fig6_1 <- ggplot(hull_dat, aes(x = x, y = y)) +
  geom_point(size = 2.5) +
  geom_path(data = hull_poly, colour = "black", linewidth = 0.7) +
  labs(x = NULL, y = NULL,
       title = "Figure 6.1: Convex hull of a bivariate normal sample (n = 15)") +
  theme_classic() +
  theme(axis.text = element_text(size = 9))
print(fig6_1)
ggsave(file.path("output", "fig6_1_r.pdf"), plot = fig6_1, width = 5, height = 4)
cat("Saved output/fig6_1_r.pdf\n")

# ── NOTE: Book Table 6.2 (WhatIf convex hull analysis) ────────────────────────
# The book's Table 6.2 (p. 102) reports model-dependence diagnostics from a
# WhatIf-based convex hull analysis (Stoll, King & Zorn).  It evaluates what
# fraction of the 150 counterfactual scenarios per scenario set fall inside the
# convex hull of the observed covariate distribution and how many observed data
# points are "nearby" each scenario.  This is computed with WhatIf::whatif()
# below, in the model-interpretation section (after the scenario matrices X.l
# and X.h are built) — mirroring lines 157-158 of the original script.
# ──────────────────────────────────────────────────────────────────────────────

# ── ROC comparison: 10-fold cross-validation ──────────────────────────────────
# Both models are evaluated on their ability to predict out-of-sample democratic
# transitions.  The dataset is randomly split into 10 folds; each fold serves
# once as the hold-out test set.  ROC curves and AUC summarize discrimination.
#
# cv.dat is restricted to rows present in the Model 1 design matrix (complete
# cases for all predictors in the more complex specification).
#
# NOTE: The original script uses a runif()-based fold assignment method;
# this rewrite uses sample(rep_len(...)) for a perfectly balanced fold split.
# AUC values will differ slightly from the original due to this RNG difference.

cv.dat <- is.rs[rownames(sv.i.rle$model), ]
n_cv   <- nrow(cv.dat)
K      <- 10
set.seed(98)
fold_id <- sample(rep_len(seq_len(K), n_cv))   # balanced fold assignment

y.hat.ni <- numeric(n_cv)
y.hat.i  <- numeric(n_cv)

for (j in seq_len(K)) {
  test_idx  <- which(fold_id == j)
  train_idx <- which(fold_id != j)

  fit0 <- glm(f_m0, data = cv.dat[train_idx, ],
              family = binomial("probit"),
              control = glm.control(epsilon = 1e-4, maxit = 100))
  fit1 <- glm(f_m1, data = cv.dat[train_idx, ],
              family = binomial("probit"),
              control = glm.control(epsilon = 1e-4, maxit = 100))

  y.hat.ni[test_idx] <- predict(fit0, newdata = cv.dat[test_idx, ], type = "response")
  y.hat.i[test_idx]  <- predict(fit1, newdata = cv.dat[test_idx, ], type = "response")
}

roc_m0 <- roc(cv.dat$svolik.dem, y.hat.ni, quiet = TRUE)
roc_m1 <- roc(cv.dat$svolik.dem, y.hat.i,  quiet = TRUE)
auc_m0 <- as.numeric(auc(roc_m0))
auc_m1 <- as.numeric(auc(roc_m1))
cat(sprintf("\n10-fold CV AUC — Model 0: %.4f  |  Model 1: %.4f\n", auc_m0, auc_m1))

fig_roc <- ggroc(
  list("Model 0 (no RLE×Trade)" = roc_m0,
       "Model 1 (RLE×Trade)"    = roc_m1),
  linewidth = 1.2
) +
  geom_abline(slope = 1, intercept = 1, linetype = "dashed", colour = "grey50") +
  scale_colour_manual(
    values = c("Model 0 (no RLE×Trade)" = "black",
               "Model 1 (RLE×Trade)"    = "grey40")
  ) +
  annotate("text", x = 0.30, y = 0.55, size = 3.5,
           label = sprintf("AUC (Model 0) = %.3f", auc_m0)) +
  annotate("text", x = 0.30, y = 0.45, size = 3.5,
           label = sprintf("AUC (Model 1) = %.3f", auc_m1)) +
  labs(
    x      = "False positive rate (1 − Specificity)",
    y      = "True positive rate (Sensitivity)",
    title  = "ROC Curve (10-fold CV): Democratic transitions",
    colour = NULL
  ) +
  theme_classic() +
  theme(legend.position = c(0.75, 0.20))
print(fig_roc)
ggsave(file.path("output", "fig6_roc_r.pdf"), plot = fig_roc, width = 5, height = 5)
cat("Saved output/fig6_roc_r.pdf\n")

# ── Figure 6.2: Simulation-based predicted probability plot ────────────────────
# Predicted P(democratic transition) as world trade varies over its interquartile
# range, comparing a labor-scarce country (Argentina 1980, low log labor endowment)
# with a labor-abundant country (China 1980, high log labor endowment).
#
# Other covariates are fixed at 1980 cross-sectional values:
#   - prop.dem.svolik: global share of democracies in 1980
#   - nb.dem.prop.sv:  mean proportion of neighboring democracies in 1980
#   - lagged democracy, GDP growth, previous dem. death, communist: 0
#   - xr.reg: set to the 4th factor level (matching the original script)
#   - I(nb.demtrans.sv.m1 > 0): FALSE (no neighboring democratic transition)
#
# Uncertainty: 1000 draws from MVN(coef(sv.i.rle), vcovHC(sv.i.rle)).
# Each draw yields a predicted probability curve; the 2.5/97.5 percentiles
# across draws form the shaded 95% CI ribbon.

trade.span <- {
  tq <- quantile(unique(is.rs$world.trade.gdp.interp), c(0.25, 0.75), na.rm = TRUE)
  seq(tq[1], tq[2], length.out = 150)
}

low.endow <- log(is.rs$labor.endow[is.rs$oid == "ARG1980"])[1]
hi.endow  <- log(is.rs$labor.endow[is.rs$oid == "CHN1980"])[1]

props_1980 <- unique(is.rs$prop.dem.svolik[is.rs$year == 1980])
nb_1980    <- mean(is.rs$nb.dem.prop.sv[is.rs$year == 1980], na.rm = TRUE)
xr_levels  <- levels(is.rs$xr.reg)
# Use the 4th factor level to match the scenario in the original script
xr_ref     <- factor(xr_levels[min(4L, length(xr_levels))], levels = xr_levels)

make_scen <- function(labor_log, trade_vals) {
  tibble(
    svolik.dem.m1          = 0,
    labor.endow            = exp(labor_log),
    world.trade.gdp.interp = trade_vals,
    prop.dem.svolik        = props_1980,
    nb.dem.prop.sv         = nb_1980,
    prev.dem.death.sv      = 0,
    communist              = 0,
    xr.reg                 = xr_ref,
    nb.demtrans.sv.m1      = 0,
    gdppc.growth           = 0
  )
}

scen_lo <- make_scen(low.endow, trade.span)
scen_hi <- make_scen(hi.endow,  trade.span)

# ── Table 6.2: WhatIf convex-hull model-dependence analysis ───────────────────
# Restores the original WhatIf::whatif() calls (chapter_6-13.R lines 157-158).
# The counterfactual matrices X.l / X.h are the seven covariates the original
# feeds to whatif(); cht is the observed data on those same seven columns.
# whatif() reports, for each of the 150 scenarios, whether it lies inside the
# convex hull of the observed data and what fraction of observed points are
# "nearby" (Gower distance) — the model-dependence diagnostic in Table 6.2.
whatif_cols <- c("labor.endow", "world.trade.gdp.interp", "prop.dem.svolik",
                 "nb.dem.prop.sv", "prev.dem.death.sv", "communist",
                 "nb.demtrans.sv.m1")
X.l <- as.matrix(scen_lo[, whatif_cols])   # labor.endow already on exp() scale
X.h <- as.matrix(scen_hi[, whatif_cols])
cht <- as.data.frame(is.rs)[, whatif_cols] # observed data on the same columns

cht.l <- whatif(data = cht, cfact = X.l)
cht.h <- whatif(data = cht, cfact = X.h)

cat("\n### Table 6.2: WhatIf convex-hull model dependence ###\n")
cat(sprintf("Labor Scarce (Argentina 1980): %.0f%% of scenarios inside hull\n",
            100 * mean(cht.l$in.hull)))
cat(sprintf("Labor Abundant (China 1980):   %.0f%% of scenarios inside hull\n",
            100 * mean(cht.h$in.hull)))

# Build design matrices using the fitted model's term encoding
# (factor levels, interaction terms, etc. automatically handled)
X_lo <- model.matrix(delete.response(terms(sv.i.rle)), data = scen_lo)
X_hi <- model.matrix(delete.response(terms(sv.i.rle)), data = scen_hi)

# Draw 1000 coefficient vectors from the HC-robust sampling distribution
set.seed(98)
Betas <- MASS::mvrnorm(1000, mu = coef(sv.i.rle), Sigma = s2.sv.rle)

# Predicted probabilities: rows = trade scenarios, cols = simulation draws
p_lo <- pnorm(X_lo %*% t(Betas))   # 150 × 1000
p_hi <- pnorm(X_hi %*% t(Betas))   # 150 × 1000

fig6_2_dat <- bind_rows(
  tibble(
    trade = trade.span,
    group = "Labor scarce (Argentina)",
    mean  = rowMeans(p_lo),
    lo    = apply(p_lo, 1, quantile, 0.025),
    hi    = apply(p_lo, 1, quantile, 0.975)
  ),
  tibble(
    trade = trade.span,
    group = "Labor abundant (China)",
    mean  = rowMeans(p_hi),
    lo    = apply(p_hi, 1, quantile, 0.025),
    hi    = apply(p_hi, 1, quantile, 0.975)
  )
) |>
  mutate(group = factor(group, levels = c("Labor scarce (Argentina)",
                                           "Labor abundant (China)")))

fig6_2 <- ggplot(fig6_2_dat,
                 aes(x = trade, y = mean,
                     colour = group, fill = group, linetype = group)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.20, colour = NA) +
  geom_line(linewidth = 1.2) +
  scale_colour_manual(
    values = c("Labor scarce (Argentina)" = "black",
               "Labor abundant (China)"   = "grey40")
  ) +
  scale_fill_manual(
    values = c("Labor scarce (Argentina)" = "grey60",
               "Labor abundant (China)"   = "grey80")
  ) +
  scale_linetype_manual(
    values = c("Labor scarce (Argentina)" = "solid",
               "Labor abundant (China)"   = "dashed")
  ) +
  coord_cartesian(ylim = c(0, 0.10)) +
  labs(
    x        = "World trade, % of world GDP",
    y        = "Predicted probability",
    title    = "Figure 6.2: Predicted P(democratic transition)",
    subtitle = "Shaded band = 95% CI from 1000 MVN draws of HC-robust VCV",
    colour   = NULL, fill = NULL, linetype = NULL
  ) +
  theme_classic() +
  theme(legend.position = c(0.68, 0.88),
        plot.subtitle   = element_text(size = 8))
print(fig6_2)
ggsave(file.path("output", "fig6_2_r.pdf"), plot = fig6_2, width = 6, height = 5)
cat("Saved output/fig6_2_r.pdf\n")


cat("\nChapter 6 (tidyverse) complete.\n")
