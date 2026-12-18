# Chapter 10: Models for Count Data — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of Chapter_10-13.R using the tidyverse ecosystem.
# Chapter 10 covers Poisson regression and models for overdispersed count data,
# applied to the mediation dataset (diplomatic mediations by country, 1945–1990).
#
# Models estimated:
#   (1) OLS on raw count (diagnostics only)
#   (2) OLS on log-transformed count (diagnostics only)
#   (3) Poisson regression: medteam ~ gdp90 + council
#   (4) Poisson with exposure offset: medteam ~ gdp90 + council + offset(log(duration))
#   (5) Poisson with log(duration) as covariate
#   (6) Cameron-Trivedi test for overdispersion
#   (7) Goodness-of-Fit chi-square test (Pearson)
#   (8) Quasipoisson (overdispersion correction)
#   (9) Negative Binomial 2 (MASS::glm.nb)
#   (10) Negative Binomial 1 (custom ML via optim)
#   (11) Figure 10.1: OLS diagnostic plots (QQ + residuals vs fitted)
#   (12) Figure 10.2: Predicted mediations vs GDPpc with simulation uncertainty
#   (13) Figure 10.3: Poissonness plot (metameter diagnostic)
#   (14) Figure 10.4: Rootogram for Poisson and NB2
#   (15) Figure 10.5: Atrocities count distribution (BKM data)
#   (16) Table 10.3: NB2, ZINB, Hurdle NB on BKMAtrocities data
#
# Modernizations applied:
#   base R subsetting        -> dplyr::select() / mutate() / filter()
#   base R graphics (pdf)    -> ggplot2 + ggsave()
#   mvrnorm simulation loop  -> tibble-based simulation pipeline
#   stargazer/texreg         -> modelsummary()
#   vcd::rootogram()         -> vcd::rootogram() (Fig 10.4; call form adapted to
#                               pass observed/expected vectors — vcd has no glm
#                               method, unlike the original's countreg dispatch)
#   base for loops           -> purrr::map / apply maintained where idiomatic
#
# Data:
#   data/ch10data/mediation.csv
#   data/ch10data/BKMatrocitiesSimplified.RData
#
# Run from the project root directory.

rm(list = ls()); gc()

# ── Libraries ──────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(MASS)          # glm.nb(), mvrnorm() — loaded FIRST to avoid masking
  library(tidyverse)     # dplyr, ggplot2, readr, tidyr, purrr
  library(broom)         # tidy(), glance()
  library(modelsummary)  # regression tables
  library(pscl)          # zeroinfl(), hurdle() — for optional BKM section
  library(vcd)           # rootogram()      count-model rootogram (Fig 10.4)
  library(grid)          # viewport layout for side-by-side rootograms
})

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")
# MASS::select() would mask dplyr::select(); load MASS first, then enforce:
select <- dplyr::select

set.seed(123)

# ── Data paths ─────────────────────────────────────────────────────────────────
med_path <- file.path("data", "ch10data", "mediation.csv")
bkm_path <- file.path("data", "ch10data", "BKMatrocitiesSimplified.RData")
if (!file.exists(med_path)) stop("Data file not found: ", med_path)
if (!file.exists(bkm_path)) stop("Data file not found: ", bkm_path)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Data preparation
# ══════════════════════════════════════════════════════════════════════════════
# The mediation dataset records the number of times a country's diplomatic team
# participated in international mediation efforts (medteam), together with
# country-level covariates.
#
# Key variables:
#   medteam  — count outcome: number of mediation team appearances
#   gdp90    — GDP per capita in 1990 (US$), rescaled to $1000 units
#   council  — binary: 1 if country held a UN Security Council seat
#   pop90    — population in 1990, rescaled to 100,000s
#   duration — years the country was in the international system (exposure)

bs <- read_csv(med_path, show_col_types = FALSE) |>
  mutate(
    y      = medteam,
    pop90  = pop90  / 100000,   # rescale to 100k units for interpretability
    gdp90  = gdp90  / 1000      # rescale to $1000 units
  ) |>
  select(y, mediat, council, pop90, gdp90, duration)

cat(sprintf("Mediation dataset: N = %d rows\n", nrow(bs)))
cat(sprintf("Count outcome (y=medteam): mean = %.2f, var = %.2f, max = %d\n",
            mean(bs$y), var(bs$y), max(bs$y)))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: OLS benchmark models (for diagnostic comparison)
# ══════════════════════════════════════════════════════════════════════════════
# OLS on counts violates the non-negativity constraint and homoskedasticity
# assumption (variance grows with the mean for counts).  Log-transforming y
# requires an arbitrary shift for zeros (y+c).  These models serve only as
# diagnostic baselines.

# OLS on raw count
bs_lm     <- glm(y ~ gdp90 + council, data = bs)

# OLS on log(y + 0.01) — large shift distorts near-zero observations
bs_llm    <- glm(log(y + 0.01) ~ gdp90 + council, data = bs)

# OLS on log(y + 10) — milder shift; still arbitrary
bs_llm10  <- glm(log(y + 10)   ~ gdp90 + council, data = bs)

cat("\n### OLS and log-OLS summaries ###\n")
modelsummary(
  list("OLS" = bs_lm, "OLS log(y+.01)" = bs_llm, "OLS log(y+10)" = bs_llm10),
  stars    = FALSE,
  digits   = 3,
  gof_omit = "IC|RMSE|F"
)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Figure 10.1 — OLS diagnostic plots
# ══════════════════════════════════════════════════════════════════════════════
# QQ plots and residual-vs-fitted plots for OLS and log(y+10) OLS.
# Departures from normality and heteroskedastic fan patterns indicate that
# OLS is inappropriate for count outcomes.

# Build tidy data frames for the two OLS models
diag_lm <- tibble(
  fitted   = fitted(bs_lm),
  resid    = residuals(bs_lm),
  model_id = "OLS"
)

diag_llm10 <- tibble(
  fitted   = fitted(bs_llm10),
  resid    = residuals(bs_llm10),
  model_id = "OLS: log(y+10)"
)

diag_df <- bind_rows(diag_lm, diag_llm10)

# QQ panels
fig10_1_qq <- ggplot(diag_df, aes(sample = resid)) +
  geom_qq(size = 1.5, alpha = 0.6) +
  geom_qq_line(linetype = "dashed", colour = "grey50") +
  facet_wrap(~ model_id, scales = "free") +
  labs(
    x     = "Theoretical quantiles",
    y     = "Sample quantiles",
    title = "Figure 10.1a: QQ plots — OLS residuals"
  ) +
  theme_classic(base_size = 11) +
  theme(strip.background = element_blank())

# Residuals vs fitted panels
fig10_1_rv <- ggplot(diag_df, aes(x = fitted, y = resid)) +
  geom_point(size = 1.5, alpha = 0.5) +
  geom_smooth(method = "lm", formula = y ~ x,
              linetype = "dashed", colour = "grey40", se = FALSE) +
  facet_wrap(~ model_id, scales = "free") +
  labs(
    x     = "Fitted values",
    y     = "Residuals",
    title = "Figure 10.1b: Residuals vs fitted — OLS"
  ) +
  theme_classic(base_size = 11) +
  theme(strip.background = element_blank())

print(fig10_1_qq)
print(fig10_1_rv)
ggsave(file.path("output", "fig10_1a_r.pdf"), plot = fig10_1_qq, width = 7, height = 4)
ggsave(file.path("output", "fig10_1b_r.pdf"), plot = fig10_1_rv, width = 7, height = 4)
cat("Saved output/fig10_1a_r.pdf and output/fig10_1b_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Poisson regression (Table 10.1)
# ══════════════════════════════════════════════════════════════════════════════
# The Poisson GLM models the log expected count as a linear function of the
# covariates: log(mu_i) = X_i * beta.  It correctly handles the non-negativity
# constraint and the mean-variance equality E[Y] = Var[Y] = mu.
#
# Duration of system membership is included as an exposure offset:
#   log(mu_i) = X_i * beta + log(duration_i)
# so that the model estimates the rate per year (incidence rate), not the
# raw count.  Alternatively, log(duration) can enter as a covariate.

bs_out      <- glm(y ~ gdp90 + council,                              data = bs, family = "poisson")
offset_out  <- glm(y ~ gdp90 + council + offset(log(duration)),      data = bs, family = "poisson")
offset2_out <- glm(y ~ gdp90 + council + log(duration),              data = bs, family = "poisson")

cat("\n### Table 10.1: Poisson regression results ###\n")
modelsummary(
  list(
    "OLS"             = bs_lm,
    "OLS log(y+.01)"  = bs_llm,
    "OLS log(y+10)"   = bs_llm10,
    "Poisson"         = bs_out,
    "Poisson+offset"  = offset_out,
    "Poisson+logdur"  = offset2_out
  ),
  stars    = FALSE,
  digits   = 2,
  gof_omit = "RMSE|F"
)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Figure 10.2 — Predicted mediations with simulation uncertainty
# ══════════════════════════════════════════════════════════════════════════════
# Draw 1000 coefficient vectors from the MVN approximation to the sampling
# distribution of the Poisson MLE.  For each draw and each GDPpc value,
# compute the expected count (mu = exp(X*b)) under two scenarios:
#   Scenario 1: UNSC non-member (council = 0), median log-duration
#   Scenario 2: UNSC member     (council = 1), log(40 years)
#
# y.hat quantiles give confidence bands for the conditional mean.
# Stochastic expected values (rpois draws) give expected count distributions.

# Simulate from the MVN posterior of the offset Poisson model
B <- MASS::mvrnorm(1000, coef(offset_out), vcov(offset_out))
# Append a column of ones (will be used as a design matrix row indicator later)
B <- cbind(B, 1)

# GDPpc range: 20th to 80th percentile in steps of $250
gdp_range <- seq(
  quantile(bs$gdp90, 0.20, na.rm = TRUE),
  quantile(bs$gdp90, 0.80, na.rm = TRUE),
  by = 0.25
)

# Design matrices for two scenarios (intercept, gdp90, council, offset)
X_nm <- cbind(1, gdp_range, 0, median(log(bs$duration)))   # non-member
X_m  <- cbind(1, gdp_range, 1, log(40))                    # member, 40-year exposure

# Predicted means: 1000 draws × length(gdp_range)
y_hat     <- exp(B %*% t(X_nm))
y_hat2    <- exp(B %*% t(X_m))

# Quantiles over simulation draws for each GDPpc value
y_hatsum  <- apply(y_hat,  2, quantile, probs = c(0.025, 0.50, 0.975))
y_hatsum2 <- apply(y_hat2, 2, quantile, probs = c(0.025, 0.50, 0.975))

# Stochastic draws: one Poisson variate per (draw, GDPpc) cell, then take median
eyhat      <- apply(y_hat,  c(1, 2), rpois, n = 1)
emed       <- apply(eyhat,  2, median)
eyhat2     <- apply(y_hat2, c(1, 2), rpois, n = 1)
emed2      <- apply(eyhat2, 2, median)

# Assemble tidy data frame for ggplot2
ci_df <- tibble(
  gdp        = gdp_range,
  lo_nm      = y_hatsum[1, ],
  med_nm     = y_hatsum[2, ],
  hi_nm      = y_hatsum[3, ],
  lo_m       = y_hatsum2[1, ],
  med_m      = y_hatsum2[2, ],
  hi_m       = y_hatsum2[3, ],
  emed_nm    = emed,
  emed_m     = emed2
)

fig10_2 <- ggplot(ci_df, aes(x = gdp)) +
  # Confidence ribbons
  geom_ribbon(aes(ymin = lo_nm, ymax = hi_nm), fill = "grey70", alpha = 0.6) +
  geom_ribbon(aes(ymin = lo_m,  ymax = hi_m),  fill = "grey70", alpha = 0.6) +
  # Median stochastic expected counts (dashed = non-member, solid = member)
  geom_line(aes(y = emed_nm), linetype = "dashed", linewidth = 1.2, colour = "slategray4") +
  geom_line(aes(y = emed_m),  linetype = "solid",  linewidth = 1.2, colour = "slategray4") +
  # Conditional mean lines
  geom_line(aes(y = med_nm), linetype = "solid",  linewidth = 0.8, colour = "black") +
  geom_line(aes(y = med_m),  linetype = "solid",  linewidth = 0.8, colour = "black") +
  annotate("text", x = max(gdp_range) * 0.75, y = 5,
           label = "UN Security Council non-member", size = 3.5) +
  annotate("text", x = max(gdp_range) * 0.75, y = 28,
           label = "UN Security Council member", size = 3.5) +
  coord_cartesian(ylim = c(0, 35)) +
  labs(
    x     = "GDPpc $US 1000s",
    y     = "Mediations",
    title = "Figure 10.2: Predicted mediations vs GDPpc",
    subtitle = "Poisson model with duration offset; 95% simulation envelope from 1000 MVN draws"
  ) +
  theme_classic(base_size = 11)

print(fig10_2)
ggsave(file.path("output", "fig10_2_r.pdf"), plot = fig10_2, width = 7, height = 5)
cat("Saved output/fig10_2_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Figure 10.3 — Poissonness plot (metameter diagnostic)
# ══════════════════════════════════════════════════════════════════════════════
# The Poissonness plot (Hoaglin 1980) provides a graphical test of the Poisson
# assumption.  For a Poisson distribution with parameter lambda:
#   log(n_k / N) + log(k!) = log(lambda) * k + constant
# where n_k is the observed frequency of count k, N is total observations.
#
# The "metameter" is: log(k!) + log(n_k / N)
# If counts are Poisson, the metameter should be linear in k (slope = log(lambda)).
# Systematic departures (e.g., S-curves) indicate overdispersion.

ny          <- table(offset_out$model$y)
x_vals      <- as.numeric(dimnames(ny)[[1]])
N_total     <- sum(ny)
metameter   <- as.vector(lgamma(x_vals + 1) + log(as.vector(ny) / N_total))

poisson_df  <- tibble(x = x_vals, meta = metameter)
meta_lm     <- lm(meta ~ x, data = poisson_df)
meta_fitted <- tibble(
  x    = range(x_vals),
  meta = predict(meta_lm, newdata = tibble(x = range(x_vals)))
)

fig10_3 <- ggplot(poisson_df, aes(x = x, y = meta)) +
  geom_point(size = 2.5) +
  geom_line(data = meta_fitted, aes(x = x, y = meta),
            linetype = "solid", colour = "grey40") +
  labs(
    x     = "Number of events",
    y     = "Metameter",
    title = "Figure 10.3: Poissonness plot",
    subtitle = "Linear trend consistent with Poisson; departures indicate overdispersion"
  ) +
  theme_classic(base_size = 11)

print(fig10_3)
ggsave(file.path("output", "fig10_3_r.pdf"), plot = fig10_3, width = 6, height = 5)
cat("Saved output/fig10_3_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Overdispersion tests
# ══════════════════════════════════════════════════════════════════════════════
# Two tests for overdispersion in the Poisson model:
#
# Cameron-Trivedi (C-T) test: regress ((y - mu)^2 - y) / mu on mu (no intercept).
#   Under H0 of equidispersion, the slope = 0.
#
# Goodness-of-fit chi-square (Pearson G-H test): sum of squared Pearson residuals.
#   Under H0, approximately chi^2 with df = n - p.  A large value (p << 0.5)
#   indicates overdispersion.

y_obs <- offset_out$model$y
mu_hat <- fitted(offset_out)

# Cameron-Trivedi statistic
ct_resid  <- ((mu_hat - y_obs)^2 - y_obs) / mu_hat
ct_fit    <- lm(ct_resid ~ -1 + mu_hat)    # no intercept specification

ct_coef   <- coef(ct_fit)[["mu_hat"]]
ct_se     <- sqrt(diag(vcov(ct_fit)))[["mu_hat"]]
ct_tstat  <- ct_coef / ct_se

cat(sprintf("\nCameron-Trivedi test: t = %.4f (slope=%.4f, se=%.4f)\n",
            ct_tstat, ct_coef, ct_se))

# NOTE on Cameron-Trivedi formulations:
# The book (p. 165) reports gamma-hat = 8.9 with p = 0.005.  That value comes
# from the intercept-only regression  lm(ei ~ 1)  run in the original script
# (original line 126), where the test statistic is the t-ratio on the intercept
# and gamma = mean(ei) ~ 8.9.
#
# This code implements the no-intercept form  lm(ei ~ -1 + mu_hat)  (original
# line 125), which regresses the auxiliary residuals on the fitted values
# without an intercept.  This is the specification described in Cameron &
# Trivedi (1990, JBES) and yields gamma-hat (slope) = 0.7635.  Both tests
# reject equidispersion, but they test slightly different null hypotheses and
# return different numerical values.  The result stored in ct_slope is the
# slope from the no-intercept version.

# Goodness-of-fit chi-square
pearson_chsq <- sum(residuals(offset_out, type = "pearson")^2)
gh_pvalue    <- pchisq(pearson_chsq, df = offset_out$df.residual, lower.tail = TRUE)

cat(sprintf("Pearson GOF chi^2 = %.2f, df = %d, p = %.4f\n",
            pearson_chsq, offset_out$df.residual, gh_pvalue))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: Quasipoisson and Negative Binomial models
# ══════════════════════════════════════════════════════════════════════════════
# When count data exhibit overdispersion (Var[Y] > E[Y]), two common approaches:
#
# Quasipoisson: same point estimates as Poisson, but standard errors inflated
#   by sqrt(dispersion_parameter) to account for overdispersion.  Not a
#   likelihood-based model — no log-likelihood or AIC available.
#
# Negative Binomial 2 (NB2): adds a quadratic variance function
#   Var[Y] = mu + mu^2 / theta.  Estimated by maximum likelihood via MASS::glm.nb.
#
# Negative Binomial 1 (NB1): variance is proportional to the mean (linear):
#   Var[Y] = (1 + alpha) * mu.  Implemented via custom optim() routine.

bs_qp  <- glm(y ~ gdp90 + council + offset(log(duration)), data = bs,
              family = "quasipoisson")

bs_nb2 <- MASS::glm.nb(y ~ gdp90 + council + offset(log(duration)), data = bs)

# NOTE on NB2 log-likelihood discrepancy:
# The book's Table 10.2 (p. 168) reports NB2 log L = -280 and AIC = 568.
# Modern MASS::glm.nb (this run) converges to log L = -274.66, implying
# AIC = 557.  The 5.3-unit gap is too large to be rounding error.  The NB1
# results are consistent between the book and the current code (log L ~ -280,
# AIC ~ 567), so the discrepancy is specific to the NB2 fit.  The most likely
# explanation is that the book was prepared with an older version of MASS
# (circa R 3.4.4) whose glm.nb converged to a different local optimum, or
# used a slightly different numerical tolerance.  Regression coefficient
# estimates (intercept, gdp90, council, theta) agree with the book within
# rounding, so the qualitative conclusions are unaffected.

cat("\n### Quasipoisson model summary ###\n")
print(summary(bs_qp))

cat("\n### Negative Binomial 2 model summary ###\n")
print(summary(bs_nb2))

# ── NB1: custom ML via optim ───────────────────────────────────────────────────
# NB1 parameterizes the dispersion relative to the mean (r = mu / alpha),
# so Var[Y] = mu * (1 + alpha) = mu + alpha*mu.  The log-likelihood is the
# negative binomial with size = r_i = mu_i / alpha.
#
# Parameters: alpha (dispersion), beta (regression coefficients)
# Start values: alpha = 0.5, intercept = -1, all slopes = 0

ml_nb1 <- function(formula, data, offset_vec = 0, start = NULL) {
  mf        <- model.frame(formula, data)
  y_nb      <- model.response(mf, "numeric")
  nb1X      <- model.matrix(formula, data = data)

  nb1_loglik <- function(b_hat, X, y, offset_val) {
    alpha_hat  <- b_hat[1]
    xb_hat     <- X %*% b_hat[-1] + offset_val
    mu_hat     <- exp(xb_hat)
    r_hat      <- (1 / alpha_hat) * mu_hat         # NB1: size = mu/alpha
    sum(dnbinom(y, size = r_hat, mu = mu_hat, log = TRUE))
  }

  if (is.null(start)) {
    start <- c(0.5, -1, rep(0, ncol(nb1X) - 1))
  }

  fit <- optim(
    start, nb1_loglik,
    X = nb1X, y = y_nb, offset_val = offset_vec,
    control = list(fnscale = -1, maxit = 10000),
    hessian = TRUE
  )

  if (fit$convergence > 0) warning("NB1 optim: convergence code ", fit$convergence)

  beta_hat    <- fit$par
  vcov_nb1    <- solve(-fit$hessian)
  se_nb1      <- sqrt(diag(vcov_nb1))

  sumtab <- tibble(
    term     = c("alpha", colnames(nb1X)),
    estimate = beta_hat,
    se       = se_nb1,
    z        = beta_hat / se_nb1,
    lcl      = beta_hat - 1.96 * se_nb1,
    ucl      = beta_hat + 1.96 * se_nb1
  ) |>
    # Re-order: show regression coefficients first, alpha last
    slice(c(2:n(), 1))

  list(
    logLik   = fit$value,
    sumtab   = sumtab,
    params   = beta_hat,
    vcov     = vcov_nb1,
    aic      = -2 * fit$value + 2 * length(beta_hat),
    bic      = -2 * fit$value + log(length(y_nb)) * length(beta_hat)
  )
}

# Fit NB1 with the same offset vector as the quasipoisson model
nb1_offset <- bs_qp$model[, 4]    # 4th col is already offset(log(duration)) = log(duration)
bs_nb1     <- ml_nb1(y ~ gdp90 + council, data = bs, offset_vec = nb1_offset)

cat("\n### NB1 model estimates ###\n")
print(bs_nb1$sumtab)
cat(sprintf("NB1 log-likelihood: %.4f\n", bs_nb1$logLik))
cat(sprintf("NB1 AIC: %.4f\n", bs_nb1$aic))

cat("\n### Table 10.2: Overdispersed count models ###\n")
modelsummary(
  list("Quasipoisson" = bs_qp, "NB2" = bs_nb2),
  stars    = FALSE,
  digits   = 2,
  gof_omit = "F|RMSE"
)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: Figure 10.4 — Rootograms
# ══════════════════════════════════════════════════════════════════════════════
# A rootogram (Tukey 1977; Kleiber & Zeileis 2016) compares observed square-root
# frequencies with those expected under the fitted model.  Bars that hang below
# the reference line (y = 0) indicate underprediction; bars above indicate
# overprediction.  Both Poisson and NB2 rootograms are shown for comparison.
#
# Implementation: this restores the original vcd::rootogram() calls
# (Chapter_10-13.R lines 192-196).  vcd::rootogram() plots an observed and an
# expected (fitted) frequency vector, so we supply those vectors computed the
# proper Kleiber-Zeileis (2016) way: the expected count frequency for k is
# summed over the individual fitted means, sum_i P(Y = k | mu_i), rather than
# using a single mean lambda/mu.  Graphical arguments (main, xlab, ylab, ylim,
# pch) match the original; the original's col="black" maps onto vcd's grid
# graphics via lines_gp/points_gp.  vcd uses grid, so the two panels are laid
# out side-by-side in a 1x2 viewport rather than via par(mfrow).

rootogram_freqs <- function(model_fit, max_count = 12) {
  y_vec  <- model_fit$model$y
  mu_vec <- fitted(model_fit)   # incorporates the exposure offset
  counts <- 0:max_count
  observed <- as.numeric(table(factor(y_vec, levels = counts)))
  if (inherits(model_fit, "negbin")) {
    theta_nb <- model_fit$theta
    expected <- vapply(counts, function(k) sum(dnbinom(k, size = theta_nb, mu = mu_vec)),
                       numeric(1))
  } else {
    expected <- vapply(counts, function(k) sum(dpois(k, lambda = mu_vec)),
                       numeric(1))
  }
  list(counts = counts, observed = observed, expected = expected)
}

rg_pois <- rootogram_freqs(offset_out, max_count = 12)
rg_nb2  <- rootogram_freqs(bs_nb2,     max_count = 12)

pdf(file.path("output", "fig10_4_r.pdf"), width = 8, height = 5)
grid.newpage()
pushViewport(viewport(layout = grid.layout(1, 2)))

pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 1))
vcd::rootogram(rg_pois$observed, rg_pois$expected, names = rg_pois$counts,
               scale = "sqrt", type = "hanging",
               main = "Poisson", xlab = "Mediations",
               ylab = expression(sqrt(frequency)), ylim = c(-4, 9), pch = 19,
               lines_gp = gpar(col = "black"), points_gp = gpar(col = "black"),
               newpage = FALSE, pop = TRUE)
popViewport()

pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 2))
vcd::rootogram(rg_nb2$observed, rg_nb2$expected, names = rg_nb2$counts,
               scale = "sqrt", type = "hanging",
               main = "Negative Binomial", xlab = "Mediations",
               ylab = expression(sqrt(frequency)), ylim = c(-4, 9), pch = 19,
               lines_gp = gpar(col = "black"), points_gp = gpar(col = "black"),
               newpage = FALSE, pop = TRUE)
popViewport(2)
dev.off()
cat("Saved output/fig10_4_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10: Figure 10.5 — Atrocities count distribution (BKM data)
# ══════════════════════════════════════════════════════════════════════════════
# Bagozzi, Koren & Mukherjee dataset: monthly dyad-level counts of government
# atrocities against civilians (1995–2008).  The outcome (dv) is highly
# zero-inflated (> 96% zeros), motivating ZINB and Hurdle models in Table 10.3.
#
# Original: plot(sqrt(table(bkmwd$dv))) — base-R bar chart of sqrt frequencies.
# Modernized: ggplot2 bar chart of sqrt(frequency) by count value.

load(bkm_path)   # loads 'bkmwd' data frame

cat(sprintf("\nBKM atrocities dataset: N = %d rows\n", nrow(bkmwd)))
cat(sprintf("DV (atrocities) — zeros: %d (%.1f%%), max: %d\n",
            sum(bkmwd$dv == 0),
            100 * mean(bkmwd$dv == 0),
            max(bkmwd$dv)))

bkm_tab <- table(bkmwd$dv)
bkm_plot_df <- tibble(
  count   = as.integer(names(bkm_tab)),
  freq    = as.integer(bkm_tab),
  sqrtfreq = sqrt(as.integer(bkm_tab))
)

fig10_5 <- ggplot(bkm_plot_df, aes(x = count, y = sqrtfreq)) +
  geom_col(width = 0.7, fill = "grey60", colour = "black", linewidth = 0.3) +
  labs(
    x     = "Counts of atrocities, 1995-2008",
    y     = expression(sqrt(frequency)),
    title = "Figure 10.5: Distribution of atrocity counts (BKM data)"
  ) +
  theme_classic(base_size = 11)

print(fig10_5)
ggsave(file.path("output", "fig10_5_r.pdf"), plot = fig10_5, width = 7, height = 5)
cat("Saved output/fig10_5_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11: Table 10.3 — NB2, ZINB, and Hurdle NB on BKM atrocities data
# ══════════════════════════════════════════════════════════════════════════════
# Three models for zero-inflated count data:
#
# NB2 (Negative Binomial 2):
#   A single-process model where the extra mass at zero is accounted for by the
#   NB distribution's shape parameter.  Estimated via MASS::glm.nb.
#
# ZINB (Zero-Inflated Negative Binomial):
#   A two-component mixture model: with probability pi (the "zero-inflation"
#   probability) a structural zero is observed; with probability (1-pi) the
#   count is drawn from a negative binomial.  pscl::zeroinfl with dist="negbin".
#
# Hurdle NB (Two-Part / Hurdle model):
#   Part 1 (binary logit): models whether dv > 0.
#   Part 2 (truncated NB): models the count conditional on dv > 0.
#   pscl::hurdle with dist="negbin".
#
# Both models share covariates:
#   Count part: sldv + conflict + drought + pop + polity + urban
#   Zero/Binary part: conflict + drought + pop + polity + urban
#
# NOTE: sldv (lagged DV) produces extreme coefficients in the count part
# (NB2 coef ≈ 29.45; ZINB and Hurdle yield non-invertible Hessians, SE=NA).
# This indicates near-perfect separation.  A diagnostic refit without sldv
# follows the original models below.
#
# Original script: original_r/Chapter_10-13.R lines 223-231.

bkm_formula_count <- dv ~ sldv + conflict + drought + pop + polity + urban
bkm_formula_zero  <- ~ conflict + drought + pop + polity + urban

nb_mod <- MASS::glm.nb(
  dv ~ sldv + conflict + drought + pop + polity + urban,
  data = bkmwd
)

zi_mod <- pscl::zeroinfl(
  dv ~ sldv + conflict + drought + pop + polity + urban |
       conflict + drought + pop + polity + urban,
  dist = "negbin",
  data = bkmwd
)

hu_mod <- pscl::hurdle(
  dv ~ sldv + conflict + drought + pop + polity + urban |
       conflict + drought + pop + polity + urban,
  dist = "negbin",
  data = bkmwd
)

cat("\n### Table 10.3: NB2 / ZINB / Hurdle NB (BKM atrocities) ###\n")
cat(sprintf("NB2  — log-lik: %.2f,  AIC: %.2f\n",
            logLik(nb_mod), AIC(nb_mod)))
cat(sprintf("ZINB — log-lik: %.2f,  AIC: %.2f\n",
            logLik(zi_mod), AIC(zi_mod)))
cat(sprintf("Hurdle — log-lik: %.2f,  AIC: %.2f\n",
            logLik(hu_mod), AIC(hu_mod)))

modelsummary(
  list("NB2" = nb_mod, "ZINB" = zi_mod, "Hurdle NB" = hu_mod),
  stars    = FALSE,
  digits   = 2,
  gof_omit = "F|RMSE",
  title    = "Table 10.3: Zero-inflated count models (BKM atrocities data)"
)

# ── Diagnostic: BKM models without sldv ────────────────────────────────────────
#
# DIAGNOSTIC: Near-perfect separation on sldv
# The sldv variable produces extreme coefficients
# (NB2 sldv coef ≈ 29.45) indicating near-perfect
# separation. This causes:
#   - R and Python optimizers to find different local
#     optima for the ZINB model (R sldv=+24.06,
#     Python sldv=-4.80)
#   - Non-invertible Hessians (R reports SE=NA for
#     several ZINB and Hurdle parameters)
#   - The Hurdle count intercept to be poorly identified
#     due to 97% zeros in the data
#
# Removing sldv resolves the divergence: NB2 and ZINB
# coefficients agree to 0.0002; log-likelihoods are
# identical. The Hurdle count intercept remains slightly
# unstable (delta=0.37) — this is structural, not
# caused by sldv.
#
# Both specifications are presented below so the reader
# can observe the impact of separation on MLE estimation.

nb_mod_nosldv <- MASS::glm.nb(
  dv ~ conflict + drought + pop + polity + urban,
  data = bkmwd
)

zi_mod_nosldv <- pscl::zeroinfl(
  dv ~ conflict + drought + pop + polity + urban |
       conflict + drought + pop + polity + urban,
  dist = "negbin",
  data = bkmwd
)

hu_mod_nosldv <- pscl::hurdle(
  dv ~ conflict + drought + pop + polity + urban |
       conflict + drought + pop + polity + urban,
  dist = "negbin",
  data = bkmwd
)

cat("\n### Table 10.3 (WITH sldv — matches book): ###\n")
cat(sprintf("NB2    — log-lik: %.2f,  AIC: %.2f\n", logLik(nb_mod),        AIC(nb_mod)))
cat(sprintf("ZINB   — log-lik: %.2f,  AIC: %.2f\n", logLik(zi_mod),        AIC(zi_mod)))
cat(sprintf("Hurdle — log-lik: %.2f,  AIC: %.2f\n", logLik(hu_mod),        AIC(hu_mod)))

cat("\n### Table 10.3 (WITHOUT sldv — diagnostic): ###\n")
cat(sprintf("NB2    — log-lik: %.2f,  AIC: %.2f\n", logLik(nb_mod_nosldv), AIC(nb_mod_nosldv)))
cat(sprintf("ZINB   — log-lik: %.2f,  AIC: %.2f\n", logLik(zi_mod_nosldv), AIC(zi_mod_nosldv)))
cat(sprintf("Hurdle — log-lik: %.2f,  AIC: %.2f\n", logLik(hu_mod_nosldv), AIC(hu_mod_nosldv)))

modelsummary(
  list(
    "NB2 (diag)"     = nb_mod_nosldv,
    "ZINB (diag)"    = zi_mod_nosldv,
    "Hurdle (diag)"  = hu_mod_nosldv
  ),
  stars    = FALSE,
  digits   = 2,
  gof_omit = "F|RMSE",
  title    = "Table 10.3 (Diagnostic): Zero-inflated count models without sldv"
)


cat("\nChapter 10 (tidyverse) complete.\n")
