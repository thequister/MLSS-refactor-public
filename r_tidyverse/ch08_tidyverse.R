# Chapter 8: Ordered Logit Models — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of Chapter_8-13.R using the tidyverse ecosystem.
# Chapter 8 covers the ordered logit (proportional-odds) model, applied to:
#   (1) ANES 2016 pilot: ideology placement of Obama (7-point scale) as a
#       function of party ID, demographics, and political engagement.
#   (2) Krain genocide severity (0–5 scale) as a function of conflict and
#       structural predictors.
#   (3) Polity IV executive constraints and child mortality (log OLS).
#
# Modernizations applied:
#   read.csv()                  -> readr::read_csv()
#   foreign::read.dta()         -> haven::read_dta()
#   rms::lrm()                  -> unchanged (proportional-odds diagnostic, Fig 8.5)
#   rms::plot.xmean.ordinaly()  -> unchanged (base-graphics diagnostic, Fig 8.4)
#   stargazer()                 -> modelsummary()
#   attach()                    -> data-masking in dplyr / tidyr
#   base R plot/lines/density   -> ggplot2 geom_density/geom_line/geom_boxplot
#   base R for-loop             -> purrr::map() / tidyr::pivot_longer()
#
# Data:
#   anes_pilot_2016.csv, isq05.dta, politymortality.csv
#   All extracted from data/ch8data-13.zip
#   Run from the project root directory.

rm(list = ls()); gc()

# ── Libraries ──────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(MASS)           # polr(), mvrnorm() — loaded FIRST so tidyverse masks it
  library(rms)            # lrm(), plot.xmean.ordinaly() — ordinal diagnostics (Figs 8.4–8.5)
  library(tidyverse)      # dplyr, ggplot2, readr, tidyr, purrr
  library(haven)          # read_dta()       replaces foreign::read.dta()
  library(broom)          # tidy(), glance()
  library(modelsummary)   # regression tables
  library(RColorBrewer)   # brewer.pal() colour palettes
})

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")
conflict_prefer("summarize", "dplyr")
conflict_prefer("summarise", "dplyr")
conflict_prefer("src", "dplyr")
# MASS::select() / rms would mask dplyr::select(); loading them first lets tidyverse win.
select <- dplyr::select

set.seed(123)

# ── Data setup ─────────────────────────────────────────────────────────────────
zip_path   <- file.path("data", "ch8data-13.zip")
anes_path  <- file.path("data", "ch8data", "anes_pilot_2016.csv")
krain_path <- file.path("data", "ch8data", "isq05.dta")
poly_path  <- file.path("data", "ch8data", "politymortality.csv")

if (!file.exists(anes_path)) {
  if (!file.exists(zip_path)) stop("data/ch8data-13.zip not found.")
  unzip(zip_path, exdir = "data")
  message("Extracted ch8data-13.zip to data/ch8data/")
}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Logistic distribution illustration (Figure 8.1)
# ══════════════════════════════════════════════════════════════════════════════
# Two logistic density curves centred at 0 and 2 illustrate how varying
# the linear predictor x'β shifts the latent-variable distribution relative
# to fixed category thresholds (τ values).

taus <- c(-2, -0.9, 0.7, 2.4)   # illustrative cutpoints

logis_dat <- tibble(
  y   = seq(-6, 6, length.out = 600),
  f1  = dlogis(y, location = 0, scale = 1),
  f2  = dlogis(y, location = 2, scale = 1)
) |>
  pivot_longer(c(f1, f2), names_to = "group", values_to = "density") |>
  mutate(group = if_else(group == "f1",
                         "x[i]^T*beta (location 0)",
                         "x[j]^T*beta (location 2)"))

# Cutpoint segments
tau_df <- tibble(
  x    = taus,
  ymax = dlogis(taus, location = 0, scale = 1)
)

fig8_1 <- ggplot(logis_dat, aes(x = y, y = density,
                                 linetype = group, colour = group)) +
  geom_line(linewidth = 0.9) +
  geom_segment(data = tau_df,
               aes(x = x, xend = x, y = 0, yend = ymax),
               inherit.aes = FALSE, colour = "grey50", linewidth = 0.7) +
  scale_x_continuous(
    breaks = taus,
    labels = c(expression(tau[SD-D]), expression(tau[D-DK]),
               expression(tau[DK-A]), expression(tau[A-SA]))
  ) +
  scale_colour_manual(
    values = c("x[i]^T*beta (location 0)" = "black",
               "x[j]^T*beta (location 2)" = "grey40"),
    labels = c(expression(bold(x)[i]^T ~ beta),
               expression(bold(x)[j]^T ~ beta))
  ) +
  scale_linetype_manual(
    values = c("x[i]^T*beta (location 0)" = "solid",
               "x[j]^T*beta (location 2)" = "dashed"),
    labels = c(expression(bold(x)[i]^T ~ beta),
               expression(bold(x)[j]^T ~ beta))
  ) +
  annotate("text", x = 3.5, y = 0.012, size = 3,
           label = "strongly\nagree", colour = "grey40") +
  annotate("text", x = 1.3, y = 0.012, size = 3,
           label = "agree", colour = "grey40") +
  labs(x = expression(Y^"*"), y = NULL,
       title = "Figure 8.1: Logistic latent-variable model with thresholds",
       colour = NULL, linetype = NULL) +
  theme_classic() +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(),
        legend.position = c(0.20, 0.85))

print(fig8_1)
ggsave(file.path("output", "fig8_1_r.pdf"), plot = fig8_1, width = 6, height = 4)
cat("Saved output/fig8_1_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: ANES 2016 pilot survey — Obama ideology placement (7-point scale)
# ══════════════════════════════════════════════════════════════════════════════

# ── ANES data preparation ─────────────────────────────────────────────────────
anes_raw <- read_csv(anes_path, show_col_types = FALSE)

# Survey timing: sum columns 239–374 (1-indexed) and convert to minutes.
# Note: columns are 1-indexed in R; in readr the column at position k is
# selected via positional subsetting on the tibble.
anes_raw <- anes_raw |>
  mutate(
    qtime = rowSums(across(239:374)) / 60,
    age   = 2016 - birthyr
  )

# Select the 16 analysis variables (the %in% order is preserved here
# by explicitly naming the variables).
use_vars <- c("caseid", "weight", "age", "qtime", "faminc", "pid7",
              "educ", "race", "givefut", "follow",
              "incgap20", "getahead", "disc_m", "disc_b", "lcbo", "lazyb")

anes_sub <- anes_raw |>
  select(all_of(use_vars)) |>
  mutate(
    faminc   = if_else(faminc   > 16, NA_real_, as.numeric(faminc)),
    lcbo     = if_else(lcbo     >  7, NA_real_, as.numeric(lcbo)),
    disc_b   = if_else(disc_b   >  7, NA_real_, as.numeric(disc_b)),
    lazyb    = if_else(lazyb    >  7, NA_real_, as.numeric(lazyb)),
    pid7     = if_else(pid7     >  7, NA_real_, as.numeric(pid7)),
    incgap20 = if_else(incgap20 >  5, NA_real_, as.numeric(incgap20)),
    disc_m   = if_else(disc_m   >  7, NA_real_, as.numeric(disc_m)),
    getahead = if_else(getahead >  7, NA_real_, as.numeric(getahead)),
    white    = (race == 1)
  ) |>
  rename(
    follow.politics    = follow,
    political.donation = givefut,
    lazy.black         = lazyb,
    Obama.LR           = lcbo,
    black.disc         = disc_b,
    men.disc           = disc_m,
    ineq.up            = incgap20,
    get.ahead          = getahead,
    education          = educ,
    income             = faminc,
    pid                = pid7,
    survey.time        = qtime
  ) |>
  drop_na() |>
  mutate(
    # Reverse-code so that higher values = more discrimination / lazier
    blacks.discrimination = -1 * black.disc + 6,
    blacks.lazy           = -1 * lazy.black + 6
  )

cat(sprintf("ANES analysis sample: %d respondents\n", nrow(anes_sub)))

# ── Ordered logit 1: blacks.discrimination ~ blacks.lazy ─────────────────────
# Diagnostic: does perceiving Black Americans as lazy predict perceived
# discrimination against them?  (Ordered logit, 7-point scale DV.)
ol_r <- polr(
  as.ordered(blacks.discrimination) ~ blacks.lazy,
  data   = anes_sub,
  method = "logistic",
  Hess   = TRUE
)
cat("\n### Ordered logit: blacks.discrimination ~ blacks.lazy ###\n")
print(summary(ol_r))

# ── Ordered logit 2: Obama ideology ~ PID + demographics ─────────────────────
# DV: Obama.LR — 7-point liberal–conservative ideology placement of Obama
#     (1 = extremely liberal, 7 = extremely conservative)
# IVs: party ID (pid, 1–7), political engagement (follow.politics),
#      age, education, income, white (indicator for non-Hispanic white)
polr_out <- polr(
  as.ordered(Obama.LR) ~
    follow.politics + pid + age + education + income + white,
  data   = anes_sub,
  method = "logistic",
  Hess   = TRUE
)

cat("\n### Table 8.1: Ordered logit of Obama ideology placement ###\n")
modelsummary(
  list("Ordered logit" = polr_out),
  stars   = FALSE,
  digits  = 4,
  gof_omit = "IC|RMSE|F",
  title   = "Table 8.1: Ordered logit — ANES 2016 Obama ideology placement"
)

# ── Figure 8.2: Predicted probabilities across party ID ───────────────────────
# Fix all covariates at their medians; vary PID over its observed range (1–7).
# Each line represents the predicted probability of one ideology category.

beta_out <- coef(polr_out)
tau_out  <- polr_out$zeta

pid_range <- min(anes_sub$pid):max(anes_sub$pid)

X_pred <- cbind(
  median(anes_sub$follow.politics),
  pid_range,
  median(anes_sub$age),
  median(anes_sub$education),
  median(anes_sub$income),
  TRUE                             # white = TRUE (median for binary indicator)
)

# Cumulative probabilities: P(Y <= j) = plogis(tau_j - X*beta)
# Category probabilities:  P(Y = j) = P(Y <= j) - P(Y <= j-1)
# as.vector() converts the 7×1 matrix from %*% to a plain vector for outer().
xb   <- as.vector(X_pred %*% beta_out)
cumP <- outer(tau_out, xb, FUN = function(t, xb) plogis(t - xb))

catP <- rbind(cumP[1, ], diff(cumP), 1 - cumP[nrow(cumP), ])  # 7 × n_pid

category_labels <- c(
  "Pr(extremely liberal)",      "Pr(liberal)",
  "Pr(slightly liberal)",       "Pr(moderate)",
  "Pr(slightly conservative)",  "Pr(conservative)",
  "Pr(extremely conservative)"
)

fig8_2_dat <- as_tibble(t(catP), .name_repair = ~ category_labels) |>
  mutate(pid_val = pid_range) |>
  pivot_longer(-pid_val, names_to = "category", values_to = "prob") |>
  mutate(
    category = factor(category, levels = category_labels),
    pid_lab  = factor(
      pid_val,
      levels = 1:7,
      labels = c("Strong\nDem", "WD", "ID", "Ind", "IR", "WR", "Strong\nRep")
    )
  )

grey_pal <- rev(RColorBrewer::brewer.pal(7, "Greys"))

fig8_2 <- ggplot(fig8_2_dat,
                 aes(x = pid_val, y = prob,
                     colour = category, group = category)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 2) +
  scale_colour_manual(values = grey_pal) +
  scale_x_continuous(
    breaks = 1:7,
    labels = c("Strong\nDem", "WD", "ID", "Ind", "IR", "WR", "Strong\nRep")
  ) +
  coord_cartesian(ylim = c(0, 1)) +
  labs(
    x      = "Party identification",
    y      = expression(hat(pi)),
    title  = "Figure 8.2: Predicted P(Obama ideology) over party ID",
    colour = NULL
  ) +
  theme_classic() +
  theme(legend.position  = c(0.18, 0.60),
        legend.key.size  = unit(0.5, "cm"),
        legend.text      = element_text(size = 7))

print(fig8_2)
ggsave(file.path("output", "fig8_2_r.pdf"), plot = fig8_2, width = 7, height = 5)
cat("Saved output/fig8_2_r.pdf\n")

# ── Figure 8.3: First-difference densities ────────────────────────────────────
# Compare moving from PID = 1 (weak Democrat) to PID = 3 (Independent) on:
#   - P(Obama.LR = 2) — "liberal"
#   - P(Obama.LR = 4) — "moderate"
#
# Uncertainty from 1000 MVN draws using solve(polr_out$Hessian) as the VCV.
# Parameters are stacked: beta (k) then zeta (J-1).

X_wd  <- matrix(c(median(anes_sub$follow.politics), 1,
                   median(anes_sub$age),
                   median(anes_sub$education),
                   median(anes_sub$income), 1), nrow = 1)
X_ind <- matrix(c(median(anes_sub$follow.politics), 3,
                   median(anes_sub$age),
                   median(anes_sub$education),
                   median(anes_sub$income), 1), nrow = 1)

draws <- MASS::mvrnorm(
  1000,
  mu    = c(coef(polr_out), polr_out$zeta),
  Sigma = solve(polr_out$Hessian)
)
k      <- length(coef(polr_out))
B      <- draws[, 1:k]
Taus   <- draws[, (k + 1):ncol(draws)]

# P(Y = j | X) = plogis(tau_j - X*B) - plogis(tau_{j-1} - X*B)
# Liberal = category 2: uses tau[1] and tau[2]
pi_lib_wd  <- plogis(Taus[, 2] - B %*% t(X_wd))  - plogis(Taus[, 1] - B %*% t(X_wd))
pi_lib_ind <- plogis(Taus[, 2] - B %*% t(X_ind)) - plogis(Taus[, 1] - B %*% t(X_ind))

# Moderate = category 4: uses tau[3] and tau[4]
pi_mod_wd  <- plogis(Taus[, 4] - B %*% t(X_wd))  - plogis(Taus[, 3] - B %*% t(X_wd))
pi_mod_ind <- plogis(Taus[, 4] - B %*% t(X_ind)) - plogis(Taus[, 3] - B %*% t(X_ind))

fd_lib <- as.vector(pi_lib_ind - pi_lib_wd)
fd_mod <- as.vector(pi_mod_ind - pi_mod_wd)

fig8_3_dat <- bind_rows(
  tibble(fd = fd_mod, group = "Moderate"),
  tibble(fd = fd_lib, group = "Liberal")
) |>
  mutate(group = factor(group, levels = c("Moderate", "Liberal")))

fig8_3 <- ggplot(fig8_3_dat, aes(x = fd, colour = group, linetype = group)) +
  geom_density(adjust = 1.5, linewidth = 1.2) +
  geom_vline(xintercept = 0, linetype = "dotted", colour = "grey50") +
  scale_colour_manual(
    values = c("Moderate" = "black", "Liberal" = "grey50"),
    labels = c(
      "Moderate" = "Pr('moderate' | Ind) - Pr('moderate' | WD)",
      "Liberal"  = "Pr('liberal' | Ind) - Pr('liberal' | WD)"
    )
  ) +
  scale_linetype_manual(
    values = c("Moderate" = "solid", "Liberal" = "dashed"),
    labels = c(
      "Moderate" = "Pr('moderate' | Ind) - Pr('moderate' | WD)",
      "Liberal"  = "Pr('liberal' | Ind) - Pr('liberal' | WD)"
    )
  ) +
  coord_cartesian(xlim = c(-0.2, 0.2)) +
  labs(
    x      = "Change in predicted probability",
    y      = NULL,
    title  = "Figure 8.3: First differences — Independent vs Weak Democrat",
    subtitle = "1000 MVN simulation draws; other covariates at medians",
    colour = NULL, linetype = NULL
  ) +
  theme_classic() +
  theme(
    axis.text.y     = element_blank(),
    axis.ticks.y    = element_blank(),
    legend.position = c(0.75, 0.85),
    legend.text     = element_text(size = 7),
    plot.subtitle   = element_text(size = 8)
  )

print(fig8_3)
ggsave(file.path("output", "fig8_3_r.pdf"), plot = fig8_3, width = 6, height = 4)
cat("Saved output/fig8_3_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Krain genocide severity data
# ══════════════════════════════════════════════════════════════════════════════

krain <- haven::read_dta(krain_path) |>
  as_tibble() |>
  zap_labels()   # strip Stata value labels; keep numeric codes

cat(sprintf("\nKrain genocide data: %d observations, %d variables\n",
            nrow(krain), ncol(krain)))

# ── Table 8.3: Codebook ───────────────────────────────────────────────────────
# Selected variables with substantive descriptions.
codebook <- tribble(
  ~variable,    ~description,
  "coldwar",    "Cold War dummy (0 = Cold War, 1 = post-Cold War)",
  "ethkrain",   "Krain ethnic fractionalization score",
  "genyr",      "Duration of geno/politicide (1 = 1st year, 2 = 2nd yr, ...)",
  "icntglag",   "Contiguous intervener present in prior year (dummy)",
  "intrvlag",   "Neutral/anti-perpetrator intervention, lagged (dummy)",
  "maglag",     "Prior-year severity of geno/politicide (0–5)",
  "magnitud",   "Magnitude/severity of geno/politicide (0–5)",
  "regtype",    "Polity IV regime type (-10 to 10)",
  "stfl",       "State failure dummy (1 = failure, 0 = none)",
  "marg",       "Degree of economic marginalization within world economy"
)

cat("\n### Table 8.3: Krain data codebook ###\n")
print(codebook)

# ── Table 8.4: OLS and ordered logit of genocide severity ─────────────────────
# DV: magnitud (0–5 ordered severity scale).
# Treating the ordinal DV as continuous (OLS) vs ordered logit.

form_krain <- magnitud ~ intrvlag + icntglag + maglag + genyr + stfl +
              regtype + ethkrain + marg + coldwar

ols_fit   <- glm(form_krain, data = krain)

polr_krain <- polr(
  as.ordered(magnitud) ~ intrvlag + icntglag + maglag + genyr + stfl +
                         regtype + ethkrain + marg + coldwar,
  data   = krain,
  method = "logistic",
  Hess   = TRUE
)

cat("\n### Table 8.4: OLS and ordered logit — Krain genocide severity ###\n")
modelsummary(
  list("OLS" = ols_fit, "Ordered logit" = polr_krain),
  stars   = FALSE,
  digits  = 3,
  gof_omit = "IC|RMSE|F",
  title   = "Table 8.4: OLS vs ordered logit of genocide severity (Krain)"
)

# ── Ordered logit with factor variables ───────────────────────────────────────
# Treating icntglag, intrvlag, maglag, stfl as categorical.
krain_f <- krain |>
  mutate(
    magnitud  = as.ordered(magnitud),
    icntglag  = as.factor(icntglag),
    intrvlag  = as.factor(intrvlag),
    maglag    = as.factor(maglag),
    stfl      = as.factor(stfl)
  )

z_out <- polr(
  magnitud ~ intrvlag + icntglag + maglag + genyr + stfl + regtype +
             ethkrain + marg + coldwar,
  data   = krain_f,
  method = "logistic",
  Hess   = TRUE
)

cat("\n### Table 8.5 (factor version): Ordered logit with categorical predictors ###\n")
print(summary(z_out))

# ── Table 8.5: Cuts illustration table ───────────────────────────────────────
# Shows how the 11 ordered categories of magnitud (0, 0.5, 1, ..., 5)
# can be collapsed into 10 binary comparisons (Y >= m for each threshold).

cuts <- seq(0, 5, 0.5)
cuts_table <- map_dfr(seq_len(length(cuts) - 1), function(i) {
  tibble(
    Y        = paste("Y =", cuts[i]),
    `Y = 1`  = paste(cuts[1:i],            collapse = ", "),
    `Y = 0`  = paste(cuts[(i + 1):length(cuts)], collapse = ", ")
  )
})

cat("\n### Table 8.5: Binary cut-point illustration ###\n")
print(cuts_table)

# ── Figure 8.4: rms::plot.xmean.ordinaly proportional-odds diagnostic ────────
# For each predictor, plots the mean covariate value stratified by each level of
# the ordinal response, with the values implied by a fitted proportional-odds
# (and, dashed, an unconstrained) model overlaid.  Departures from linearity
# flag violations of the parallel-regressions assumption.  This is a base-graphics
# diagnostic supplied by the rms package, so the original call is retained.
krain$magnitud <- as.numeric(krain$magnitud)   # makes the internal looping easier

pred_vars <- c("intrvlag", "icntglag", "maglag", "genyr",
               "stfl", "regtype", "ethkrain", "marg", "coldwar")

pdf(file.path("output", "fig8_4_r.pdf"), width = 9, height = 8)
par(mfrow = c(4, 3), las = 1)
plot.xmean.ordinaly(magnitud ~ intrvlag + icntglag + maglag +
                      genyr + stfl + regtype + ethkrain + marg + coldwar,
                    data = krain, pch = 19)
dev.off()
cat("Saved output/fig8_4_r.pdf\n")

# ── Figure 8.5: Sequential binary logit coefficients ─────────────────────────
# For each cumulative threshold m (Y >= m), fit a binary logit and record
# the coefficient on each predictor.  If proportional odds holds, the
# coefficients should be roughly constant across thresholds.
#
# The sequential binary fits use rms::lrm(), exactly as the original script.

krain_num <- krain |>
  mutate(
    # Consecutive factor codes 1..K for the ordinal response.  The original read
    # magnitud with foreign::read.dta and indexed thresholds by
    # levels(as.factor(magnitud))[-1]; coding as as.numeric(as.factor(.)) gives
    # the same 1..K integer codes so that Y = magnitud - 1 makes every threshold
    # Y >= m split the data (raw as.numeric() leaves half-step values 0,0.5,...,5
    # for which the top thresholds are all-FALSE and lrm() is not estimable).
    magnitud  = as.numeric(as.factor(magnitud)),
    icntglag  = as.numeric(as.factor(icntglag)),
    intrvlag  = as.numeric(as.factor(intrvlag)),
    maglag    = as.numeric(as.factor(maglag)),
    stfl      = as.numeric(as.factor(stfl))
  )

Y     <- krain_num$magnitud - 1
ncut  <- length(unique(Y)) - 1

coef_df <- map_dfr(seq_len(ncut), function(m) {
  # rms::lrm() fits the cumulative binary logit Y >= m; coef(f)[-1] drops the
  # intercept.  The original used the legacy f$var slot; current rms exposes the
  # coefficient covariance via vcov(f), so SEs = sqrt(diag(vcov(f))[-1]).
  f   <- lrm(Y >= m ~ intrvlag + icntglag + maglag + genyr + stfl +
               regtype + ethkrain + marg + coldwar, data = krain_num)
  est <- coef(f)[-1]
  se  <- sqrt(diag(vcov(f))[-1])
  tibble(term      = names(est),
         estimate  = as.numeric(est),
         std.error = as.numeric(se),
         threshold = m)
})

cat(sprintf("\nFigure 8.5: Fitted %d × %d coefficient matrix\n",
            ncut, length(pred_vars)))
cat("(First row shown:)\n")
print(coef_df |> filter(threshold == 1) |> select(term, estimate, std.error))

fig8_5 <- ggplot(coef_df, aes(x = threshold, y = estimate)) +
  geom_point(size = 1.5) +
  geom_line(linetype = "dashed") +
  geom_errorbar(
    aes(ymin = estimate - 2 * std.error,
        ymax = estimate + 2 * std.error),
    width = 0.15, linewidth = 0.4
  ) +
  geom_hline(yintercept = 0, colour = "grey50", linewidth = 0.6) +
  facet_wrap(~ term, scales = "free_y", nrow = 4) +
  labs(
    x     = "Cumulative threshold m  (Y \u2265 m)",
    y     = "Coefficient",
    title = "Figure 8.5: Sequential binary logit coefficients\nacross genocide severity thresholds"
  ) +
  theme_bw(base_size = 9) +
  theme(strip.text = element_text(size = 7))

print(fig8_5)
ggsave(file.path("output", "fig8_5_r.pdf"), plot = fig8_5,
       width = 9, height = 8)
cat("Saved output/fig8_5_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Polity IV and child mortality
# ══════════════════════════════════════════════════════════════════════════════

dta    <- read_csv(poly_path, show_col_types = FALSE)
using  <- dta |> filter(YEAR == 2000)

cat(sprintf("\nPolity-mortality sample (year 2000): %d observations\n", nrow(using)))

# ── Figure 8.6: Boxplot — log(child mortality) by executive constraints ────────
fig8_6 <- ggplot(using, aes(x = as.factor(XCONST), y = log(MORTALIT))) +
  geom_boxplot(fill = "grey90", outlier.size = 1.5) +
  labs(
    x     = "POLITY IV executive constraints (XCONST)",
    y     = "Log child mortality",
    title = "Figure 8.6: Child mortality by executive constraints (year 2000)"
  ) +
  theme_classic()

print(fig8_6)
ggsave(file.path("output", "fig8_6_r.pdf"), plot = fig8_6, width = 6, height = 4)
cat("Saved output/fig8_6_r.pdf\n")

# ── Table 8.6: Three regression models of log(child mortality) ────────────────
# Model 1: XCONST enters as a continuous numeric predictor
# Model 2: XCONST as a set of dummy variables (factor)
# Model 3: XCONST with successive-difference contrasts (MASS::contr.sdif)
#   — each coefficient tests whether adjacent categories differ

fit_1 <- glm(log(MORTALIT) ~ XCONST,                             data = using)
fit_2 <- glm(log(MORTALIT) ~ as.factor(XCONST),                  data = using)
fit_3 <- glm(log(MORTALIT) ~ C(as.factor(XCONST), contr.sdif),   data = using)

cat("\n### Table 8.6: Log child mortality ~ executive constraints ###\n")
modelsummary(
  list(
    "Linear"    = fit_1,
    "Dummies"   = fit_2,
    "Succ-diff" = fit_3
  ),
  stars   = FALSE,
  digits  = 3,
  gof_omit = "IC|RMSE|F",
  title   = "Table 8.6: Log(child mortality) ~ POLITY IV executive constraints"
)


cat("\nChapter 8 (tidyverse) complete.\n")
