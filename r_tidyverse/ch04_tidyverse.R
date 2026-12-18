# Chapter 4: Implementation — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of Chapter_4-13.R using the tidyverse ecosystem.
# Chapter 4 is short: two conceptual figures and one replication model.
#
# Modernizations applied:
#   foreign::read.dta()   -> haven::read_dta()
#   stargazer()           -> modelsummary()
#   All base R plots      -> ggplot2
#
# Data setup:
#   rauchhaus.dta is extracted from data/ch4data-13.zip on first run.
#   Run this script from the project root directory.

rm(list = ls()); gc()
set.seed(123)

# ── Libraries ─────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(tidyverse)      # dplyr, ggplot2, tidyr, readr, purrr
  library(haven)          # read_dta()   replaces foreign
  library(broom)          # tidy()
  library(modelsummary)   # tables       replaces stargazer
})

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")

# ── Data setup ────────────────────────────────────────────────────────────────
# Unzip ch4data-13.zip the first time; subsequent runs skip this.
zip_path <- file.path("data", "ch4data-13.zip")
dta_path <- file.path("data", "ch4data", "rauchhaus.dta")

if (!file.exists(dta_path)) {
  if (!file.exists(zip_path)) stop("data/ch4data-13.zip not found.")
  unzip(zip_path, exdir = "data")
  message("Extracted ch4data-13.zip to data/ch4data/")
}

# ── Figure 4.1: Uniform Likelihood ────────────────────────────────────────────
# The sufficient statistic for Uniform(-theta, theta) is T = max|x_i|.
# L(theta | x) = (2*theta)^(-n) for theta >= T, and 0 otherwise.
# The MLE is theta_hat = T = max|x_i|: L is maximised as small as possible.
set.seed(123)
n       <- 10L
x_obs   <- runif(n, -2, 2)
y_mle   <- max(abs(x_obs))          # MLE = max|x_i|
theta   <- seq(0, 5, by = 0.01)
L_curve <- (2 * theta)^(-n)
L_curve[theta < y_mle] <- 0         # truncated: 0 below the MLE
L_max   <- (2 * y_mle)^(-n)         # likelihood value at the MLE

# Build data frames for each visual element
df_zero  <- tibble(theta = c(0, y_mle),    L = c(0, 0))
df_curve <- tibble(theta = theta, L = L_curve) |> filter(theta >= y_mle)

fig4_1 <- ggplot() +
  # Horizontal segment at L = 0 for theta in [0, y_mle]
  geom_line(data = df_zero,  aes(theta, L), linewidth = 1.2) +
  # Likelihood curve for theta >= MLE (decreasing as theta increases)
  geom_line(data = df_curve, aes(theta, L), linewidth = 1.2) +
  # Open circle at (y_mle, 0): likelihood is not achieved from the left
  geom_point(aes(x = y_mle, y = 0),     shape = 1,  size = 3.5) +
  # Filled circle at (y_mle, L_max): the MLE itself
  geom_point(aes(x = y_mle, y = L_max), shape = 19, size = 3.5) +
  scale_x_continuous(
    breaks = c(y_mle, 5),
    labels = c(expression(paste("max{|", x[i], "|}")), ""),
    limits = c(0, 4.6)
  ) +
  labs(
    x     = expression(theta),
    y     = "",
    title = "Figure 4.1: Uniform Likelihood"
  ) +
  theme_classic() +
  theme(
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.line.y  = element_blank()
  )
print(fig4_1)
ggsave(file.path("output", "fig4_1_r.pdf"), plot = fig4_1, width = 5, height = 4)

# ── Figure 4.2: Flat Uniform Likelihood ───────────────────────────────────────
# For Uniform(theta, theta+2), the support width is fixed at 2.
# L(theta | x) = (1/2)^n = 4^(-n) for theta in [max(x) - 2, min(x)], else 0.
# This interval is flat: every theta in the range is equally good — no unique MLE.
set.seed(123)   # same seed as above
n     <- 10L; x_obs <- runif(n, -2, 2)
x_min <- min(x_obs); x_max <- max(x_obs)
# Interval of maximum likelihood: [x_max - 2,  x_min + 2]
left_end  <- x_max - 2    # = max(x) - 2
right_end <- x_min + 2    # = min(x) + 2
L_flat    <- 4^(-n)       # constant likelihood height (1/2^n)

fig4_2 <- ggplot() +
  # Zero segments (to the left and right of the flat region)
  geom_segment(aes(x = x_min,    xend = left_end,  y = 0,      yend = 0),
               linewidth = 1.2) +
  geom_segment(aes(x = right_end, xend = x_max,    y = 0,      yend = 0),
               linewidth = 1.2) +
  # Flat likelihood at its maximum
  geom_segment(aes(x = left_end, xend = right_end, y = L_flat, yend = L_flat),
               linewidth = 1.2) +
  # Open circles where likelihood rises from zero
  geom_point(
    data = tibble(x = c(left_end, right_end), y = c(0, 0)),
    aes(x, y), shape = 1, size = 3.5
  ) +
  # Filled circles at the top of the likelihood plateau
  geom_point(
    data = tibble(x = c(left_end, right_end), y = c(L_flat, L_flat)),
    aes(x, y), shape = 19, size = 3.5
  ) +
  scale_x_continuous(
    breaks = c(x_min, left_end, right_end, x_max),
    labels = c(
      "",
      expression(paste("max{", x[i], "}-2")),
      expression(paste("min{", x[i], "}+2")),
      ""
    ),
    limits = c(-1, 1)
  ) +
  labs(
    x     = expression(theta),
    y     = "",
    title = "Figure 4.2: Flat Uniform Likelihood"
  ) +
  theme_classic() +
  theme(
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.line.y  = element_blank()
  )
print(fig4_2)
ggsave(file.path("output", "fig4_2_r.pdf"), plot = fig4_2, width = 5, height = 4)

# ── Table 4.1: Nuclear Deterrence — Rauchhaus (2009) Replication ───────────────
# Replication of Rauchhaus (2009): does nuclear weapons possession deter
# militarized interstate disputes (MIDs)?  Dyadic binary outcome model.
#
# NOTE on complete/quasi-complete separation:
#   twonukedyad == 1 → warl2 = 0 in every row (zero wars in two-nuke dyads).
#   SmlDependence > 0.02 → warl2 = 0 in every row.
#   For these predictors the logit MLE is -∞; glm() fits via IRLS and prints
#   "fitted probabilities numerically 0 or 1 occurred" when SEs are computed.
#   The coefficients are approximations to the true -∞ MLE and should be
#   interpreted with caution.  The book acknowledges this as a feature of the
#   data (nuclear deterrence prevents war).
nukes <- read_dta(dta_path)

rep_mod <- glm(
  warl2 ~ onenukedyad + twonukedyad + logCapabilityRatio + Ally +
          SmlDemocracy + SmlDependence + logDistance + Contiguity +
          MajorPower + NIGOs,
  family = binomial(link = "logit"),
  data   = nukes
)

# Coefficient labels for the table
coef_labels <- c(
  onenukedyad       = "One Nuclear Dyad",
  twonukedyad       = "Two Nuclear Dyads",
  logCapabilityRatio = "Log Capability Ratio",
  Ally              = "Ally",
  SmlDemocracy      = "Smaller Democracy",
  SmlDependence     = "Smaller Dependence",
  logDistance       = "Log Distance",
  Contiguity        = "Contiguity",
  MajorPower        = "Major Power",
  NIGOs             = "Number of IGOs"
)

modelsummary(
  rep_mod,
  coef_rename = coef_labels,
  stars       = FALSE,
  digits      = 2,
  gof_omit    = "IC|RMSE",
  title       = "Table 4.1: Nuclear Deterrence and Militarized Interstate Disputes (Rauchhaus 2009)"
)

cat("\n### Table 4.1 summary ###\n")
print(round(coef(rep_mod), 3))
cat(sprintf("Log-likelihood: %.3f\n", as.numeric(logLik(rep_mod))))
cat(sprintf("N: %d\n", nobs(rep_mod)))


cat("\nChapter 4 (tidyverse) complete.\n")
