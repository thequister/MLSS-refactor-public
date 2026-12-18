# Chapter 1: Introduction to Maximum Likelihood — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# Modernized rewrite of Chapter_1-13.R.
#
# Modernizations applied:
#   MASS::truehist()              -> ggplot2 histogram
#   base R plots                  -> ggplot2
#   xtable() / stargazer()        -> modelsummary()
#   attach()                      -> explicit dplyr pipelines
#   WDI() live API                -> wdi2010.csv (local file)
#
# Data note:
#   The original script fetched 2012 data via WDI().  The CO2 emissions
#   indicator (EN.ATM.CO2E.KT) has since been retired from the World Bank API.
#   We use data/wdi2010.csv (included with the book materials) which has the
#   same variables and demonstrates the same statistical concepts.
#   pop.den (population density) is not in wdi2010.csv; log(pop) is used in
#   its place for the LRT demonstration.
#
# Bugs fixed from original:
#   - Figure 1.4: referenced undefined `fit.lm` (should be `out`)
#   - Manual MLE: `sigma` was defined circularly and self-referentially
#   - Table 1.2: `xtable` package was never loaded
#   - Line 126: used `<–` (em-dash) instead of `<-`
#
# NOT replaced (no tidyverse equivalent):
#   ProfileLikelihood::profilelike.lm() -- retained as-is
#
# Run from the project root (which must contain data/wdi2010.csv and output/).

rm(list = ls()); gc()
set.seed(123)

# ── Libraries ─────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(tidyverse)
  library(ProfileLikelihood)
  library(modelsummary)
  library(broom)
})

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")

# ── Data: World Development Indicators (2010) ─────────────────────────────────
# wdi2010.csv columns: Country.Name, wb.code, co2.kt, gdp.pc.ppp, pop, ...
wdi_raw <- read.csv("data/wdi2010.csv", header = TRUE, stringsAsFactors = FALSE)

wdi <- wdi_raw |>
  as_tibble() |>
  rename(country = Country.Name, iso3c = wb.code) |>
  drop_na(co2.kt, gdp.pc.ppp) |>
  mutate(lgdppc = log(gdp.pc.ppp))

cat(sprintf("WDI data: %d countries after NA removal\n", nrow(wdi)))

# Save the cleaned data to output/; ch02_tidyverse.R reads this file.
write_csv(wdi, file.path("output", "wdi_data.csv"))
cat("Saved output/wdi_data.csv\n")

# ── OLS model (used in Figures 1.3, 1.4 and Table 1.2) ───────────────────────
out <- lm(log(co2.kt) ~ log(gdp.pc.ppp), data = wdi)
cat("\n### OLS: log(CO2) ~ log(GDP per capita) ###\n")
print(summary(out))

# ── Figure 1.1: Bernoulli Likelihood Curve ────────────────────────────────────
# Likelihood of observing (y1=1, y2=1, y3=0) from Bernoulli(theta):
#   L(theta) = theta^2 * (1 - theta)^1,  maximized at theta = 2/3.
theta_max_11 <- 2 / 3
lik_max_11   <- theta_max_11^2 * (1 - theta_max_11)

fig1_1 <- tibble(theta = seq(0, 1, by = 0.001),
                 lik   = theta^2 * (1 - theta)^1) |>
  ggplot(aes(theta, lik)) +
  geom_line(linewidth = 1) +
  annotate("segment",
           x = theta_max_11, xend = theta_max_11, y = 0, yend = lik_max_11,
           colour = "grey30", linewidth = 0.9) +
  annotate("segment",
           x = 0, xend = theta_max_11, y = lik_max_11, yend = lik_max_11,
           colour = "grey30", linewidth = 0.9) +
  labs(x = expression(hat(theta)), y = NULL,
       title = "Figure 1.1: Bernoulli Likelihood") +
  theme_classic()
print(fig1_1)
ggsave(file.path("output", "fig1_1_r.pdf"), fig1_1, width = 5, height = 5)

# ── Figure 1.2: Sampling Distribution of the Mean ────────────────────────────
# Simulates 1000 samples of size 10 from N(10, 1); plots distribution of means.
# MASS::truehist() replaced by ggplot2 geom_histogram().
set.seed(123)
pop_sim    <- rnorm(10000, mean = 10, sd = 1)
smpls      <- replicate(1000, mean(sample(pop_sim, 10, replace = TRUE)))
smpls_mean <- mean(smpls)

fig1_2 <- tibble(xbar = smpls) |>
  ggplot(aes(xbar)) +
  geom_histogram(binwidth = 0.1, boundary = 9,
                 fill = "slategray3", colour = "white") +
  geom_vline(xintercept = 10, linewidth = 1.2) +
  scale_x_continuous(limits = c(9, 11)) +
  labs(x = "Sample mean", y = NULL,
       title = "Figure 1.2: Sampling Distribution of the Mean") +
  theme_classic() +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
print(fig1_2)
ggsave(file.path("output", "fig1_2_r.pdf"), fig1_2, width = 5, height = 5)
cat(sprintf("\nFig 1.2: mean of sampling distribution = %.4f (expected 10)\n",
            smpls_mean))

# ── Figure 1.3: CO2 Emissions vs GDP per Capita ───────────────────────────────
# Original used attach() and complex row-name indexing for the USA arrow.
# Replaced with explicit dplyr filter and predict().
usa_row   <- wdi |> filter(iso3c == "USA")
usa_fit_y <- predict(out, newdata = usa_row)
usa_act_y <- log(usa_row$co2.kt)

fig1_3 <- ggplot(wdi, aes(log(gdp.pc.ppp), log(co2.kt))) +
  geom_point(size = 1.5, alpha = 0.7) +
  geom_smooth(method = "lm", formula = y ~ x,
              se = FALSE, colour = "black", linewidth = 0.9) +
  annotate("segment",
           x = log(usa_row$gdp.pc.ppp), xend = log(usa_row$gdp.pc.ppp),
           y = usa_fit_y, yend = usa_act_y,
           arrow = arrow(length = unit(0.12, "inches"), angle = 20),
           linewidth = 1.2) +
  geom_point(data = usa_row, aes(log(gdp.pc.ppp), log(co2.kt)),
             size = 4, shape = 19) +
  labs(x = "GDP per capita at PPP, log $US",
       y = "CO2 emissions, log Ktons",
       title = "Figure 1.3: CO2 Emissions vs GDP per Capita") +
  theme_classic()
print(fig1_3)
ggsave(file.path("output", "fig1_3_r.pdf"), fig1_3, width = 6, height = 5)

# ── Figure 1.4: Profile Likelihood (Least Squares as MLE) ────────────────────
# ProfileLikelihood::profilelike.lm() profiles beta_1 (the coefficient of
# lgdppc = log(gdp.pc.ppp)) over [lo.theta, hi.theta], optimizing over all
# other parameters (intercept, sigma^2) at each evaluation.
# The profile maximum = OLS estimate.
#
# Original bug: `abline(v = coef(fit.lm)[2])` referenced undefined fit.lm.
# Fixed: use coef(out)[2].
# profilelike.lm() requires a plain data.frame; tibbles fail is.numeric() check.
xx <- profilelike.lm(
  formula       = log(co2.kt) ~ 1,
  data          = as.data.frame(wdi),
  profile.theta = "lgdppc",
  lo.theta      = 0.94, hi.theta = 1.14, length = 500
)

theta_hat_pl <- with(xx, theta[which.max(profile.lik)])
# Normalize to [0,1] for a scale-independent comparison with Python.
plik_norm <- (xx$profile.lik - min(xx$profile.lik)) /
               (max(xx$profile.lik) - min(xx$profile.lik))
plik_at_theta0      <- approx(xx$theta, xx$profile.lik,      xout = 1.0)$y
plik_norm_at_theta0 <- approx(xx$theta, plik_norm, xout = 1.0)$y

cat(sprintf("\nProfile likelihood theta_hat: %.5f\n", theta_hat_pl))
cat(sprintf("OLS coef[lgdppc]:             %.5f\n", coef(out)[2]))

fig1_4 <- tibble(theta = xx$theta, loglik = xx$profile.lik) |>
  ggplot(aes(theta, loglik)) +
  geom_line(linewidth = 1) +
  geom_vline(xintercept = coef(out)[2], colour = "grey50", linewidth = 0.9,
             linetype = "dashed") +
  geom_hline(yintercept = max(xx$profile.lik), colour = "grey50",
             linewidth = 0.9, linetype = "dashed") +
  labs(x = expression(beta[1]),
       y = "Profile log-likelihood",
       title = "Figure 1.4: Least Squares as MLE (Profile Likelihood)") +
  theme_classic()
print(fig1_4)
ggsave(file.path("output", "fig1_4_r.pdf"), fig1_4, width = 5, height = 5)

# ── Manual MLE ────────────────────────────────────────────────────────────────
# Optimizes log-likelihood of N(x'beta, sigma^2) over (beta_0, beta_1) with
# sigma^2 profiled out analytically at each evaluation.
#
# Bugs fixed from original:
#   - sigma was defined circularly (referenced itself before assignment)
#   - starting values c(5,5) retained; par has length K=2
x_mle <- cbind(1, log(wdi$gdp.pc.ppp))
y_mle <- log(wdi$co2.kt)

loglik_normal <- function(par, X, y) {
  xbeta  <- X %*% par
  resid  <- y - xbeta
  sigma2 <- sum(resid^2) / length(y)      # MLE sigma^2 (profiled)
  sum(-(1/2) * log(2 * pi) - (1/2) * log(sigma2) -
        (1 / (2 * sigma2)) * resid^2)
}

mle_fit <- optim(
  c(5, 5), loglik_normal, X = x_mle, y = y_mle,
  method  = "BFGS",
  control = list(maxit = 10000, fnscale = -1),
  hessian = TRUE
)
if (mle_fit$convergence != 0) warning("MLE convergence problems!")

stderrors <- sqrt(diag(-solve(mle_fit$hessian)))
z_stat    <- mle_fit$par / stderrors
p_z       <- 2 * (1 - pnorm(abs(z_stat)))

cat("\n### Manual MLE (corrected from original) ###\n")
mle_tbl <- tibble(
  term = c("(Intercept)", "log(gdp.pc.ppp)"),
  Est  = round(mle_fit$par, 4),
  SE   = round(stderrors, 4),
  Z    = round(z_stat, 3),
  pval = round(p_z, 4)
)
print(mle_tbl)
cat(sprintf("(OLS estimates: intercept = %.4f, slope = %.4f)\n",
            coef(out)[1], coef(out)[2]))

# ── Table 1.2: OLS Regression Table ───────────────────────────────────────────
# xtable() / stargazer() replaced by modelsummary().
modelsummary(
  out,
  stars    = FALSE,
  gof_omit = "IC|RMSE",
  title    = "Table 1.2: OLS — log CO2 on log GDP per capita"
)

# ── LRT: simple vs. augmented model ───────────────────────────────────────────
# Original used pop.den (population density), unavailable in wdi2010.csv.
# Using log(pop) as a substitute for total emissions scale.
out2 <- glm(log(co2.kt) ~ log(gdp.pc.ppp) + log(pop), data = wdi)
cat("\n### LRT: log(CO2) ~ log(GDP) vs. + log(pop) ###\n")
print(anova(out, out2, test = "LRT"))

cat("Chapter 1 (tidyverse) complete.\n")
