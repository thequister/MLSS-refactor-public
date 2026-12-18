# Chapter 3: Binary Outcome Models — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of Chapter_3-13.R using the tidyverse ecosystem.
# All results should be numerically identical to the original except where noted.
#
# Modernizations applied:
#   foreign::read.dta()       -> haven::read_dta()
#   DataCombine::slide()      -> dplyr::lag() inside group_by()
#   car::recode()             -> dplyr::case_when()
#   arm::inv.logit()          -> plogis()  [base R]
#   arm::coefplot()           -> broom::tidy() + ggplot2
#   VGAM::cloglog(inverse=T)  -> manual 1 - exp(-exp(x))
#   verification::brier()     -> mean((pred - obs)^2)
#   xtable() / stargazer()    -> modelsummary()
#   ROCR                      -> pROC + ggplot2
#   Custom clust.se()         -> sandwich::vcovCL()
#   attach() / subset()       -> explicit dplyr pipelines
#   All base R plots          -> ggplot2 (+patchwork for multi-panel)
#
# NOT replaced (no tidyverse equivalent):
#   glmx::hetglm()            -- heteroskedastic probit; retained as-is
#   separationplot::separationplot() -- retained; no ggplot2 equivalent
#
# NOTE: Run from the project root so data/ paths resolve correctly.
# NOTE: Column positions for MilitaryRegimes_CS_JPR.dta are dataset-specific
#       and follow the original script exactly.

rm(list = ls()); gc()
set.seed(123)

# ── Libraries ─────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(tidyverse)      # dplyr, ggplot2, tidyr, purrr, readr
  library(haven)          # read_dta()        replaces foreign
  library(broom)          # tidy(), glance(), augment()
  library(modelsummary)   # tables            replaces stargazer / xtable
  library(MASS)           # mvrnorm()
  library(sandwich)       # vcovCL(), vcovHC()
  library(lmtest)         # coeftest()
  library(pROC)           # roc(), ggroc()    replaces ROCR
  library(patchwork)      # multi-panel ggplot2 layout
  library(glmx)           # hetglm()          no tidyverse replacement
  library(separationplot) # Figure 3.6        no ggplot2 equivalent
  library(conflicted)
  conflict_prefer("select", "dplyr")
  conflict_prefer("filter", "dplyr")
  conflict_prefer("rename", "dplyr")
  conflict_prefer("lag", "dplyr")
})

# ── Data: Labor Force Participation (Long 1997) ───────────────────────────────
# haven::read_dta() replaces foreign::read.dta().
# haven returns haven_labelled columns; as.character(as_factor(.)) recovers labels.
lfp_raw <- read_dta(file.path("data", "ch3data", "binlfp2.dta"))

lfp <- lfp_raw |>
  set_names(c("LFP", "young_kids", "school_kids", "age",
              "college_woman", "college_man", "wage", "income")) |>
  mutate(
    # haven::read_dta() returns plain numeric 0/1 for this dataset.
    # (foreign::read.dta() returned factors with labels "inLF"/"NotInLF".)
    # 1 = in labour force (inLF), 0 = not in labour force (NotInLF).
    lfpbin        = as.integer(LFP),
    # 1 = College, 0 = NoCol — direct numeric encoding from Stata file.
    college_woman = as.integer(college_woman)
  )

# ── Table 3.1 ─────────────────────────────────────────────────────────────────
tbl3_1a <- tibble(
  gender   = c("M","M","M","F","F","F","M","M","M"),
  employed = c("yes","no","no","yes","no","no","no","no","yes"),
  voted    = c("no","yes","no","no","no","yes","yes","yes","yes")
)
cat("\n### Table 3.1 Part A ###\n"); print(tbl3_1a)

tbl3_1b <- tibble(
  `(Gender, Employed)` = c("(M, yes)", "(M, no)", "(F, yes)", "(F, no)"),
  `Class Size`         = c(2L, 4L, 1L, 2L),
  Voted                = c(1L, 3L, 0L, 1L)
)
cat("\n### Table 3.1 Part B ###\n"); print(tbl3_1b)

# ── Table 3.2 ─────────────────────────────────────────────────────────────────
tbl3_2 <- tibble(
  `Variable Name` = c("LFP","young_kids","school_kids","age",
                       "college_woman","college_man","wage","income"),
  Description = c(
    "1 if in paid labor force; else 0",
    "Number of children younger than 6",
    "Number of children ages 6 to 18",
    "Age in years",
    "1 if attended college; else 0",
    "1 if nonwife attended college; else 0",
    "Log of woman's estimated wage rate",
    "Family income, excluding woman's wages"
  )
)
cat("\n### Table 3.2 ###\n"); print(tbl3_2)

# ── Table 3.3 ─────────────────────────────────────────────────────────────────
# Cross-tab: LFP by young children count (capped at 3, matching original).
# dplyr/tidyr pipeline replaces with(lfp, table(...)).
yk_tbl <- lfp |>
  mutate(Kids = pmin(young_kids, 3L)) |>
  count(LFP = lfpbin, Kids) |>
  pivot_wider(names_from = Kids, values_from = n, values_fill = 0L)

yk_no  <- yk_tbl |> filter(LFP == 0) |> select(-LFP)
yk_yes <- yk_tbl |> filter(LFP == 1) |> select(-LFP)
tbl3_3 <- bind_rows(
  mutate(yk_no,          label = "No"),
  mutate(yk_yes,         label = "Yes"),
  mutate(yk_yes / yk_no, label = "Odds")
) |>
  tibble::column_to_rownames("label")

cat("\n### Table 3.3: LFP by Young Children ###\n")
print(round(tbl3_3, 3))

# ── Table 3.4: Linear Probability Model ───────────────────────────────────────
# Original had a syntax error here (*** instead of ###); fixed below.
linprob_fit <- lm(
  lfpbin ~ young_kids + school_kids + age + college_woman + wage,
  data = lfp
)
cat("\n### Table 3.4: Linear Probability Model ###\n")
modelsummary(linprob_fit, stars = FALSE,
             gof_omit  = "IC|Log|F|RMSE",
             title     = "Table 3.4: Linear Probability Model")

# ── Figure 3.1: LPM Diagnostics ───────────────────────────────────────────────
# Original had a syntax error here (*** instead of ###); fixed below.
# patchwork replaces par(mfrow=c(1,3)); augment() replaces manual residual work.
lpm_aug <- augment(linprob_fit)

p_avp <- ggplot(lpm_aug, aes(x = .fitted, y = lfpbin)) +
  geom_point(alpha = 0.35, size = 1.2) +
  geom_smooth(method = "lm", se = FALSE, linewidth = 0.9, colour = "black") +
  scale_y_continuous(breaks = c(0, 1), labels = c("No", "Yes")) +
  labs(x = expression(hat(y)), y = "LFP", title = "Actual vs Predicted") +
  theme_classic()

p_resfit <- ggplot(lpm_aug, aes(x = .fitted, y = .resid)) +
  geom_point(alpha = 0.35, size = 1.2) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_smooth(method = "loess", se = FALSE, linewidth = 0.7, colour = "grey40") +
  labs(x = "Fitted values", y = "Residuals", title = "Residuals vs Fitted") +
  theme_classic()

p_qq <- ggplot(lpm_aug, aes(sample = .resid)) +
  stat_qq(size = 1.2, alpha = 0.4) +
  stat_qq_line(linewidth = 0.8) +
  labs(title = "Normal Q-Q") +
  theme_classic()

fig3_1 <- p_avp | p_resfit | p_qq
print(fig3_1)
ggsave(file.path("output", "fig3_1_r.pdf"), plot = fig3_1, width = 12, height = 4)

# ── Figure 3.2: Inverse Logit Curve ───────────────────────────────────────────
fig3_2 <- tibble(x = seq(-5, 5, by = 0.1), p = plogis(x)) |>
  ggplot(aes(x, p)) +
  geom_line(linewidth = 1) +
  geom_segment(aes(x = 0,  xend = 0,  y = 0,   yend = 0.5),
               linetype = "dotted", colour = "slateblue2") +
  geom_segment(aes(x = 0,  xend = -6, y = 0.5, yend = 0.5),
               linetype = "dotted", colour = "slateblue2") +
  annotate("text", x = 0.5, y = 0.52, label = "slope = 1/4",
           colour = "slateblue4", angle = 55, size = 3) +
  labs(x = expression(x[i]^T * beta),
       y = expression(logit^{-1}*(x[i]^T * beta))) +
  theme_classic()
print(fig3_2)
ggsave(file.path("output", "fig3_2_r.pdf"), plot = fig3_2, width = 5, height = 4)

# ── Code Example 3.2: Logit via glm() ─────────────────────────────────────────
fit_glm <- glm(
  lfpbin ~ young_kids + school_kids + age + college_woman + wage,
  family = binomial(link = "logit"),
  data   = lfp
)
summary(fit_glm)

# ── Table 3.5: Manual MLE ─────────────────────────────────────────────────────
# Replicates the hand-rolled BFGS optimizer from the original.
# plogis() replaces arm::inv.logit() throughout.
binreg <- function(X, y, method = "BFGS") {
  X <- cbind(1, X)
  negLL <- function(b, X, y) {
    p <- as.vector(plogis(X %*% b))
    -sum(y * log(p) + (1 - y) * log(1 - p))
  }
  gradient <- function(b, X, y) {
    p <- as.vector(plogis(X %*% b))
    -apply((y - p) * X, 2, sum)
  }
  res <- optim(rep(0, ncol(X)), negLL, gr = gradient,
               hessian = TRUE, method = method, X = X, y = y)
  list(
    coefficients = res$par,
    var          = solve(res$hessian),
    deviance     = 2 * res$value,
    converged    = res$convergence == 0
  )
}

# model.matrix() approach: explicit, no dependency on model object internals
X_mat <- model.matrix(
  ~ young_kids + school_kids + age + college_woman + wage, data = lfp
)[, -1]   # drop intercept; binreg() prepends its own
y_vec <- lfp$lfpbin

mlebin_fit <- binreg(X_mat, y_vec)
cat("\n### Table 3.5: Manual MLE coefficients (rounded to 2 dp) ###\n")
print(round(mlebin_fit$coefficients, 2))

modelsummary(fit_glm, stars = FALSE,
             title = "Table 3.5: Logit — Labour Force Participation")

# ── Table 3.6: Not included in original script; skipped ──────────────────────

# ── Table 3.7: Variance-Covariance Matrix ─────────────────────────────────────
cat("\n### Table 3.7: VCV Matrix from glm() ###\n")
print(round(vcov(fit_glm), 4))

# ── Table 3.8: Coburn Amendment Replication ───────────────────────────────────
repl_df <- read_dta(file.path("data", "ch3data", "coburn.dta"))

simple_logit_fit <- glm(
  voteno ~ democrat,
  family = binomial(link = "logit"),
  data   = repl_df
)

# Explicit formula replaces update(simple_logit_fit, .~. + ...)
repl_logit_fit <- glm(
  voteno ~ democrat + female + poliscimajor +
           top20phd + top50phd + phdprograms + advancedpercent +
           petitioners + nsfgrants + yearstoelection + hhsera + seniority,
  family = binomial(link = "logit"),
  data   = repl_df
)

cov_labels <- c(
  democrat        = "Democrat",
  female          = "Gender (Female)",
  poliscimajor    = "Poli Sci Major",
  top20phd        = "Top 20 PhD Programs",
  top50phd        = "Top 50 PhD Programs",
  phdprograms     = "Total PhD Programs",
  advancedpercent = "% Advanced Degrees",
  petitioners     = "Amendment Petitioners",
  nsfgrants       = "NSF Grants 2008",
  yearstoelection = "Years to Election",
  hhsera          = "Labor HHS Subcommittee",
  seniority       = "Seniority"
)

modelsummary(
  list("Party Only" = simple_logit_fit, "Full Model" = repl_logit_fit),
  coef_rename  = cov_labels,
  stars        = FALSE,
  title        = "Table 3.8: Replication of Uscinski & Klofstad (2010)",
  gof_omit     = "IC|RMSE"
)

# ── Figure 3.3: Predicted Probabilities — Wages, Children, LFP ────────────────
# Uses MASS::mvrnorm() to draw from coefficient posterior (unchanged).
# plogis() replaces arm::inv.logit().
# geom_ribbon() + geom_line() replace polygon() + lines().
wage_range <- seq(min(lfp$wage), max(lfp$wage), by = 0.1)

# Build covariate matrices: fix everything at median, vary wage across columns
make_X <- function(young_kids_val) {
  X <- matrix(
    c(1, young_kids_val, median(lfp$school_kids),
      median(lfp$age), 0, median(lfp$wage)),
    nrow = 6, ncol = length(wage_range)
  )
  X[6, ] <- wage_range   # wage varies across columns
  X
}
X_lo <- make_X(0)   # no young children
X_hi <- make_X(1)   # one young child

B_tilde <- mvrnorm(1000, coef(fit_glm), vcov(fit_glm))

sim_q <- function(B, X) {
  apply(plogis(B %*% X), 2, quantile, probs = c(0.025, 0.5, 0.975))
}
q_lo <- sim_q(B_tilde, X_lo)
q_hi <- sim_q(B_tilde, X_hi)

sim_df <- bind_rows(
  tibble(wage = wage_range, lo = q_lo[1,], med = q_lo[2,], hi = q_lo[3,],
         group = "No Young Children"),
  tibble(wage = wage_range, lo = q_hi[1,], med = q_hi[2,], hi = q_hi[3,],
         group = "One Young Child")
)

fig3_3 <- ggplot(sim_df, aes(x = wage, y = med, group = group)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.2, fill = "grey40") +
  geom_line(aes(linetype = group), linewidth = 1) +
  ylim(0, 0.9) +
  scale_linetype_manual(values = c("No Young Children" = "solid",
                                   "One Young Child"   = "dotted")) +
  labs(x     = "Wage index",
       y     = "Predicted Probability of LFP",
       title = "Figure 3.3: Wages, Children, and LFP",
       linetype = NULL) +
  theme_classic() +
  theme(legend.position = c(0.2, 0.85))
print(fig3_3)
ggsave(file.path("output", "fig3_3_r.pdf"), plot = fig3_3, width = 6, height = 5)

# ── Figure 3.4: Coefficient Plot ──────────────────────────────────────────────
# broom::tidy() + ggplot2 replaces arm::coefplot() (deprecated).
coef_df <- bind_rows(
  tidy(repl_logit_fit,   conf.int = TRUE) |> mutate(model = "Full Model"),
  tidy(simple_logit_fit, conf.int = TRUE) |> mutate(model = "Party Only")
) |>
  filter(term != "(Intercept)") |>
  mutate(term = unname(coalesce(cov_labels[term], term)))

fig3_4 <- ggplot(coef_df,
                 aes(x = estimate, xmin = conf.low, xmax = conf.high,
                     y = term, colour = model, shape = model)) +
  geom_pointrange(position = position_dodge(width = 0.45), linewidth = 0.7) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey40") +
  scale_colour_manual(values = c("Full Model" = "black", "Party Only" = "grey55")) +
  labs(x      = "Coefficient estimate (95% CI)",
       y      = NULL,
       title  = "Figure 3.4: Coburn Amendment — Logit Coefficients",
       colour = NULL, shape = NULL) +
  theme_classic() +
  theme(legend.position = "bottom")
print(fig3_4)
ggsave(file.path("output", "fig3_4_r.pdf"), plot = fig3_4, width = 7, height = 6)

# ── Table 3.9: Confusion Matrix and Brier Score ───────────────────────────────
# verification::brier() replaced by mean((pred - obs)^2) — identical formula.
predicted <- fitted(repl_logit_fit)
pred_simp <- fitted(simple_logit_fit)
actual    <- as.integer(repl_logit_fit$model$voteno)

brier_score <- function(obs, pred) mean((pred - obs)^2)

cat("\n### Table 3.9: Brier Scores ###\n")
cat(sprintf("  Full model:  %.4f\n", brier_score(actual, predicted)))
cat(sprintf("  Party-only:  %.4f\n", brier_score(actual, pred_simp)))

pred_class <- as.integer(predicted >= 0.5)
cat("\nConfusion matrix (threshold = 0.5):\n")
print(table(Predicted = pred_class, Observed = actual))

# ── Figure 3.5: ROC Curves — Coburn Models ────────────────────────────────────
# pROC::roc() + ggroc() replaces ROCR::prediction() / performance().
roc_full   <- roc(actual, predicted, quiet = TRUE)
roc_simple <- roc(actual, pred_simp,  quiet = TRUE)

fig3_5 <- ggroc(
  list(`Full Model` = roc_full, `Party Only` = roc_simple),
  linewidth = 1
) +
  geom_abline(slope = 1, intercept = 1, linetype = "dashed", colour = "grey50") +
  scale_colour_manual(
    values = c("Full Model" = "black", "Party Only" = "grey60")
  ) +
  labs(title  = "Figure 3.5: ROC Curves — Coburn Amendment Models",
       colour = NULL) +
  theme_classic()
print(fig3_5)
ggsave(file.path("output", "fig3_5_r.pdf"), plot = fig3_5, width = 5, height = 5)

# ── Figure 3.6: Separation Plots ──────────────────────────────────────────────
# separationplot has no ggplot2 equivalent; package retained as-is.
# pdf()/dev.off() used instead of ggsave() for this base-R graphic.
pdf(file.path("output", "fig3_6_r.pdf"), width = 8, height = 5)
par(mfrow = c(2, 1), mar = c(2, 2, 2, 1))
separationplot(pred_simp, actual, heading = "Party-only Model",
               height = 0.75, width = 3, lwd1 = 0.9, newplot = FALSE)
separationplot(predicted, actual, heading = "Full Model",
               height = 0.75, width = 3, lwd1 = 1, lwd2 = 1, newplot = FALSE)
par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))   # restore R defaults
dev.off()

# ── Table 3.10: Odds Ratios ───────────────────────────────────────────────────
# broom::tidy(exponentiate=TRUE) replaces manual exp(cbind(coef, confint)).
cat("\n### Table 3.10: Odds Ratios — Coburn Amendment ###\n")
or_df <- tidy(repl_logit_fit, conf.int = TRUE, exponentiate = TRUE) |>
  filter(term != "(Intercept)") |>
  mutate(term = unname(coalesce(cov_labels[term], term))) |>
  dplyr::select(term, OR = estimate, `CI low` = conf.low, `CI high` = conf.high)
print(or_df |> mutate(across(where(is.numeric), \(x) round(x, 3))))

modelsummary(repl_logit_fit, exponentiate = TRUE, stars = FALSE,
             title    = "Table 3.10: Odds Ratios — Coburn Amendment",
             gof_omit = "IC|RMSE")

# ── Wald Test (Table 3.10 supplement) ────────────────────────────────────────
# Original used aod::wald.test(b=coef(repl.logit.fit), Sigma=vcov(repl.logit.fit),
# Terms=c(1:10)). Replicated here without aod using a direct chi-squared statistic:
#   W = b' V^{-1} b  ~  chi^2(df),  where b and V are the first 10 elements.
{
  .b <- coef(repl_logit_fit)[1:10]
  .V <- vcov(repl_logit_fit)[1:10, 1:10]
  .W <- as.numeric(t(.b) %*% solve(.V) %*% .b)
  cat(sprintf("\n### Table 3.10: Wald Test (Terms 1–10) ###\n"))
  cat(sprintf("  Chi^2(%d) = %.3f,  p = %.4g\n",
              length(.b), .W, pchisq(.W, df = length(.b), lower.tail = FALSE)))
}

# ── Figure 3.7: Predicted Probabilities — Coburn ──────────────────────────────
# with() / within() / cbind() replaced by dplyr pipelines.
# predict.glm() argument is se.fit (not se); explicit here.
make_simdata <- function(dem_val) {
  repl_df |>
    summarise(
      female          = min(female),
      poliscimajor    = max(poliscimajor),
      top20phd        = mean(top20phd),
      top50phd        = mean(top50phd),
      phdprograms     = mean(phdprograms),
      advancedpercent = mean(advancedpercent),
      petitioners     = mean(petitioners),
      nsfgrants       = min(nsfgrants),
      hhsera          = max(hhsera),
      # NOTE: Original script used min(hhsera) here — likely a copy-paste error.
      # Reproducing for exact replication. Use min(seniority) for substantive work.
      seniority       = min(hhsera)
    ) |>
    crossing(democrat = dem_val, yearstoelection = c(1, 3, 5))
}

pred_with_ci <- function(newdat, model) {
  p <- predict(model, newdata = newdat, type = "link", se.fit = TRUE)
  newdat |>
    mutate(
      fit            = p$fit,
      se_fit         = p$se.fit,
      predicted_prob = plogis(fit),
      LL             = plogis(fit - 1.96 * se_fit),
      UL             = plogis(fit + 1.96 * se_fit)
    )
}

fig3_7_df <- bind_rows(
  pred_with_ci(make_simdata(1L), repl_logit_fit) |> mutate(party = "Democrats"),
  pred_with_ci(make_simdata(0L), repl_logit_fit) |> mutate(party = "Other")
) |>
  mutate(x = yearstoelection + if_else(party == "Other", 0.15, 0))

fig3_7 <- ggplot(fig3_7_df,
                 aes(x = x, y = predicted_prob, ymin = LL, ymax = UL,
                     colour = party, shape = party, group = party)) +
  geom_pointrange(linewidth = 0.9) +
  geom_line(linetype = "dashed") +
  scale_colour_manual(values = c("Democrats" = "grey45", "Other" = "black")) +
  scale_shape_manual(values  = c("Democrats" = 1,       "Other" = 16)) +
  ylim(0, 1.1) +
  labs(x      = "Years to Election",
       y      = "Predicted Probability of Nay Vote",
       title  = "Figure 3.7: Voting on the Coburn Amendment",
       colour = NULL, shape = NULL) +
  theme_classic() +
  theme(legend.position = c(0.85, 0.2))
print(fig3_7)
ggsave(file.path("output", "fig3_7_r.pdf"), plot = fig3_7, width = 5, height = 5)

# ── Figure 3.8: Binary Link Functions ─────────────────────────────────────────
# VGAM::cloglog(x, inverse=TRUE) replaced by inline 1 - exp(-exp(x)).
inv_cloglog <- function(x) 1 - exp(-exp(x))

fig3_8 <- tibble(x = seq(-5, 5, by = 0.1)) |>
  mutate(
    logit   = plogis(x),
    probit  = pnorm(x),
    cloglog = inv_cloglog(x)
  ) |>
  pivot_longer(-x, names_to = "link", values_to = "p") |>
  mutate(link = factor(link, levels = c("cloglog", "probit", "logit"))) |>
  ggplot(aes(x = x, y = p, colour = link, linetype = link, linewidth = link)) +
  geom_line() +
  scale_colour_manual(
    values = c(cloglog = "black", probit = "grey50", logit = "grey50")
  ) +
  scale_linetype_manual(
    values = c(cloglog = "solid", probit = "solid", logit = "dashed")
  ) +
  scale_linewidth_manual(
    values = c(cloglog = 1.2, probit = 0.8, logit = 0.8)
  ) +
  labs(x = expression(x[i]^T * beta), y = expression(theta),
       colour = "Link", linetype = "Link", linewidth = "Link") +
  theme_classic()
print(fig3_8)
ggsave(file.path("output", "fig3_8_r.pdf"), plot = fig3_8, width = 5, height = 4)

# ── Table 3.11: Cook & Savun (2016) Replication ───────────────────────────────

## Data preparation
mydata <- read_dta(file.path("data", "ch3data", "MilitaryRegimes_CS_JPR.dta"))

# dplyr::lag() inside group_by() replaces DataCombine::slide()
mydata <- mydata |>
  arrange(ccode, year) |>
  group_by(ccode) |>
  mutate(
    gdpLag = lag(ln_gdp, 1),
    popLag = lag(ln_pop, 1)
  ) |>
  ungroup()

# Column positions are dataset-specific; follow original script exactly.
# NOTE: if the Stata file has changed column order, update positions accordingly.
mydata_sel <- mydata |> filter(gwf_demo_plus == 1)
names(mydata_sel)[62] <- "spline1"
names(mydata_sel)[63] <- "spline2"
names(mydata_sel)[64] <- "spline3"

small_df <- mydata_sel[, c(1:5, 11, 32, 33, 36, 61:64, 97, 98)]
names(small_df)[6]  <- "onset"
names(small_df)[7]  <- "military"
names(small_df)[8]  <- "party"
names(small_df)[9]  <- "personal"
names(small_df)[10] <- "peaceyrs"
# Columns 97-98 are gdpLag and popLag added by lag() above

# Ensure small_df has ccode for clustering
small_df$ccode <- mydata_sel$ccode

# Drop rows with NAs in model variables so nrow(small_df) == nobs(model).
# (gdpLag/popLag are NA for the first year of each country.)
# This makes the cluster vector length unambiguous for vcovCL().
small_df <- small_df |>
  drop_na(onset, military, personal, party, gdpLag, popLag, peaceyrs)

## Model fits
cs_form <- onset ~ military + personal + party + gdpLag + popLag +
                   peaceyrs + spline1 + spline2 + spline3

model_logit   <- glm(cs_form, family = binomial("logit"),   data = small_df)
model_probit  <- glm(cs_form, family = binomial("probit"),  data = small_df)
model_cloglog <- glm(cs_form, family = binomial("cloglog"), data = small_df)
model_loglog  <- glm(
  I((onset - 1)^2) ~ military + personal + party + gdpLag + popLag +
                     peaceyrs + spline1 + spline2 + spline3,
  family = binomial("cloglog"), data = small_df
)
model_hprobit <- hetglm(
  onset ~ military + personal + party + gdpLag + popLag +
          peaceyrs + spline1 + spline2 + spline3 | popLag,
  family = binomial("probit"), data = small_df
)

## Clustered SEs: vcovCL() replaces the custom clust.se() function.
# vcovCL() implements the standard sandwich cluster estimator with the same
# G/(G-1) small-sample correction used in the original's clust.se().
# Pass ccode as a vector (not formula) to avoid model.frame scoping issues
# when called from inside modelsummary's call stack.
cs_vcov <- function(mod) vcovCL(mod, cluster = small_df$ccode)

# NOTE: hetglm has no modelsummary extractor; printed separately below.
cat("\n### Het. Probit (hetglm) — separate summary ###\n")
print(summary(model_hprobit))

modelsummary(
  list(
    Logit   = model_logit,
    Probit  = model_probit,
    CLogLog = model_cloglog,
    LogLog  = model_loglog
  ),
  vcov      = list(cs_vcov(model_logit), cs_vcov(model_probit),
                   cs_vcov(model_cloglog), cs_vcov(model_loglog)),
  coef_omit = "spline",
  stars     = FALSE,
  title     = "Table 3.11: Replication of Cook & Savun (2016), Table II",
  notes     = "Standard errors clustered by country."
)

# ── Figure 3.9: ROC Curves — CS Models ───────────────────────────────────────
actual_cs <- model_logit$y
actual_ll <- (actual_cs - 1)^2

roc_list <- list(
  `Het. Probit` = roc(actual_cs, fitted(model_hprobit), quiet = TRUE),
  Logit         = roc(actual_cs, fitted(model_logit),   quiet = TRUE),
  Probit        = roc(actual_cs, fitted(model_probit),  quiet = TRUE),
  CLogLog       = roc(actual_cs, fitted(model_cloglog), quiet = TRUE),
  LogLog        = roc(actual_ll, fitted(model_loglog),  quiet = TRUE)
)

fig3_9 <- ggroc(roc_list, linewidth = 0.9) +
  geom_abline(slope = 1, intercept = 1, linetype = "dotted", colour = "grey40") +
  labs(title  = "Figure 3.9: ROC Curves — Cook & Savun Models",
       colour = "Model") +
  theme_classic()
print(fig3_9)
ggsave(file.path("output", "fig3_9_r.pdf"), plot = fig3_9, width = 5, height = 5)

cat("\nChapter 3 (tidyverse) complete.\n")
