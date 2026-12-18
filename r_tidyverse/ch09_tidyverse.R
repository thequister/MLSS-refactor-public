# Chapter 9: Multinomial Logistic Regression — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of Chapter_9-13.R using the tidyverse ecosystem.
# Chapter 9 covers multinomial logistic regression (MNL), applied to vote
# choice in the 2013 Australian federal election.  Three outcome categories:
#   Labor, Coalition (Liberal + National), Other (Greens + informal + other)
#
# Models estimated:
#   (1) MNL: vc.simp ~ income2 + union + religion.simp + sex + age
#       — Labor as reference category
#   (2) Same model with Coalition as reference category
#   (3) Hausman-McFadden IIA test (by hand)
#   (4) Confusion matrix, one-vs-all ROC/AUC
#   (5) Stacked cumulative probability plot across age (Figure 9.4)
#   (6) Income gradient with simulation uncertainty (Figure 9.5)
#   (7) Figure 9.2: 3D probability simplex (plot3D)
#   (8) Figure 9.3: Ternary plot union vs non-union (ggtern)
#   (9) Table 9.5: Conditional and mixed MNL (mlogit/dfidx)
#  (10) Table 9.6: Rectangular data structure display
#  (11) Table 9.7: Long/grouped-response data structure display
#  (12) BIC comparison (conditional vs mixed MNL)
#  (13) Heteroskedastic MNL sandbox
#  (14) Nested MNL sandbox
#  (15) Random-coefficient MNL sandbox
#
# All sections implemented.
#
# Modernizations applied:
#   foreign::read.spss()     -> haven::read_sav()
#   base R subsetting        -> dplyr::select() / mutate() / filter()
#   ifelse() chains          -> case_when() / mutate()
#   income recode blocks     -> tibble lookup + left_join()
#   relevel(as.factor(...))  -> forcats::fct_relevel()
#   base R for-loop ROC      -> pROC::roc() + purrr::map_dfr()
#   base R graphics (pdf)    -> ggplot2 + ggsave()
#   stargazer/texreg         -> modelsummary()
#   ROCR package             -> pROC package (both widely used)
#   mlogit.data()            -> dfidx::dfidx()  (modern replacement)
#   compositions             -> ggtern  (ternary plots)
#
# Data:
#   aes_2013_01259-13_uvaV3nh.sav
#   Stored directly in data/ (no zip extraction needed)
#
# Run from the project root directory.

rm(list = ls()); gc()

# ── Libraries ──────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(MASS)          # mvrnorm() — loaded FIRST so tidyverse masks select()
  library(tidyverse)     # dplyr, ggplot2, readr, tidyr, purrr, forcats
  library(haven)         # read_sav()  replaces foreign::read.spss()
  library(nnet)          # multinom()
  library(pROC)          # roc(), auc()  replaces ROCR
  library(broom)         # tidy(), glance()
  library(modelsummary)  # regression tables
  library(plot3D)        # polygon3D, segments3D, text3D — Figure 9.2
  library(mlogit)        # conditional and mixed MNL — Tables 9.5-9.7 and sandboxes
  library(dfidx)         # modern replacement for mlogit.data() — creates indexed data
})

# ggtern is loaded locally just before Figure 9.3 to avoid interference with
# earlier ggplot2 figures (ggtern modifies ggplot2 internals on attach).

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")
# MASS::select() would mask dplyr::select(); loading MASS first lets tidyverse win.
select <- dplyr::select

set.seed(123)

# ── Data path ─────────────────────────────────────────────────────────────────
sav_path <- file.path("data", "aes_2013_01259-13_uvaV3nh.sav")
if (!file.exists(sav_path)) stop("Data file not found: ", sav_path)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Data preparation
# ══════════════════════════════════════════════════════════════════════════════
# The 2013 Australian Election Study (AES) asks respondents which party they
# voted for in the House of Representatives (b9reps).  We simplify to three
# categories: Labor, Coalition (Liberal + National), Other.
#
# Key covariates:
#   income2     — annual household income (AU$10k units), converted from
#                 labelled categories to numeric midpoints
#   union       — union membership (Yes / No)
#   religion.simp — simplified religion (Protestant, Catholic, None, Other)
#   sex         — Male / Female
#   age         — numeric age in years (converted from SPSS factor encoding)
#   contact.*   — binary indicators for being contacted by each party

# Read the SPSS file; haven preserves value labels as labelled vectors
oz13_raw <- haven::read_sav(sav_path)

# Select and rename the 11 analysis variables
myoz <- oz13_raw |>
  select(
    votechoice = b9reps,
    union      = g6,
    sex        = h1,
    age        = age,
    income     = h15,
    religion   = h6,
    lib.contact    = a9p2,
    labor.contact  = a9p3,
    nat.contact    = a9p4,
    green.contact  = a9p5,
    other.contact  = a9p6
  ) |>
  # Convert haven labelled vectors to character/numeric for downstream processing
  mutate(across(c(votechoice, union, sex, religion, income),
                ~ as.character(as_factor(.x)))) |>
  mutate(age = as.numeric(as.character(age)))

# ── Contact variables ──────────────────────────────────────────────────────────
# Each a9p* variable is a "check-all-that-apply" item: respondents check a box
# if they were contacted by a given party.  NA means not contacted.
# We dichotomize: 1 = contacted, 0 = not contacted.
# We then combine: contact.Coalition = (Liberal OR National contact).
#                  contact.Other     = (Green OR Other contact).

myoz <- myoz |>
  mutate(
    lib.contact   = if_else(is.na(as.numeric(lib.contact)),   0, 1),
    labor.contact = if_else(is.na(as.numeric(labor.contact)), 0, 1),
    nat.contact   = if_else(is.na(as.numeric(nat.contact)),   0, 1),
    green.contact = if_else(is.na(as.numeric(green.contact)), 0, 1),
    other.contact = if_else(is.na(as.numeric(other.contact)), 0, 1)
  ) |>
  mutate(
    contact.Coalition = if_else(nat.contact + lib.contact > 0, 1, 0),
    contact.Other     = if_else(other.contact + green.contact > 0, 1, 0)
  ) |>
  rename(contact.Labor = labor.contact) |>
  select(-lib.contact, -nat.contact, -green.contact, -other.contact)

# ── Income: recode labelled categories to numeric midpoints ────────────────────
# Income is recorded as ordered categories.  We assign midpoint values
# (in AU$ '000s, then divide by 10 to work in AU$10k units).

income_lookup <- tribble(
  ~income_label,                         ~income2,
  "Less than $10,000 per year",            5000,
  "$10,001 to $15,000 per year",          12500,
  "$15,001 to $20,000 per year",          17500,
  "$20,001 to $25,000 per year",          22500,
  "$25,001 to $30,000 per year",          27500,
  "$30,001 to $35,000 per year",          32500,
  "$35,001 to $40,000 per year",          37500,
  "$40,001 to $45,000 per year",          42500,
  "$45,001 to $50,000 per year",          47500,
  "$50,001 to $60,000 per year",          55000,
  "$60,001 to $70,000 per year",          65000,
  "$70,001 to $80,000 per year",          75000,
  "$80,001 to $90,000 per year",          85000,
  "$90,001 to $100,000 per year",         95000,
  "$100,001 to $110,000 per year",       105000,
  "$110,001 to $120,000 per year",       115000,
  "$120,001 to $130,000 per year",       125000,
  "$130,001 to $140,000 per year",       135000,
  "$140,001 to $150,000 per year",       145000,
  "$150,001 to $160,000 per year",       155000,
  "$160,001 to $180,000 per year",       170000,
  "More than $180,000 per year",         200000
)

myoz <- myoz |>
  left_join(income_lookup, by = c("income" = "income_label")) |>
  mutate(income2 = income2 / 10000)   # rescale to AU$10k units

# ── Vote choice: simplify to 3-category outcome ────────────────────────────────
# Labor       = Labor Party (ALP)
# Coalition   = Liberal Party + National (Country) Party
# Other       = Greens + Other + Informal/Did not vote
# NA          = voted but response is missing

myoz <- myoz |>
  mutate(
    vc.simp = case_when(
      votechoice == "Labor Party (ALP)"        ~ "Labor",
      votechoice == "Liberal Party"            ~ "Coalition",
      votechoice == "National (Country) Party" ~ "Coalition",
      is.na(votechoice)                        ~ NA_character_,
      TRUE                                     ~ "Other"
    ),
    # vc.simp with Labor as reference category
    vc.simp   = fct_relevel(factor(vc.simp),   "Labor"),
    # vc.simp.c with Coalition as reference category (for Table 9.1 second column)
    vc.simp.c = fct_relevel(factor(vc.simp), "Coalition")
  )

# ── Religion: simplify to 4 categories ────────────────────────────────────────
myoz <- myoz |>
  mutate(
    religion.simp = case_when(
      religion == "Roman Catholic"           ~ "Catholic",
      religion == "No religion"              ~ "None",
      religion %in% c("Other (please specify)", "Orthodox Church") ~ "Other",
      TRUE                                   ~ "Protestant"
    ),
    religion.simp = fct_relevel(factor(religion.simp), "Protestant"),
    # union and sex as factors with reference levels
    union = fct_relevel(factor(union), "No"),
    sex   = factor(sex)
    # NOTE: factor(sex) uses alphabetical ordering: "Female" < "Male",
    # so "Female" is the reference level and the model dummy is sexMale
    # (sexMale = 1 for Male, sexMale = 0 for Female).
    # This differs from the original script where "Male" was the reference
    # (under foreign::read.spss SPSS factor encoding).
  )

# ── Drop incomplete cases ──────────────────────────────────────────────────────
myoz <- myoz |> drop_na()

n_obs <- nrow(myoz)
cat(sprintf("Analysis sample after listwise deletion: N = %d\n", n_obs))
cat(sprintf("Vote choice distribution:\n"))
print(table(myoz$vc.simp))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Multinomial logit — Table 9.1
# ══════════════════════════════════════════════════════════════════════════════
# The MNL model uses the log-odds of each non-reference category relative to
# the reference.  With J=3 categories and Labor as reference:
#   log(Pr(Coalition)/Pr(Labor)) = X beta_Coal
#   log(Pr(Other)/Pr(Labor))     = X beta_Other
#
# Parameters are estimated by maximizing the multinomial log-likelihood.

# Model with Labor as reference
mnl_fit <- multinom(
  vc.simp ~ income2 + union + religion.simp + sex + age,
  Hess   = TRUE,
  model  = TRUE,
  data   = myoz,
  maxit  = 200,
  trace  = FALSE
)

# Model with Coalition as reference (same MLEs, different parameterisation)
mnl_fit_c <- multinom(
  vc.simp.c ~ income2 + union + religion.simp + sex + age,
  Hess   = TRUE,
  model  = TRUE,
  data   = myoz,
  maxit  = 200,
  trace  = FALSE
)

cat("\n### Table 9.1: Multinomial logit on vote choice (Labor reference) ###\n")
modelsummary(
  list("Labor ref" = mnl_fit, "Coalition ref" = mnl_fit_c),
  shape    = term + response ~ model,
  stars    = FALSE,
  digits   = 4,
  gof_omit = "IC|RMSE|F",
  title    = "Table 9.1: MNL vote choice — 2013 Australian Election"
)

mnl_loglik <- as.numeric(logLik(mnl_fit))
cat(sprintf("\nLog-likelihood: %.4f\n", mnl_loglik))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Wald test for combining categories (Code Example 9.1)
# ══════════════════════════════════════════════════════════════════════════════
# H0: all slope coefficients are identical across Coalition and Other equations.
# This tests whether Coalition and Other can be merged into a single category
# without loss of fit.
#
# Wald statistic: W = (A*beta)' [A*V*A']^{-1} (A*beta)  ~ chi^2(df=nrow(A))
# where beta = vec(B') stacks both equation coefficient vectors,
# and A specifies the linear constraints (coefficient i in eq 1 = coef i in eq 2).

wald_beta   <- as.vector(t(coef(mnl_fit)))   # vectorize row-by-row

# Constraint matrix: 7 coefficient pairs (income through age),
# each row says coef_j(Coalition) = coef_j(Other) => coef_j(Coal) - coef_j(Other) = 0
# With 8 params per equation (intercept + 7 covariates), the coef positions are:
#   Coalition: positions 1..8,  Other: positions 9..16
# Skip intercepts (position 1 and 9); test positions 2..8 vs 10..16
wald_A <- rbind(
  c(0,1,0,0,0,0,0,0,0,-1,0,0,0,0,0,0),  # income2
  c(0,0,1,0,0,0,0,0,0, 0,-1,0,0,0,0,0),  # unionYes
  c(0,0,0,1,0,0,0,0,0, 0, 0,-1,0,0,0,0),  # Catholic
  c(0,0,0,0,1,0,0,0,0, 0, 0, 0,-1,0,0,0),  # None
  c(0,0,0,0,0,1,0,0,0, 0, 0, 0, 0,-1,0,0),  # Other religion
  c(0,0,0,0,0,0,1,0,0, 0, 0, 0, 0, 0,-1,0),  # sexMale
  c(0,0,0,0,0,0,0,1,0, 0, 0, 0, 0, 0, 0,-1)   # age
)

wald_vcov     <- vcov(mnl_fit)
wald_Abeta    <- wald_A %*% wald_beta
wald_sandwich <- wald_A %*% wald_vcov %*% t(wald_A)
wald_stat     <- as.numeric(t(wald_Abeta) %*% solve(wald_sandwich, wald_Abeta))
wald_df       <- nrow(wald_A)
wald_pvalue   <- pchisq(wald_stat, df = wald_df, lower.tail = FALSE)

cat(sprintf("\nWald test (combining Coalition and Other): W = %.4f, df = %d, p = %.4e\n",
            wald_stat, wald_df, wald_pvalue))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Hausman-McFadden IIA test (by hand)
# ══════════════════════════════════════════════════════════════════════════════
# The independence of irrelevant alternatives (IIA) assumption requires that
# the odds ratio for any two alternatives is independent of the remaining
# alternatives.  HM test: re-estimate the model on a subset that drops one
# alternative; if IIA holds, coefficients should not change significantly.
#
# Here we drop "Other" and compare the Coalition equation to the full model.
# HM statistic: chi^2 = (b_r - b_f)' [V_r - V_f_sub]^{-1} (b_r - b_f)

myoz_hm <- myoz |> filter(vc.simp %in% c("Labor", "Coalition")) |>
  mutate(vc.simp = droplevels(vc.simp))

mnl_fit_r <- multinom(
  vc.simp ~ income2 + union + religion.simp + sex + age,
  Hess  = TRUE, model = TRUE,
  data  = myoz_hm, maxit = 200, trace = FALSE
)

# Coefficient difference: restricted model minus full model (Coalition row)
hm_coef_diff <- coef(mnl_fit_r) - coef(mnl_fit)[1, ]

# Variance difference: V_restricted minus V_full (removing Other rows/cols)
other_idx  <- grep("Other:", rownames(vcov(mnl_fit)))
vcov_full_sub <- vcov(mnl_fit)[-other_idx, -other_idx]
hm_vcov_diff  <- vcov(mnl_fit_r) - vcov_full_sub

hm_stat    <- as.numeric(hm_coef_diff %*% solve(hm_vcov_diff, hm_coef_diff))
hm_df      <- nrow(vcov(mnl_fit_r))
hm_pvalue  <- pchisq(hm_stat, df = hm_df, lower.tail = FALSE)

cat(sprintf("\nHausman-McFadden IIA test (dropping Other): chi^2 = %.4f, df = %d, p = %.4f\n",
            hm_stat, hm_df, hm_pvalue))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Confusion matrix and classification accuracy (Code Example 9.2)
# ══════════════════════════════════════════════════════════════════════════════
# Predicted vote choice = argmax predicted probability over the three categories.
# Confusion matrix cross-tabulates actual versus predicted categories.
# One-vs-all ROC curves assess the model's discriminatory ability for each class.

pred_class <- predict(mnl_fit)                          # argmax predictions
actual_vc  <- mnl_fit$model[, 1]                        # actual vc.simp

conf_mat   <- table(actual_vc, pred_class,
                    dnn = list("actual", "predicted"))   # confusion matrix

cat("\n### Table 9.2/9.3: Confusion matrix ###\n")
print(conf_mat)

overall_accuracy <- sum(diag(conf_mat)) / sum(conf_mat)
cat(sprintf("\nOverall accuracy: %.4f\n", overall_accuracy))

# One-vs-all binary breakdown
ova_list <- map(seq_len(ncol(conf_mat)), function(i) {
  tp <- conf_mat[i, i]
  fn <- rowSums(conf_mat)[i] - tp
  fp <- colSums(conf_mat)[i] - tp
  tn <- sum(conf_mat) - rowSums(conf_mat)[i] - colSums(conf_mat)[i] + tp
  matrix(c(tp, fn, fp, tn), nrow = 2, byrow = TRUE,
         dimnames = list(
           c(paste("actual", colnames(conf_mat)[i]),
             paste("actual non", colnames(conf_mat)[i])),
           c(paste("predicted", colnames(conf_mat)[i]),
             paste("predicted non", colnames(conf_mat)[i]))
         ))
})
names(ova_list) <- colnames(conf_mat)

# Per-class error rates
per_class_errors <- map_dbl(ova_list, function(m) 1 - sum(diag(m)) / sum(m))
cat("\nPer-class error rates:\n")
print(round(per_class_errors, 4))

# Mean per-class error
smat      <- Reduce("+", ova_list)
mean_pce  <- 1 - sum(diag(smat)) / sum(smat)
cat(sprintf("Mean per-class error: %.4f\n", mean_pce))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: ROC curves (Figure 9.1)
# ══════════════════════════════════════════════════════════════════════════════
# For each vote-choice category, compute the one-vs-all ROC curve from the
# fitted multinomial probabilities.  AUC summarises overall discrimination.

fitted_probs <- fitted(mnl_fit)           # N × 3 matrix of fitted probabilities
outcome_lvls <- levels(actual_vc)         # "Labor", "Coalition", "Other"

# Collect ROC data for ggplot2
roc_df <- map_dfr(seq_along(outcome_lvls), function(i) {
  lev    <- outcome_lvls[i]
  y_bin  <- as.numeric(actual_vc == lev)
  roc_i  <- pROC::roc(y_bin, fitted_probs[, i], quiet = TRUE, direction = "<")
  auc_i  <- round(as.numeric(pROC::auc(roc_i)), 3)
  tibble(
    fpr      = 1 - roc_i$specificities,
    tpr      = roc_i$sensitivities,
    category = paste0(lev, "\nAUC = ", auc_i)
  )
})


fig9_1 <- ggplot(roc_df, aes(x = fpr, y = tpr)) +
  geom_line(linewidth = 0.9) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "grey60") +
  facet_wrap(~ category, nrow = 2) +
  labs(
    x     = "False positive rate",
    y     = "True positive rate",
    title = "Figure 9.1: One-vs-all ROC curves — 2013 Australian vote choice"
  ) +
  theme_classic(base_size = 10) +
  theme(strip.background = element_blank(),
        strip.text       = element_text(size = 9))

print(fig9_1)
ggsave(file.path("output", "fig9_1_r.pdf"), plot = fig9_1, width = 7, height = 5)
cat("Saved output/fig9_1_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Figure 9.2 — 3D probability simplex (plot3D)
# ══════════════════════════════════════════════════════════════════════════════
# The probability simplex for three categories is a triangle in 3D where each
# vertex represents probability = 1 for one category and 0 for the others.
# This illustrates the geometric constraint that probabilities sum to 1.
# plot3D uses base R graphics; there is no ggplot2 equivalent for 3D polygons.

pdf(file.path("output", "fig9_2_r.pdf"))
polygon3D(c(0, 1, 0), c(1, 0, 0), c(0, 0, 1),
          theta = 50, phi = 20, bty = "n", alpha = 0.5)
segments3D(0, 0, 0, 0, 0, 1.05, add = TRUE)
segments3D(0, 0, 0, 0, 1.05, 0, add = TRUE)
segments3D(0, 0, 0, 1.05, 0, 0, add = TRUE)
text3D(x = c(-.05, .05, .95, -.10),
       y = c(-.05,  1, -0.02, -.02),
       z = c(-0.05, -0.05, -.05, 1),
       labels = c(0, 1, 1, 1), pch = 2, add = TRUE)
dev.off()
cat("Saved output/fig9_2_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: Stacked cumulative probability plot across age (Figure 9.4)
# ══════════════════════════════════════════════════════════════════════════════
# Fix all covariates at modal/median values; vary age from 20 to 70.
# Each band shows the cumulative probability of voting for a given category.
# This is the "stacked area" (OzStacked) figure from the original.

age_seq   <- 20:70
med_inc   <- median(myoz$income2)
med_age   <- median(myoz$age)

# Prediction data frame: modal/median covariate values
X_age <- tibble(
  income2      = med_inc,
  union        = factor("No",         levels = levels(myoz$union)),
  religion.simp = factor("Protestant", levels = levels(myoz$religion.simp)),
  sex          = factor("Male",       levels = levels(myoz$sex)),
  age          = age_seq
)

pp_age <- predict(mnl_fit, newdata = X_age, type = "probs")   # N_age × 3 matrix

# Compute cumulative probabilities for stacked chart
# Column order from model: Labor, Coalition, Other
cumP_age <- t(apply(pp_age, 1, cumsum))

stacked_df <- as_tibble(cumP_age, .name_repair = ~ c("Labor", "Coalition", "Other")) |>
  mutate(age = age_seq) |>
  pivot_longer(-age, names_to = "category", values_to = "cum_prob") |>
  mutate(category = factor(category, levels = c("Labor", "Coalition", "Other")))

fig9_4 <- ggplot(stacked_df, aes(x = age, y = cum_prob,
                                   linetype = category, group = category)) +
  geom_line(linewidth = 0.9) +
  annotate("text", x = 45, y = 0.18, label = "Labor",     size = 3.5) +
  annotate("text", x = 45, y = 0.60, label = "Coalition", size = 3.5) +
  annotate("text", x = 45, y = 0.95, label = "Other",     size = 3.5) +
  scale_y_continuous(limits = c(0, 1)) +
  scale_x_continuous(limits = c(20, 70)) +
  scale_linetype_manual(values = c("Labor" = "solid",
                                   "Coalition" = "dashed",
                                   "Other" = "dotted")) +
  labs(
    x        = "Age",
    y        = "Cumulative predicted probability",
    title    = "Figure 9.4: Stacked vote-choice predictions by age",
    subtitle = "Modal covariates: income at median, No union, Protestant, Male",
    linetype = NULL
  ) +
  theme_classic() +
  theme(legend.position = "none")

print(fig9_4)
ggsave(file.path("output", "fig9_4_r.pdf"), plot = fig9_4, width = 6, height = 4)
cat("Saved output/fig9_4_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: Income gradient with simulation uncertainty (Figure 9.5)
# ══════════════════════════════════════════════════════════════════════════════
# Simulate uncertainty about predicted probabilities by drawing from the
# multivariate normal approximation to the posterior of the MNL coefficients.
# Fix gender = Female, union = No, Protestant; vary income over the 20th-80th
# percentile range; hold age at median for female respondents.
#
# For each draw of B, compute predicted probabilities and collect quantiles.
# This replicates Code Example 9.3 and Figure 9.5 from the book.

# Draw 1000 coefficient vectors from MVN approximation to sampling distribution
k_coef <- ncol(coef(mnl_fit))     # number of parameters per equation

B_draws <- MASS::mvrnorm(
  1000,
  mu    = c(coef(mnl_fit)[1, ], coef(mnl_fit)[2, ]),
  Sigma = vcov(mnl_fit)
)
# B_draws: 1000 × 2k, rows 1..k = Coalition, rows (k+1)..(2k) = Other

# ── Union effect (Code Example 9.3) ───────────────────────────────────────────
# Compare union member to non-member at median income (among union members)
#  and median age (among union members).
# Book (p.141): scenario is "a male, Protestant with income and age equal the
#   median among union members."
# Covariate vector: [intercept, income2, unionYes, Catholic, None, OtherRel, sexMale, age]
# sex   = "Female" is the reference level (alphabetical ordering of factor(sex));
#   the model dummy is sexMale: sexMale=1 means Male, sexMale=0 means Female.
med_inc_union  <- median(myoz$income2[myoz$union == "Yes"])
med_age_union  <- median(myoz$age[myoz$union == "Yes"])

X_union    <- c(1, med_inc_union, 1, 0, 0, 0, 1, med_age_union)  # union member, Male
X_nounion  <- c(1, med_inc_union, 0, 0, 0, 0, 1, med_age_union)  # non-member, Male

denom_u  <- 1 + exp(B_draws[, 1:k_coef] %*% X_union) +
                exp(B_draws[, (k_coef+1):(2*k_coef)] %*% X_union)
denom_nu <- 1 + exp(B_draws[, 1:k_coef] %*% X_nounion) +
                exp(B_draws[, (k_coef+1):(2*k_coef)] %*% X_nounion)

pp_coal_u   <- exp(B_draws[, 1:k_coef] %*% X_union)    / denom_u
pp_other_u  <- exp(B_draws[, (k_coef+1):(2*k_coef)] %*% X_union)  / denom_u
pp_coal_nu  <- exp(B_draws[, 1:k_coef] %*% X_nounion)  / denom_nu
pp_other_nu <- exp(B_draws[, (k_coef+1):(2*k_coef)] %*% X_nounion) / denom_nu

union_pp_mat    <- cbind(pp_coal_u,  pp_other_u,  1 - pp_coal_u  - pp_other_u)
nounion_pp_mat  <- cbind(pp_coal_nu, pp_other_nu, 1 - pp_coal_nu - pp_other_nu)
colnames(union_pp_mat) <- colnames(nounion_pp_mat) <- c("Coalition", "Other", "Labor")

cat("\nUnion member predicted probabilities (median):\n")
cat(sprintf("  Coalition: %.4f  Other: %.4f  Labor: %.4f\n",
            median(union_pp_mat[, 1]),
            median(union_pp_mat[, 2]),
            median(union_pp_mat[, 3])))
cat("Non-union member predicted probabilities (median):\n")
cat(sprintf("  Coalition: %.4f  Other: %.4f  Labor: %.4f\n",
            median(nounion_pp_mat[, 1]),
            median(nounion_pp_mat[, 2]),
            median(nounion_pp_mat[, 3])))

# ── Income gradient (Figure 9.5) ──────────────────────────────────────────────
# Scenario: Female, no union, Protestant, median female age; income varies
# from 20th to 80th percentile of the income distribution.
income_seq  <- seq(quantile(myoz$income2, 0.20),
                   quantile(myoz$income2, 0.80), by = 0.5)

med_age_f   <- median(myoz$age[myoz$sex == "Female"])

# Build predictor matrix: [intercept, income, union=0, Catholic=0, None=0, OtherRel=0, sexMale=0, age]
# sexMale = 0 corresponds to Female (Female is the reference level under factor(sex)).
X_inc_mat <- cbind(1, income_seq, 0, 0, 0, 0, 0, med_age_f)

# Predicted probabilities for each draw × income value
denom_inc   <- 1 + exp(B_draws[, 1:k_coef] %*% t(X_inc_mat)) +
                   exp(B_draws[, (k_coef+1):(2*k_coef)] %*% t(X_inc_mat))
pp_coal_inc  <- exp(B_draws[, 1:k_coef] %*% t(X_inc_mat)) / denom_inc
pp_other_inc <- exp(B_draws[, (k_coef+1):(2*k_coef)] %*% t(X_inc_mat)) / denom_inc
pp_labor_inc <- 1 - pp_coal_inc - pp_other_inc

# Quantiles across simulation draws for each income value
other_pp  <- apply(pp_other_inc,  2, quantile, probs = c(0.025, 0.50, 0.975))
coal_pp   <- apply(pp_coal_inc,   2, quantile, probs = c(0.025, 0.50, 0.975))
labor_pp  <- apply(pp_labor_inc,  2, quantile, probs = c(0.025, 0.50, 0.975))

income_au <- income_seq * 10   # convert back to AU$1k for x-axis labelling

# Assemble data frame for ggplot2
make_ribbon_df <- function(pp_mat, income_x, label) {
  tibble(
    income = income_x,
    lo     = pp_mat[1, ],
    mid    = pp_mat[2, ],
    hi     = pp_mat[3, ],
    party  = label
  )
}

inc_df <- bind_rows(
  make_ribbon_df(labor_pp, income_au, "Labor"),
  make_ribbon_df(coal_pp,  income_au, "Coalition"),
  make_ribbon_df(other_pp, income_au, "Other")
) |>
  mutate(party = factor(party, levels = c("Labor", "Coalition", "Other")))

fig9_5 <- ggplot(inc_df, aes(x = income, colour = party, fill = party)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.2, colour = NA) +
  geom_line(aes(y = mid, linetype = party), linewidth = 1.0) +
  scale_colour_manual(values = c("Labor" = "black",
                                 "Coalition" = "grey30",
                                 "Other" = "grey60")) +
  scale_fill_manual(values   = c("Labor" = "grey80",
                                 "Coalition" = "grey80",
                                 "Other" = "grey80")) +
  scale_linetype_manual(values = c("Labor" = "dotted",
                                   "Coalition" = "solid",
                                   "Other" = "dashed")) +
  # Line labels: the original script reuses `labs <- c("Labor", "Coalition", "Other")`
  # from Figure 9.4.  At x = 80 (AU$1k), the simulated medians are
  # Coalition ~ 0.58 (solid line, near y = 0.65) and Labor ~ 0.26 (dotted, near y = 0.33).
  annotate("text", x = 80, y = 0.65, label = "Coalition", size = 3.5) +
  annotate("text", x = 80, y = 0.33, label = "Labor",     size = 3.5) +
  annotate("text", x = 80, y = 0.10, label = "Other",     size = 3.5) +
  scale_x_continuous(limits = c(20, 140)) +
  scale_y_continuous(limits = c(0, 0.75)) +
  labs(
    x        = "Income (AU$'000)",
    y        = "Predicted probability",
    title    = "Figure 9.5: Vote choice predictions across income",
    subtitle = "Female, no union, Protestant; 95% simulation envelope from 1000 MVN draws",
    colour = NULL, fill = NULL, linetype = NULL
  ) +
  theme_classic() +
  theme(legend.position = "none")

print(fig9_5)
ggsave(file.path("output", "fig9_5_r.pdf"), plot = fig9_5, width = 7, height = 5)
cat("Saved output/fig9_5_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10: Figure 9.3 — Ternary plot of union vs non-union (ggtern)
# ══════════════════════════════════════════════════════════════════════════════
# ggtern is loaded HERE (after all earlier ggplot2 figures are done) because
# ggtern modifies ggplot2 internals on attach and can interfere with standard
# ggplot2 plots if loaded at the top of the script.
#
# The ternary plot shows predicted probabilities for union and non-union members
# on the probability simplex (Coalition, Labor, Other).  Ellipses capture the
# 95% confidence region from the 1000 MVN simulation draws.
#
# NOTE: The original figure includes compositional confidence ellipses produced
# by compositions::ellipses(), which operate in Aitchison (log-ratio) geometry.
# ggtern's stat_ellipse() uses Euclidean geometry in ternary coordinates and
# produces visually different results.  The ellipses are therefore omitted from
# this figure.  The simulation scatter points convey the same group comparison.

# Declare aes() preference before attaching ggtern, which also exports aes().
# This satisfies the conflicted package, which otherwise throws an error on
# any unqualified aes() call when two packages export it.
# Resolve all ggtern vs ggplot2 conflicts; we prefer ggplot2 for all
# but use ggtern::ggtern() explicitly for the ternary plot call.
conflict_prefer("aes",            "ggplot2")
conflict_prefer("annotate",       "ggplot2")
conflict_prefer("coord_equal",    "ggplot2")
conflict_prefer("geom_point",     "ggplot2")
conflict_prefer("labs",           "ggplot2")
conflict_prefer("scale_colour_manual", "ggplot2")
conflict_prefer("scale_shape_manual",  "ggplot2")
conflict_prefer("theme_bw",       "ggplot2")
conflict_prefer("theme_classic",  "ggplot2")
suppressPackageStartupMessages(library(ggtern))

# Build tidy tibble from simulation matrices (columns: Coalition, Other, Labor)
# Reorder to ggtern convention: x=Coalition, y=Labor, z=Other
union_tern_df   <- as_tibble(union_pp_mat)   |> mutate(group = "Union")
nounion_tern_df <- as_tibble(nounion_pp_mat) |> mutate(group = "Non-union")
tern_df <- bind_rows(union_tern_df, nounion_tern_df) |>
  mutate(group = factor(group, levels = c("Union", "Non-union")))

fig9_3 <- ggtern::ggtern(tern_df,
                          ggplot2::aes(x = Coalition, y = Labor, z = Other,
                                       colour = group, shape = group)) +
  geom_point(alpha = 0.3, size = 0.6) +
  scale_colour_manual(values = c("Union" = "red", "Non-union" = "blue")) +
  scale_shape_manual(values  = c("Union" = 16,   "Non-union" = 3)) +
  labs(
    title    = "Figure 9.3: Predicted probability simplex — union vs non-union",
    subtitle = "1000 MVN simulation draws",
    colour   = NULL, shape = NULL
  ) +
  theme_bw()

# ggtern::ggsave is required after ggtern has been attached
ggtern::ggsave(file.path("output", "fig9_3_r.pdf"),
               plot = fig9_3, width = 6, height = 5)
cat("Saved output/fig9_3_r.pdf\n")

# ── Detach ggtern so subsequent code (modelsummary) uses plain ggplot2 ─────────
# ggtern patches several ggplot2 internals; detaching restores them.
suppressWarnings(detach("package:ggtern", unload = TRUE, character.only = TRUE))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11: Table 9.5 — Conditional and mixed MNL (mlogit / dfidx)
# ══════════════════════════════════════════════════════════════════════════════
# mlogit requires data in long (individual × alternative) format.
# dfidx::dfidx() is the modern replacement for the deprecated mlogit.data().
#
# Step 1: Reshape wide myoz to long format — one row per person × alternative.
# Step 2: Create dfidx object indexing by (individual, alternative).
# Step 3: Fit conditional MNL (choice-specific contact only).
# Step 4: Fit mixed MNL (choice-specific contact + individual-level covariates).

# -- Step 1: Reshape to long format --------------------------------------------
# pivot_longer on the three contact columns; each row becomes one
# individual x alternative observation.  The contact value is the
# indicator that the respondent was contacted by *that* alternative's party.
myoz_long <- myoz |>
  mutate(chid = row_number()) |>
  pivot_longer(
    cols         = c(contact.Labor, contact.Coalition, contact.Other),
    names_to     = "alt",
    names_prefix = "contact[.]",
    values_to    = "contact"
  ) |>
  mutate(
    alt    = factor(alt, levels = c("Labor", "Coalition", "Other")),
    chosen = (as.character(vc.simp) == as.character(alt))
  )

# -- Step 2: Create dfidx object (long format) ---------------------------------
# dfidx() is the modern replacement for mlogit.data().
# shape = "long" tells dfidx the data is already in long form.
# idx   = list("chid", "alt") specifies the individual and alternative ID cols.
myoz3 <- dfidx::dfidx(
  as.data.frame(myoz_long),
  idx    = list("chid", "alt"),
  choice = "chosen",
  shape  = "long"
)

# -- Step 3: Conditional MNL (Coalition as reference) --------------------------
# The conditional logit includes only the choice-specific variable (contact).
# Alternative-specific intercepts are included by default (mlogit convention).
# This replicates original: mlogit(vc.simp ~ contact, data=myoz3, ...)
cmnl_fit <- mlogit::mlogit(
  chosen ~ contact,
  data     = myoz3,
  reflevel = "Coalition"
)

# -- Step 4: Mixed MNL ---------------------------------------------------------
# The mixed (conditional-multinomial) logit combines choice-specific contact
# with individual-level covariates (income2, union, religion.simp, sex, age).
# Individual-level vars appear after | and get alternative-specific coefficients.
mmnl_fit <- mlogit::mlogit(
  chosen ~ contact | income2 + union + religion.simp + sex + age,
  data     = myoz3,
  reflevel = "Coalition"
)

# ── Log-likelihoods and BIC (original lines 323-324) ──────────────────────────
# BIC = -2 * log-lik + log(N) * k, where k = number of free parameters and
# N = number of respondents (3342), as in the book.  logLik() is used rather
# than fit$logLik: from mlogit 2.0 the $logLik element holds the model,
# saturated and null log-likelihoods together.
ll_cmnl  <- logLik(cmnl_fit)
ll_mmnl  <- logLik(mmnl_fit)
bic_cmnl <- -2 * as.numeric(ll_cmnl) + log(nrow(myoz)) * attr(ll_cmnl, "df")
bic_mmnl <- -2 * as.numeric(ll_mmnl) + log(nrow(myoz)) * attr(ll_mmnl, "df")

cat("\n### Table 9.5: Conditional and mixed MNL on vote choice ###\n")
# Since mlogit 2.0, nobs() counts the long-format rows (respondents x 3
# alternatives), so modelsummary's default N and BIC would not match the book.
# Keep only AIC (which does not depend on N) and add n, log L and BIC rows
# computed at the respondent level, matching the book's Table 9.5.
t95_rows <- tibble(
  term          = c("n", "log L", "BIC"),
  `Cond. Logit` = c(sprintf("%d", nrow(myoz)), sprintf("%.2f", as.numeric(ll_cmnl)),
                    sprintf("%.2f", bic_cmnl)),
  `Mixed MNL`   = c(sprintf("%d", nrow(myoz)), sprintf("%.2f", as.numeric(ll_mmnl)),
                    sprintf("%.2f", bic_mmnl))
)
modelsummary(
  list("Cond. Logit" = cmnl_fit, "Mixed MNL" = mmnl_fit),
  stars    = FALSE,
  digits   = 4,
  gof_map  = "aic",
  add_rows = t95_rows,
  title    = "Table 9.5: Conditional and mixed MNL on vote choice"
)

cat(sprintf("BIC — Conditional MNL: %.2f\n", bic_cmnl))
cat(sprintf("BIC — Mixed MNL:       %.2f\n", bic_mmnl))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12: Table 9.6 — Rectangular data structure display
# ══════════════════════════════════════════════════════════════════════════════
# Show the wide-format data structure (one row per individual, with
# choice-specific contact variables as separate columns).

cat("\n### Table 9.6: Rectangular data structure (wide format) ###\n")
head(myoz) |>
  select(vc.simp, income2, union, religion.simp, sex, age,
         contact.Labor, contact.Coalition, contact.Other) |>
  print(n = 6)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 13: Table 9.7 — Long/grouped-response data structure display
# ══════════════════════════════════════════════════════════════════════════════
# Show the long format (one row per individual × alternative) used by mlogit.
# First 18 rows = 6 individuals × 3 alternatives each.

cat("\n### Table 9.7: Grouped-response data structure (long format) ###\n")
head(myoz_long, 18) |>
  select(chid, alt, chosen, contact, income2, union, religion.simp, sex, age) |>
  print(n = 18)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 14: Heteroskedastic MNL sandbox
# ══════════════════════════════════════════════════════════════════════════════
# The standard MNL assumes homoskedastic errors across alternatives.
# The heteroskedastic MNL relaxes this by estimating alternative-specific
# scale parameters.  Wrapped in tryCatch because convergence can be slow or fail.

cat("\n### Heteroskedastic MNL (sandbox) ###\n")
mmnl_het_result <- tryCatch(
  {
    mlogit::mlogit(
      chosen ~ contact | income2 + union + religion.simp + sex + age,
      data      = myoz3,
      reflevel  = "Coalition",
      heterosc  = TRUE
    )
  },
  error   = function(e) { cat("Heteroskedastic MNL error:", conditionMessage(e), "\n"); NULL },
  warning = function(w) { cat("Heteroskedastic MNL warning:", conditionMessage(w), "\n"); NULL }
)
if (!is.null(mmnl_het_result)) {
  cat(sprintf("Heteroskedastic MNL log-lik: %.4f\n",
              as.numeric(logLik(mmnl_het_result))))
}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 15: Nested MNL sandbox
# ══════════════════════════════════════════════════════════════════════════════
# The nested logit relaxes IIA within nests while maintaining it across nests.
# Here we group "Other" in a "protest" nest and Labor+Coalition in "mainstream".
# reflevel = "Labor" following the original script.

cat("\n### Nested MNL (sandbox) ###\n")
nested_fit <- tryCatch(
  {
    mlogit::mlogit(
      chosen ~ contact | income2 + union + religion.simp + sex + age,
      data     = myoz3,
      reflevel = "Labor",
      nests    = list(protest    = c("Other"),
                      mainstream = c("Labor", "Coalition")),
      unscaled = TRUE
    )
  },
  error   = function(e) { cat("Nested MNL error:", conditionMessage(e), "\n"); NULL },
  warning = function(w) { cat("Nested MNL warning:", conditionMessage(w), "\n"); NULL }
)
if (!is.null(nested_fit)) {
  nested_bic <- -2 * as.numeric(logLik(nested_fit)) +
                 log(nrow(myoz)) * attributes(logLik(nested_fit))$df
  cat(sprintf("Nested MNL log-lik: %.4f  BIC: %.2f\n",
              as.numeric(logLik(nested_fit)), nested_bic))
  cat(sprintf("Mixed MNL BIC: %.2f (for comparison)\n", bic_mmnl))
}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 16: Random-coefficient MNL sandbox
# ══════════════════════════════════════════════════════════════════════════════
# The random-coefficient (mixed) logit allows intercepts for Labor and Other
# to vary randomly across individuals (normal mixing distribution).
# R = 500 Halton draws are used for simulation; set.seed() ensures reproducibility.

cat("\n### Random-coefficient MNL (sandbox) ###\n")
set.seed(123)
# rpar names must match the coefficient names from mlogit output.
# With dfidx long-format and reflevel="Coalition", the alternative-specific
# intercepts are named "(Intercept):Labor" and "(Intercept):Other".
mxmmnl_fit <- tryCatch(
  {
    mlogit::mlogit(
      chosen ~ contact | income2 + union + religion.simp + sex + age,
      data        = myoz3,
      reflevel    = "Coalition",
      rpar        = c("(Intercept):Labor" = "n", "(Intercept):Other" = "n"),
      R           = 500,
      print.level = 0
    )
  },
  error   = function(e) { cat("Random-coef MNL error:", conditionMessage(e), "\n"); NULL },
  warning = function(w) { cat("Random-coef MNL warning:", conditionMessage(w), "\n"); NULL }
)
if (!is.null(mxmmnl_fit)) {
  cat(sprintf("Random-coef MNL log-lik: %.4f\n", as.numeric(logLik(mxmmnl_fit))))
  modelsummary(
    list("Random-Coef MNL" = mxmmnl_fit),
    stars  = FALSE,
    digits = 4,
    title  = "Random-coefficient MNL subset (Table 9.8 equivalent)"
  )
}


cat("\nChapter 9 (tidyverse) complete.\n")
