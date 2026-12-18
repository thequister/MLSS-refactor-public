#!/usr/bin/env python3
"""
Chapter 9: Multinomial Logistic Regression — Python Edition

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Python translation of original_r/Chapter_9-13.R (and ch09_tidyverse.R).

Covers:
  - Data preparation: AES 2013 Australian Election Study (.sav file)
  - Income recode: labelled categories -> numeric midpoints (AU$10k units)
  - Vote choice simplification: Labor / Coalition / Other
  - Religion simplification: Protestant / Catholic / None / Other
  - Table 9.1: MNL on vote choice (Labor and Coalition as reference categories)
  - Code Example 9.1: Wald test for combining Coalition and Other categories
  - Hausman-McFadden IIA test (by hand, dropping Other)
  - Table 9.2/9.3: Confusion matrix and overall accuracy
  - Per-class error rates
  - Figure 9.1: One-vs-all ROC curves with AUC values
  - Figure 9.4: Stacked cumulative probability plot across age
  - Code Example 9.3: Union-member predicted probability comparison
  - Figure 9.5: Income gradient with 95% simulation uncertainty bands

Omitted sections (see ch09_tidyverse.R for rationale):
  - Figure 9.2 (3D simplex diagram): no matplotlib equivalent to plot3D
  - Figure 9.3 (ternary/compositions plot): no standard Python ternary library
  - Table 9.5-9.7 and conditional/mixed MNL: mlogit API changes; no direct
    Python equivalent for the mlogit.data() long-format workflow
  - Heteroskedastic, nested, and random-coefficient MNL sandboxes: same reason

Translation notes:
  foreign::read.spss()    -> pyreadstat.read_sav()
  nnet::multinom()        -> statsmodels.discrete.discrete_model.MNLogit
  MASS::mvrnorm()         -> numpy.random.multivariate_normal
  pROC::roc()             -> sklearn.metrics.roc_curve, roc_auc_score
  ggplot2 geom_ribbon     -> matplotlib fill_between
  forcats::fct_relevel()  -> pandas.Categorical with explicit categories
  table() confusion matrix -> sklearn.metrics.confusion_matrix
  predict(mnl, type='probs') -> model.predict()

Sex dummy convention:
  sex_Male = (sex == "Male").astype(float), so sex_Male=1 means Male,
  sex_Male=0 means Female.  This matches the R tidyverse script where
  factor(sex) uses alphabetical ordering with "Female" as reference and
  the model dummy is sexMale.

Numerical differences vs R:
  - MNL coefficients: very close to nnet::multinom() output; minor differences
    due to optimiser (Newton in statsmodels vs. Newton-Raphson in nnet) and
    convergence tolerances.
  - AUC values: equivalent computation; differences < 0.005 expected.
  - Simulation draws (Figure 9.5): different RNG stream from R's set.seed(123);
    confidence band shapes are equivalent.

Run from the project root directory.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyreadstat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
import statsmodels.api as sm
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(123)

# ── Output directory ───────────────────────────────────────────────────────────
os.makedirs("output", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Data preparation
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("Chapter 9: Multinomial Logit — 2013 Australian Election Study")
print("=" * 70)

sav_path = os.path.join("data", "aes_2013_01259-13_uvaV3nh.sav")


def load_aes_data():
    """
    Load the AES 2013 SPSS file with pyreadstat (equivalent of haven::read_sav).
    Returns a pandas DataFrame with the raw 11 analysis variables, using the
    SPSS value labels for the categorical items.
    """
    if not os.path.exists(sav_path):
        raise FileNotFoundError(f"{sav_path} not found. See data/README.md.")
    oz13_raw, _meta = pyreadstat.read_sav(sav_path, apply_value_formats=True)
    raw_cols = ["b9reps", "g6", "h1", "age", "h15", "h6",
                "a9p2", "a9p3", "a9p4", "a9p5", "a9p6"]
    df = oz13_raw[raw_cols].copy()
    # Convert pandas Categorical columns to plain strings so string
    # operations (map, apply) work correctly downstream.
    for col in ["b9reps", "g6", "h1", "h15", "h6"]:
        df[col] = df[col].astype(str).replace("nan", np.nan)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    # Dichotomize contact variables: 1 = present (any non-NA), 0 = absent
    for col in ["a9p2", "a9p3", "a9p4", "a9p5", "a9p6"]:
        df[col] = df[col].notna().astype(int)
    return df


oz13_raw = load_aes_data()

# Rename columns to descriptive names
oz13_raw = oz13_raw.rename(columns={
    "b9reps": "votechoice",
    "g6":     "union",
    "h1":     "sex",
    "age":    "age",
    "h15":    "income",
    "h6":     "religion",
    "a9p2":   "lib_contact",
    "a9p3":   "labor_contact",
    "a9p4":   "nat_contact",
    "a9p5":   "green_contact",
    "a9p6":   "other_contact",
})
myoz = oz13_raw.copy()

# ── Contact variables ──────────────────────────────────────────────────────────
# Combine individual party contact indicators into three party-group dummies.
myoz["contact_Coalition"] = ((myoz["lib_contact"] + myoz["nat_contact"]) > 0).astype(int)
myoz["contact_Other"]     = ((myoz["green_contact"] + myoz["other_contact"]) > 0).astype(int)
myoz = myoz.rename(columns={"labor_contact": "contact_Labor"})
myoz = myoz.drop(columns=["lib_contact", "nat_contact",
                           "green_contact", "other_contact"])

# ── Income: recode labelled categories to numeric midpoints ────────────────────
# Map text labels to midpoint values (AU$), then scale to AU$10k units.
income_map = {
    "Less than $10,000 per year":            5000,
    "$10,001 to $15,000 per year":          12500,
    "$15,001 to $20,000 per year":          17500,
    "$20,001 to $25,000 per year":          22500,
    "$25,001 to $30,000 per year":          27500,
    "$30,001 to $35,000 per year":          32500,
    "$35,001 to $40,000 per year":          37500,
    "$40,001 to $45,000 per year":          42500,
    "$45,001 to $50,000 per year":          47500,
    "$50,001 to $60,000 per year":          55000,
    "$60,001 to $70,000 per year":          65000,
    "$70,001 to $80,000 per year":          75000,
    "$80,001 to $90,000 per year":          85000,
    "$90,001 to $100,000 per year":         95000,
    "$100,001 to $110,000 per year":       105000,
    "$110,001 to $120,000 per year":       115000,
    "$120,001 to $130,000 per year":       125000,
    "$130,001 to $140,000 per year":       135000,
    "$140,001 to $150,000 per year":       145000,
    "$150,001 to $160,000 per year":       155000,
    "$160,001 to $180,000 per year":       170000,
    "More than $180,000 per year":         200000,
}
myoz["income2"] = myoz["income"].map(income_map) / 10000.0

# ── Vote choice: simplify to 3 categories ─────────────────────────────────────
def recode_votechoice(vc):
    if pd.isna(vc):
        return np.nan
    if vc == "Labor Party (ALP)":
        return "Labor"
    if vc in ("Liberal Party", "National (Country) Party"):
        return "Coalition"
    return "Other"

myoz["vc_simp"] = myoz["votechoice"].apply(recode_votechoice)

# ── Religion: simplify to 4 categories ────────────────────────────────────────
def recode_religion(rel):
    if pd.isna(rel):
        return np.nan
    if rel == "Roman Catholic":
        return "Catholic"
    if rel == "No religion":
        return "None"
    if rel in ("Other (please specify)", "Orthodox Church"):
        return "Other"
    return "Protestant"

myoz["religion_simp"] = myoz["religion"].apply(recode_religion)

# ── Drop incomplete cases ──────────────────────────────────────────────────────
analysis_cols = ["vc_simp", "union", "sex", "age", "income2", "religion_simp",
                 "contact_Labor", "contact_Coalition", "contact_Other"]
myoz = myoz.dropna(subset=analysis_cols).reset_index(drop=True)

n_obs = len(myoz)
print(f"\nAnalysis sample after listwise deletion: N = {n_obs}")
print(f"Vote choice distribution:\n{myoz['vc_simp'].value_counts()}")

# ── Build dummy-coded design matrix ───────────────────────────────────────────
# Reference categories: union = "No", religion_simp = "Protestant", sex = "Male"
# (Note: "Male" is the explicit reference here — sex_Male=1 for Male, 0 for Female —
# matching the conventional Male-as-reference treatment in the book.  The R tidyverse
# script uses factor(sex) which alphabetically puts Female first, but the model dummy
# sexMale is identical: 1=Male, 0=Female.)
# MNLogit in statsmodels does not accept formula strings for categorical variables;
# we manually create dummies (equivalent to R's default treatment contrasts).

myoz["union_Yes"]           = (myoz["union"]         == "Yes").astype(float)
myoz["religion_Catholic"]   = (myoz["religion_simp"]  == "Catholic").astype(float)
myoz["religion_None"]       = (myoz["religion_simp"]  == "None").astype(float)
myoz["religion_Other"]      = (myoz["religion_simp"]  == "Other").astype(float)
myoz["sex_Male"]            = (myoz["sex"]            == "Male").astype(float)

# Predictor names (must match R's colnames(coef(mnl_fit)))
coef_names = ["(Intercept)", "income2", "unionYes",
              "religion.simpCatholic", "religion.simpNone", "religion.simpOther",
              "sexMale", "age"]

feature_cols = ["income2", "union_Yes",
                "religion_Catholic", "religion_None", "religion_Other",
                "sex_Male", "age"]

X_mat = sm.add_constant(myoz[feature_cols].values.astype(float),
                        has_constant="add")

# Outcome: integer-coded with Labor=0, Coalition=1, Other=2
# (Labor is the base/reference category in MNLogit)
category_order = ["Labor", "Coalition", "Other"]
y_codes = myoz["vc_simp"].map({v: i for i, v in enumerate(category_order)}).values

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: MNL estimation — Table 9.1
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("Table 9.1: Multinomial logit on vote choice (Labor reference)")
print("=" * 70)

# statsmodels.MNLogit: base category = 0 (Labor); coefficient matrix is (J-1 × K)
#   row 0 = Coalition vs Labor
#   row 1 = Other vs Labor
mnl_model  = sm.MNLogit(y_codes, X_mat)
mnl_result = mnl_model.fit(method="newton", maxiter=500, disp=False)

# MNLogit returns params as (K × J-1) — transpose to (J-1 × K) = (Coalition, Other)
mnl_params = mnl_result.params.T  # shape (2, 8): row 0=Coalition, row 1=Other

print("\nCoefficients (Labor as reference):")
coef_df = pd.DataFrame(
    mnl_params,
    index   = ["Coalition", "Other"],
    columns = coef_names
)
print(coef_df.round(4).to_string())

mnl_loglik = float(mnl_result.llf)
print(f"\nLog-likelihood: {mnl_loglik:.4f}")
print(f"N = {n_obs}")

# Coalition reference: recode so Coalition = 0, Labor = 1, Other = 2
category_order_c = ["Coalition", "Labor", "Other"]
y_codes_c = myoz["vc_simp"].map({v: i for i, v in enumerate(category_order_c)}).values

mnl_model_c  = sm.MNLogit(y_codes_c, X_mat)
mnl_result_c = mnl_model_c.fit(method="newton", maxiter=500, disp=False)
print(f"\nLog-likelihood (Coalition reference): {float(mnl_result_c.llf):.4f}")
print("(Should match Labor-reference log-likelihood — same model, different parameterisation)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Wald test (Code Example 9.1)
# ══════════════════════════════════════════════════════════════════════════════
# Test H0: slope coefficients are equal across Coalition and Other equations.
# beta = [beta_Coal (8), beta_Other (8)] stacked
# Constraint matrix A: 7 rows (skip intercepts), each row sets
#   beta_j(Coal) = beta_j(Other)
print("\n" + "=" * 70)
print("Code Example 9.1: Wald test for combining Coalition and Other")
print("=" * 70)

# Vectorise coefficients row-by-row: [Coalition_params, Other_params]
wald_beta = np.concatenate([mnl_params[0, :], mnl_params[1, :]])

# Constraint matrix (7 x 16): test coefs 2..8 of Coal eq = coefs 2..8 of Other eq
# Positions 0..7 = Coalition coefs; positions 8..15 = Other coefs
wald_A = np.zeros((7, 16))
for j in range(7):
    wald_A[j, j + 1] = 1.0      # position in Coalition block (skip intercept at 0)
    wald_A[j, j + 9] = -1.0     # position in Other block (offset by 8)

# Variance-covariance matrix of stacked betas
# MNLogit stores vcov as (K*(J-1) x K*(J-1)) with params stacked column-wise
vcov_full = mnl_result.cov_params()   # shape (K*(J-1), K*(J-1)) = (16, 16)

wald_Abeta    = wald_A @ wald_beta
wald_sandwich = wald_A @ vcov_full @ wald_A.T
wald_stat     = float(wald_Abeta @ np.linalg.solve(wald_sandwich, wald_Abeta))
wald_df       = wald_A.shape[0]
wald_pvalue   = float(chi2.sf(wald_stat, df=wald_df))

print(f"\nWald statistic: {wald_stat:.4f}")
print(f"Degrees of freedom: {wald_df}")
print(f"p-value: {wald_pvalue:.4e}")
print("(p < 0.05 => reject IIA-based category merging)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Hausman-McFadden IIA test (by hand)
# ══════════════════════════════════════════════════════════════════════════════
# Drop "Other" and re-estimate; compare restricted Coalition coefficients to full.
print("\n" + "=" * 70)
print("Hausman-McFadden IIA test (dropping Other)")
print("=" * 70)

mask_hm    = myoz["vc_simp"].isin(["Labor", "Coalition"])
myoz_hm    = myoz[mask_hm].reset_index(drop=True)
y_codes_hm = myoz_hm["vc_simp"].map({"Labor": 0, "Coalition": 1}).values
X_hm       = sm.add_constant(
    myoz_hm[feature_cols].values.astype(float), has_constant="add"
)

mnl_hm        = sm.MNLogit(y_codes_hm, X_hm)
mnl_hm_result = mnl_hm.fit(method="newton", maxiter=500, disp=False)

# Restricted model has (K x 1) parameters (binary logit) vs full (K x 2)
coef_restricted   = mnl_hm_result.params[:, 0]        # shape (K,)
coef_full_coal    = mnl_params[0, :]                   # shape (K,)
hm_coef_diff      = coef_restricted - coef_full_coal

# Variance matrices: (K x K)
vcov_restricted      = mnl_hm_result.cov_params()          # (K, K)
vcov_full_coal_block = vcov_full[:X_mat.shape[1], :X_mat.shape[1]]
hm_vcov_diff         = vcov_restricted - vcov_full_coal_block

hm_stat   = float(hm_coef_diff @ np.linalg.solve(hm_vcov_diff, hm_coef_diff))
hm_df     = len(coef_restricted)
hm_pvalue = float(chi2.sf(hm_stat, df=hm_df))

print(f"\nHausman-McFadden statistic: {hm_stat:.4f}")
print(f"Degrees of freedom: {hm_df}")
print(f"p-value: {hm_pvalue:.4f}")
print("(p > 0.05 => no evidence against IIA)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Confusion matrix and classification accuracy
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("Confusion matrix and classification accuracy")
print("=" * 70)

# Predicted probabilities: (N x J) matrix
fitted_probs = mnl_result.predict(X_mat)   # N x 3: [Labor, Coalition, Other]
pred_class   = np.argmax(fitted_probs, axis=1)

conf_mat_raw = confusion_matrix(y_codes, pred_class)

print("\nConfusion matrix (rows=actual, cols=predicted):")
conf_df = pd.DataFrame(
    conf_mat_raw,
    index   = [f"actual {c}" for c in category_order],
    columns = [f"pred {c}"   for c in category_order]
)
print(conf_df.to_string())

overall_accuracy = np.trace(conf_mat_raw) / conf_mat_raw.sum()
print(f"\nOverall accuracy: {overall_accuracy:.4f}")

# Per-class (one-vs-all) error rates
per_class_errors = {}
for i, cat in enumerate(category_order):
    tp = conf_mat_raw[i, i]
    fn = conf_mat_raw[i, :].sum() - tp
    fp = conf_mat_raw[:, i].sum() - tp
    tn = conf_mat_raw.sum() - conf_mat_raw[i, :].sum() - conf_mat_raw[:, i].sum() + tp
    ova_i = np.array([[tp, fn], [fp, tn]])
    per_class_errors[cat] = 1.0 - np.trace(ova_i) / ova_i.sum()

print("\nPer-class error rates:")
for cat, err in per_class_errors.items():
    print(f"  {cat}: {err:.4f}")

# Mean per-class error (macro-average)
mean_pce = float(np.mean(list(per_class_errors.values())))
print(f"Mean per-class error: {mean_pce:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: ROC curves (Figure 9.1)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("Figure 9.1: One-vs-all ROC curves")
print("=" * 70)

auc_values = {}

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for i, cat in enumerate(category_order):
    y_bin = (y_codes == i).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, fitted_probs[:, i])
    auc_i       = roc_auc_score(y_bin, fitted_probs[:, i])
    auc_values[cat] = float(auc_i)

    ax = axes[i]
    ax.plot(fpr, tpr, color="black", lw=1.5)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.0)
    ax.set_xlabel("False positive rate", fontsize=9)
    ax.set_ylabel("True positive rate", fontsize=9)
    ax.set_title(f"ROC for {cat}\nAUC = {auc_i:.3f}", fontsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

print(f"AUC values: {auc_values}")

plt.suptitle("Figure 9.1: One-vs-all ROC — 2013 Australian vote choice",
             fontsize=10)
plt.tight_layout()
fig9_1_path = os.path.join("output", "fig9_1_py.pdf")
plt.savefig(fig9_1_path)
plt.close()
print(f"Saved {fig9_1_path}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Stacked cumulative probability plot across age (Figure 9.4)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("Figure 9.4: Stacked cumulative probability predictions across age")
print("=" * 70)

age_seq = np.arange(20, 71)
med_inc = float(np.median(myoz["income2"]))

# Scenario: median income, no union, Protestant (all religion dummies = 0),
# Male (sex_Male = 1), age varies from 20 to 70.
# sex_Male = 1 encodes Male; Female would be sex_Male = 0.
X_age = np.column_stack([
    np.ones(len(age_seq)),             # intercept
    np.full(len(age_seq), med_inc),    # income2
    np.zeros(len(age_seq)),            # union_Yes = 0
    np.zeros(len(age_seq)),            # Catholic = 0
    np.zeros(len(age_seq)),            # None = 0
    np.zeros(len(age_seq)),            # Other religion = 0
    np.ones(len(age_seq)),             # sex_Male = 1 (Male scenario)
    age_seq.astype(float),             # age
])

# Predicted probabilities: (len(age_seq) x 3)  [Labor, Coalition, Other]
pp_age = mnl_result.predict(X_age)

# Cumulative sum across categories for stacked-area chart
cumP_age = np.cumsum(pp_age, axis=1)   # (51 x 3)

fig, ax = plt.subplots(figsize=(7, 4))
lty = ["solid", "dashed", "dotted"]
for j, cat in enumerate(category_order):
    ax.plot(age_seq, cumP_age[:, j], lw=1.5,
            linestyle=lty[j], color="black", label=cat)

ax.annotate("Labor",     xy=(45, 0.18), fontsize=9)
ax.annotate("Coalition", xy=(45, 0.60), fontsize=9)
ax.annotate("Other",     xy=(45, 0.95), fontsize=9)

ax.set_xlim(20, 70)
ax.set_ylim(0, 1)
ax.set_xlabel("Age", fontsize=10)
ax.set_ylabel("Cumulative predicted probability", fontsize=10)
ax.set_title("Figure 9.4: Stacked vote-choice predictions by age\n"
             "(modal: median income, No union, Protestant, Male)")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
fig9_4_path = os.path.join("output", "fig9_4_py.pdf")
plt.savefig(fig9_4_path)
plt.close()
print(f"Saved {fig9_4_path}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: Income gradient with simulation uncertainty (Figure 9.5)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("Figure 9.5 / Code Example 9.3: Income gradient with uncertainty bands")
print("=" * 70)

# Draw 1000 MVN coefficient samples from the approximate sampling distribution.
# theta = [beta_Coalition (K), beta_Other (K)], Sigma = vcov(mnl_result)
# vcov_full has shape (2K, 2K) with column order: [Coal params, Other params]

theta_hat = np.concatenate([mnl_params[0, :], mnl_params[1, :]])
B_draws   = np.random.multivariate_normal(theta_hat, vcov_full, size=1000)
k_coef    = X_mat.shape[1]   # 8 parameters per equation

# ── Union member effect (Code Example 9.3) ────────────────────────────────────
# Compare union member to non-member at median income and median age
# (both computed among current union members).
# Book (p.141): scenario is "a male, Protestant with income and age equal the
#   median among union members."  sex_Male = 1 encodes Male.
med_inc_union = float(np.median(myoz.loc[myoz["union"] == "Yes", "income2"]))
med_age_union = float(np.median(myoz.loc[myoz["union"] == "Yes", "age"]))

# Covariate vector: [intercept, income2, union=1, Cath=0, None=0, Orel=0, sex_Male=1 (Male), age]
X_union   = np.array([1, med_inc_union, 1, 0, 0, 0, 1, med_age_union])
X_nounion = np.array([1, med_inc_union, 0, 0, 0, 0, 1, med_age_union])

xb_coal_u   = B_draws[:, :k_coef]  @ X_union
xb_other_u  = B_draws[:, k_coef:]  @ X_union
xb_coal_nu  = B_draws[:, :k_coef]  @ X_nounion
xb_other_nu = B_draws[:, k_coef:]  @ X_nounion

denom_u  = 1.0 + np.exp(xb_coal_u)  + np.exp(xb_other_u)
denom_nu = 1.0 + np.exp(xb_coal_nu) + np.exp(xb_other_nu)

pp_coal_u   = np.exp(xb_coal_u)  / denom_u
pp_other_u  = np.exp(xb_other_u) / denom_u
pp_coal_nu  = np.exp(xb_coal_nu) / denom_nu
pp_other_nu = np.exp(xb_other_nu) / denom_nu

print("\nUnion member predicted probabilities (simulation medians):")
print(f"  Coalition: {np.median(pp_coal_u):.4f}  "
      f"Other: {np.median(pp_other_u):.4f}  "
      f"Labor: {np.median(1 - pp_coal_u - pp_other_u):.4f}")
print("Non-union predicted probabilities (simulation medians):")
print(f"  Coalition: {np.median(pp_coal_nu):.4f}  "
      f"Other: {np.median(pp_other_nu):.4f}  "
      f"Labor: {np.median(1 - pp_coal_nu - pp_other_nu):.4f}")

# ── Income gradient (Figure 9.5) ──────────────────────────────────────────────
# Scenario: Female, no union, Protestant, median female age; income varies
# from 20th to 80th percentile.
# sex_Male = 0 encodes Female.
income_q20 = float(np.quantile(myoz["income2"], 0.20))
income_q80 = float(np.quantile(myoz["income2"], 0.80))
income_seq = np.arange(income_q20, income_q80 + 0.05, 0.5)
med_age_f  = float(np.median(myoz.loc[myoz["sex"] == "Female", "age"]))

X_inc = np.column_stack([
    np.ones(len(income_seq)),
    income_seq,
    np.zeros(len(income_seq)),         # union
    np.zeros(len(income_seq)),         # Catholic
    np.zeros(len(income_seq)),         # None
    np.zeros(len(income_seq)),         # Other religion
    np.zeros(len(income_seq)),         # sex_Male = 0 means Female
    np.full(len(income_seq), med_age_f),
])

# Linear predictors: (1000 draws x N_income)
xb_coal_inc  = B_draws[:, :k_coef] @ X_inc.T   # (1000, N_inc)
xb_other_inc = B_draws[:, k_coef:] @ X_inc.T

denom_inc    = 1.0 + np.exp(xb_coal_inc) + np.exp(xb_other_inc)
pp_coal_inc  = np.exp(xb_coal_inc)  / denom_inc   # (1000, N_inc)
pp_other_inc = np.exp(xb_other_inc) / denom_inc
pp_labor_inc = 1.0 - pp_coal_inc - pp_other_inc

# Quantile bands across draws for each income value
def quantile_bands(arr):
    """Return (lo=2.5%, mid=50%, hi=97.5%) across simulation draws (axis 0)."""
    return (np.percentile(arr, 2.5,  axis=0),
            np.percentile(arr, 50.0, axis=0),
            np.percentile(arr, 97.5, axis=0))

lo_labor, mid_labor, hi_labor = quantile_bands(pp_labor_inc)
lo_coal,  mid_coal,  hi_coal  = quantile_bands(pp_coal_inc)
lo_other, mid_other, hi_other = quantile_bands(pp_other_inc)

income_au = income_seq * 10   # convert AU$10k to AU$1k for labelling

fig, ax = plt.subplots(figsize=(7, 5))

for lo, mid, hi, label, lty in [
    (lo_coal,  mid_coal,  hi_coal,  "Coalition", "-"),
    (lo_labor, mid_labor, hi_labor, "Labor",     ":"),
    (lo_other, mid_other, hi_other, "Other",     "--"),
]:
    ax.fill_between(income_au, lo, hi, alpha=0.15, color="gray")
    ax.plot(income_au, mid, lw=2.0, linestyle=lty, color="black", label=label)

# Line labels: at x = 80 (AU$1k), the simulated medians are
# Coalition ~ 0.58 (solid line, near y = 0.65) and Labor ~ 0.26 (dotted, near y = 0.33).
ax.annotate("Coalition", xy=(80, 0.65), fontsize=9)
ax.annotate("Labor",     xy=(80, 0.33), fontsize=9)
ax.annotate("Other",     xy=(80, 0.10), fontsize=9)

ax.set_xlim(20, 140)
ax.set_ylim(0, 0.75)
ax.set_xlabel("Income (AU$'000)", fontsize=10)
ax.set_ylabel("Predicted probability", fontsize=10)
ax.set_title("Figure 9.5: Vote choice predictions across income\n"
             "(Female, no union, Protestant; 95% simulation envelope)")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
fig9_5_path = os.path.join("output", "fig9_5_py.pdf")
plt.savefig(fig9_5_path)
plt.close()
print(f"Saved {fig9_5_path}")


print("\nChapter 9 (Python) complete.")
