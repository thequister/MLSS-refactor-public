#!/usr/bin/env python3
"""
Chapter 6: Counterfactual Analysis and Model Comparison — Python Edition

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Python translation of ch06_tidyverse.R.

Covers:
  - Table 6.1: Two probit models of democratic transitions (Ahlquist & Wibbels 2012)
  - Figure 6.1: Convex hull illustration
  - ROC curve: 10-fold cross-validation AUC comparison
  - Figure 6.2: Simulation-based predicted probability plot

Translation notes:
  read.csv()                    -> pandas.read_csv()
  glm(family=binomial("probit")) -> statsmodels.formula.api.probit()
  vcovHC()                      -> .fit(cov_type='HC3')  (statsmodels 0.11+)
  pROC::roc() + ggroc()         -> sklearn roc_curve + matplotlib
  chull() + ggplot2             -> scipy.spatial.ConvexHull + matplotlib
  MASS::mvrnorm() + pnorm()     -> numpy multivariate_normal + scipy.special.ndtr
  modelsummary()                -> fit.summary2()

Numerical differences vs R:
  - Probit coefficients: should be essentially identical (same MLE problem)
  - CV AUCs: very close but not identical; R and Python use different random
    fold assignments (R sample() vs numpy RNG).
  - HC3 SE computation: minor numerical differences between sandwich::vcovHC
    and statsmodels HC3; coefficients are unaffected.

Run from the project root directory.
"""

import os
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import patsy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.spatial import ConvexHull
from scipy.special import ndtr          # standard normal CDF (= pnorm in R)
from scipy.stats import multivariate_normal
from sklearn.metrics import roc_curve, auc as sk_auc
from sklearn.model_selection import KFold

# ── Data setup ────────────────────────────────────────────────────────────────
zip_path = os.path.join("data", "ch6data-13.zip")
csv_path = os.path.join("data", "ch6data",
                        "AhlquistWibbelsRidingTheWaveAJPSdata.csv")

if not os.path.exists(csv_path):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Expected {zip_path}. Run from project root.")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall("data")
    print("Extracted ch6data-13.zip to data/ch6data/")

os.makedirs("output", exist_ok=True)

# ── Data preparation ───────────────────────────────────────────────────────────
# pandas column names cannot contain dots in formula strings; rename using
# underscores.  xr_reg is kept as integer then cast to Categorical so that
# C(xr_reg) in the formula creates the correct dummy encoding.
md = pd.read_csv(csv_path)
md.columns = [c.replace(".", "_") for c in md.columns]

md["prop_dem_svolik"] = 100.0 * md["prop_dem_svolik"]
# Sort categories case-insensitively to match R's as.factor() alphabetical order:
# R produces: bretWood, goldStd, interwar, PostbretWood (reference = bretWood).
# pandas default sort is ASCII (uppercase before lowercase), giving PostbretWood first.
xr_raw_cats = sorted(md["xr_reg"].dropna().unique(), key=lambda s: s.lower())
md["xr_reg"]          = pd.Categorical(md["xr_reg"], categories=xr_raw_cats, ordered=False)

is_rs = md[(md["country_existence"] == 1) &
           (md["year"] > 1874) &
           (md["WB_code"] != "ZAR")].copy()

print(f"Analysis sample: {len(is_rs)} country-year observations")

# Pre-compute interaction terms to keep the formula readable.
# These mirror the I(...) expressions in the R formula.
is_rs["log_labor_endow"]  = np.log(is_rs["labor_endow"])
is_rs["lagy_log_labor"]   = is_rs["svolik_dem_m1"] * np.log(is_rs["labor_endow"])
is_rs["lagy_trade"]       = is_rs["svolik_dem_m1"] * is_rs["world_trade_gdp_interp"]
is_rs["lagy_prop_dem"]    = is_rs["svolik_dem_m1"] * is_rs["prop_dem_svolik"]
is_rs["lagy_nb_dem"]      = is_rs["svolik_dem_m1"] * is_rs["nb_dem_prop_sv"]
is_rs["lagy_prev_death"]  = is_rs["svolik_dem_m1"] * is_rs["prev_dem_death_sv"]
is_rs["lagy_growth"]      = is_rs["svolik_dem_m1"] * is_rs["gdppc_growth"]
# Preserve NaN values: rows where nb_demtrans_sv_m1 is NA must remain NA so that
# they are excluded from the model, matching R's I(nb.demtrans.sv.m1 > 0) behavior
# (R's I() propagates NA, whereas pandas (NaN>0) gives False/0.0, hiding the NA).
is_rs["nb_trans_flag"]    = (is_rs["nb_demtrans_sv_m1"] > 0).where(is_rs["nb_demtrans_sv_m1"].notna(), other=np.nan)
# Interaction of log(labor) × trade and its lagged counterpart
is_rs["log_labor_x_trade"]      = is_rs["log_labor_endow"] * is_rs["world_trade_gdp_interp"]
is_rs["lagy_log_labor_x_trade"] = is_rs["lagy_log_labor"] * is_rs["lagy_trade"]

# ── Table 6.1: Probit models ──────────────────────────────────────────────────
# Model 0: no interaction between labor endowment and trade.
# Model 1: adds log(labor) × trade (and its lagged counterpart).
# C(xr_reg) creates dummy coding for the exchange rate regime factor.

formula_m0 = (
    "svolik_dem ~ svolik_dem_m1 + "
    "log_labor_endow + world_trade_gdp_interp + "
    "lagy_log_labor + lagy_trade + "
    "prop_dem_svolik + lagy_prop_dem + "
    "nb_dem_prop_sv + lagy_nb_dem + "
    "prev_dem_death_sv + lagy_prev_death + "
    "communist + C(xr_reg) + nb_trans_flag + lagy_growth"
)

formula_m1 = (
    "svolik_dem ~ svolik_dem_m1 + "
    "log_labor_endow + world_trade_gdp_interp + "
    "lagy_log_labor + lagy_trade + "
    "prop_dem_svolik + lagy_prop_dem + "
    "nb_dem_prop_sv + lagy_nb_dem + "
    "prev_dem_death_sv + lagy_prev_death + "
    "communist + C(xr_reg) + nb_trans_flag + lagy_growth + "
    "log_labor_x_trade + lagy_log_labor_x_trade"
)

# HC3-robust standard errors passed to .fit(cov_type='HC3').
# This is the statsmodels 0.11-compatible equivalent of R's sandwich::vcovHC().
# The fitted object's .cov_params() then returns the HC3 variance-covariance
# matrix; log-likelihood and coefficient point estimates are unaffected by
# cov_type (cov_type only affects the reported SEs).
print("\nFitting probit models...")
m0_fit = smf.probit(formula_m0, data=is_rs).fit(
    method="newton", maxiter=100, gtol=1e-4, cov_type="HC3", disp=False
)
m1_fit = smf.probit(formula_m1, data=is_rs).fit(
    method="newton", maxiter=100, gtol=1e-4, cov_type="HC3", disp=False
)

print("\n### Table 6.1: Model 0 (probit, HC3-robust SEs) ###")
print(m0_fit.summary2())
print("\n### Table 6.1: Model 1 (probit, HC3-robust SEs) ###")
print(m1_fit.summary2())

# BIC (uses -2*llf + k*log(n) penalty)
n_obs  = m1_fit.nobs
bic_m0 = -2 * m0_fit.llf + len(m0_fit.params) * np.log(n_obs)
bic_m1 = -2 * m1_fit.llf + len(m1_fit.params) * np.log(n_obs)
print(f"\nBIC  Model 0: {bic_m0:.2f}")
print(f"BIC  Model 1: {bic_m1:.2f}")

# ── Figure 6.1: Convex hull illustration ──────────────────────────────────────
# 15 draws from a bivariate normal; plot the convex hull boundary.
rng = np.random.default_rng(98765)
pts = rng.multivariate_normal(
    mean=[4, 0],
    cov=[[1, -0.1], [-0.1, 2]],
    size=15
)
# NOTE: numpy seed 98765 gives a different draw than R's set.seed(98765)
#       via MASS::mvrnorm.  The figure is illustrative; exact points differ.
hull = ConvexHull(pts)
hull_pts = np.vstack([pts[hull.vertices], pts[hull.vertices[0]]])  # close polygon

fig, ax = plt.subplots(figsize=(5, 4))
ax.scatter(pts[:, 0], pts[:, 1], color="black", s=40, zorder=3)
ax.plot(hull_pts[:, 0], hull_pts[:, 1], color="black", linewidth=0.8)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_title("Figure 6.1: Convex hull of bivariate normal sample (n = 15)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig6_1_py.pdf"))
plt.close()
print("Saved output/fig6_1_py.pdf")

# ── ROC comparison: 10-fold cross-validation ──────────────────────────────────
# cv_dat: rows present in Model 1's design matrix (complete cases).
cv_dat = is_rs.loc[m1_fit.model.data.row_labels].copy()
n_cv   = len(cv_dat)

rng_cv = np.random.default_rng(98)
fold_id = rng_cv.integers(0, 10, size=n_cv)  # 10 folds

# NOTE: numpy RNG with seed 98 produces a different fold assignment than
#       R's sample(rep_len(1:K, n), seed=98).  AUCs will be close but not
#       identical; the cross-validation method is equivalent.

y_hat_m0 = np.empty(n_cv)
y_hat_m1 = np.empty(n_cv)

cv_dat = cv_dat.reset_index(drop=True)

print("\nRunning 10-fold CV...")
for j in range(10):
    test_mask  = (fold_id == j)
    train_mask = ~test_mask

    train_df = cv_dat[train_mask]
    test_df  = cv_dat[test_mask]

    fit0 = smf.probit(formula_m0, data=train_df).fit(
        method="newton", maxiter=100, gtol=1e-4, disp=False
    )
    fit1 = smf.probit(formula_m1, data=train_df).fit(
        method="newton", maxiter=100, gtol=1e-4, disp=False
    )
    y_hat_m0[test_mask] = fit0.predict(test_df)
    y_hat_m1[test_mask] = fit1.predict(test_df)

actual = cv_dat["svolik_dem"].values
fpr0, tpr0, _ = roc_curve(actual, y_hat_m0)
fpr1, tpr1, _ = roc_curve(actual, y_hat_m1)
auc_m0 = sk_auc(fpr0, tpr0)
auc_m1 = sk_auc(fpr1, tpr1)
print(f"10-fold CV AUC — Model 0: {auc_m0:.4f}  |  Model 1: {auc_m1:.4f}")

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr0, tpr0, "k-",  linewidth=1.5,
        label=f"Model 0 (no RLE×Trade): AUC={auc_m0:.3f}")
ax.plot(fpr1, tpr1, "k--", linewidth=1.5,
        label=f"Model 1 (RLE×Trade): AUC={auc_m1:.3f}")
ax.plot([0, 1], [0, 1], "grey", linestyle="dashed", linewidth=0.8)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC Curve (10-fold CV): Democratic transitions")
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig6_roc_py.pdf"))
plt.close()
print("Saved output/fig6_roc_py.pdf")

# ── Figure 6.2: Simulation-based predicted probability plot ────────────────────
# Reproduce Figure 6.2: predicted P(transition) across the IQR of world trade,
# comparing Argentina 1980 (low labor endowment) vs China 1980 (high endowment).
#
# Uncertainty: 1000 draws from MVN(coef(m1), HC3-robust VCV), then
# pnorm(X @ beta) for each draw; 2.5/97.5 percentiles form the CI ribbon.
#
# Design matrix is built using patsy with the factor encoding from the training
# data, so that C(xr_reg) dummies align with the fitted model parameters.

trade_q = np.quantile(is_rs["world_trade_gdp_interp"].dropna().unique(),
                      [0.25, 0.75])
trade_span = np.linspace(trade_q[0], trade_q[1], 150)

arg1980 = is_rs.loc[is_rs["oid"] == "ARG1980", "labor_endow"]
chn1980 = is_rs.loc[is_rs["oid"] == "CHN1980", "labor_endow"]
low_endow = np.log(arg1980.iloc[0])
hi_endow  = np.log(chn1980.iloc[0])

props_1980 = is_rs.loc[is_rs["year"] == 1980, "prop_dem_svolik"].unique()[0]
nb_1980    = is_rs.loc[is_rs["year"] == 1980, "nb_dem_prop_sv"].mean()

# xr_reg level: use the 4th category (matching the original script's scenario)
xr_categories = is_rs["xr_reg"].cat.categories
xr_ref_val    = xr_categories[min(3, len(xr_categories) - 1)]  # 0-indexed → level 4

def make_scenario(labor_log, trade_vals):
    n = len(trade_vals)
    log_lab  = np.full(n, labor_log)
    trade    = trade_vals
    lagy_ll  = np.zeros(n)   # svolik_dem_m1 = 0, so all lagged interactions = 0
    lagy_tr  = np.zeros(n)
    # log_labor_x_trade = log(labor_endow) * world_trade_gdp_interp
    log_x_tr = labor_log * trade_vals          # scalar × array
    df = pd.DataFrame({
        "svolik_dem_m1":         np.zeros(n),
        "log_labor_endow":       log_lab,
        "world_trade_gdp_interp": trade,
        "lagy_log_labor":        lagy_ll,
        "lagy_trade":            lagy_tr,
        "prop_dem_svolik":       np.full(n, props_1980),
        "lagy_prop_dem":         np.zeros(n),
        "nb_dem_prop_sv":        np.full(n, nb_1980),
        "lagy_nb_dem":           np.zeros(n),
        "prev_dem_death_sv":     np.zeros(n),
        "lagy_prev_death":       np.zeros(n),
        "communist":             np.zeros(n),
        "xr_reg":                pd.Categorical(
                                     [xr_ref_val] * n,
                                     categories=xr_categories),
        "nb_trans_flag":         np.zeros(n),
        "lagy_growth":           np.zeros(n),
        "log_labor_x_trade":     log_x_tr,
        "lagy_log_labor_x_trade": np.zeros(n),
    })
    return df

scen_lo = make_scenario(low_endow, trade_span)
scen_hi = make_scenario(hi_endow,  trade_span)

# Build design matrices using the factor encoding from the full training data.
# patsy.build_design_matrices() reuses the factor levels and contrast coding
# from the original fit, ensuring column alignment with m1_fit.params even
# when scenario dataframes contain only one level of C(xr_reg) — without this,
# patsy would omit factor levels not present in the scenario data, producing a
# matrix with fewer columns than m1_fit.params and silently wrong predictions.
rhs_formula = formula_m1.split("~", 1)[1].strip()
dm_full = patsy.dmatrix(rhs_formula, data=is_rs, return_type="matrix")
design_info = dm_full.design_info

X_lo = np.asarray(patsy.build_design_matrices([design_info], scen_lo)[0])
X_hi = np.asarray(patsy.build_design_matrices([design_info], scen_hi)[0])

# Verify that the design matrices have the same number of columns as the fitted
# model has parameters.  A mismatch here would make the matrix multiply below
# produce results for a different model than m1_fit.
assert X_lo.shape[1] == len(m1_fit.params), (
    f"Design matrix columns ({X_lo.shape[1]}) != model params ({len(m1_fit.params)}). "
    "Check that patsy design_info was built from the full training data."
)
assert X_hi.shape[1] == len(m1_fit.params), (
    f"Design matrix columns ({X_hi.shape[1]}) != model params ({len(m1_fit.params)}). "
    "Check that patsy design_info was built from the full training data."
)

# 1000 draws from MVN(coef(m1), HC3-robust VCV).
# m1_fit.cov_params() returns the HC3 VCV because cov_type='HC3' was passed
# to .fit() above.
rng_sim = np.random.default_rng(98)
m1_coef = m1_fit.params.values
m1_vcov = m1_fit.cov_params()
Betas   = rng_sim.multivariate_normal(mean=m1_coef, cov=m1_vcov, size=1000)

# Predicted probabilities: shape (150, 1000)
p_lo = ndtr(X_lo @ Betas.T)
p_hi = ndtr(X_hi @ Betas.T)

fig, ax = plt.subplots(figsize=(6, 5))

for p_mat, color, linestyle, label in [
    (p_lo, "black",  "solid",  "Labor scarce (Argentina)"),
    (p_hi, "0.40",   "dashed", "Labor abundant (China)")
]:
    mean_p = p_mat.mean(axis=1)
    lo_p   = np.percentile(p_mat, 2.5,  axis=1)
    hi_p   = np.percentile(p_mat, 97.5, axis=1)
    ax.fill_between(trade_span, lo_p, hi_p, color=color, alpha=0.15)
    ax.plot(trade_span, mean_p, color=color, linestyle=linestyle,
            linewidth=1.5, label=label)

ax.set_ylim(0, 0.10)
ax.set_xlabel("World trade, % of world GDP")
ax.set_ylabel("Predicted probability")
ax.set_title("Figure 6.2: Predicted P(democratic transition)\n"
             "Shaded band = 95% CI from 1000 MVN draws")
ax.legend(loc="upper right", frameon=False, fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig6_2_py.pdf"))
plt.close()
print("Saved output/fig6_2_py.pdf")


print("\nChapter 6 (Python) complete.")
