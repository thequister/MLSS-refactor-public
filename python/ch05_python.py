#!/usr/bin/env python3
"""
Chapter 5: Model Fit, Selection, and Validation — Python Edition

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Python translation of ch05_tidyverse.R.

Covers:
  - Table 5.1: Fearon & Laitin (2003) civil war onset logit
  - Figure 5.2: In-sample vs out-of-sample ROC curves
  - Table 5.2: Rose / Tomz-Goldstein-Rivers trade gravity OLS w/ clustered SEs
  - Table 5.3: 5-fold cross-validation MSEs

Translation notes:
  haven::read_dta()              -> pandas.read_stata()
  read.csv()                     -> pandas.read_csv()
  glm(family=binomial)           -> statsmodels.formula.api.logit()
  lm() + sandwich::vcovCL()      -> statsmodels OLS + get_robustcov_results(cluster)
  pROC::roc() + ggroc()          -> sklearn.metrics.roc_curve + matplotlib
  crossval::crossval()           -> sklearn.model_selection.KFold + numpy lsfit
  modelsummary()                 -> fit.summary2()

Run from the project root directory.
"""

import os
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.metrics import roc_curve, auc as sk_auc
from sklearn.model_selection import KFold

# ── Data setup ────────────────────────────────────────────────────────────────
zip_path = os.path.join("data", "ch5data-13.zip")
csv_path = os.path.join("data", "ch5data", "flmdw.csv")
dta_path = os.path.join("data", "ch5data", "TGR2007.dta")

if not os.path.exists(csv_path):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Expected {zip_path}. Run from the project root.")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall("data")
    print("Extracted ch5data-13.zip to data/ch5data/")

os.makedirs("output", exist_ok=True)

# ── Table 5.1: Fearon & Laitin (2003) Civil War Onset ─────────────────────────
# The CSV has a spurious index column at position 0; drop it.
flmdw = pd.read_csv(csv_path).iloc[:, 1:]

print(f"flmdw: {flmdw.shape[0]} rows × {flmdw.shape[1]} cols")

fl_formula = (
    "onset ~ warl + gdpenl + lpopl1 + lmtnest + ncontig + "
    "Oil + nwstate + instab + polity2l + ethfrac + relfrac"
)
fl_fit = smf.logit(fl_formula, data=flmdw).fit(disp=False)
print("\n### Table 5.1: Fearon & Laitin Civil War Onset ###")
print(fl_fit.summary2())

# ── Figure 5.2: In-sample vs Out-of-sample ROC ────────────────────────────────
# Matches R: set.seed(123) then 50/50 random split; fit on each half, predict
# on the other, then swap so every row has both IS and OOS predictions.
#
# NOTE: numpy RNG with seed 123 gives a different split from R's set.seed(123).
#       The AUC values will differ slightly from R.  The method is equivalent.
rng = np.random.default_rng(123)
n_fl = len(flmdw)
idx  = np.arange(n_fl)
rng.shuffle(idx)
train_idx = idx[: n_fl // 2]
test_idx  = idx[n_fl // 2 :]

fl_train = flmdw.iloc[train_idx].reset_index(drop=True)
fl_test  = flmdw.iloc[test_idx].reset_index(drop=True)

# Predictors list
pred_cols = ["warl", "gdpenl", "lpopl1", "lmtnest", "ncontig",
             "Oil", "nwstate", "instab", "polity2l", "ethfrac", "relfrac"]

def fit_logit(df):
    return smf.logit(fl_formula, data=df).fit(disp=False)

fit1 = fit_logit(fl_train)
pi_is_train  = fit1.predict(fl_train)
pi_oos_test  = fit1.predict(fl_test)

fit2 = fit_logit(fl_test)
pi_is_test   = fit2.predict(fl_test)
pi_oos_train = fit2.predict(fl_train)

# Assemble into original-order arrays
pi_is  = np.empty(n_fl)
pi_oos = np.empty(n_fl)
pi_is[train_idx]  = pi_is_train.values
pi_is[test_idx]   = pi_is_test.values
pi_oos[train_idx] = pi_oos_train.values
pi_oos[test_idx]  = pi_oos_test.values

actual = flmdw["onset"].values
fpr_is,  tpr_is,  _ = roc_curve(actual, pi_is)
fpr_oos, tpr_oos, _ = roc_curve(actual, pi_oos)
auc_is  = sk_auc(fpr_is,  tpr_is)
auc_oos = sk_auc(fpr_oos, tpr_oos)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr_is,  tpr_is,  "k-",  linewidth=2, label="In-sample")
ax.plot(fpr_oos, tpr_oos, "k--", linewidth=2, label="Out-of-sample")
ax.plot([0, 1], [0, 1], "grey", linestyle="dashed", linewidth=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Figure 5.2: In-sample vs Out-of-sample ROC — Civil War")
ax.legend(loc="lower right", frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig5_2_py.pdf"))
plt.close()
print("Saved output/fig5_2_py.pdf")

# ── Trade / Gravity Model Data (Tomz, Goldstein & Rivers 2007) ────────────────
# Load only the columns used by the four models to limit memory.
tgr_cols = [
    "ltrade", "ldist", "lrgdp", "lrgdppc", "year",
    "gattff", "gattfn", "gattnn", "gattfo", "gattno",
    "bothin", "onein",
    "gsp", "regional", "custrict", "comlang", "border",
    "landl", "island", "lareap", "comcol", "curcol", "colony", "comctry",
    "dyad",
]
print("\nLoading TGR2007.dta — this may take a moment…")
tgr = pd.read_stata(dta_path, columns=tgr_cols, convert_categoricals=False)
tgr["year_f"] = tgr["year"].astype("category")
print(f"TGR: {tgr.shape[0]} rows, years {int(tgr.year.min())}–{int(tgr.year.max())}")

# ── K-Fold Cross-Validation Helper ────────────────────────────────────────────
# Mirrors kfold_mse() in R: uses np.linalg.lstsq (equivalent to lsfit).
# X does NOT include an intercept; np.column_stack([1,X]) is used for predict.
def kfold_mse(X, y, k=5, seed=123):
    kf  = KFold(n_splits=k, shuffle=True, random_state=seed)
    preds = np.empty(len(y))
    fold_mses = []
    for train_i, test_i in kf.split(X):
        X_tr, y_tr = X[train_i], y[train_i]
        X_te, y_te = X[test_i],  y[test_i]
        coef, _, _, _ = np.linalg.lstsq(
            np.column_stack([np.ones(len(y_tr)), X_tr]), y_tr, rcond=None
        )
        pred_te = np.column_stack([np.ones(len(y_te)), X_te]) @ coef
        preds[test_i] = pred_te
        fold_mses.append(np.mean((pred_te - y_te) ** 2))
    mse    = float(np.mean((preds - y) ** 2))
    mse_se = float(np.std(fold_mses, ddof=1) / np.sqrt(k))
    return {"cv_fit": preds, "mse": mse, "mse_se": mse_se}

# ── OLS Model Helper ──────────────────────────────────────────────────────────
def fit_ols_clustered(formula, df, cluster_col):
    """Fit OLS via statsmodels formula API, return fit with cluster-robust SEs."""
    res = smf.ols(formula, data=df).fit()
    res_cl = res.get_robustcov_results(
        cov_type="cluster", groups=df[cluster_col], use_correction=True
    )
    return res, res_cl

# ── Table 5.2: Trade Gravity Model Replications ───────────────────────────────
print("\nFitting gravity models…")

f_basic     = "ltrade ~ ldist + lrgdp + lrgdppc + C(year)"
f_basic_wto = ("ltrade ~ ldist + lrgdp + lrgdppc + C(year) "
               "+ gattff + gattfn + gattnn + gattfo + gattno")
f_default   = ("ltrade ~ gsp + ldist + lrgdp + lrgdppc + C(year) "
               "+ regional + custrict + comlang + border + landl + island "
               "+ lareap + comcol + curcol + colony + comctry")
f_TGR3      = ("ltrade ~ gattff + gattfn + gattnn + gattfo + gattno + gsp "
               "+ ldist + lrgdp + lrgdppc + C(year) + regional + custrict "
               "+ comlang + border + landl + island + lareap + comcol "
               "+ curcol + colony + comctry")

# Fit each model (plain OLS first, then compute cluster-robust SEs)
lm_basic,     lm_basic_cl     = fit_ols_clustered(f_basic,     tgr, "dyad")
lm_basic_wto, lm_basic_wto_cl = fit_ols_clustered(f_basic_wto, tgr, "dyad")
lm_default,   lm_default_cl   = fit_ols_clustered(f_default,   tgr, "dyad")
lm_TGR3,      lm_TGR3_cl      = fit_ols_clustered(f_TGR3,      tgr, "dyad")

print("\n### Table 5.2: TGR3 model (cluster-robust SEs) ###")
print(lm_TGR3_cl.summary())

# In-sample RMSE for each model
for name, m in [("Basic", lm_basic), ("Basic+WTO", lm_basic_wto),
                ("Default", lm_default), ("TGR3", lm_TGR3)]:
    rmse = float(np.sqrt(np.mean(m.resid ** 2)))
    print(f"  {name}: R²={m.rsquared:.4f}  RMSE={rmse:.4f}  AIC={m.aic:.2f}")

# ── Table 5.3: 5-Fold Cross-Validation MSEs ───────────────────────────────────
# Build design matrices (intercept-free; np.linalg.lstsq prepends its own).
print("\nRunning 5-fold CV (full data)…")

def make_X(formula, df):
    """Create X matrix from a patsy-style formula (excludes intercept)."""
    import patsy
    y_dm, X_dm = patsy.dmatrices(formula + " - 1", df, return_type="matrix")
    return np.asarray(X_dm)

y_trade = tgr["ltrade"].values

X_simple     = make_X("ltrade ~ ldist + lrgdp + lrgdppc + C(year)", tgr)
X_simple_wto = make_X("ltrade ~ ldist + lrgdp + lrgdppc + C(year) "
                       "+ gattff + gattfn + gattnn + gattfo + gattno", tgr)
X_base       = make_X(f_default, tgr)
X_TGR3       = make_X(f_TGR3,   tgr)

cv_simple     = kfold_mse(X_simple,     y_trade)
cv_simple_wto = kfold_mse(X_simple_wto, y_trade)
cv_base       = kfold_mse(X_base,       y_trade)
cv_TGR3       = kfold_mse(X_TGR3,       y_trade)

print("\n### Table 5.3: 5-Fold CV — Full Data (1948–1999) ###")
for name, cv in [("Simple gravity",       cv_simple),
                 ("Simple gravity + WTO", cv_simple_wto),
                 ("Full gravity (no WTO)", cv_base),
                 ("TGR3 (full)",          cv_TGR3)]:
    print(f"  {name}: CV MSE={cv['mse']:.4f}  SE={cv['mse_se']:.4f}")

# Early period (year < 1967)
print("\nRunning 5-fold CV (early period: 1948–1966)…")
tgr_early = tgr[tgr["year"] < 1967].copy()
y_early   = tgr_early["ltrade"].values

X_simple_e     = make_X("ltrade ~ ldist + lrgdp + lrgdppc + C(year)", tgr_early)
X_simple_wto_e = make_X("ltrade ~ ldist + lrgdp + lrgdppc + C(year) "
                         "+ gattff + gattfn + gattnn + gattfo + gattno", tgr_early)
X_base_e       = make_X(f_default, tgr_early)
X_TGR3_e       = make_X(f_TGR3,   tgr_early)

cv_simple_e     = kfold_mse(X_simple_e,     y_early)
cv_simple_wto_e = kfold_mse(X_simple_wto_e, y_early)
cv_base_e       = kfold_mse(X_base_e,       y_early)
cv_TGR3_e       = kfold_mse(X_TGR3_e,       y_early)

print("\n### Table 5.3: 5-Fold CV — Early Period (1948–1966) ###")
for name, cv in [("Simple gravity",       cv_simple_e),
                 ("Simple gravity + WTO", cv_simple_wto_e),
                 ("Full gravity (no WTO)", cv_base_e),
                 ("TGR3 (full)",          cv_TGR3_e)]:
    print(f"  {name}: CV MSE={cv['mse']:.4f}  SE={cv['mse_se']:.4f}")


print("\nChapter 5 (Python) complete.")
