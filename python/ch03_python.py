#!/usr/bin/env python3
"""
ch03_python.py
Python translation of Chapter 3: Binary Outcome Models

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Requirements:
    pip install pandas numpy scipy statsmodels matplotlib seaborn scikit-learn

Run from the project root so data/ paths resolve correctly.

Translation notes:
  foreign/haven::read_dta()  -> pandas.read_stata()
  DataCombine::slide()        -> pandas groupby().shift()
  car::recode()               -> numpy.where()
  arm::inv.logit()            -> scipy.special.expit()
  MASS::mvrnorm()             -> numpy.random.multivariate_normal()
  glm(family=binomial)        -> statsmodels.formula.api.logit/probit
  glm(family=binomial,cloglog)-> statsmodels GLM with CLogLog link
  sandwich::vcovCL()          -> fit.get_robustcov_results(cov_type='cluster')
  ROCR                        -> sklearn.metrics.roc_curve
  xtable/stargazer            -> print(fit.summary2())
  base R plots                -> matplotlib / seaborn

NOT translated (no Python equivalent):
  glmx::hetglm()              -- heteroskedastic probit; section skipped

Faithfully replicated:
  separationplot::separationplot()  -- Figure 3.6 (see separation_plot() docstring)

Encoding note:
  The tidyverse R script uses as.integer(college_woman), yielding the same
  0 = no college / 1 = college encoding as Python.  Both implementations
  produce identical coefficients, fitted values, and log-likelihoods.
  No sign flip occurs.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")          # non-interactive backend; remove for live plots
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

np.random.seed(123)

# ── Helper: Hessian via central finite differences ────────────────────────────
def numerical_hessian(f, x, args=(), eps=1e-5):
    """Return the n×n Hessian of f(x, *args) by central differences."""
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            xpp = x.copy(); xpp[i] += eps; xpp[j] += eps
            xpm = x.copy(); xpm[i] += eps; xpm[j] -= eps
            xmp = x.copy(); xmp[i] -= eps; xmp[j] += eps
            xmm = x.copy(); xmm[i] -= eps; xmm[j] -= eps
            H[i, j] = (f(xpp, *args) - f(xpm, *args)
                       - f(xmp, *args) + f(xmm, *args)) / (4 * eps ** 2)
            H[j, i] = H[i, j]
    return H


# ─────────────────────────────────────────────────────────────────────────────
# DATA: Labor Force Participation (Long 1997 / Mroz 1987)
# ─────────────────────────────────────────────────────────────────────────────
# convert_categoricals=False keeps Stata labeled integers as numeric codes,
# avoiding ambiguity in how Python interprets the labels vs R's factor encoding.
lfp_raw = pd.read_stata(os.path.join("data", "ch3data", "binlfp2.dta"), convert_categoricals=False)

lfp = lfp_raw.copy()
lfp.columns = ["LFP", "young_kids", "school_kids", "age",
               "college_woman", "college_man", "wage", "income"]

# Binary outcome: in Long's dataset, LFP = 1 means in labour force.
# With convert_categoricals=False, the column is numeric (0/1).
lfp["lfpbin"] = lfp["LFP"].astype(float).astype(int)

# college_woman: numeric 0/1 (0 = no college, 1 = college).
# Tidyverse R uses the same as.integer(0/1) encoding; coefficients match directly.
lfp["college_woman"] = lfp["college_woman"].astype(float).astype(int)

# ── Tables 3.1–3.3: Descriptive tables ───────────────────────────────────────
print("\n### Table 3.1 Part A ###")
tbl3_1a = pd.DataFrame({
    "gender":   ["M","M","M","F","F","F","M","M","M"],
    "employed": ["yes","no","no","yes","no","no","no","no","yes"],
    "voted":    ["no","yes","no","no","no","yes","yes","yes","yes"]
})
print(tbl3_1a.to_string(index=False))

print("\n### Table 3.1 Part B ###")
tbl3_1b = pd.DataFrame({
    "(Gender, Employed)": ["(M, yes)","(M, no)","(F, yes)","(F, no)"],
    "Class Size": [2, 4, 1, 2],
    "Voted":      [1, 3, 0, 1]
})
print(tbl3_1b.to_string(index=False))

print("\n### Table 3.2 ###")
tbl3_2 = pd.DataFrame({
    "Variable":    ["LFP","young_kids","school_kids","age",
                    "college_woman","college_man","wage","income"],
    "Description": [
        "1 if in paid labor force; else 0",
        "Number of children younger than 6",
        "Number of children ages 6 to 18",
        "Age in years",
        "1 if attended college; else 0",
        "1 if nonwife attended college; else 0",
        "Log of woman's estimated wage rate",
        "Family income, excluding woman's wages"
    ]
})
print(tbl3_2.to_string(index=False))

print("\n### Table 3.3: LFP by Young Children ###")
yk = np.minimum(lfp["young_kids"].values, 3)
yk_ct = pd.crosstab(lfp["lfpbin"], yk)
yk_ct.index = ["No", "Yes"]
yk_ct.index.name = None
odds_row = pd.DataFrame(
    [yk_ct.loc["Yes"] / yk_ct.loc["No"]], index=["Odds"]
)
print(pd.concat([yk_ct, odds_row]).round(3))

# ── Table 3.4: Linear Probability Model ───────────────────────────────────────
# smf.ols() is the statsmodels equivalent of R's lm()
lpm = smf.ols(
    "lfpbin ~ young_kids + school_kids + age + college_woman + wage",
    data=lfp
).fit()
print("\n### Table 3.4: Linear Probability Model ###")
print(lpm.summary2().tables[1].round(4))

# ── Figure 3.1: LPM Diagnostics ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].scatter(lpm.fittedvalues, lfp["lfpbin"], alpha=0.3, s=8)
coefs = np.polyfit(lpm.fittedvalues, lfp["lfpbin"], 1)
x_line = np.linspace(lpm.fittedvalues.min(), lpm.fittedvalues.max(), 100)
axes[0].plot(x_line, np.polyval(coefs, x_line), "k-", linewidth=1.5)
axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["No", "Yes"])
axes[0].set_xlabel("Fitted"); axes[0].set_ylabel("LFP")
axes[0].set_title("Actual vs Predicted")
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

axes[1].scatter(lpm.fittedvalues, lpm.resid, alpha=0.3, s=8)
axes[1].axhline(0, linestyle="--", color="grey", linewidth=1)
axes[1].set_xlabel("Fitted"); axes[1].set_ylabel("Residuals")
axes[1].set_title("Residuals vs Fitted")
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

stats.probplot(lpm.resid, plot=axes[2])
axes[2].set_title("Normal Q-Q")
axes[2].spines["top"].set_visible(False)
axes[2].spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_1_py.pdf"), bbox_inches="tight")
plt.close()

# ── Figure 3.2: Inverse Logit ─────────────────────────────────────────────────
# scipy.special.expit() == plogis() == arm::inv.logit()
x_seq = np.linspace(-5, 5, 101)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(x_seq, special.expit(x_seq), "k-", linewidth=1.5)
ax.axvline(0, color="slateblue", linestyle="dotted", ymax=0.5)
ax.axhline(0.5, color="slateblue", linestyle="dotted", xmax=0.5)
ax.annotate("slope = 1/4", xy=(0.4, 0.52), rotation=52,
            color="slateblue", fontsize=9)
ax.set_xlabel(r"$x_i^T\beta$")
ax.set_ylabel(r"$\mathrm{logit}^{-1}(x_i^T\beta)$")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_2_py.pdf"), bbox_inches="tight")
plt.close()

# ── Code Example 3.2 / Table 3.5: Logit via statsmodels ──────────────────────
# smf.logit() is the statsmodels equivalent of R's glm(family=binomial("logit"))
fit_glm = smf.logit(
    "lfpbin ~ young_kids + school_kids + age + college_woman + wage",
    data=lfp
).fit(disp=False)

print("\n### Table 3.5: Logit — Labour Force Participation ###")
print(fit_glm.summary2().tables[1].round(4))

# ── Table 3.5: Manual MLE via scipy.optimize.minimize ────────────────────────
# Replicates the hand-rolled binreg() function from the original R script.
# scipy.optimize.minimize(..., method='BFGS') replaces R's optim(..., method='BFGS')
X_mat = sm.add_constant(
    lfp[["young_kids", "school_kids", "age", "college_woman", "wage"]].values
).astype(float)
y_vec = lfp["lfpbin"].values.astype(float)


def neg_log_lik(beta, X, y):
    p = special.expit(X @ beta)
    return -np.sum(y * np.log(p + 1e-15) + (1 - y) * np.log(1 - p + 1e-15))


def gradient(beta, X, y):
    p = special.expit(X @ beta)
    return -np.sum((y - p)[:, None] * X, axis=0)

# note small epsilon to prevent log(0) = -inf when predicted 
# probabilities hit the boundary (p=0 or p=1) during optimization.
# This is a standard guard against numerical instability in MLE —
# see Chapter 4 for discussion of boundary pathologies.

mle_result = optimize.minimize(
    neg_log_lik, x0=np.zeros(X_mat.shape[1]),
    args=(X_mat, y_vec), jac=gradient,
    method="BFGS", options={"maxiter": 10000}
)

# Hessian-based SEs: numerical_hessian() replaces optim(..., hessian=TRUE)
H = numerical_hessian(neg_log_lik, mle_result.x, args=(X_mat, y_vec))
mle_se = np.sqrt(np.diag(np.linalg.inv(H)))
mle_coef = mle_result.x

print("\n### Table 3.5: Manual MLE coefficients ###")
coef_names = ["Intercept", "young_kids", "school_kids", "age",
              "college_woman", "wage"]
for name, c, s in zip(coef_names, mle_coef, mle_se):
    print(f"  {name:<22}  {c:8.4f}  (SE = {s:.4f})")

# ── Table 3.7: Variance-Covariance Matrix ─────────────────────────────────────
# fit.cov_params() is the statsmodels equivalent of R's vcov(fit.glm)
print("\n### Table 3.7: VCV Matrix ###")
print(fit_glm.cov_params().round(4))

# ── Table 3.8: Coburn Amendment Replication ───────────────────────────────────
repl_df = pd.read_stata(os.path.join("data", "ch3data", "coburn.dta"), convert_categoricals=False)

simple_fit = smf.logit("voteno ~ democrat", data=repl_df).fit(disp=False)

# Explicit full formula; replaces R's update(simple.logit.fit, .~. + ...)
repl_fit = smf.logit(
    "voteno ~ democrat + female + poliscimajor + top20phd + top50phd + "
    "phdprograms + advancedpercent + petitioners + nsfgrants + "
    "yearstoelection + hhsera + seniority",
    data=repl_df
).fit(disp=False)

print("\n### Table 3.8: Coburn Simple Logit ###")
print(simple_fit.summary2().tables[1].round(3))
print("\n### Table 3.8: Coburn Full Logit ###")
print(repl_fit.summary2().tables[1].round(3))

# ── Figure 3.3: Predicted Probabilities — Wages, Children, LFP ───────────────
# numpy.random.multivariate_normal() replaces MASS::mvrnorm()
# special.expit() replaces arm::inv.logit()
wage_range = np.arange(lfp["wage"].min(), lfp["wage"].max(), 0.1)

def make_X_pred(young_kids_val):
    n = len(wage_range)
    return np.column_stack([
        np.ones(n),
        np.full(n, young_kids_val),
        np.full(n, np.median(lfp["school_kids"])),
        np.full(n, np.median(lfp["age"])),
        np.zeros(n),    # college_woman = 0
        wage_range
    ])

X_lo, X_hi = make_X_pred(0), make_X_pred(1)

B_tilde = np.random.multivariate_normal(
    fit_glm.params.values, fit_glm.cov_params().values, size=1000
)

def sim_quantiles(B, X):
    return np.quantile(special.expit(B @ X.T), [0.025, 0.5, 0.975], axis=0)

q_lo = sim_quantiles(B_tilde, X_lo)
q_hi = sim_quantiles(B_tilde, X_hi)

fig, ax = plt.subplots(figsize=(6, 5))
ax.fill_between(wage_range, q_lo[0], q_lo[2], alpha=0.2, color="grey")
ax.fill_between(wage_range, q_hi[0], q_hi[2], alpha=0.2, color="grey")
ax.plot(wage_range, q_lo[1], "k-",  linewidth=1.5, label="No Young Children")
ax.plot(wage_range, q_hi[1], "k--", linewidth=1.5, label="One Young Child")
ax.set_ylim(0, 0.9)
ax.set_xlabel("Wage index")
ax.set_ylabel("Predicted Probability of LFP")
ax.set_title("Figure 3.3: Wages, Children, and LFP")
ax.legend(loc="upper left"); ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_3_py.pdf"), bbox_inches="tight")
plt.close()

# ── Figure 3.4: Coefficient Plot ─────────────────────────────────────────────
# broom::tidy() + ggplot2 -> direct extraction + matplotlib
label_map = {
    "democrat":        "Democrat",
    "female":          "Gender (Female)",
    "poliscimajor":    "Poli Sci Major",
    "top20phd":        "Top 20 PhD Programs",
    "top50phd":        "Top 50 PhD Programs",
    "phdprograms":     "Total PhD Programs",
    "advancedpercent": "% Advanced Degrees",
    "petitioners":     "Amendment Petitioners",
    "nsfgrants":       "NSF Grants 2008",
    "yearstoelection": "Years to Election",
    "hhsera":          "Labor HHS Subcommittee",
    "seniority":       "Seniority",
}

def coef_df(fit, model_label):
    ci = fit.conf_int()
    rows = [
        {"term":     label_map.get(t, t),
         "estimate": fit.params[t],
         "ci_low":   ci.loc[t, 0],
         "ci_high":  ci.loc[t, 1],
         "model":    model_label}
        for t in fit.params.index if t != "Intercept"
    ]
    return pd.DataFrame(rows)

coefs = pd.concat([
    coef_df(repl_fit,   "Full Model"),
    coef_df(simple_fit, "Party Only")
])

full_terms = coefs[coefs["model"] == "Full Model"]["term"].tolist()
colors = {"Full Model": "black", "Party Only": "grey"}
dodge  = {"Full Model": 0.0,     "Party Only": 0.25}

fig, ax = plt.subplots(figsize=(7, 6))
for model_name, grp in coefs.groupby("model"):
    y_pos = [full_terms.index(t) + dodge[model_name]
             if t in full_terms else 0 for t in grp["term"]]
    ax.scatter(grp["estimate"], y_pos, color=colors[model_name],
               zorder=3, label=model_name)
    ax.hlines(y_pos, grp["ci_low"], grp["ci_high"],
              color=colors[model_name], linewidth=1.5)

ax.set_yticks(range(len(full_terms)))
ax.set_yticklabels(full_terms)
ax.axvline(0, linestyle="--", color="grey", linewidth=0.8)
ax.set_xlabel("Coefficient estimate (95% CI)")
ax.set_title("Figure 3.4: Coburn Amendment Coefficients")
ax.legend(); ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_4_py.pdf"), bbox_inches="tight")
plt.close()

# ── Table 3.9: Brier Score and Confusion Matrix ───────────────────────────────
# verification::brier(obs, pred) == mean((pred - obs)**2)
predicted  = repl_fit.predict()
pred_simp  = simple_fit.predict()
actual_cob = repl_fit.model.endog.astype(int)

brier = lambda obs, pred: float(np.mean((pred - obs) ** 2))

print("\n### Table 3.9: Brier Scores ###")
print(f"  Full model:  {brier(actual_cob, predicted):.4f}")
print(f"  Party-only:  {brier(actual_cob, pred_simp):.4f}")
pred_class = (predicted >= 0.5).astype(int)
print("\nConfusion matrix (threshold = 0.5):")
print(pd.crosstab(pred_class, actual_cob,
                  rownames=["Predicted"], colnames=["Observed"]))

# ── Figure 3.5: ROC Curves ───────────────────────────────────────────────────
# sklearn.metrics.roc_curve replaces ROCR
fpr_full, tpr_full, _ = roc_curve(actual_cob, predicted)
fpr_simp, tpr_simp, _ = roc_curve(actual_cob, pred_simp)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr_full, tpr_full, "k-",        linewidth=1.5, label="Full")
ax.plot(fpr_simp, tpr_simp, color="grey", linewidth=1.5, label="Party")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Figure 3.5: ROC Curves — Coburn Models")
ax.legend(); ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_5_py.pdf"), bbox_inches="tight")
plt.close()

# ── Figure 3.6: Separation Plot ──────────────────────────────────────────────
def separation_plot(pred, obs, title, ax, lwd1=0.5, lwd2=0.5):
    """Replicates separationplot::separationplot() (type="line", zerosfirst=T).

    See R source via: library(separationplot); separationplot

    R algorithm (defaults type="line", line=T, shuffle=T, zerosfirst=T,
    col0="#FEF0D9", col1="#E34A33"):
      1. resultsmatrix <- data.frame(pred, actual)
      2. shuffle=T: set.seed(1); permute rows (a tie-breaker only — with
         continuous predicted probabilities there are no ties, so a plain
         stable sort by pred is numerically identical and is used here).
      3. order by pred ascending; position <- 1:rows
      4. draw a vertical segment (y 0->1) at each position, coloured col0 for
         non-events (actual==0) then col1 for events (actual==1) on top
         (zerosfirst=T). Non-overlapping columns, so per-column colour suffices.
      5. line=T: overlay lines(1:rows, pred, lwd=lwd2) — the sorted predicted
         probabilities as a black curve.
      6. plot region ylim=c(-0.1, 1).
    lwd1 is R's segment line width (the event/non-event band, drawn here as
    full-width bars); lwd2 is the predicted-probability line width.
    """
    df = pd.DataFrame({"pred": pred, "actual": obs}).sort_values(
        "pred", kind="stable").reset_index(drop=True)
    col0, col1 = "#FEF0D9", "#E34A33"     # R defaults for non-events / events
    bar_colors = [col1 if a == 1 else col0 for a in df["actual"]]
    ax.bar(range(len(df)), 1, bottom=0, color=bar_colors, width=1,
           linewidth=lwd1, edgecolor="none")
    ax.plot(range(len(df)), df["pred"], color="black", linewidth=lwd2)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.5, len(df) - 0.5)
    ax.set_ylim(-0.1, 1)
    ax.axis("off")

fig, axes = plt.subplots(2, 1, figsize=(8, 3))
# lwd values match the original R calls (Chapter_3-13.R lines 316-323):
#   party-only: lwd1=0.9   |   full: lwd1=1, lwd2=1
separation_plot(pred_simp, actual_cob, "Party-only Model", axes[0], lwd1=0.9)
separation_plot(predicted, actual_cob, "Full Model",       axes[1], lwd1=1, lwd2=1)
plt.suptitle("Figure 3.6: Separation Plots", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_6_py.pdf"), bbox_inches="tight")
plt.close()

# ── Table 3.10: Odds Ratios ───────────────────────────────────────────────────
# tidy(exponentiate=TRUE) -> np.exp(params) + np.exp(conf_int())
ci = repl_fit.conf_int()
or_df = pd.DataFrame({
    "OR":      np.exp(repl_fit.params),
    "CI low":  np.exp(ci[0]),
    "CI high": np.exp(ci[1])
}).drop("Intercept", errors="ignore")
print("\n### Table 3.10: Odds Ratios ###")
print(or_df.rename(index=label_map).round(3))

# ── Figure 3.7: Predicted Probabilities — Coburn ─────────────────────────────
def make_simdata(dem_val):
    base = {
        "female":          float(repl_df["female"].min()),
        "poliscimajor":    float(repl_df["poliscimajor"].max()),
        "top20phd":        float(repl_df["top20phd"].mean()),
        "top50phd":        float(repl_df["top50phd"].mean()),
        "phdprograms":     float(repl_df["phdprograms"].mean()),
        "advancedpercent": float(repl_df["advancedpercent"].mean()),
        "petitioners":     float(repl_df["petitioners"].mean()),
        "nsfgrants":       float(repl_df["nsfgrants"].min()),
        "hhsera":          float(repl_df["hhsera"].max()),
        "seniority":       float(repl_df["hhsera"].min()),
        "democrat":        int(dem_val),
    }
    rows = []
    for yrs in [1, 3, 5]:
        row = dict(base); row["yearstoelection"] = yrs
        rows.append(row)
    return pd.DataFrame(rows)


def predict_with_ci(newdat, fit):
    """Delta-method CIs on the probability scale."""
    # Manually prepend a column of ones for the intercept.
    # sm.add_constant() can silently skip adding the constant when all rows
    # share the same value in a predictor column (e.g. democrat=1 for all rows
    # in make_simdata(1)), giving the wrong matrix shape.
    _pred_cols = ["democrat", "female", "poliscimajor", "top20phd", "top50phd",
                  "phdprograms", "advancedpercent", "petitioners", "nsfgrants",
                  "yearstoelection", "hhsera", "seniority"]
    X_vals = newdat[_pred_cols].values.astype(float)
    Xmat = np.column_stack([np.ones(len(X_vals)), X_vals])
    eta    = Xmat @ fit.params.values
    V      = fit.cov_params().values
    se_eta = np.sqrt(np.einsum("ij,jk,ik->i", Xmat, V, Xmat))
    return pd.DataFrame({
        "yearstoelection": newdat["yearstoelection"].values,
        "predicted_prob":  special.expit(eta),
        "LL":              special.expit(eta - 1.96 * se_eta),
        "UL":              special.expit(eta + 1.96 * se_eta),
    })


sim_dem = predict_with_ci(make_simdata(1), repl_fit)
sim_rep = predict_with_ci(make_simdata(0), repl_fit)

fig, ax = plt.subplots(figsize=(5, 5))
for row in sim_dem.itertuples():
    ax.errorbar(row.yearstoelection, row.predicted_prob,
                yerr=[[row.predicted_prob - row.LL], [row.UL - row.predicted_prob]],
                fmt="o", color="grey", capsize=4)
ax.plot(sim_dem["yearstoelection"], sim_dem["predicted_prob"],
        "--", color="grey", label="Democrats")
for row in sim_rep.itertuples():
    ax.errorbar(row.yearstoelection + 0.15, row.predicted_prob,
                yerr=[[row.predicted_prob - row.LL], [row.UL - row.predicted_prob]],
                fmt="s", color="black", capsize=4)
ax.plot(sim_rep["yearstoelection"] + 0.15, sim_rep["predicted_prob"],
        "--", color="black", label="Other")
ax.set_xlabel("Years to Election"); ax.set_ylabel("P(Nay Vote)")
ax.set_title("Figure 3.7: Coburn Amendment")
ax.set_ylim(0, 1.1); ax.legend(); ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_7_py.pdf"), bbox_inches="tight")
plt.close()

# ── Figure 3.8: Binary Link Functions ────────────────────────────────────────
# VGAM::cloglog(x, inverse=TRUE) -> 1 - exp(-exp(x))
inv_cloglog = lambda x: 1 - np.exp(-np.exp(x))

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(x_seq, special.expit(x_seq), "k--", linewidth=1.5, label="logit")
ax.plot(x_seq, stats.norm.cdf(x_seq),  color="grey", linewidth=1.5, label="probit")
ax.plot(x_seq, inv_cloglog(x_seq),     "k-",  linewidth=2.0, label="cloglog")
ax.set_xlabel(r"$x_i^T\beta$"); ax.set_ylabel(r"$\theta$")
ax.set_title("Figure 3.8: Binary Link Functions")
ax.legend(); ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_8_py.pdf"), bbox_inches="tight")
plt.close()

# ── Table 3.11: Cook & Savun (2016) Replication ──────────────────────────────
print("\nLoading MilitaryRegimes_CS_JPR.dta ...")
mydata = pd.read_stata(os.path.join("data", "ch3data", "MilitaryRegimes_CS_JPR.dta"), convert_categoricals=False)

# dplyr::lag() -> pandas groupby().shift()
mydata = mydata.sort_values(["ccode", "year"]).copy()
mydata["gdpLag"] = mydata.groupby("ccode")["ln_gdp"].shift(1)
mydata["popLag"] = mydata.groupby("ccode")["ln_pop"].shift(1)

mydata_sel = mydata[mydata["gwf_demo_plus"] == 1].copy()

# Rename spline columns (R positions 62-64 = Python 0-indexed 61-63)
if mydata_sel.shape[1] >= 64:
    cols = list(mydata_sel.columns)
    cols[61], cols[62], cols[63] = "spline1", "spline2", "spline3"
    mydata_sel.columns = cols

# Select columns matching R's: c(1:5, 11, 32, 33, 36, 61:64)
# R's 1-based indices -> Python 0-based: subtract 1
pos_cols = list(range(5)) + [10, 31, 32, 35, 60, 61, 62, 63]
small_df = mydata_sel.iloc[:, pos_cols].copy()
small_df.columns = ["c1", "c2", "c3", "c4", "c5",
                    "onset", "military", "party", "personal",
                    "peaceyrs", "spline1", "spline2", "spline3"]

# Attach the computed lag variables and the cluster ID by name (robust to
# unknown column count), replacing the original's positional c(...,97,98)
small_df["gdpLag"] = mydata_sel["gdpLag"].values
small_df["popLag"] = mydata_sel["popLag"].values
small_df["ccode"]  = mydata_sel["ccode"].values
small_df = small_df.dropna(
    subset=["onset", "military", "party", "personal",
            "gdpLag", "popLag", "peaceyrs"]
)

cs_formula = ("onset ~ military + personal + party + gdpLag + popLag + "
              "peaceyrs + spline1 + spline2 + spline3")

# Logit and probit: smf.logit / smf.probit
cs_logit  = smf.logit( cs_formula, data=small_df).fit(disp=False)
cs_probit = smf.probit(cs_formula, data=small_df).fit(disp=False)

# Complementary log-log: sm.GLM with CLogLog link
# Replaces R's glm(family=binomial(link="cloglog"))
_X = sm.add_constant(
    small_df[["military", "personal", "party", "gdpLag", "popLag",
              "peaceyrs", "spline1", "spline2", "spline3"]].astype(float)
)
try:
    _cloglog_link = sm.families.links.cloglog()   # statsmodels ≤ 0.13 name
except AttributeError:
    _cloglog_link = sm.families.links.CLogLog()   # statsmodels ≥ 0.14 name

cs_cloglog = sm.GLM(
    small_df["onset"].astype(float), _X,
    family=sm.families.Binomial(link=_cloglog_link)
).fit()

# Log-log: DV = I((onset-1)^2), same cloglog link
onset_ll = ((small_df["onset"].astype(float) - 1) ** 2)
cs_loglog = sm.GLM(
    onset_ll, _X,
    family=sm.families.Binomial(link=_cloglog_link)
).fit()

# hetglm: NO Python equivalent
print("\n[NOTE] hetglm (heteroskedastic probit) has no Python equivalent. Skipped.")

# Clustered SEs: cov_type='cluster' replaces sandwich::vcovCL()
# Both implement the same sandwich estimator (G/(G-1) correction)
cs_logit_cl = smf.logit(cs_formula, data=small_df).fit(
    cov_type="cluster", cov_kwds={"groups": small_df["ccode"].values}, disp=False
)
cs_probit_cl = smf.probit(cs_formula, data=small_df).fit(
    cov_type="cluster", cov_kwds={"groups": small_df["ccode"].values}, disp=False
)

# Clustered SEs for cloglog and loglog: refit sm.GLM with cov_type='cluster'
# (smf.logit/probit accept cov_type at fit time; sm.GLM also supports it)
cs_cloglog_cl = sm.GLM(
    small_df["onset"].astype(float), _X,
    family=sm.families.Binomial(link=_cloglog_link)
).fit(cov_type="cluster", cov_kwds={"groups": small_df["ccode"].values})

cs_loglog_cl = sm.GLM(
    onset_ll, _X,
    family=sm.families.Binomial(link=_cloglog_link)
).fit(cov_type="cluster", cov_kwds={"groups": small_df["ccode"].values})

print("\n### Table 3.11: CS Logit (clustered SEs) ###")
print(cs_logit_cl.summary2().tables[1].round(3))
print("\n### Table 3.11: CS Probit (clustered SEs) ###")
print(cs_probit_cl.summary2().tables[1].round(3))
print("\n### Table 3.11: CS CLogLog (clustered SEs) ###")
print(cs_cloglog_cl.summary2().tables[1].round(3))
print("\n### Table 3.11: CS LogLog (clustered SEs) ###")
print(cs_loglog_cl.summary2().tables[1].round(3))

# ── Figure 3.9: ROC Curves — CS Models ───────────────────────────────────────
actual_cs = small_df["onset"].astype(int).values
actual_ll_arr = ((actual_cs - 1) ** 2)

roc_data = {
    "Logit":   roc_curve(actual_cs, cs_logit.predict()),
    "Probit":  roc_curve(actual_cs, cs_probit.predict()),
    "CLogLog": roc_curve(actual_cs, cs_cloglog.fittedvalues),
    "LogLog":  roc_curve(actual_ll_arr, cs_loglog.fittedvalues),
}

fig, ax = plt.subplots(figsize=(5, 5))
for (name, (fpr, tpr, _)), ls in zip(
    roc_data.items(), ["k-", "k:", "k--", "k-."]
):
    ax.plot(fpr, tpr, ls, linewidth=1.5, label=name)
ax.plot([0, 1], [0, 1], "k:", linewidth=0.8)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Figure 3.9: ROC Curves — CS Models")
ax.legend(fontsize=8); ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join("output", "fig3_9_py.pdf"), bbox_inches="tight")
plt.close()

print("Chapter 3 (Python) complete.")
