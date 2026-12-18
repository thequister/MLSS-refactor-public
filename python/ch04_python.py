#!/usr/bin/env python3
"""
Chapter 4: Implementation — Python Edition

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Python translation of ch04_tidyverse.R.

Chapter 4 covers two conceptual likelihood illustrations and one
replication model (Rauchhaus 2009 nuclear deterrence logit).

Translation notes:
  haven::read_dta()          -> pandas.read_stata()
  ggplot2                    -> matplotlib
  glm(family=binomial)       -> statsmodels.formula.api.logit()
  modelsummary()             -> fit.summary2()
  set.seed(123) + runif()    -> numpy.random.default_rng(seed).uniform()
                               NOTE: R and Python RNGs differ; Figure values
                               will not match R exactly.  The logit model
                               (Table 4.1) is deterministic and will match.

Run from the project root directory.
"""

import os
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend; remove for interactive use
import matplotlib.pyplot as plt
import statsmodels.api as sm

# ── Data setup ────────────────────────────────────────────────────────────────
zip_path = os.path.join("data", "ch4data-13.zip")
dta_path = os.path.join("data", "ch4data", "rauchhaus.dta")

if not os.path.exists(dta_path):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Expected {zip_path}. Run from the project root.")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall("data")
    print("Extracted ch4data-13.zip to data/ch4data/")

os.makedirs("output", exist_ok=True)

# ── Figure 4.1: Uniform Likelihood ────────────────────────────────────────────
# For Uniform(-theta, theta), L(theta | x) = (2*theta)^(-n) for theta >= max|x_i|,
# and 0 otherwise.  The MLE is theta_hat = max|x_i| (the smallest feasible theta).
#
# NOTE: numpy RNG with seed 123 produces different draws than R's set.seed(123).
#       The figure is a conceptual illustration; exact values differ from R.
rng  = np.random.default_rng(123)
n    = 10
x    = rng.uniform(-2, 2, n)
y_mle = float(np.max(np.abs(x)))    # MLE = max|x_i|

theta = np.arange(0, 5.01, 0.01)
L     = (2 * theta) ** (-n)
L[theta < y_mle] = 0                # truncated: 0 below the MLE
L_max = float((2 * y_mle) ** (-n))  # likelihood value at the MLE

fig, ax = plt.subplots(figsize=(5, 4))
# Zero segment from 0 to MLE
ax.plot([0, y_mle], [0, 0], "k-", linewidth=2)
# Likelihood curve for theta >= MLE
mask = theta >= y_mle
ax.plot(theta[mask], L[mask], "k-", linewidth=2)
# Open circle at (y_mle, 0) — left-continuity gap
ax.plot(y_mle, 0,     "o", markerfacecolor="white", markeredgecolor="black", ms=8)
# Filled circle at (y_mle, L_max) — the MLE
ax.plot(y_mle, L_max, "o", markerfacecolor="black", markeredgecolor="black", ms=8)

ax.set_xlim(0, 4.6)
ax.set_xticks([y_mle])
ax.set_xticklabels([r"max{|$x_i$|}"])
ax.set_xlabel(r"$\theta$")
ax.set_ylabel("")
ax.yaxis.set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_title("Figure 4.1: Uniform Likelihood")
plt.tight_layout()
plt.savefig(os.path.join("output", "fig4_1_py.pdf"))
plt.close()
print("Saved output/fig4_1_py.pdf")

# ── Figure 4.2: Flat Uniform Likelihood ───────────────────────────────────────
# For Uniform(theta, theta+2), the support width is fixed at 2.
# L(theta | x) = (1/2)^n for theta in [max(x)-2, min(x)], else 0.
# Every theta in this interval gives the same likelihood — no unique MLE.
#
# NOTE: Same numpy RNG run, so x values differ from R's Figure 4.2.
rng2  = np.random.default_rng(123)   # re-seed to match R's set.seed(123) call
x2    = rng2.uniform(-2, 2, n)
x_min = float(np.min(x2))
x_max = float(np.max(x2))

left_end  = x_max - 2     # left boundary of flat likelihood region
right_end = x_min + 2     # right boundary of flat likelihood region
L_flat    = 4.0 ** (-n)   # constant likelihood value = (1/2)^n = (1/4)^n

fig, ax = plt.subplots(figsize=(5, 4))
# Zero segments on both sides of the flat region
ax.plot([x_min, left_end],   [0, 0],          "k-", linewidth=2)
ax.plot([right_end, x_max],  [0, 0],          "k-", linewidth=2)
# Flat likelihood at maximum
ax.plot([left_end, right_end], [L_flat, L_flat], "k-", linewidth=2)
# Open circles where likelihood jumps from zero
ax.plot([left_end,  right_end], [0, 0],
        "o", markerfacecolor="white", markeredgecolor="black", ms=8)
# Filled circles at the likelihood plateau
ax.plot([left_end,  right_end], [L_flat, L_flat],
        "o", markerfacecolor="black", markeredgecolor="black", ms=8)

ax.set_xlim(-1, 1)
ax.set_xticks([x_min, left_end, right_end, x_max])
ax.set_xticklabels(["", r"max{$x_i$}-2", r"min{$x_i$}+2", ""], fontsize=8)
ax.set_xlabel(r"$\theta$")
ax.set_ylabel("")
ax.yaxis.set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_title("Figure 4.2: Flat Uniform Likelihood")
plt.tight_layout()
plt.savefig(os.path.join("output", "fig4_2_py.pdf"))
plt.close()
print("Saved output/fig4_2_py.pdf")

# ── Table 4.1: Nuclear Deterrence — Rauchhaus (2009) Replication ──────────────
# Replication of Rauchhaus (2009): binary logit model for militarized interstate
# disputes (MIDs).  Outcome: warl2 (binary MID indicator).
#
# NOTE on complete/quasi-complete separation:
#   twonukedyad == 1 → warl2 = 0 in every observation (zero wars in two-nuke
#   dyads).  SmlDependence > 0.02 → warl2 = 0 in every observation.
#   For these predictors the logit MLE is -∞ (the coefficient has no finite
#   maximum likelihood estimate).  R's glm() handles this via IRLS, stopping
#   when fitted probabilities reach 0/1 and printing a warning.  statsmodels
#   sm.GLM() exhibits the same IRLS behaviour and converges to the same
#   large-but-finite coefficient values.
#   Coefficients for unaffected predictors are comparable to R's output;
#   coefficients for twonukedyad and SmlDependence depend on the IRLS tolerance
#   and will differ numerically between R and Python (both are approximations to
#   the true -∞ MLE).  Standard errors for these predictors are unreliable.
nukes = pd.read_stata(dta_path, convert_categoricals=False)

print(f"\nNukes dataset: {nukes.shape[0]} rows, {nukes.shape[1]} columns")

# Build design matrix: sm.GLM mirrors R's glm(family=binomial) more closely
# than smf.logit(), especially for IRLS convergence with separated predictors.
pred_vars = [
    "onenukedyad", "twonukedyad", "logCapabilityRatio", "Ally",
    "SmlDemocracy", "SmlDependence", "logDistance",
    "Contiguity", "MajorPower", "NIGOs",
]
model_cols = ["warl2"] + pred_vars
sub = nukes[model_cols].dropna()

X = sm.add_constant(sub[pred_vars], prepend=True)
y = sub["warl2"]

fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100)
print(fit.summary())

print("\nCoefficients:")
print(fit.params.round(4))
print(f"\nLog-likelihood: {fit.llf:.4f}")
print(f"N: {int(fit.nobs)}")
print(f"Converged: {fit.converged}")


print("\nChapter 4 (Python) complete.")
