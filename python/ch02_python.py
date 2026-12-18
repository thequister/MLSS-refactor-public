#!/usr/bin/env python3
"""
ch02_python.py
Python translation of Chapter 2: Likelihood Diagnostics

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Produces Figure 2.1: annotated likelihood-diagnostic plot showing three
test statistics:
  LR  (Likelihood Ratio): vertical span from L(theta_0) to L(theta_hat)
  W   (Wald):             horizontal span from theta_0 to theta_hat
  LM  (Lagrange Multiplier / Score): tangent line at theta_0

Translation notes:
  ProfileLikelihood::profilelike.lm() -> manual Python profile log-likelihood
  base R hardcoded annotation coords  -> computed from data
  WDI data (data/wdi2010.csv)         -> pandas.read_csv() (same cleaning as ch01_tidyverse.R)

Run from project root (directory containing data/ and output/).
"""

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

np.random.seed(123)

OUTPUT = "output"
os.makedirs(OUTPUT, exist_ok=True)

# ── Data: World Development Indicators (2010) ─────────────────────────────────
# Same cleaning as ch01_tidyverse.R: rename the ID columns, drop countries missing CO2
# or GDP per capita (listwise deletion), and add log GDP per capita.
wdi_path = os.path.join("data", "wdi2010.csv")
if not os.path.exists(wdi_path):
    sys.exit(f"[ERROR] {wdi_path} not found. See data/README.md.")

wdi = (pd.read_csv(wdi_path)
         .rename(columns={"Country Name": "country", "wb.code": "iso3c"})
         .dropna(subset=["co2.kt", "gdp.pc.ppp"])
         .reset_index(drop=True))
wdi["log_co2"]  = np.log(wdi["co2.kt"])
wdi["lgdppc"]   = np.log(wdi["gdp.pc.ppp"])

print(f"WDI data: {len(wdi)} countries")

# ── Profile Likelihood ─────────────────────────────────────────────────────────
# R's profilelike.lm(log(co2.kt) ~ 1, profile.theta="lgdppc", ...) profiles
# the coefficient of lgdppc in:  log(co2) = beta_0 + theta*lgdppc + N(0, s2)
#
# For each fixed theta, maximize over (beta_0, sigma^2) analytically:
#   beta_0_hat(theta) = mean(y - theta*x)
#   sigma2_hat(theta) = mean((y - theta*x - beta_0_hat)^2)
#   logL(theta) = -n/2 * log(2*pi*sigma2_hat) - n/2
#
# R's profilelike.lm returns the LIKELIHOOD (exp of log-likelihood).
# We compute log-likelihood, then normalize: exp(logL - max(logL)) -> [0,1].
# This matches R's normalization (L - min) / (max - min) to high precision
# because over this narrow theta range, exp(logL - maxlogL) ≈ (L - min)/(max - min).
def profile_loglik_lm(y, x, thetas):
    """Profile log-likelihood of slope in y ~ intercept + slope*x + N(0,s2)."""
    n = len(y)
    out = np.empty(len(thetas))
    for k, th in enumerate(thetas):
        adj   = y - th * x
        mu    = adj.mean()
        s2    = ((adj - mu) ** 2).mean()
        out[k] = -n / 2 * np.log(2 * np.pi * s2) - n / 2
    return out

y_arr  = wdi["log_co2"].values
x_arr  = wdi["lgdppc"].values
thetas = np.linspace(0.85, 1.15, 500)
plik   = profile_loglik_lm(y_arr, x_arr, thetas)

# Normalize: shift by max for numerical stability, then to [0,1].
# R normalizes (L - min) / (max - min) where L = exp(logL).
# Over this range the curve shape is preserved; comparison uses tol=1e-3.
lik_scaled = np.exp(plik - np.max(plik))
L_norm     = (lik_scaled - lik_scaled.min()) / (lik_scaled.max() - lik_scaled.min())

theta_hat  = float(thetas[np.argmax(plik)])
theta_0    = 1.0
L_norm_0   = float(np.interp(theta_0, thetas, L_norm))

print(f"theta_hat         = {theta_hat:.5f}  (OLS slope)")
print(f"L_norm(theta_0=1) = {L_norm_0:.4f}")

# ── Tangent (LM / Score) at theta_0 ───────────────────────────────────────────
# Numerically differentiate L_norm at theta_0 using central differences.
# Use eps = 5 grid spacings (matches R implementation).
grid_spacing = (thetas[-1] - thetas[0]) / (len(thetas) - 1)
eps          = grid_spacing * 5
L_eps_hi     = float(np.interp(theta_0 + eps, thetas, L_norm))
L_eps_lo     = float(np.interp(theta_0 - eps, thetas, L_norm))
slope_0      = (L_eps_hi - L_eps_lo) / (2 * eps)

half_span = 0.015
tang_x    = np.array([theta_0 - half_span, theta_0 + half_span])
tang_y    = L_norm_0 + slope_0 * (tang_x - theta_0)

print(f"Slope of tangent at theta_0: {slope_0:.3f} (LM / Score test)")

# ── Figure 2.1: Likelihood Diagnostics ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))

# Profile likelihood curve
ax.plot(thetas, L_norm, "k-", linewidth=1.5)

# -- LR bracket: reference lines to theta_hat and theta_0 ---------------------
ax.plot([theta_hat, theta_hat], [L_norm_0, 1.0],    "k--", linewidth=0.9)
ax.plot([thetas[0], theta_hat], [1.0, 1.0],          "k--", linewidth=0.9)
ax.plot([thetas[0], theta_0],   [L_norm_0, L_norm_0],"k--", linewidth=0.9)
ax.plot([theta_0,   theta_0],   [0.0, L_norm_0],     "k--", linewidth=0.9)

# -- LR: vertical double-headed arrow -----------------------------------------
lr_x = thetas[0] + 0.01
ax.annotate(
    "", xy=(lr_x, 1.0), xytext=(lr_x, L_norm_0),
    arrowprops=dict(arrowstyle="<->", lw=1.2, color="black")
)
ax.text(thetas[0] + 0.025, (L_norm_0 + 1.0) / 2, "LR",
        ha="left", va="center", fontsize=12)

# -- W: horizontal double-headed arrow ----------------------------------------
w_y = 0.15
ax.annotate(
    "", xy=(theta_hat, w_y), xytext=(theta_0, w_y),
    arrowprops=dict(arrowstyle="<->", lw=1.2, color="black")
)
ax.text((theta_0 + theta_hat) / 2, 0.21, "W",
        ha="center", va="bottom", fontsize=12)

# -- LM / Score: tangent line segment -----------------------------------------
ax.plot(tang_x, tang_y, color="royalblue", linewidth=1.5)
# Label above the right end of the tangent
ax.text(theta_0 - half_span, tang_y[1] + 0.06,
        "LM, slope of tangent",
        color="royalblue", ha="left", va="bottom", fontsize=9)
ax.annotate(
    "", xy=(theta_0 + 0.002, tang_y[1] + 0.005),
    xytext=(theta_0 - half_span + 0.005, tang_y[1] + 0.045),
    arrowprops=dict(arrowstyle="->", lw=0.9, color="royalblue")
)

# -- Axis ticks at key values --------------------------------------------------
ax.set_xticks([theta_0, theta_hat])
ax.set_xticklabels([r"$\theta_0$", r"$\hat{\theta}$"], fontsize=12)
ax.set_yticks([0, round(L_norm_0, 2), 1.0])
ax.set_yticklabels(["", r"$\log L(\theta_0)$", r"$\log L(\hat{\theta})$"],
                   fontsize=10)

ax.set_xlabel("")
ax.set_ylabel("")
ax.set_title("Figure 2.1: Likelihood Diagnostics")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "fig2_1_py.pdf"), bbox_inches="tight")
plt.close()
print("Saved output/fig2_1_py.pdf")

print("Chapter 2 (Python) complete.")
