#!/usr/bin/env python3
"""
ch01_python.py
Python translation of Chapter 1: Introduction to Maximum Likelihood

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Translation notes:
  MASS::truehist()              -> matplotlib histogram
  base R plots                  -> matplotlib
  ProfileLikelihood::profilelike.lm() -> manual Python implementation
  read.csv("data/wdi2010.csv")  -> pandas.read_csv()
  optim(method="BFGS")         -> scipy.optimize.minimize(method="BFGS")

NOT translated (no Python equivalent):
  ProfileLikelihood::profilelike.lm() -- implemented manually below

Key data note:
  Reads data/wdi2010.csv (World Development Indicators, 2010) and applies the
  same cleaning as ch01_tidyverse.R, so both scripts analyze identical data.

Run from the project root (the directory that contains data/ and output/).
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats
import statsmodels.formula.api as smf
import statsmodels.api as sm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(123)

OUTPUT = "output"
os.makedirs(OUTPUT, exist_ok=True)

# ── Data: World Development Indicators (2010) ─────────────────────────────────
# Mirrors ch01_tidyverse.R: rename the ID columns, drop countries missing CO2
# or GDP per capita (listwise deletion), and add log GDP per capita.
wdi_path = os.path.join("data", "wdi2010.csv")
if not os.path.exists(wdi_path):
    sys.exit(f"[ERROR] {wdi_path} not found. See data/README.md.")

wdi = (pd.read_csv(wdi_path)
         .rename(columns={"Country Name": "country", "wb.code": "iso3c"})
         .dropna(subset=["co2.kt", "gdp.pc.ppp"])
         .reset_index(drop=True))
wdi["log_co2"]    = np.log(wdi["co2.kt"])
wdi["log_gdp_pc"] = np.log(wdi["gdp.pc.ppp"])
wdi["lgdppc"]     = wdi["log_gdp_pc"]   # alias used in profile likelihood

print(f"WDI 2010: {len(wdi)} countries")

# ── OLS model ─────────────────────────────────────────────────────────────────
ols_fit = smf.ols("log_co2 ~ log_gdp_pc", data=wdi).fit()
print("\n### OLS: log(CO2) ~ log(GDP per capita) ###")
print(ols_fit.summary2().tables[1].round(4))

# ── Figure 1.1: Bernoulli Likelihood Curve ────────────────────────────────────
theta_seq = np.linspace(0, 1, 1001)
lik_seq   = theta_seq**2 * (1 - theta_seq)**1
theta_max = 2 / 3
lik_max   = theta_max**2 * (1/3)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(theta_seq, lik_seq, "k-", linewidth=1.5)
ax.plot([theta_max, theta_max], [0, lik_max], color="dimgrey", linewidth=1.2)
ax.plot([0, theta_max], [lik_max, lik_max], color="dimgrey", linewidth=1.2)
ax.set_xlabel(r"$\hat{\theta}$")
ax.set_ylabel("")
ax.set_title("Figure 1.1: Bernoulli Likelihood")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "fig1_1_py.pdf"), bbox_inches="tight")
plt.close()

# ── Figure 1.2: Sampling Distribution of the Mean ────────────────────────────
# Replicates MASS::truehist() with matplotlib histogram.
# set.seed(123) in R uses a different RNG than numpy, so the simulated values
# differ from R's; the shape of the sampling distribution is the same.
np.random.seed(123)
pop_sim = np.random.normal(10, 1, 10000)
smpls   = [np.mean(np.random.choice(pop_sim, 10, replace=True))
           for _ in range(1000)]
smpls_mean = float(np.mean(smpls))

fig, ax = plt.subplots(figsize=(5, 5))
ax.hist(smpls, bins=19, range=(9, 11), color="slategray", edgecolor="white")
ax.axvline(10, color="black", linewidth=2.5)
ax.set_xlim(9, 11)
ax.set_xlabel("Sample mean")
ax.set_title("Figure 1.2: Sampling Distribution of the Mean")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "fig1_2_py.pdf"), bbox_inches="tight")
plt.close()
print(f"\nFig 1.2: mean of sampling distribution = {smpls_mean:.4f} (expected ~10)")

# ── Figure 1.3: CO2 vs GDP per Capita ────────────────────────────────────────
usa = wdi[wdi["iso3c"] == "USA"].iloc[0]
usa_fit_y = float(ols_fit.params["Intercept"] +
                  ols_fit.params["log_gdp_pc"] * usa["log_gdp_pc"])
usa_act_y = float(usa["log_co2"])

x_line = np.linspace(wdi["log_gdp_pc"].min(), wdi["log_gdp_pc"].max(), 200)
y_line = ols_fit.params["Intercept"] + ols_fit.params["log_gdp_pc"] * x_line

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(wdi["log_gdp_pc"], wdi["log_co2"], s=20, alpha=0.7, color="black")
ax.plot(x_line, y_line, "k-", linewidth=1.5)
ax.annotate(
    "", xy=(usa["log_gdp_pc"], usa_fit_y),
    xytext=(usa["log_gdp_pc"], usa_act_y),
    arrowprops=dict(arrowstyle="->", lw=2.0)
)
ax.scatter([usa["log_gdp_pc"]], [usa_act_y], s=60, color="black", zorder=5)
ax.set_xlabel("GDP per capita at PPP, log $US")
ax.set_ylabel("CO2 emissions, log Ktons")
ax.set_title("Figure 1.3: CO2 Emissions vs GDP per Capita")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "fig1_3_py.pdf"), bbox_inches="tight")
plt.close()

# ── Profile Likelihood ────────────────────────────────────────────────────────
def profile_loglik_lm(y, x, thetas):
    """Replicates ProfileLikelihood::profilelike.lm().

    See R source via: library(ProfileLikelihood); profilelike.lm
    (original script calls it as `library(profilelike); profilelike.lm`; the
    package is distributed as `ProfileLikelihood`.)

    R algorithm for profilelike.lm(formula=log(co2.kt)~1, data=wdi,
    profile.theta="lgdppc", ...):
        X        <- model.matrix(~1)          # intercept-only design
        theta.off <- data[, "lgdppc"]          # the profiled covariate
        for each theta in seq(lo, hi, length):
            y.off      <- y - theta * theta.off
            fit        <- lm(y.off ~ -1 + X)   # regress residual on intercept
            log.lik[i] <- logLik(fit)          # Gaussian logLik at MLE
        profile.lik      <- exp(log.lik)
        profile.lik.norm <- exp(log.lik - max(log.lik))

    This function returns R's internal `log.lik` (the caller exponentiates as
    needed). For the intercept-only X, lm(y.off ~ -1 + X) fits the mean, so
    R's logLik.lm value is
        logLik = -N/2 * (log(2*pi) + 1 - log(N) + log(RSS))
               = -N/2 * log(2*pi * sigma2_hat) - N/2,
    with sigma2_hat = RSS/N = mean((y.off - mean(y.off))**2) the MLE variance.
    Verified identical to profilelike.lm to 6 decimals.
    """
    n = len(y)
    out_lik = np.empty(len(thetas))
    for k, theta in enumerate(thetas):
        adj_y   = y - theta * x                       # y.off = y - theta*theta.off
        mu_hat  = adj_y.mean()                        # lm(y.off ~ -1 + X): the mean
        sigma2  = ((adj_y - mu_hat)**2).mean()        # RSS/N (MLE variance)
        out_lik[k] = -n/2 * np.log(2 * np.pi * sigma2) - n/2   # logLik.lm value
    return out_lik

y_arr  = wdi["log_co2"].values
x_arr  = wdi["lgdppc"].values
thetas = np.linspace(0.94, 1.14, 500)
plik   = profile_loglik_lm(y_arr, x_arr, thetas)

theta_hat_pl = float(thetas[np.argmax(plik)])
print(f"\nProfile likelihood theta_hat: {theta_hat_pl:.5f}")
print(f"OLS coef[log_gdp_pc]:         {ols_fit.params['log_gdp_pc']:.5f}")

# Profile likelihood at theta_0 = 1.0 (interpolated)
# R's profilelike.lm returns the likelihood (not log-likelihood).
# Normalize exp(plik) on a stable scale: subtract max before exponentiating.
lik_scaled = np.exp(plik - np.max(plik))   # == likelihood / max(likelihood)
lik_norm   = (lik_scaled - lik_scaled.min()) / (lik_scaled.max() - lik_scaled.min())

plik_at_theta0      = float(np.interp(1.0, thetas, plik))
plik_norm_at_theta0 = float(np.interp(1.0, thetas, lik_norm))

# ── Figure 1.4: Profile Likelihood ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(thetas, plik, "k-", linewidth=1.5)
ax.axvline(ols_fit.params["log_gdp_pc"], color="grey", linewidth=1.0,
           linestyle="--")
ax.axhline(np.max(plik), color="grey", linewidth=1.0, linestyle="--")
ax.set_xlabel(r"$\beta_1$")
ax.set_ylabel("Profile log-likelihood")
ax.set_title("Figure 1.4: Least Squares as MLE")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "fig1_4_py.pdf"), bbox_inches="tight")
plt.close()

# ── Manual MLE ────────────────────────────────────────────────────────────────
# Optimizes the normal log-likelihood over (beta_0, beta_1) with sigma^2
# profiled out analytically — matching the corrected R implementation.
X_mat = np.column_stack([np.ones(len(wdi)), wdi["log_gdp_pc"].values])
y_vec = wdi["log_co2"].values
n_obs = len(y_vec)


def neg_loglik(par, X, y):
    xbeta  = X @ par
    resid  = y - xbeta
    sigma2 = np.sum(resid**2) / len(y)
    return np.sum(0.5 * np.log(2 * np.pi) + 0.5 * np.log(sigma2) +
                  resid**2 / (2 * sigma2))


def neg_loglik_grad(par, X, y):
    xbeta  = X @ par
    resid  = y - xbeta
    sigma2 = np.sum(resid**2) / len(y)
    d_beta = -(X.T @ resid) / sigma2
    return d_beta


mle_result = optimize.minimize(
    neg_loglik, x0=np.array([5.0, 5.0]), args=(X_mat, y_vec),
    jac=neg_loglik_grad, method="BFGS",
    options={"maxiter": 10000}
)

# Numerical Hessian of NEGATIVE log-likelihood for SE calculation
eps = 1e-5
H   = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        xpp = mle_result.x.copy(); xpp[i] += eps; xpp[j] += eps
        xpm = mle_result.x.copy(); xpm[i] += eps; xpm[j] -= eps
        xmp = mle_result.x.copy(); xmp[i] -= eps; xmp[j] += eps
        xmm = mle_result.x.copy(); xmm[i] -= eps; xmm[j] -= eps
        H[i, j] = (neg_loglik(xpp, X_mat, y_vec) - neg_loglik(xpm, X_mat, y_vec)
                   - neg_loglik(xmp, X_mat, y_vec) + neg_loglik(xmm, X_mat, y_vec)
                   ) / (4 * eps**2)
        H[j, i] = H[i, j]

stderrs = np.sqrt(np.diag(np.linalg.inv(H)))
z_stat  = mle_result.x / stderrs
p_z     = 2 * (1 - stats.norm.cdf(np.abs(z_stat)))

print("\n### Manual MLE ###")
for nm, c, s, z, p in zip(["(Intercept)", "log(gdp.pc.ppp)"],
                           mle_result.x, stderrs, z_stat, p_z):
    print(f"  {nm:<20}  {c:8.4f}  SE={s:.4f}  Z={z:.3f}  p={p:.4f}")
print(f"(OLS: intercept={ols_fit.params['Intercept']:.4f}, "
      f"slope={ols_fit.params['log_gdp_pc']:.4f})")

print("Chapter 1 (Python) complete.")
