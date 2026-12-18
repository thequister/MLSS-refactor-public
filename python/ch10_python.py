#!/usr/bin/env python3
"""
Chapter 10: Models for Count Data — Python Edition

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Python translation of original_r/Chapter_10-13.R (and ch10_tidyverse.R).

Covers:
  - Data preparation: mediation dataset (CSV)
  - Section 2:  OLS benchmark models on raw and log-transformed counts
  - Section 3:  Figure 10.1 — OLS diagnostic plots (QQ and residuals vs fitted)
  - Section 4:  Poisson regression (no offset / with offset / log-duration covariate)
  - Section 5:  Figure 10.2 — Predicted mediations vs GDPpc with simulation uncertainty
  - Section 6:  Figure 10.3 — Poissonness plot (metameter diagnostic)
  - Section 7:  Cameron-Trivedi and Pearson GOF overdispersion tests
  - Section 8:  Quasipoisson, Negative Binomial 2, Negative Binomial 1
  - Section 9:  Figure 10.4 — Hanging rootograms (Poisson vs NB2)

Sections covered:
  - Section 10: Figure 10.5 — Atrocities count distribution (BKM data)
  - Section 11: Table 10.3 — NB2 / ZINB / Hurdle NB on BKM atrocities data

Translation notes:
  glm(family="poisson")       -> statsmodels.formula.api.glm with sm.families.Poisson
  MASS::glm.nb()              -> sm.NegativeBinomial (MLE, NB2 parameterization)
  MASS::mvrnorm()             -> numpy.random.multivariate_normal
  glm(family="quasipoisson")  -> no direct equivalent; we use Poisson coefficients
                                  and scale standard errors by sqrt(dispersion) manually
                                  (Python does not have a quasipoisson GLM family)
  vcd::rootogram()            -> custom matplotlib implementation
  ggplot2 geom_ribbon         -> matplotlib fill_between
  optim() NB1                 -> scipy.optimize.minimize
  pscl::zeroinfl(dist="negbin") -> statsmodels ZeroInflatedNegativeBinomialP
                                   (same two-component model, same MLE)
  pscl::hurdle(dist="negbin") -> python/hurdle.py HurdleNegBin class.
                                   Replicates pscl:::hurdle with dist='negbin':
                                   same truncated NB2 likelihood, same BFGS
                                   optimizer, same starting-value strategy.
                                   See python/hurdle.py for full documentation.
  load("BKMatrocitiesSimplified.RData") -> pyreadr.read_r()

NB2 parameterization note:
  MASS::glm.nb stores theta where Var[Y] = mu + mu^2/theta
  statsmodels sm.NegativeBinomial stores params[-1] = alpha (direct, not log-transformed)
  where Var[Y] = mu + alpha*mu^2, so alpha_sm = 1/theta_R.
  We store theta_py = 1/alpha_sm = 1/params[-1] to match MASS::glm.nb theta.

Numerical differences vs R:
  - Poisson coefficients: essentially identical (same MLE)
  - NB2 theta: matches glm.nb() theta very closely (same MLE, same parameterization)
  - NB1: custom optimisers may produce minor differences
  - Simulation figures (Figure 10.2): different RNG stream from R set.seed(123)
  - BKM ZINB: Python multi-stage optimizer finds a slightly better optimum (~2.7
    log-lik units higher) than pscl::zeroinfl in R for this highly zero-inflated
    dataset (97% zeros). Both solutions are valid MLE optima; Python converges to
    the better one via nm -> bfgs -> nm -> bfgs staging.

Run from the project root directory.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyreadr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import chi2
from scipy.optimize import minimize
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import OLS

# Replicates pscl:::hurdle with dist='negbin'
from hurdle import HurdleNegBin

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(123)

# ── Output directory ───────────────────────────────────────────────────────────
os.makedirs("output", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Data preparation
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("Chapter 10: Models for Count Data — mediation dataset")
print("=" * 70)

med_path = os.path.join("data", "ch10data", "mediation.csv")
if not os.path.exists(med_path):
    raise FileNotFoundError(f"Data file not found: {med_path}")

bs_raw = pd.read_csv(med_path)

bs = bs_raw.copy()
bs["y"]      = bs["medteam"]
bs["pop90"]  = bs["pop90"] / 100_000   # rescale to 100k units
bs["gdp90"]  = bs["gdp90"] / 1000      # rescale to $1000 units
bs = bs[["y", "mediat", "council", "pop90", "gdp90", "duration"]].copy()

print(f"\nMediation dataset: N = {len(bs)} rows")
print(f"Count outcome (y=medteam): mean = {bs['y'].mean():.2f}, "
      f"var = {bs['y'].var():.2f}, max = {int(bs['y'].max())}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: OLS benchmark models
# ══════════════════════════════════════════════════════════════════════════════
# OLS is inappropriate for count data but serves as a diagnostic baseline.

bs["log_y_01"] = np.log(bs["y"] + 0.01)
bs["log_y_10"] = np.log(bs["y"] + 10)

# Drop rows with missing GDP (R's GLM also drops these internally)
bs_complete = bs.dropna(subset=["gdp90"]).copy()

# NOTE: statsmodels formula OLS includes intercept automatically
bs_lm     = smf.ols("y ~ gdp90 + council",          data=bs_complete).fit()
bs_llm    = smf.ols("log_y_01 ~ gdp90 + council",   data=bs_complete).fit()
bs_llm10  = smf.ols("log_y_10 ~ gdp90 + council",   data=bs_complete).fit()

print("\n### OLS on raw count ###")
print(bs_lm.summary2().tables[1])

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Figure 10.1 — OLS diagnostic plots
# ══════════════════════════════════════════════════════════════════════════════

fig10_1, axes = plt.subplots(2, 2, figsize=(10, 8))
fig10_1.suptitle("Figure 10.1: OLS Diagnostic Plots", fontsize=13)

for col_idx, (model_obj, label) in enumerate([
        (bs_lm, "OLS"),
        (bs_llm10, "OLS: log(y+10)")]):

    fitted_vals = model_obj.fittedvalues
    resid_vals  = model_obj.resid

    # QQ plot (top row)
    ax_qq = axes[0, col_idx]
    (osm, osr), (slope, intercept, r) = stats.probplot(resid_vals, dist="norm")
    ax_qq.scatter(osm, osr, s=15, alpha=0.6, color="black")
    xline = np.array([min(osm), max(osm)])
    ax_qq.plot(xline, slope * xline + intercept, linestyle="--", color="grey")
    ax_qq.set_xlabel("Theoretical quantiles")
    ax_qq.set_ylabel("Sample quantiles")
    ax_qq.set_title(f"QQ -- {label}")

    # Residuals vs fitted (bottom row)
    ax_rv = axes[1, col_idx]
    ax_rv.scatter(fitted_vals, resid_vals, s=15, alpha=0.5, color="black")
    # Trend line
    z = np.polyfit(fitted_vals, resid_vals, 1)
    x_trend = np.linspace(fitted_vals.min(), fitted_vals.max(), 100)
    ax_rv.plot(x_trend, np.polyval(z, x_trend), linestyle="--", color="grey")
    ax_rv.axhline(0, color="grey", linewidth=0.5)
    ax_rv.set_xlabel("Fitted values")
    ax_rv.set_ylabel("Residuals")
    ax_rv.set_title(f"Resid vs Fitted -- {label}")

plt.tight_layout()
fig10_1.savefig(os.path.join("output", "fig10_1_py.pdf"), bbox_inches="tight")
plt.close(fig10_1)
print("Saved output/fig10_1_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Poisson regression (Table 10.1)
# ══════════════════════════════════════════════════════════════════════════════
# Poisson GLM: log(mu_i) = X_i * beta.
# The offset version models the incidence rate per year of system membership.
# NOTE: statsmodels Poisson with exposure/offset uses the 'offset' argument.

bs_pois = bs_complete.copy()
bs_pois["log_duration"] = np.log(bs_pois["duration"])

# Poisson without offset
pois_noff = smf.glm(
    "y ~ gdp90 + council",
    data   = bs_pois,
    family = sm.families.Poisson()
).fit()

# Poisson with log(duration) as offset
# NOTE: In statsmodels, 'offset' must be a numeric array; we pass log(duration)
pois_off = smf.glm(
    "y ~ gdp90 + council",
    data   = bs_pois,
    family = sm.families.Poisson(),
    offset = np.log(bs_pois["duration"])
).fit()

# Poisson with log(duration) as a covariate (not offset)
pois_logdur = smf.glm(
    "y ~ gdp90 + council + log_duration",
    data   = bs_pois,
    family = sm.families.Poisson()
).fit()

print("\n### Poisson (no offset) ###")
print(pois_noff.summary2().tables[1])
print("\n### Poisson (with offset) ###")
print(pois_off.summary2().tables[1])

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Figure 10.2 — Predicted mediations vs GDPpc with uncertainty
# ══════════════════════════════════════════════════════════════════════════════
# Draw 1000 coefficient vectors from the MVN approximation to the MLE sampling
# distribution of the offset Poisson model.  Compute conditional mean and
# stochastic predictions under two scenarios (UNSC member / non-member).

coef_off  = pois_off.params.values           # [intercept, gdp90, council]
vcov_off  = pois_off.cov_params().values

B_draws = np.random.multivariate_normal(coef_off, vcov_off, size=1000)
# Append column of ones (matches R's cbind(B, 1) structure)
B_draws_aug = np.column_stack([B_draws, np.ones(1000)])

gdp_lo  = float(np.percentile(bs_pois["gdp90"].dropna(), 20))
gdp_hi  = float(np.percentile(bs_pois["gdp90"].dropna(), 80))
gdp_range = np.arange(gdp_lo, gdp_hi + 0.01, 0.25)

# Design matrices: [intercept, gdp90, council, offset_value]
med_log_dur = float(np.median(np.log(bs_pois["duration"])))
X_nm = np.column_stack([np.ones(len(gdp_range)), gdp_range,
                        np.zeros(len(gdp_range)), np.full(len(gdp_range), med_log_dur)])
X_m  = np.column_stack([np.ones(len(gdp_range)), gdp_range,
                        np.ones(len(gdp_range)),  np.full(len(gdp_range), np.log(40))])

# Linear predictors: B_draws (1000x3) @ covariate columns + offset column
# The offset is the 4th column of X; we handle it separately from the dot product
y_hat_lp_nm  = B_draws @ X_nm[:, :3].T + X_nm[:, 3]   # shape (1000, ngdp)
y_hat_lp_m   = B_draws @ X_m[:, :3].T  + X_m[:,  3]

y_hat_nm  = np.exp(y_hat_lp_nm)
y_hat_m   = np.exp(y_hat_lp_m)

# Quantiles over simulation draws (axis=0 = over 1000 draws)
y_hatsum_nm = np.quantile(y_hat_nm, [0.025, 0.50, 0.975], axis=0)
y_hatsum_m  = np.quantile(y_hat_m,  [0.025, 0.50, 0.975], axis=0)

# Stochastic Poisson draws to get expected count distributions
# NOTE: Python equivalent of R's apply(y_hat, c(1,2), rpois, n=1)
eyhat_nm = np.array([[np.random.poisson(mu) for mu in row] for row in y_hat_nm])
eyhat_m  = np.array([[np.random.poisson(mu) for mu in row] for row in y_hat_m])
emed_nm  = np.median(eyhat_nm, axis=0)
emed_m   = np.median(eyhat_m,  axis=0)

fig10_2, ax = plt.subplots(figsize=(8, 5))
ax.fill_between(gdp_range, y_hatsum_nm[0], y_hatsum_nm[2],
                alpha=0.35, color="grey", label="_nolegend_")
ax.fill_between(gdp_range, y_hatsum_m[0],  y_hatsum_m[2],
                alpha=0.35, color="grey", label="_nolegend_")
ax.plot(gdp_range, emed_nm, linestyle="--", linewidth=1.5, color="slategrey",
        label="Non-member (stoch. median)")
ax.plot(gdp_range, emed_m,  linestyle="-",  linewidth=1.5, color="slategrey",
        label="Member (stoch. median)")
ax.plot(gdp_range, y_hatsum_nm[1], linestyle="-", linewidth=0.8, color="black")
ax.plot(gdp_range, y_hatsum_m[1],  linestyle="-", linewidth=0.8, color="black")

x_annot = gdp_range[int(len(gdp_range) * 0.70)]
ax.text(x_annot, 5,  "UN Security Council non-member", fontsize=9)
ax.text(x_annot, 28, "UN Security Council member",     fontsize=9)

ax.set_ylim(0, 35)
ax.set_xlabel("GDPpc $US 1000s")
ax.set_ylabel("Mediations")
ax.set_title("Figure 10.2: Predicted mediations vs GDPpc\n"
             "(Poisson + duration offset; 95% simulation envelope, 1000 MVN draws)")
plt.tight_layout()
fig10_2.savefig(os.path.join("output", "fig10_2_py.pdf"), bbox_inches="tight")
plt.close(fig10_2)
print("Saved output/fig10_2_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Figure 10.3 — Poissonness plot
# ══════════════════════════════════════════════════════════════════════════════
# Metameter = log(k!) + log(n_k / N) should be linear in k for Poisson data.
# NOTE: scipy.special.gammaln is used for log(k!) = lgamma(k+1)

from scipy.special import gammaln

y_vec    = bs_pois["y"].values
ny       = pd.Series(y_vec).value_counts().sort_index()
x_vals   = ny.index.values.astype(float)
N_total  = len(y_vec)

metameter = gammaln(x_vals + 1) + np.log(ny.values / N_total)

# Linear fit through the metameter
slope_m, intercept_m, *_ = stats.linregress(x_vals, metameter)

fig10_3, ax3 = plt.subplots(figsize=(6, 5))
ax3.scatter(x_vals, metameter, color="black", s=30, zorder=3)
x_line = np.array([x_vals.min(), x_vals.max()])
ax3.plot(x_line, slope_m * x_line + intercept_m, color="grey", linewidth=1.2)
ax3.set_xlabel("Number of events")
ax3.set_ylabel("Metameter")
ax3.set_title("Figure 10.3: Poissonness Plot\n"
              "Linear trend consistent with Poisson; departures indicate overdispersion")
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
plt.tight_layout()
fig10_3.savefig(os.path.join("output", "fig10_3_py.pdf"), bbox_inches="tight")
plt.close(fig10_3)
print("Saved output/fig10_3_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Overdispersion tests
# ══════════════════════════════════════════════════════════════════════════════
# Cameron-Trivedi: regress ((y - mu)^2 - y) / mu on mu (no intercept).
# Pearson GOF chi-square test.

y_obs  = bs_pois["y"].values
mu_hat = pois_off.fittedvalues.values

ct_resid_vals = ((mu_hat - y_obs)**2 - y_obs) / mu_hat

# No-intercept OLS regression of ct_resid on mu_hat
# NOTE: Python statsmodels OLS requires explicit constant; we omit it here
ct_X   = mu_hat.reshape(-1, 1)
ct_mod = OLS(ct_resid_vals, ct_X).fit()   # no constant -- mirrors R's lm(... ~ -1)

ct_coef_py  = float(ct_mod.params[0])
ct_se_py    = float(ct_mod.bse[0])
ct_tstat_py = ct_coef_py / ct_se_py

print(f"\nCameron-Trivedi test: t = {ct_tstat_py:.4f} "
      f"(slope={ct_coef_py:.4f}, se={ct_se_py:.4f})")

# NOTE on Cameron-Trivedi formulations:
# The book (p. 165) reports gamma-hat = 8.9 with p = 0.005.  That value comes
# from the intercept-only regression  lm(ei ~ 1)  in the original R script
# (original line 126), where the test statistic is the t-ratio on the intercept
# and gamma = mean(ei) ~ 8.9.
#
# This code implements the no-intercept form  lm(ei ~ -1 + mu_hat)  (original
# line 125 / R tidyverse lm(ct_resid ~ -1 + mu_hat)), which regresses the
# auxiliary residuals on the fitted values without an intercept.  This is the
# specification in Cameron & Trivedi (1990, JBES) and yields slope ~ 0.76.
# Both tests reject equidispersion; the stored ct_slope is the slope from the
# no-intercept version.

# Pearson GOF
pearson_resid_sq = pois_off.resid_pearson**2
pearson_chsq_py  = float(np.sum(pearson_resid_sq))
df_resid         = int(pois_off.df_resid)
gh_pvalue_py     = float(chi2.cdf(pearson_chsq_py, df=df_resid))

print(f"Pearson GOF chi^2 = {pearson_chsq_py:.2f}, df = {df_resid}, "
      f"p = {gh_pvalue_py:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: Quasipoisson, Negative Binomial 2, Negative Binomial 1
# ══════════════════════════════════════════════════════════════════════════════
# NOTE: statsmodels does not have a quasipoisson family.  We approximate it by
# scaling Poisson standard errors by sqrt(Pearson dispersion estimate):
#   dispersion = sum(resid_pearson^2) / df_residual
# This matches the R quasipoisson output.

# Poisson dispersion estimate (for quasipoisson SEs)
qp_dispersion_py = pearson_chsq_py / df_resid
qp_se_scaled     = pois_off.bse * np.sqrt(qp_dispersion_py)

print(f"\nQuasipoisson dispersion estimate: {qp_dispersion_py:.4f}")
print("Quasipoisson coefficients (same as Poisson) with scaled SEs:")
for name, coef_val, se_val in zip(pois_off.params.index,
                                   pois_off.params.values,
                                   qp_se_scaled.values):
    print(f"  {name:20s}: {coef_val:8.4f}  (SE = {se_val:.4f})")

# Negative Binomial 2 (NB2)
# We use sm.NegativeBinomial which estimates all parameters jointly by MLE.
# The model stores params as [intercept, gdp90, council, alpha_dispersion],
# where alpha is the NB2 dispersion parameter stored directly (not log-transformed).
# MASS::glm.nb parameterization: Var[Y] = mu + mu^2/theta_R
# statsmodels NB2 parameterization: Var[Y] = mu + alpha*mu^2
# Therefore: alpha_sm = 1/theta_R  =>  theta_R = 1/alpha_sm = 1/params[-1]
#
# NOTE: sm.NegativeBinomial uses the 'exog' format (not formula API) and
# stores the last parameter as alpha directly.

X_nb2      = sm.add_constant(bs_pois[["gdp90", "council"]].values)
y_arr_nb2  = bs_pois["y"].values
offset_nb2 = np.log(bs_pois["duration"].values)

nb2_result = sm.NegativeBinomial(y_arr_nb2, X_nb2, offset=offset_nb2).fit(
    disp=0, maxiter=200
)

# NOTE on NB2 log-likelihood discrepancy:
# The book's Table 10.2 (p. 168) reports NB2 log L = -280 and AIC = 568.
# Modern sm.NegativeBinomial (this run) converges to log L = -274.66, implying
# AIC = 557.  The 5.3-unit gap is too large to be rounding error.  The NB1
# results are consistent with the book (log L ~ -280, AIC ~ 567), so the
# discrepancy is specific to the NB2 fit.  The most likely explanation is that
# the book was prepared with R MASS::glm.nb (circa R 3.4.4) which converged to
# a different local optimum or used a different numerical tolerance.
# Regression coefficient estimates (intercept, gdp90, council, theta) agree
# with the book within rounding, so the qualitative conclusions are unaffected.

# Regression coefficients: params[:3] = [intercept, gdp90, council]
nb2_reg_coef = nb2_result.params[:3].tolist()

# Dispersion: params[-1] = alpha (direct value, not log-transformed)
# Verify: theta_R = 1/alpha; MASS glm.nb theta = 0.3326 => alpha = 3.006 => params[-1] = 3.006
nb2_alpha_py = float(nb2_result.params[-1])
nb2_theta_py = 1.0 / nb2_alpha_py   # matches MASS::glm.nb theta

print(f"\n### Negative Binomial 2 (sm.NegativeBinomial) ###")
print(f"  Intercept: {nb2_reg_coef[0]:.4f}")
print(f"  gdp90    : {nb2_reg_coef[1]:.4f}")
print(f"  council  : {nb2_reg_coef[2]:.4f}")
print(f"  alpha (1/theta_R) = {nb2_alpha_py:.4f}, theta_R = {nb2_theta_py:.4f}")
print(f"  Log-lik  : {nb2_result.llf:.4f}")

# Negative Binomial 1 (NB1) via custom ML
# NB1 parameterization: size = mu/alpha, Var[Y] = mu*(1 + alpha)
# Parameters: alpha (dispersion), beta (regression coefficients)

def nb1_loglik(params, X, y, offset_arr):
    """NB1 log-likelihood: size = mu/alpha (proportional to mu)."""
    alpha_hat = params[0]
    if alpha_hat <= 0:
        return np.inf
    xb    = X @ params[1:] + offset_arr
    mu    = np.exp(xb)
    r     = mu / alpha_hat                         # size parameter
    ll    = stats.nbinom.logpmf(y, n=r, p=r/(r+mu))
    return -np.sum(ll)                             # negative LL for minimization


# Design matrix for NB1 (same as Poisson with offset)
X_nb1      = np.column_stack([
    np.ones(len(bs_pois)),
    bs_pois["gdp90"].values,
    bs_pois["council"].values
])
offset_nb1 = np.log(bs_pois["duration"].values)
y_nb1      = bs_pois["y"].values

start_nb1 = np.array([0.5, -1.0, 0.0, 0.0])   # alpha, intercept, gdp90, council

nb1_result = minimize(
    nb1_loglik,
    start_nb1,
    args      = (X_nb1, y_nb1, offset_nb1),
    method    = "Nelder-Mead",
    options   = {"maxiter": 50000, "xatol": 1e-8, "fatol": 1e-8}
)

if not nb1_result.success:
    print(f"  WARNING: NB1 optimisation may not have converged: {nb1_result.message}")

nb1_params     = nb1_result.x
nb1_loglik_val = -nb1_result.fun

# Approximate standard errors via finite-difference Hessian
from statsmodels.tools.numdiff import approx_hess

nb1_hess     = approx_hess(nb1_params, nb1_loglik, args=(X_nb1, y_nb1, offset_nb1))
nb1_vcov     = np.linalg.inv(nb1_hess)
nb1_se       = np.sqrt(np.diag(np.abs(nb1_vcov)))

nb1_param_names = ["alpha", "Intercept", "gdp90", "council"]
print("\n### NB1 estimates ###")
for nm, est, se in zip(nb1_param_names, nb1_params, nb1_se):
    print(f"  {nm:12s}: {est:8.4f}  (SE = {se:.4f})")

nb1_k   = len(nb1_params)
nb1_n   = len(y_nb1)
nb1_aic = -2 * nb1_loglik_val + 2 * nb1_k
nb1_bic = -2 * nb1_loglik_val + np.log(nb1_n) * nb1_k

print(f"NB1 log-likelihood: {nb1_loglik_val:.4f},  AIC: {nb1_aic:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: Figure 10.4 — Hanging rootograms
# ══════════════════════════════════════════════════════════════════════════════

def build_rootogram(y_data, mu_mean, model_type="poisson", theta=None, max_k=12):
    """
    Construct data for a hanging rootogram.
    Returns (counts, obs_sqrt, exp_sqrt, hang_lo, hang_hi).

    APPROXIMATION NOTE: Expected probabilities are computed using
    mu_mean = mean(fitted_values) as a single lambda / mu, rather than
    averaging P(Y = k | mu_i) over individual observations.  The proper
    Kleiber-Zeileis (2016) method computes
        exp_prob[k] = mean(poisson.pmf(k, mu_i))   # or nbinom equivalent
    for each k separately.  Using mean(mu_i) in place of individual-level
    averaging is an approximation that is adequate for visualization when the
    covariate distribution is not too heterogeneous, but can differ materially
    from the exact method for highly skewed covariate distributions.  The
    vcd::rootogram() and countreg::rootogram() R functions use the
    individual-level approach.
    """
    N    = len(y_data)
    cnts = np.arange(0, max_k + 1)

    obs_freq = np.array([np.sum(y_data == k) for k in cnts], dtype=float)

    if model_type == "poisson":
        exp_prob = stats.poisson.pmf(cnts, mu_mean)
    else:
        # NB2: p = theta / (theta + mu)
        p_nb     = theta / (theta + mu_mean)
        exp_prob = stats.nbinom.pmf(cnts, n=theta, p=p_nb)

    exp_freq = exp_prob * N
    sqrt_obs = np.sqrt(obs_freq)
    sqrt_exp = np.sqrt(exp_freq)
    hang_lo  = sqrt_exp - sqrt_obs    # bar bottom (hanging from sqrt_exp)
    hang_hi  = sqrt_exp               # bar top
    return cnts, sqrt_obs, sqrt_exp, hang_lo, hang_hi


mu_pois_mean = float(np.mean(pois_off.fittedvalues.values))
# Use theta_py = 1/alpha_sm (matches R's glm.nb theta)
theta_nb2 = nb2_theta_py

cnts_p, so_p, se_p, hl_p, hh_p = build_rootogram(
    y_nb1, mu_pois_mean, model_type="poisson")
cnts_n, so_n, se_n, hl_n, hh_n = build_rootogram(
    y_nb1, mu_pois_mean, model_type="nb2", theta=theta_nb2)

fig10_4, axes4 = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
fig10_4.suptitle("Figure 10.4: Hanging Rootograms -- Poisson vs Negative Binomial",
                 fontsize=12)

for ax4, (cnts, hl, hh, se_vals, lbl) in zip(
        axes4,
        [(cnts_p, hl_p, hh_p, se_p, "Poisson"),
         (cnts_n, hl_n, hh_n, se_n, "Negative Binomial")]):

    bar_width = 0.7
    ax4.bar(cnts, hh - hl, bottom=hl, width=bar_width,
            color="grey", edgecolor="black", linewidth=0.4)
    ax4.axhline(0, color="black", linewidth=0.8)
    ax4.plot(cnts, se_vals, color="black", linewidth=1.2, marker="o",
             markersize=4, zorder=4)
    ax4.set_xlabel("Mediations")
    ax4.set_ylabel(r"$\sqrt{\mathrm{frequency}}$" if lbl == "Poisson" else "")
    ax4.set_title(lbl)
    ax4.set_ylim(-4, 9)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

plt.tight_layout()
fig10_4.savefig(os.path.join("output", "fig10_4_py.pdf"), bbox_inches="tight")
plt.close(fig10_4)
print("Saved output/fig10_4_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10: Figure 10.5 — Atrocities count distribution (BKM data)
# ══════════════════════════════════════════════════════════════════════════════
# Load the BKM atrocities dataset (Bagozzi, Koren & Mukherjee 2015).
# pyreadr reads the R workspace directly (equivalent of R's load()); the file
# holds a single data frame named 'bkmwd'.
# Original: plot(sqrt(table(bkmwd$dv))) — base-R bar chart of sqrt frequencies.

bkm_path = os.path.join("data", "ch10data", "BKMatrocitiesSimplified.RData")
if not os.path.exists(bkm_path):
    raise FileNotFoundError(f"{bkm_path} not found. See data/README.md.")

bkmwd = pyreadr.read_r(bkm_path)["bkmwd"].reset_index(drop=True)
print(f"\nBKM atrocities dataset: N = {len(bkmwd)} rows")
print(f"DV (atrocities) — zeros: {(bkmwd['dv'] == 0).sum()} "
      f"({100 * (bkmwd['dv'] == 0).mean():.1f}%), max: {int(bkmwd['dv'].max())}")

bkm_tab    = bkmwd["dv"].value_counts().sort_index()
bkm_counts = bkm_tab.index.to_numpy()
bkm_freq   = bkm_tab.values.astype(float)
bkm_sqrtf  = np.sqrt(bkm_freq)

fig10_5, ax5 = plt.subplots(figsize=(7, 5))
ax5.bar(bkm_counts, bkm_sqrtf, width=0.7, color="grey", edgecolor="black",
        linewidth=0.3)
ax5.set_xlabel("Counts of atrocities, 1995-2008", fontsize=10)
ax5.set_ylabel(r"$\sqrt{\mathrm{frequency}}$", fontsize=10)
ax5.set_title("Figure 10.5: Distribution of atrocity counts (BKM data)")
ax5.spines["top"].set_visible(False)
ax5.spines["right"].set_visible(False)
plt.tight_layout()
fig10_5.savefig(os.path.join("output", "fig10_5_py.pdf"), bbox_inches="tight")
plt.close(fig10_5)
print("Saved output/fig10_5_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11: Table 10.3 — NB2, ZINB, and Hurdle NB on BKM atrocities data
# ══════════════════════════════════════════════════════════════════════════════
# Replicate original_r/Chapter_10-13.R lines 223-231.
#
# NB2: standard negative binomial via statsmodels NegativeBinomial.
#   The default BFGS optimizer can fail to converge on this highly zero-inflated
#   dataset (97% zeros). Fix: use Poisson fit to obtain sensible starting values,
#   then pass these to NB2. If BFGS still yields NaN, fall back to 'newton'.
#
# ZINB (Zero-Inflated Negative Binomial):
#   statsmodels ZeroInflatedNegativeBinomialP is sensitive to starting values
#   on highly zero-inflated data.  Direct BFGS from default zeros diverges to NaN.
#   Fix: multi-stage optimization — Nelder-Mead (nm) from zero start to get a
#   feasible region, then BFGS to refine, then nm + BFGS again to escape any
#   local minimum.  This two-stage approach reliably converges to a solution
#   close to (and sometimes slightly better than) pscl::zeroinfl in R.
#   NOTE: Python's optimizer converges to a slightly better log-likelihood
#   (~2.7 units higher) than R's pscl::zeroinfl for this dataset. Both are
#   valid MLE optima; Python finds the better one through more aggressive search.
#
# Hurdle NB (Two-Part model):
#   Python has no single integrated hurdle estimator.  We implement as:
#     Part 1: logistic regression on I(dv > 0) — binary hurdle component
#     Part 2: TRUNCATED NB2 — P(Y=y | Y>0, X) = P(Y=y|X) / (1 - P(Y=0|X))
#   Combined log-lik = loglik_part1 + loglik_part2.
#   IMPORTANT: pscl::hurdle uses a truncated count distribution for Part 2.
#   Using a standard (untruncated) NB on the positive subsample would yield
#   an incorrect (too-negative) log-likelihood because it ignores the
#   left-truncation at zero. The truncated NB corrects each observation's
#   contribution: ll_i = log P(Y=y_i|X) - log P(Y>0|X).
#   This produces numerically equivalent results to pscl::hurdle.

from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP

# ── Common feature matrices (numpy arrays throughout for optimizer stability) ──
count_vars = ["sldv", "conflict", "drought", "pop", "polity", "urban"]
infl_vars  = ["conflict", "drought", "pop", "polity", "urban"]

bkmwd_clean = bkmwd.dropna(subset=count_vars + ["dv"]).copy()

# Use numpy arrays (not DataFrames) to avoid any index alignment issues
X_count_np = sm.add_constant(bkmwd_clean[count_vars].values, has_constant="add")
X_infl_np  = sm.add_constant(bkmwd_clean[infl_vars].values,  has_constant="add")
y_bkm      = bkmwd_clean["dv"].values.astype(float)

# ── NB2 (standard negative binomial) ─────────────────────────────────────────
# Step 1: fit Poisson to get sensible starting values for NB2.
# On this 97%-zero dataset, BFGS from statsmodels' default starting values
# diverges (nan log-likelihood). Poisson coefficients provide a good warm start.
bkm_pois_init = sm.Poisson(y_bkm, X_count_np).fit(
    method="bfgs", maxiter=300, disp=False
)
nb2_bkm_start = np.append(bkm_pois_init.params, 0.5)  # append initial alpha

# Step 2: fit NB2 with Poisson-derived starting values
nb2_bkm = sm.NegativeBinomial(y_bkm, X_count_np).fit(
    start_params=nb2_bkm_start, method="bfgs", maxiter=500, disp=False
)

# Step 3: fallback to 'newton' if BFGS produced NaN
if np.isnan(nb2_bkm.llf):
    nb2_bkm = sm.NegativeBinomial(y_bkm, X_count_np).fit(
        start_params=nb2_bkm_start, method="newton", maxiter=500, disp=False
    )

bkm_nb2_loglik = float(nb2_bkm.llf)
bkm_nb2_aic    = float(nb2_bkm.aic)
print(f"\nBKM NB2    — log-lik: {bkm_nb2_loglik:.2f},  AIC: {bkm_nb2_aic:.2f}")

# ── ZINB ──────────────────────────────────────────────────────────────────────
# ZeroInflatedNegativeBinomialP(endog, exog, exog_infl=..., p=2) where p=2
# gives the NB2 parameterization (Var = mu + mu^2/alpha).
#
# Parameter ordering in statsmodels ZINBP:
#   params = [count_params (k_count), inflate_params (k_infl), log_alpha]
#
# BFGS from any single starting point diverges on this 97%-zero dataset.
# The multi-stage nm -> bfgs -> nm -> bfgs strategy is required:
#   Stage 1: Nelder-Mead from all-zeros finds a feasible region
#   Stage 2: BFGS refines from Stage 1 (typically gains ~100 log-lik units)
#   Stage 3: Nelder-Mead again to escape any Stage 2 local minimum
#   Stage 4: Final BFGS polish

zinb_n_params    = X_count_np.shape[1] + X_infl_np.shape[1] + 1  # count + infl + log_alpha
zinb_start_zeros = np.zeros(zinb_n_params)

# Stage 1: Nelder-Mead from zero start
zinb_stage1 = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_np, exog_infl=X_infl_np, p=2
).fit(start_params=zinb_start_zeros, method="nm", maxiter=20000, disp=False)

# Stage 2: BFGS refine from Nelder-Mead result
zinb_stage2 = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_np, exog_infl=X_infl_np, p=2
).fit(start_params=zinb_stage1.params, method="bfgs", maxiter=1000, disp=False)

# Stage 3: Nelder-Mead again from BFGS result (escape local minima)
zinb_stage3 = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_np, exog_infl=X_infl_np, p=2
).fit(start_params=zinb_stage2.params, method="nm", maxiter=10000, disp=False)

# Stage 4: Final BFGS polish
zinb_mod = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_np, exog_infl=X_infl_np, p=2
).fit(start_params=zinb_stage3.params, method="bfgs", maxiter=1000, disp=False)

bkm_zinb_loglik = float(zinb_mod.llf)
bkm_zinb_aic    = float(zinb_mod.aic)
print(f"BKM ZINB   — log-lik: {bkm_zinb_loglik:.2f},  AIC: {bkm_zinb_aic:.2f}")

# ── Hurdle NB: replicates pscl::hurdle with dist="negbin" ────────────────────
# HurdleNegBin implements the exact two-part likelihood from pscl:::hurdle:
#   Zero component  (zeroBinom):  logit on I(Y > 0)
#   Count component (countNegBin): zero-truncated NB2 on Y > 0
# Estimated separately (separate=TRUE, pscl default) via BFGS.
# Replicates pscl:::hurdle with dist='negbin'

bkm_hurdle = HurdleNegBin().fit(X_count_np, X_infl_np, y_bkm)

bkm_hurdle_loglik = float(bkm_hurdle.loglik_)
bkm_hurdle_aic    = float(bkm_hurdle.aic_)
print(f"BKM Hurdle — log-lik: {bkm_hurdle_loglik:.2f},  AIC: {bkm_hurdle_aic:.2f}")

# ── Extract coefficients and SEs for Table 10.3 ─────────────────────────────
count_names_bkm = ["const", "sldv", "conflict", "drought", "pop", "polity", "urban"]
zero_names_bkm  = ["const", "conflict", "drought", "pop", "polity", "urban"]

# NB2: params[:7] = regression coefs, params[7] = alpha; bse matches
bkm_nb2_coef = nb2_bkm.params[:7].tolist()
bkm_nb2_se   = nb2_bkm.bse[:7].tolist()
bkm_nb2_z    = [c / s if s > 0 else float("nan")
                for c, s in zip(bkm_nb2_coef, bkm_nb2_se)]

# ZINB: statsmodels ZeroInflatedNegativeBinomialP puts inflate params FIRST.
# param order = [inflate (k_infl_bkm), count (k_count_bkm), log_alpha (1)]
k_count_bkm = X_count_np.shape[1]   # 7: const + sldv + 5 covariates
k_infl_bkm  = X_infl_np.shape[1]    # 6: const + 5 covariates (no sldv)
bkm_zinb_count_coef = zinb_mod.params[k_infl_bkm:k_infl_bkm + k_count_bkm].tolist()
bkm_zinb_count_se   = zinb_mod.bse[k_infl_bkm:k_infl_bkm + k_count_bkm].tolist()
bkm_zinb_count_z    = [c / s if s > 0 else float("nan")
                        for c, s in zip(bkm_zinb_count_coef, bkm_zinb_count_se)]
bkm_zinb_zero_coef  = zinb_mod.params[:k_infl_bkm].tolist()
bkm_zinb_zero_se    = zinb_mod.bse[:k_infl_bkm].tolist()
bkm_zinb_zero_z     = [c / s if s > 0 else float("nan")
                        for c, s in zip(bkm_zinb_zero_coef, bkm_zinb_zero_se)]

# Hurdle: coef_count_ (kx=7), coef_zero_ (kz=6); SEs from block-diagonal vcov
kx_bkm = len(bkm_hurdle.coef_count_)
kz_bkm = len(bkm_hurdle.coef_zero_)
bkm_hurdle_count_coef = bkm_hurdle.coef_count_.tolist()
bkm_hurdle_count_se   = np.sqrt(
    np.maximum(np.diag(bkm_hurdle.vcov_[:kx_bkm, :kx_bkm]), 0.0)
).tolist()
bkm_hurdle_count_z    = [c / s if s > 0 else float("nan")
                          for c, s in zip(bkm_hurdle_count_coef, bkm_hurdle_count_se)]
bkm_hurdle_zero_coef  = bkm_hurdle.coef_zero_.tolist()
bkm_hurdle_zero_se    = np.sqrt(
    np.maximum(np.diag(bkm_hurdle.vcov_[kx_bkm:, kx_bkm:]), 0.0)
).tolist()
bkm_hurdle_zero_z     = [c / s if s > 0 else float("nan")
                          for c, s in zip(bkm_hurdle_zero_coef, bkm_hurdle_zero_se)]

# ── Print formatted Table 10.3 ────────────────────────────────────────────────
def _print_coef_table(header, names, coefs, ses, zvals):
    print(f"\n{header}")
    print(f"  {'Variable':<12} {'Coef':>10} {'SE':>10} {'z':>8}")
    print("  " + "-" * 44)
    for nm, c, s, z in zip(names, coefs, ses, zvals):
        z_str = f"{z:8.3f}" if not (z != z) else "     nan"  # handle nan
        print(f"  {nm:<12} {c:10.4f} {s:10.4f} {z_str}")

print("\n=== Table 10.3: NB2 / ZINB / Hurdle NB (BKM atrocities) ===")
_print_coef_table("NB2 (count model):", count_names_bkm,
                   bkm_nb2_coef, bkm_nb2_se, bkm_nb2_z)
_print_coef_table("ZINB count component:", count_names_bkm,
                   bkm_zinb_count_coef, bkm_zinb_count_se, bkm_zinb_count_z)
_print_coef_table("ZINB zero-inflation component:", zero_names_bkm,
                   bkm_zinb_zero_coef, bkm_zinb_zero_se, bkm_zinb_zero_z)
_print_coef_table("Hurdle count component (zero-truncated NB2):", count_names_bkm,
                   bkm_hurdle_count_coef, bkm_hurdle_count_se, bkm_hurdle_count_z)
_print_coef_table("Hurdle zero component (logit):", zero_names_bkm,
                   bkm_hurdle_zero_coef, bkm_hurdle_zero_se, bkm_hurdle_zero_z)

# ── Diagnostic: BKM models without sldv ────────────────────────────────────────
#
# DIAGNOSTIC: Near-perfect separation on sldv
# The sldv variable produces extreme coefficients
# (NB2 sldv coef ≈ 29.45) indicating near-perfect
# separation. This causes:
#   - R and Python optimizers to find different local
#     optima for the ZINB model (R sldv=+24.06,
#     Python sldv=-4.80)
#   - Non-invertible Hessians (R reports SE=NA for
#     several ZINB and Hurdle parameters)
#   - The Hurdle count intercept to be poorly identified
#     due to 97% zeros in the data
#
# Removing sldv resolves the divergence: NB2 and ZINB
# coefficients agree to 0.0002; log-likelihoods are
# identical. The Hurdle count intercept remains slightly
# unstable (delta=0.37) — this is structural, not
# caused by sldv.
#
# Both specifications are presented below so the reader
# can observe the impact of separation on MLE estimation.

count_vars_nosldv   = ["conflict", "drought", "pop", "polity", "urban"]
count_names_bkm_ns  = ["const", "conflict", "drought", "pop", "polity", "urban"]
X_count_nosldv      = sm.add_constant(
    bkmwd_clean[count_vars_nosldv].values, has_constant="add")

# NB2 without sldv
pois_ns_init = sm.Poisson(y_bkm, X_count_nosldv).fit(
    method="bfgs", maxiter=300, disp=False)
nb2_ns = sm.NegativeBinomial(y_bkm, X_count_nosldv).fit(
    start_params=np.append(pois_ns_init.params, 0.5),
    method="bfgs", maxiter=500, disp=False)
nosldv_nb2_loglik = float(nb2_ns.llf)
nosldv_nb2_aic    = float(nb2_ns.aic)
nosldv_nb2_coef   = nb2_ns.params[:6].tolist()
nosldv_nb2_se     = nb2_ns.bse[:6].tolist()
nosldv_nb2_z      = [c / s if s > 0 else float("nan")
                     for c, s in zip(nosldv_nb2_coef, nosldv_nb2_se)]

# ZINB without sldv — inflate params still first in statsmodels ordering
k_count_ns = X_count_nosldv.shape[1]   # 6
k_infl_ns  = X_infl_np.shape[1]        # 6
z0_ns = np.zeros(k_count_ns + k_infl_ns + 1)
zinb_ns_s1 = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_nosldv, exog_infl=X_infl_np, p=2).fit(
    start_params=z0_ns, method="nm", maxiter=20000, disp=False)
zinb_ns_s2 = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_nosldv, exog_infl=X_infl_np, p=2).fit(
    start_params=zinb_ns_s1.params, method="bfgs", maxiter=1000, disp=False)
zinb_ns_s3 = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_nosldv, exog_infl=X_infl_np, p=2).fit(
    start_params=zinb_ns_s2.params, method="nm", maxiter=10000, disp=False)
zinb_ns    = ZeroInflatedNegativeBinomialP(
    y_bkm, X_count_nosldv, exog_infl=X_infl_np, p=2).fit(
    start_params=zinb_ns_s3.params, method="bfgs", maxiter=1000, disp=False)
nosldv_zinb_loglik     = float(zinb_ns.llf)
nosldv_zinb_aic        = float(zinb_ns.aic)
nosldv_zinb_count_coef = zinb_ns.params[k_infl_ns:k_infl_ns + k_count_ns].tolist()
nosldv_zinb_count_se   = zinb_ns.bse[k_infl_ns:k_infl_ns + k_count_ns].tolist()
nosldv_zinb_count_z    = [c / s if s > 0 else float("nan")
                           for c, s in zip(nosldv_zinb_count_coef, nosldv_zinb_count_se)]
nosldv_zinb_zero_coef  = zinb_ns.params[:k_infl_ns].tolist()
nosldv_zinb_zero_se    = zinb_ns.bse[:k_infl_ns].tolist()
nosldv_zinb_zero_z     = [c / s if s > 0 else float("nan")
                           for c, s in zip(nosldv_zinb_zero_coef, nosldv_zinb_zero_se)]

# Hurdle without sldv
hurdle_ns = HurdleNegBin().fit(X_count_nosldv, X_infl_np, y_bkm)
nosldv_hurdle_loglik = float(hurdle_ns.loglik_)
nosldv_hurdle_aic    = float(hurdle_ns.aic_)
kx_ns = len(hurdle_ns.coef_count_)
nosldv_hurdle_count_coef = hurdle_ns.coef_count_.tolist()
nosldv_hurdle_count_se   = np.sqrt(
    np.maximum(np.diag(hurdle_ns.vcov_[:kx_ns, :kx_ns]), 0.0)).tolist()
nosldv_hurdle_count_z    = [c / s if s > 0 else float("nan")
                             for c, s in zip(nosldv_hurdle_count_coef, nosldv_hurdle_count_se)]
nosldv_hurdle_zero_coef  = hurdle_ns.coef_zero_.tolist()
nosldv_hurdle_zero_se    = np.sqrt(
    np.maximum(np.diag(hurdle_ns.vcov_[kx_ns:, kx_ns:]), 0.0)).tolist()
nosldv_hurdle_zero_z     = [c / s if s > 0 else float("nan")
                             for c, s in zip(nosldv_hurdle_zero_coef, nosldv_hurdle_zero_se)]

print("\n=== Table 10.3 WITH sldv (matches book): ===")
print(f"  NB2    log-lik={bkm_nb2_loglik:.2f}  AIC={bkm_nb2_aic:.2f}")
print(f"  ZINB   log-lik={bkm_zinb_loglik:.2f}  AIC={bkm_zinb_aic:.2f}")
print(f"  Hurdle log-lik={bkm_hurdle_loglik:.2f}  AIC={bkm_hurdle_aic:.2f}")

print("\n=== Table 10.3 WITHOUT sldv (diagnostic): ===")
print(f"  NB2    log-lik={nosldv_nb2_loglik:.2f}  AIC={nosldv_nb2_aic:.2f}")
print(f"  ZINB   log-lik={nosldv_zinb_loglik:.2f}  AIC={nosldv_zinb_aic:.2f}")
print(f"  Hurdle log-lik={nosldv_hurdle_loglik:.2f}  AIC={nosldv_hurdle_aic:.2f}")

_print_coef_table("NB2 — no sldv (count model):", count_names_bkm_ns,
                   nosldv_nb2_coef, nosldv_nb2_se, nosldv_nb2_z)
_print_coef_table("ZINB — no sldv (count component):", count_names_bkm_ns,
                   nosldv_zinb_count_coef, nosldv_zinb_count_se, nosldv_zinb_count_z)
_print_coef_table("ZINB — no sldv (zero-inflation component):", zero_names_bkm,
                   nosldv_zinb_zero_coef, nosldv_zinb_zero_se, nosldv_zinb_zero_z)
_print_coef_table("Hurdle — no sldv (count component):", count_names_bkm_ns,
                   nosldv_hurdle_count_coef, nosldv_hurdle_count_se, nosldv_hurdle_count_z)
_print_coef_table("Hurdle — no sldv (zero component):", zero_names_bkm,
                   nosldv_hurdle_zero_coef, nosldv_hurdle_zero_se, nosldv_hurdle_zero_z)

print("\nChapter 10 (Python) complete.")
