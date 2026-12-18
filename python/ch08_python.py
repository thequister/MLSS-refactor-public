#!/usr/bin/env python3
"""
Chapter 8: Ordered Logit Models — Python Edition

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Python translation of original_r/Chapter_8-13.R.

Covers:
  - Figure 8.1: Two logistic density curves with cutpoint vertical lines
  - ANES data prep: qtime from timing cols 238:374, age, recodes, renaming
  - Unlabeled exercise: Simple ordered logit (blacks_discrimination ~ blacks_lazy)
  - Table 8.2: Main ordered logit (Obama_LR ~ 6 predictors)
  - Figure 8.2: Predicted probabilities across PID values 1–7
  - Figure 8.3: First-difference density plots (simulation draws)
  - Table 8.3: Krain codebook
  - Table 8.4: OLS + ordered logit on krain genocide severity data
  - Table 8.5: Ordered logit with factor (categorical) variables
  - Table 8.5 cuts: Sequential binary comparison cut-point table
  - Figure 8.4: Mean(magnitud) by predictor value (xmean.ordinaly equivalent)
  - Figure 8.5: Sequential binary logit coefficients across thresholds
  - Figure 8.6: Boxplot of log(MORTALIT) by XCONST (year 2000)
  - Table 8.6: Three regressions of log(MORTALIT) ~ XCONST

Translation notes:
  polr(..., method="logistic") -> ordered_logit_fit() replicates MASS:::polr:
                                   same BFGS optimizer, same threshold
                                   reparameterization (log-diff for ordering),
                                   same starting-value strategy as polr().
  MASS::mvrnorm()              -> numpy.random.multivariate_normal
  plogis()                     -> scipy.special.expit
  rlogis()                     -> scipy.stats.logistic.rvs
  density()                    -> scipy.stats.gaussian_kde
  rms::plot.xmean.ordinaly()   -> manual: mean(y) at each unique predictor value
  rms::lrm()                   -> statsmodels.formula.api.logit()
  contr.sdif (MASS)            -> manual successive-difference contrast matrix
  stargazer()                  -> pandas DataFrame printed to stdout
  brewer.pal("Greys")          -> matplotlib gray shades

Numerical differences vs R:
  - Ordered logit coefficients: match polr() closely; same BFGS optimizer,
    same threshold reparameterization, same starting-value strategy.
  - polr.fit() supplies an analytical gradient (gmin) to optim(); this script
    uses scipy's numerical gradient (no jac= argument).  Numerical agreement
    is unaffected (max|delta| < 1e-4) because both reach the same MLE.
  - polr() with Hess=TRUE returns the Hessian in its internal reparameterized
    space; this script computes the numerical Hessian in (beta, zeta) space.
    Standard errors are equivalent up to the delta method transformation.
  - Figure 8.3 draws: different RNG stream from R's set.seed(123) + mvrnorm();
    density shapes should be equivalent.
  - Sequential binary logits (Fig 8.5) match R lrm() coefficients closely;
    small differences may arise because lrm() uses a different optimiser.

Run from the project root directory.
"""

import os
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit, logit
from scipy.stats import logistic as scipy_logistic, gaussian_kde
from scipy.optimize import minimize, approx_fprime
from numpy.linalg import inv
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(123)

# ── Output directory ───────────────────────────────────────────────────────────
os.makedirs("output", exist_ok=True)

# ── Data extraction ────────────────────────────────────────────────────────────
zip_path   = os.path.join("data", "ch8data-13.zip")
anes_path  = os.path.join("data", "ch8data", "anes_pilot_2016.csv")
krain_path = os.path.join("data", "ch8data", "isq05.dta")
polity_path = os.path.join("data", "ch8data", "politymortality.csv")

if not os.path.exists(anes_path):
    if not os.path.exists(zip_path):
        raise FileNotFoundError("data/ch8data-13.zip not found.")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall("data")
    print("Extracted ch8data-13.zip to data/ch8data/")


# ── Ordered logit helper ───────────────────────────────────────────────────────
# Replicates MASS:::polr

def ordered_logit_fit(y, X, maxiter=5000):
    """
    Fit proportional-odds ordered logistic regression.
    Replicates MASS:::polr with method='logistic'.

    Matches polr() in:
      - Link function: logistic (plogis / expit)
      - Threshold reparameterization: theta[0]=zeta[0], theta[j]=log(zeta[j]-zeta[j-1])
        for j>0 — guarantees strict ordering, as in polr.fit()
      - Optimizer: BFGS (polr.fit uses optim(..., method='BFGS'))
      - Starting values: binary logit on median split for beta; evenly spaced
        logit thresholds adjusted for intercept — exact polr() strategy

    Parameters
    ----------
    y : array-like of int, 0-indexed category labels (remapped internally)
    X : (N, p) array-like, design matrix WITHOUT intercept (polr drops intercept)
    maxiter : int — max BFGS iterations

    Returns
    -------
    beta   : (p,)      coefficient vector for predictors
    zeta   : (K-1,)    cut-point vector (same ordering as polr's $zeta)
    llf    : float     log-likelihood at convergence
    cov    : (p+K-1, p+K-1) covariance (numerical Hessian in (beta,zeta) space)
    result : scipy OptimizeResult (in internal reparameterized space)

    Model: P(Y <= j | x) = expit(zeta_j - x @ beta)
           P(Y = j  | x) = P(Y<=j) - P(Y<=j-1), boundary conditions P(Y<=-1)=0, P(Y<=K-1)=1
    """
    # Replicates MASS:::polr
    y = np.asarray(y, dtype=int)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    cats  = np.sort(np.unique(y))
    K     = len(cats)
    q     = K - 1                              # number of thresholds
    y_idx = np.searchsorted(cats, y)           # remap to 0 .. K-1

    # ── Threshold reparameterization (matching polr.fit internals) ────────────
    # Store theta = [zeta[0], log(zeta[1]-zeta[0]), ..., log(zeta[q-1]-zeta[q-2])]
    # so that zeta = cumsum([theta[0], exp(theta[1]), ..., exp(theta[q-1])])
    # This guarantees strict ordering: zeta[j] > zeta[j-1] for all j.
    def get_zeta(theta_q):
        diffs = np.concatenate([[theta_q[0]], np.exp(theta_q[1:])])
        return np.cumsum(diffs)

    # ── Vectorized negative log-likelihood (internal parameterization) ────────
    def neg_log_lik(par):
        beta   = par[:p]
        zeta   = get_zeta(par[p:])
        eta    = X @ beta                       # linear predictor

        # Cumulative probs: P(Y <= j | x) = expit(zeta[j] - eta)
        # cum_full[:,0]=0, cum_full[:,j+1]=expit(zeta[j]-eta), cum_full[:,K]=1
        cum = expit(np.clip(zeta[np.newaxis, :] - eta[:, np.newaxis], -100, 100))
        cum_full = np.concatenate([np.zeros((n, 1)), cum, np.ones((n, 1))], axis=1)

        # P(Y=j|x) = cum_full[:,j+1] - cum_full[:,j]
        p_obs = cum_full[np.arange(n), y_idx + 1] - cum_full[np.arange(n), y_idx]
        return -np.sum(np.log(np.maximum(p_obs, 1e-15)))

    # ── Starting values: exact polr() strategy ────────────────────────────────
    # polr(): q1 = llev %/% 2; binary logit on I(y > q1); evenly spaced thresholds
    q1 = K // 2                                 # median level (1-indexed in R → K//2)
    y_bin = (y_idx >= q1).astype(float)         # matches R: y > q1 (1-indexed)
    X_aug = np.column_stack([np.ones(n), X])    # add intercept for binary logit

    try:
        logit_init = sm.Logit(y_bin, X_aug).fit(method="bfgs", disp=False)
        intercept  = float(logit_init.params[0])
        beta_start = logit_init.params[1:].copy()
    except Exception:
        intercept  = 0.0
        beta_start = np.zeros(p)

    # Evenly spaced thresholds: logit((1:q)/(q+1)), shifted by intercept
    # polr(): spacing <- logit((1:q)/(q+1)); gammas <- -coefs[1] + spacing - spacing[q1]
    spacing = logit(np.arange(1, q + 1) / (q + 1))  # length q, 0-indexed
    adj_idx = max(q1 - 1, 0)                         # spacing[q1] 1-indexed → [q1-1] 0-indexed
    gammas  = -intercept + spacing - spacing[adj_idx]

    # Reparameterize to internal theta for polr.fit:
    # s0 = c(beta, gammas[0], log(diff(gammas)))
    if q > 1:
        diffs = np.diff(gammas)
        diffs = np.maximum(diffs, 1e-8)             # guard log(0)
        theta_q_start = np.concatenate([[gammas[0]], np.log(diffs)])
    else:
        theta_q_start = np.array([gammas[0]])

    par0 = np.concatenate([beta_start, theta_q_start])

    # ── BFGS optimization (matches polr.fit: optim(..., method='BFGS')) ────────
    result = minimize(neg_log_lik, par0, method="BFGS",
                      options={"maxiter": maxiter})

    par_hat    = result.x
    beta_hat   = par_hat[:p]
    zeta_hat   = get_zeta(par_hat[p:])
    llf        = -result.fun

    # ── Covariance via numerical Hessian in (beta, zeta) space ────────────────
    # polr() with Hess=TRUE returns the Hessian in polr.fit's internal
    # reparameterized space; we instead compute it in the (beta, zeta) space
    # so that SE interpretation is direct (no delta-method needed).
    def neg_ll_bz(par_bz):
        beta = par_bz[:p]
        zeta = par_bz[p:]
        eta  = X @ beta
        cum  = expit(np.clip(zeta[np.newaxis, :] - eta[:, np.newaxis], -100, 100))
        cum_full = np.concatenate([np.zeros((n, 1)), cum, np.ones((n, 1))], axis=1)
        p_obs = cum_full[np.arange(n), y_idx + 1] - cum_full[np.arange(n), y_idx]
        return -np.sum(np.log(np.maximum(p_obs, 1e-15)))

    par_bz = np.concatenate([beta_hat, zeta_hat])
    eps    = 1e-5
    n_par  = len(par_bz)
    H      = np.zeros((n_par, n_par))
    g0     = approx_fprime(par_bz, neg_ll_bz, eps)
    for j in range(n_par):
        xp = par_bz.copy()
        xp[j] += eps
        H[j] = (approx_fprime(xp, neg_ll_bz, eps) - g0) / eps
    try:
        cov = inv(H)
    except np.linalg.LinAlgError:
        cov = np.full((n_par, n_par), np.nan)

    return beta_hat, zeta_hat, llf, cov, result


def polr_summary(beta, zeta, cov, coef_names, cut_names):
    """Print a polr-style coefficient table."""
    all_params = np.concatenate([beta, zeta])
    se = np.sqrt(np.diag(cov))
    z  = all_params / se
    print(f"\n{'Variable':<30} {'Coef':>10} {'SE':>10} {'z':>8}")
    print("-" * 62)
    for name, val, s, zv in zip(
        list(coef_names) + list(cut_names),
        all_params, se, z
    ):
        print(f"  {name:<28} {val:10.4f} {s:10.4f} {zv:8.3f}")


# ── Figure 8.1: Logistic densities with cutpoints ──────────────────────────────
print("\n" + "=" * 70)
print("Figure 8.1: Logistic density curves with cut-points")
print("=" * 70)

x_grid = np.linspace(-6, 6, 500)
cutpoints = [-2.0, -0.9, 0.7, 2.4]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x_grid, scipy_logistic.pdf(x_grid, loc=0, scale=1),
        lw=2, color="black", label=r"$\mathbf{x}_i^T\beta$")
ax.plot(x_grid, scipy_logistic.pdf(x_grid, loc=2, scale=1),
        lw=2, color="black", linestyle="--", label=r"$\mathbf{x}_j^T\beta$")

for tau in cutpoints:
    y_top = scipy_logistic.pdf(tau, loc=0, scale=1)
    ax.plot([tau, tau], [0, y_top], color="gray", lw=1.2)

ax.set_xticks(cutpoints)
ax.set_xticklabels(
    [r"$\tau_{SD-D}$", r"$\tau_{D-DK}$", r"$\tau_{DK-A}$", r"$\tau_{A-SA}$"],
    fontsize=9
)
ax.set_xlabel(r"$Y^*$")
ax.set_ylabel("")
ax.set_xlim(-6, 6)
ax.text(0,  0.22, r"$\mathbf{x}_i^T\beta$", ha="center", fontsize=9)
ax.text(2,  0.22, r"$\mathbf{x}_j^T\beta$", ha="center", fontsize=9)
ax.text(3.5, 0.01, "strongly\nagree",  ha="center", fontsize=8)
ax.text(1.3, 0.01, "agree",            ha="center", fontsize=8)
ax.legend(loc="upper left", fontsize=8)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.yaxis.set_visible(False)

plt.tight_layout()
fig81_path = os.path.join("output", "fig8_1_py.pdf")
plt.savefig(fig81_path)
plt.close()
print(f"Saved {fig81_path}")


# ── ANES data preparation ──────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANES 2016 Pilot Survey — data preparation")
print("=" * 70)

anes_raw = pd.read_csv(anes_path)

# qtime: sum of page-timing columns (0-indexed positions 238:374) / 60 minutes
# These are the survey-page timing variables; fragile to column-order changes.
anes_raw["qtime"] = (
    anes_raw.iloc[:, 238:374]
    .apply(pd.to_numeric, errors="coerce")
    .sum(axis=1) / 60.0
)
anes_raw["age"] = 2016 - anes_raw["birthyr"]

# Preserve original R column ORDER (anes[,colnames(anes)%in%use]):
# columns appear in their positional order within the dataframe, NOT the order
# of the 'use' vector.  New columns (qtime, age) are appended last.
#
# Sorted by position: caseid(1), weight(2), follow(4), givefut(10), lazyb(43),
#   lcbo(63), disc_b(92), disc_m(97), incgap20(119), getahead(128),
#   race(219), educ(221), faminc(226), pid7(231), then qtime, age, white
base_cols = [
    "caseid", "weight", "follow", "givefut", "lazyb",
    "lcbo", "disc_b", "disc_m", "incgap20", "getahead",
    "race", "educ", "faminc", "pid7",
]
anes_sub = anes_raw[base_cols].copy()
anes_sub["survey_time"] = anes_raw["qtime"]
anes_sub["age"]         = anes_raw["age"]
anes_sub["white"]       = (anes_raw["race"] == 1).astype(float)

# pid7 is stored as object (includes blank string for missing)
anes_sub["pid7"] = pd.to_numeric(anes_sub["pid7"], errors="coerce")

# Recode out-of-range values to NA (same thresholds as R script)
anes_sub.loc[anes_sub["faminc"]   > 16, "faminc"]   = np.nan
anes_sub.loc[anes_sub["lcbo"]     >  7, "lcbo"]      = np.nan
anes_sub.loc[anes_sub["disc_b"]   >  7, "disc_b"]    = np.nan
anes_sub.loc[anes_sub["lazyb"]    >  7, "lazyb"]     = np.nan
anes_sub.loc[anes_sub["pid7"]     >  7, "pid7"]      = np.nan
anes_sub.loc[anes_sub["incgap20"] >  5, "incgap20"]  = np.nan
anes_sub.loc[anes_sub["disc_m"]   >  7, "disc_m"]    = np.nan
anes_sub.loc[anes_sub["getahead"] >  7, "getahead"]  = np.nan

anes_sub = anes_sub.dropna().reset_index(drop=True)

# Rename to match R's names(anes.sub)<-c(...)
anes_sub.columns = [
    "caseid", "weight", "follow_politics", "political_donation",
    "lazy_black", "Obama_LR", "black_disc", "men_disc",
    "ineq_up", "get_ahead", "race", "education", "income",
    "pid", "survey_time", "age", "white",
]

# Reverse-code so higher = more discrimination / more lazy
anes_sub["blacks_discrimination"] = -1 * anes_sub["black_disc"] + 6
anes_sub["blacks_lazy"]           = -1 * anes_sub["lazy_black"] + 6

n_anes = len(anes_sub)
print(f"ANES complete cases: {n_anes}")
print(f"Obama_LR categories: {sorted(anes_sub['Obama_LR'].unique().astype(int).tolist())}")


# ── Simple ordered logit: blacks_discrimination ~ blacks_lazy ──────────────────
print("\n" + "=" * 70)
print("Simple ordered logit: blacks_discrimination ~ blacks_lazy  (homework)")
print("=" * 70)

y_bd = anes_sub["blacks_discrimination"].values.astype(int) - 1
X_bd = anes_sub[["blacks_lazy"]].values.astype(float)

beta_bd, zeta_bd, llf_bd, cov_bd, res_bd = ordered_logit_fit(y_bd, X_bd)
polr_summary(beta_bd, zeta_bd, cov_bd,
             coef_names=["blacks_lazy"],
             cut_names=[f"tau_{j}|{j+1}" for j in range(1, len(zeta_bd)+1)])
print(f"\nLog-likelihood: {llf_bd:.4f}")
print(f"Convergence: {res_bd.success}  |  {res_bd.message}")


# ── Main ordered logit: Obama_LR ~ follow_politics + pid + age + ... ──────────
print("\n" + "=" * 70)
print("Main ordered logit: Obama_LR ~ follow_politics + pid + age + "
      "education + income + white")
print("=" * 70)

y_obama = anes_sub["Obama_LR"].values.astype(int) - 1
X_obama = anes_sub[
    ["follow_politics", "pid", "age", "education", "income", "white"]
].values.astype(float)

coef_names_obama = ["follow_politics", "pid", "age", "education", "income", "white"]

beta_obama, zeta_obama, llf_obama, cov_obama, res_obama = ordered_logit_fit(
    y_obama, X_obama
)

n_cats_obama = len(np.unique(y_obama))  # 7
cut_names_obama = [f"tau_{j}|{j+1}" for j in range(1, n_cats_obama)]

polr_summary(beta_obama, zeta_obama, cov_obama,
             coef_names=coef_names_obama,
             cut_names=cut_names_obama)
print(f"\nLog-likelihood: {llf_obama:.4f}")
print(f"Convergence: {res_obama.success}  |  {res_obama.message}")

anes_polr_coef       = beta_obama.tolist()
anes_polr_cutpoints  = zeta_obama.tolist()
anes_polr_llf        = float(llf_obama)


# ── Figure 8.2: Predicted probabilities over PID ──────────────────────────────
print("\n" + "=" * 70)
print("Figure 8.2: Predicted probabilities for Obama ideology by PID")
print("=" * 70)

# Scenario: hold covariates at median; vary PID 1–7
med_follow = float(np.median(anes_sub["follow_politics"]))
med_age    = float(np.median(anes_sub["age"]))
med_educ   = float(np.median(anes_sub["education"]))
med_income = float(np.median(anes_sub["income"]))
pid_vals   = np.arange(1, 8)   # 1,2,...,7

X_pred = np.column_stack([
    np.full(7, med_follow),
    pid_vals,
    np.full(7, med_age),
    np.full(7, med_educ),
    np.full(7, med_income),
    np.ones(7),                # white = TRUE (1)
])

xb = X_pred @ beta_obama       # linear predictor for each PID value
tau = zeta_obama               # 6 cut-points

# P(Y = j | x) = F(tau_j - xb) - F(tau_{j-1} - xb)
probs = np.zeros((7, 7))       # (PID index, category index)
for i in range(7):
    for j in range(7):
        lo = expit(tau[j - 1] - xb[i]) if j > 0 else 0.0
        hi = expit(tau[j]     - xb[i]) if j < 6 else 1.0
        probs[i, j] = hi - lo

gray_shades = [str(g) for g in np.linspace(0.05, 0.85, 7)]
cat_labels = [
    "Pr(extremely liberal)", "Pr(liberal)", "Pr(slightly liberal)",
    "Pr(moderate)", "Pr(slightly conservative)",
    "Pr(conservative)", "Pr(extremely conservative)",
]
pid_labels = ["Strong Dem", "WD", "ID", "Ind", "IR", "WR", "Strong Rep"]

fig, ax = plt.subplots(figsize=(7, 5))
for j in range(7):
    ax.plot(range(7), probs[:, j], color=gray_shades[j], lw=2,
            marker="o", label=cat_labels[j])

ax.set_xlim(-0.3, 6.3)
ax.set_ylim(0, 1)
ax.set_xticks(range(7))
ax.set_xticklabels(pid_labels, fontsize=8)
ax.set_ylabel(r"$\hat{\pi}$")
ax.set_xlabel("")
ax.legend(loc="upper left", fontsize=7, frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
fig82_path = os.path.join("output", "fig8_2_py.pdf")
plt.savefig(fig82_path)
plt.close()
print(f"Saved {fig82_path}")


# ── Figure 8.3: First-difference density plots ────────────────────────────────
print("\n" + "=" * 70)
print("Figure 8.3: First-difference density plots (simulation)")
print("=" * 70)

# 1000 draws from the approximate posterior: N(theta_hat, Sigma_hat)
# theta = [beta_1..beta_6, tau_1..tau_6]
theta_hat = np.concatenate([beta_obama, zeta_obama])
draws = np.random.multivariate_normal(theta_hat, cov_obama, size=1000)
B    = draws[:, :6]         # (1000, 6) coefficient draws
Taus = draws[:, 6:]         # (1000, 6) cut-point draws

# Scenario vectors: PID=1 (weak democrat) and PID=3 (independent)
X_wd  = np.array([[med_follow, 1.0, med_age, med_educ, med_income, 1.0]])
X_ind = np.array([[med_follow, 3.0, med_age, med_educ, med_income, 1.0]])

# B @ X.T has shape (1000,1); squeeze to (1000,)
xb_wd  = (B @ X_wd.T).ravel()
xb_ind = (B @ X_ind.T).ravel()

# P(Obama_LR = 2 | PID)  — "liberal" category (0-indexed j=1)
#   = F(tau_1 - xb) - F(tau_0 - xb)
pi_lib_wd  = expit(Taus[:, 1] - xb_wd)  - expit(Taus[:, 0] - xb_wd)
pi_lib_ind = expit(Taus[:, 1] - xb_ind) - expit(Taus[:, 0] - xb_ind)

# P(Obama_LR = 4 | PID)  — "moderate" category (0-indexed j=3)
#   = F(tau_3 - xb) - F(tau_2 - xb)
pi_mod_wd  = expit(Taus[:, 3] - xb_wd)  - expit(Taus[:, 2] - xb_wd)
pi_mod_ind = expit(Taus[:, 3] - xb_ind) - expit(Taus[:, 2] - xb_ind)

fd_lib = pi_lib_ind - pi_lib_wd
fd_mod = pi_mod_ind - pi_mod_wd

print(f"fd_lib mean={fd_lib.mean():.4f}  sd={fd_lib.std():.4f}")
print(f"fd_mod mean={fd_mod.mean():.4f}  sd={fd_mod.std():.4f}")

# KDE density plots
bw_factor = 1.5  # matches R's adjust=1.5
x_fd = np.linspace(-0.2, 0.2, 500)

kde_mod = gaussian_kde(fd_mod, bw_method=bw_factor / fd_mod.std(ddof=1))
kde_lib = gaussian_kde(fd_lib, bw_method=bw_factor / fd_lib.std(ddof=1))

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(x_fd, kde_mod(x_fd), color="black", lw=2, linestyle="-",
        label="Pr(moderate | PID='independent') –\nPr(moderate | PID='weak dem')")
ax.plot(x_fd, kde_lib(x_fd), color="gray",  lw=2, linestyle="--",
        label="Pr(liberal | PID='independent') –\nPr(liberal | PID='weak dem')")

ax.set_xlim(-0.2, 0.2)
ax.set_xlabel("Change in predicted probability")
ax.set_ylabel("")
ax.yaxis.set_visible(False)
ax.legend(loc="upper right", fontsize=8, frameon=False)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
fig83_path = os.path.join("output", "fig8_3_py.pdf")
plt.savefig(fig83_path)
plt.close()
print(f"Saved {fig83_path}")


# ── Krain genocide data ────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Krain genocide severity data (isq05.dta)")
print("=" * 70)

krain = pd.read_stata(krain_path)
n_krain = len(krain)
print(f"Krain N = {n_krain}")

# Convert float32 columns to float64 for numerical stability
for col in krain.columns:
    if krain[col].dtype == "float32":
        krain[col] = krain[col].astype(float)


# ── Table 8.3: Krain codebook ──────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Table 8.3: Krain variable descriptions")
print("=" * 70)

# R indices 5,10,4,18,19,17,7,11,8,12 (1-indexed) → 4,9,3,17,18,16,6,10,7,11 (0-indexed)
krain_codebook_idx = [4, 9, 3, 17, 18, 16, 6, 10, 7, 11]
krain_descriptions = [
    "Cold War dummy variable (0=cold war, 1=post-cold war)",
    "Krain's ethnic fractionalization score",
    "Duration of geno/politicide (1=1st year, 2=2nd year, ...)",
    "Presence of contiguous intervener in previous year (dummy)",
    "Neutral or anti-perpetrator intervention dummy variable, lagged",
    "Previous year's magnitude of severity of geno/politicide (0–5)",
    "Magnitude / severity of geno/politicide (0–5)",
    "Polity IV regime type variable (–10 autocratic to +10 democratic)",
    "State failure dummy variable (1=state failure, 0=not)",
    "Degree of economic marginalization within the global economy",
]

codebook_df = pd.DataFrame({
    "Variable": [krain.columns[i] for i in krain_codebook_idx],
    "Description": krain_descriptions,
})
print(codebook_df.to_string(index=False))


# ── Table 8.4: OLS and ordered logit on krain ─────────────────────────────────
print("\n" + "=" * 70)
print("Table 8.4: OLS and ordered logit — krain genocide severity")
print("=" * 70)

krain_predictors = [
    "intrvlag", "icntglag", "maglag", "genyr",
    "stfl", "regtype", "ethkrain", "marg", "coldwar",
]
krain_pred_labels = [
    "Intervention", "Contiguity", "Genocide severity (lag)",
    "Genocide duration", "State failures", "Regime type",
    "Ethnic fractionalization", "Economic marginalization", "Cold War",
]

# OLS
ols_formula = "magnitud ~ " + " + ".join(krain_predictors)
ols_fit = smf.ols(ols_formula, data=krain).fit()
print("\nOLS (linear regression):")
print(ols_fit.summary2())

krain_ols_coef = ols_fit.params.tolist()

# Ordered logit
y_krain = krain["magnitud"].values
cats_k  = np.sort(np.unique(y_krain))
y_krain_idx = np.searchsorted(cats_k, y_krain)
X_krain = krain[krain_predictors].values.astype(float)

print("\nFitting ordered logit on krain data (11 categories)...")
beta_k, zeta_k, llf_k, cov_k, res_k = ordered_logit_fit(y_krain_idx, X_krain)

print(f"\nOrdered logit converged: {res_k.success}")
cut_names_k = [f"tau_{i}" for i in range(len(zeta_k))]
polr_summary(beta_k, zeta_k, cov_k,
             coef_names=krain_pred_labels,
             cut_names=cut_names_k)
print(f"\nLog-likelihood: {llf_k:.4f}  |  N = {n_krain}")

krain_polr_coef       = beta_k.tolist()
krain_polr_cutpoints  = zeta_k.tolist()
krain_polr_llf        = float(llf_k)


# ── Table 8.5: Ordered logit with factor variables ─────────────────────────────
print("\n" + "=" * 70)
print("Table 8.5: Ordered logit with icntglag, intrvlag, maglag, stfl as factors")
print("=" * 70)

krain_f = krain.copy()
for col in ["icntglag", "intrvlag", "maglag", "stfl"]:
    krain_f[col] = krain_f[col].astype("category")

# Build design matrix with dummies for factor variables
factor_cols  = ["icntglag", "intrvlag", "maglag", "stfl"]
numeric_cols = ["genyr", "regtype", "ethkrain", "marg", "coldwar"]

# Create dummy columns (drop first level)
X_factor_parts = []
dummy_names = []
for col in factor_cols:
    dummies = pd.get_dummies(krain_f[col], prefix=col, drop_first=True)
    X_factor_parts.append(dummies.values.astype(float))
    dummy_names.extend(dummies.columns.tolist())

X_numeric_part = krain_f[numeric_cols].values.astype(float)
X_krain_f = np.hstack(X_factor_parts + [X_numeric_part])
all_names_f = dummy_names + numeric_cols

y_krain_f_idx = np.searchsorted(cats_k, krain_f["magnitud"].values.astype(float))

print(f"Design matrix: {X_krain_f.shape[1]} columns (factor dummies + numerics)")
print("Fitting ordered logit with factor variables...")
beta_kf, zeta_kf, llf_kf, cov_kf, res_kf = ordered_logit_fit(
    y_krain_f_idx, X_krain_f, maxiter=8000
)

print(f"\nOrdered logit (factor vars) converged: {res_kf.success}")
cut_names_kf = [f"tau_{i}" for i in range(len(zeta_kf))]
polr_summary(beta_kf, zeta_kf, cov_kf,
             coef_names=all_names_f,
             cut_names=cut_names_kf)
print(f"\nLog-likelihood: {llf_kf:.4f}")


# ── Table 8.5 cuts: Sequential binary comparison table ────────────────────────
print("\n" + "=" * 70)
print("Table 8.5 (cuts): Sequential binary comparisons for magnitud (0, 0.5, ..., 5)")
print("=" * 70)

cuts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
rows = []
for i in range(10):
    y_eq_1  = ", ".join(str(c) for c in cuts[: i + 1])
    y_eq_0  = ", ".join(str(c) for c in cuts[i + 1:])
    rows.append({
        "Y": f"Y >= {cuts[i + 1]}",
        "Y = 1 (Y >= threshold)": y_eq_1,
        "Y = 0 (Y < threshold)": y_eq_0,
    })

cuts_df = pd.DataFrame(rows)
print(cuts_df.to_string(index=False))


# ── Figure 8.4: Mean(magnitud) by predictor value ─────────────────────────────
# This is the Python equivalent of rms::plot.xmean.ordinaly()
print("\n" + "=" * 70)
print("Figure 8.4: Mean(magnitud) at each unique predictor value")
print("=" * 70)

krain_plot = krain.copy()
krain_plot["magnitud"] = krain_plot["magnitud"].astype(float)

fig, axes = plt.subplots(4, 3, figsize=(12, 10))
axes_flat = axes.flatten()

for ax_i, pred in enumerate(krain_predictors):
    ax = axes_flat[ax_i]
    grouped = (
        krain_plot.groupby(pred)["magnitud"]
        .mean()
        .reset_index()
        .sort_values(pred)
    )
    ax.plot(grouped[pred], grouped["magnitud"], "o-", color="black", lw=1.2,
            markersize=5)
    ax.set_xlabel(pred, fontsize=8)
    ax.set_ylabel("mean(magnitud)", fontsize=7)
    # Python uses LOWESS as the equivalent of R's loess smoother (book p.125:
    # "The broken line is the loess smoother describing this trend.")
    from statsmodels.nonparametric.smoothers_lowess import lowess
    x_vals = grouped[pred].values.astype(float)
    y_vals = grouped["magnitud"].values.astype(float)
    if len(x_vals) >= 5:
        lowess_fit = lowess(y_vals, x_vals, frac=0.75, return_sorted=True)
        ax.plot(lowess_fit[:, 0], lowess_fit[:, 1],
                color="gray", lw=0.8, linestyle="--")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

# Hide unused subplots (3×4 = 12, we use 9)
for ax_i in range(len(krain_predictors), 12):
    axes_flat[ax_i].set_visible(False)

plt.suptitle(
    "Figure 8.4: Mean(magnitud) at each unique predictor value\n"
    "(Python equivalent of rms::plot.xmean.ordinaly)",
    fontsize=10
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig84_path = os.path.join("output", "fig8_4_py.pdf")
plt.savefig(fig84_path)
plt.close()
print(f"Saved {fig84_path}")


# ── Figure 8.5: Sequential binary logit coefficients ─────────────────────────
# For each threshold m (magnitud >= m), run a logistic regression and collect
# coefficients and standard errors, then plot across thresholds.
print("\n" + "=" * 70)
print("Figure 8.5: Sequential binary logit coefficients across thresholds")
print("=" * 70)

# Work with numeric magnitud
krain_seq = krain.copy()
krain_seq["magnitud"] = krain_seq["magnitud"].astype(float)
# Revert factor variables to numeric for sequential binary logits
for col in ["icntglag", "intrvlag", "maglag", "stfl"]:
    krain_seq[col] = krain_seq[col].astype(float)

y_vals_seq = np.sort(krain_seq["magnitud"].unique())
# y_idx maps magnitud to 0..10
y_idx_seq  = np.searchsorted(y_vals_seq, krain_seq["magnitud"].values)

ncut = len(y_vals_seq) - 1   # 10 thresholds
k    = len(krain_predictors)  # 9 predictors

Coef_seq = np.full((ncut, k), np.nan)
SEs_seq  = np.full((ncut, k), np.nan)

for m in range(1, ncut + 1):
    y_bin = (y_idx_seq >= m).astype(int)
    krain_seq["y_bin"] = y_bin
    formula_m = "y_bin ~ " + " + ".join(krain_predictors)
    try:
        fit_m = smf.logit(formula_m, data=krain_seq).fit(disp=False)
        Coef_seq[m - 1, :] = fit_m.params[1:].values   # skip intercept
        SEs_seq[m - 1, :]  = fit_m.bse[1:].values
    except Exception as e:
        print(f"  threshold m={m} failed: {e}")

# 4×3 multi-panel plot; 9 panels used, 3 empty
fig, axes = plt.subplots(4, 3, figsize=(12, 10))
axes_flat = axes.flatten()
thresholds = np.arange(1, ncut + 1)

for pi_i, pred in enumerate(krain_predictors):
    ax = axes_flat[pi_i]
    coefs_i = Coef_seq[:, pi_i]
    ses_i   = SEs_seq[:, pi_i]

    y_lo = coefs_i - 2 * ses_i
    y_hi = coefs_i + 2 * ses_i

    ax.plot(thresholds, coefs_i, "o-", color="black", lw=1.5, markersize=5,
            linestyle="--")
    ax.fill_between(thresholds, y_lo, y_hi, alpha=0.15, color="gray")
    ax.axhline(0, color="gray", lw=0.8, linestyle="-")
    ax.set_xlabel("magnitud threshold", fontsize=8)
    ax.set_ylabel(krain_pred_labels[pi_i], fontsize=7)
    ax.set_xticks(thresholds)
    ax.set_xticklabels([f"{v:.1f}" for v in y_vals_seq[1:]], fontsize=6, rotation=45)
    y_margin = max(2 * np.nanmean(ses_i), 0.1)
    ax.set_ylim(
        np.nanmin(coefs_i) - y_margin,
        np.nanmax(coefs_i) + y_margin
    )
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

for pi_i in range(len(krain_predictors), 12):
    axes_flat[pi_i].set_visible(False)

plt.suptitle(
    "Figure 8.5: Sequential binary logit coefficients across genocide thresholds\n"
    "(±2 SE shaded; horizontal line at 0)",
    fontsize=10
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig85_path = os.path.join("output", "fig8_5_py.pdf")
plt.savefig(fig85_path)
plt.close()
print(f"Saved {fig85_path}")


# ── Polity + child mortality data ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("Polity IV + child mortality data")
print("=" * 70)

polity_raw = pd.read_csv(polity_path)
using = polity_raw[polity_raw["YEAR"] == 2000].copy()
using = using.dropna(subset=["MORTALIT", "XCONST"])
using["log_MORTALIT"] = np.log(using["MORTALIT"])
n_polity2000 = len(using)
print(f"Year-2000 subset: N = {n_polity2000}")
print(f"XCONST unique values: {sorted(using['XCONST'].unique())}")


# ── Figure 8.6: Boxplot of log(MORTALIT) by XCONST ────────────────────────────
print("\n" + "=" * 70)
print("Figure 8.6: Boxplot of log(child mortality) by executive constraints (2000)")
print("=" * 70)

xconst_vals = sorted(using["XCONST"].dropna().unique())

fig, ax = plt.subplots(figsize=(7, 5))
bp_data = [
    using.loc[using["XCONST"] == v, "log_MORTALIT"].values
    for v in xconst_vals
]
bp = ax.boxplot(
    bp_data, positions=range(1, len(xconst_vals) + 1),
    widths=0.6, patch_artist=True,
    boxprops=dict(facecolor="white", color="black"),
    medianprops=dict(color="black"),
    whiskerprops=dict(color="black"),
    capprops=dict(color="black"),
    flierprops=dict(marker="o", markersize=3, color="gray"),
)
ax.set_xticks(range(1, len(xconst_vals) + 1))
ax.set_xticklabels([str(int(v)) for v in xconst_vals])
ax.set_xlabel("POLITY IV executive constraints")
ax.set_ylabel("log child mortality")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
fig86_path = os.path.join("output", "fig8_6_py.pdf")
plt.savefig(fig86_path)
plt.close()
print(f"Saved {fig86_path}")


# ── Table 8.6: Three models of log(MORTALIT) ~ XCONST ─────────────────────────
print("\n" + "=" * 70)
print("Table 8.6: Three regressions of log(child mortality) on executive constraints")
print("=" * 70)

# Model 1: XCONST treated as a continuous numeric predictor
fit1 = smf.ols("log_MORTALIT ~ XCONST", data=using).fit()
print("\nModel 1 — linear (XCONST numeric):")
coef_df1 = pd.DataFrame({
    "Coefficient": fit1.params,
    "SE":          fit1.bse,
    "t":           fit1.tvalues,
    "p":           fit1.pvalues,
})
print(coef_df1.round(4).to_string())
print(f"N = {int(fit1.nobs)}, R² = {fit1.rsquared:.4f}")

# Model 2: XCONST as categorical dummies (treatment coding, reference = 1)
fit2 = smf.ols("log_MORTALIT ~ C(XCONST)", data=using).fit()
print("\nModel 2 — factor dummies C(XCONST) (reference level = 1):")
coef_df2 = pd.DataFrame({
    "Coefficient": fit2.params,
    "SE":          fit2.bse,
    "t":           fit2.tvalues,
    "p":           fit2.pvalues,
})
print(coef_df2.round(4).to_string())
print(f"N = {int(fit2.nobs)}, R² = {fit2.rsquared:.4f}")

# Model 3: Successive difference contrasts — Replicates MASS:::contr.sdif
# Each contrast compares adjacent levels: e.g. level 2 vs level 1, 3 vs 2, etc.
K_xconst  = len(xconst_vals)
val_to_idx = {v: i for i, v in enumerate(xconst_vals)}

def make_contr_sdif(K):
    """Replicates MASS:::contr.sdif().

    See R source via: Rscript -e "MASS:::contr.sdif"

    Successive-difference contrast matrix (K × K-1); each column contrasts
    adjacent factor levels (level j+1 vs level j).

    R source:
      cont <- col(matrix(nrow=n, ncol=n-1))   # cont[i,j] = j (1-indexed column)
      upper.tri <- !lower.tri(cont)           # TRUE on AND above the diagonal
      cont[upper.tri] <- cont[upper.tri] - n  # (i <= j): value becomes j - n
      cont / n

    lower.tri(cont) (diag=FALSE) is TRUE strictly below the diagonal (i > j),
    so !lower.tri is TRUE on and above the diagonal (1-indexed i <= j — the
    diagonal is included). Thus, with 1-indexed row/col:
      i <= j : (j - n) / n
      i >  j :  j / n
    """
    # Replicates MASS:::contr.sdif; i, j below are 0-indexed, so 1-indexed
    # column is (j + 1) and the R condition (i <= j) is unchanged under the
    # 0-index shift (i+1 <= j+1  <=>  i <= j).
    C = np.zeros((K, K - 1))
    for j in range(K - 1):        # 0-indexed column -> 1-indexed level (j+1)
        for i in range(K):        # 0-indexed row
            if i <= j:            # on/above diagonal: (j+1) - K, over K
                C[i, j] = -(K - j - 1) / K
            else:                 # strictly below diagonal: (j+1) / K
                C[i, j] = (j + 1) / K
    return C

C_sdif = make_contr_sdif(K_xconst)

# Build design matrix
xconst_idx_vec = using["XCONST"].map(val_to_idx).values
X_sdif = sm.add_constant(C_sdif[xconst_idx_vec, :])

fit3 = sm.OLS(using["log_MORTALIT"].values, X_sdif).fit()
sdif_col_names = ["Intercept"] + [
    f"XCONST: {int(xconst_vals[j+1])} vs {int(xconst_vals[j])}"
    for j in range(K_xconst - 1)
]
print("\nModel 3 — successive difference contrasts (MASS::contr.sdif equivalent):")
print("NOTE: coefficients represent the difference between adjacent XCONST levels.")
coef_df3 = pd.DataFrame({
    "Coefficient": fit3.params,
    "SE":          fit3.bse,
    "t":           fit3.tvalues,
    "p":           fit3.pvalues,
}, index=sdif_col_names)
print(coef_df3.round(4).to_string())
print(f"N = {int(fit3.nobs)}, R² = {fit3.rsquared:.4f}")



print("\nChapter 8 (Python) complete.")
