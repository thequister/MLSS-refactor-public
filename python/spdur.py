#!/usr/bin/env python3
"""
python/spdur.py — Split-population (cure) duration model.

Replicates the R spduration package (github.com/andybega/spduration).
Core likelihood functions replicate C++ backends spweib_lnl / sploglog_lnl.
All parameterization, sign conventions, and numerical guards (pmax(1e-16, ...))
match the R source read via spduration:::spweib_lnl, spduration:::hazard, etc.

Import with:
    from spdur import SplitPopDuration

References: 
Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press.

A. Beger, D. Chiba, D. Hill, N. Metternich and S. Minhas. 
Spduration: Split-population duration (cure) regression. 2025. 
URL https://CRAN.R-project.org/package=spduration. R package version 0.17.3.

"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit   # expit(x) = 1/(1+exp(-x)) = plogis(x)
from scipy.stats import norm
import matplotlib.pyplot as plt


# Replicates p_min = 1e-16 in spduration:::hazard() and predict.spdur()
_P_MIN = 1e-16


class SplitPopDuration:
    """
    Split-population (cure) survival model.

    Replicates R's spduration::spdur() and its S3 methods:
      coef.spdur, vcov.spdur, summary.spdur, predict.spdur,
      spduration:::hazard, spduration:::plot_hazard, spduration:::sepplot.

    Parameters
    ----------
    dist : {"weibull", "loglog"}
        Baseline distribution.  Matches spdur(distr=) argument.
    """

    def __init__(self, dist="weibull"):
        if dist not in ("weibull", "loglog"):
            raise ValueError("dist must be 'weibull' or 'loglog'")
        self.dist = dist

        self._params    = None   # full parameter vector [beta, gamma, p]
        self._vcv       = None   # full VCV matrix (uncapped, from Hessian inverse)
        self._loglik    = None
        self._n_beta    = None
        self._n_gamma   = None
        self._X         = None
        self._Z         = None
        self._y         = None
        self._duration  = None
        self._t0        = None
        self._dur_names  = None
        self._risk_names = None
        self._converged  = None

    # ── Likelihood functions ────────────────────────────────────────────────────

    @staticmethod
    def _weibull_lnl(params, X, Z, y, duration, t0):
        """
        Weibull split-population negative log-likelihood.

        Replicates spduration:::spweib_lnl (C++ backend).
        Parameterization:
          lambda = exp(-X @ beta)   [rate, negative sign]
          alpha  = exp(-p)          [shape, negative sign on stored p]
          pr0 = 1/(1+exp(Z@gamma)); pr1 = 1-pr0
          S(t) = exp(-(lambda*t)^alpha)
        Censored: log(pr0+pr1*S(t)) - log(pr0+pr1*S(t0))
        Event:    log(pr1) + log f(t) - log(pr0+pr1*S(t0))
        """
        n_b = X.shape[1]
        n_g = Z.shape[1]
        beta  = params[:n_b]
        gamma = params[n_b:n_b + n_g]
        p     = params[n_b + n_g]

        lam   = np.exp(-X @ beta)
        alpha = np.exp(-p)
        pr0   = 1.0 / (1.0 + np.exp(Z @ gamma))
        pr1   = 1.0 - pr0

        lt_a  = np.clip((lam * duration) ** alpha, 0.0, 1e300)
        lt0_a = np.clip((lam * t0)       ** alpha, 0.0, 1e300)

        S_t  = np.exp(-lt_a)
        S_t0 = np.exp(-lt0_a)

        lnFt = (np.log(alpha)
                + alpha * np.log(np.clip(lam, 1e-300, None))
                + (alpha - 1.0) * np.log(np.clip(duration, 1e-300, None))
                - lt_a)

        denom     = np.clip(pr0 + pr1 * S_t0, 1e-300, None)
        ll_event  = np.log(np.clip(pr1, 1e-300, None)) + lnFt - np.log(denom)
        ll_censor = np.log(np.clip(pr0 + pr1 * S_t, 1e-300, None)) - np.log(denom)

        total = np.sum(np.where(y == 1, ll_event, ll_censor))
        return -total if np.isfinite(total) else 1e15

    @staticmethod
    def _loglog_lnl(params, X, Z, y, duration, t0):
        """
        Log-logistic split-population negative log-likelihood.

        Replicates spduration:::sploglog_lnl (C++ backend).
        S(t) = 1/(1+(lambda*t)^alpha)
        log f(t) = log(alpha)+alpha*log(lambda)+(alpha-1)*log(t)-2*log(1+(lambda*t)^alpha)
        """
        n_b = X.shape[1]
        n_g = Z.shape[1]
        beta  = params[:n_b]
        gamma = params[n_b:n_b + n_g]
        p     = params[n_b + n_g]

        lam   = np.exp(-X @ beta)
        alpha = np.exp(-p)
        pr0   = 1.0 / (1.0 + np.exp(Z @ gamma))
        pr1   = 1.0 - pr0

        lt_a  = np.clip((lam * duration) ** alpha, 0.0, 1e300)
        lt0_a = np.clip((lam * t0)       ** alpha, 0.0, 1e300)

        S_t  = 1.0 / (1.0 + lt_a)
        S_t0 = 1.0 / (1.0 + lt0_a)

        lnFt = (np.log(alpha)
                + alpha * np.log(np.clip(lam, 1e-300, None))
                + (alpha - 1.0) * np.log(np.clip(duration, 1e-300, None))
                - 2.0 * np.log(1.0 + lt_a))

        denom     = np.clip(pr0 + pr1 * S_t0, 1e-300, None)
        ll_event  = np.log(np.clip(pr1, 1e-300, None)) + lnFt - np.log(denom)
        ll_censor = np.log(np.clip(pr0 + pr1 * S_t, 1e-300, None)) - np.log(denom)

        total = np.sum(np.where(y == 1, ll_event, ll_censor))
        return -total if np.isfinite(total) else 1e15

    # ── Numerical Hessian ───────────────────────────────────────────────────────

    @staticmethod
    def _num_hessian(f, x0, eps=1e-4):
        """Central-difference numerical Hessian of f at x0."""
        n  = len(x0)
        f0 = f(x0)
        H  = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    xh = x0.copy(); xh[i] += eps
                    xl = x0.copy(); xl[i] -= eps
                    H[i, i] = (f(xh) - 2.0 * f0 + f(xl)) / eps ** 2
                else:
                    xpp = x0.copy(); xpp[i] += eps; xpp[j] += eps
                    xpm = x0.copy(); xpm[i] += eps; xpm[j] -= eps
                    xmp = x0.copy(); xmp[i] -= eps; xmp[j] += eps
                    xmm = x0.copy(); xmm[i] -= eps; xmm[j] -= eps
                    H[i, j] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * eps ** 2)
                    H[j, i] = H[i, j]
        return H

    # ── Public API ──────────────────────────────────────────────────────────────

    def fit(self, X_dur, Z_risk, y, duration, t0,
            start=None, silent=False, compute_vcov=True,
            dur_names=None, risk_names=None):
        """
        Fit the split-population model.

        Replicates spduration:::spweibull() / spduration:::sploglog() —
        specifically the optimization via L-BFGS-B (R uses BFGS; L-BFGS-B
        is more stable on near-singular Hessians from milreg separation ridge).
        VCV is computed from the numerical Hessian of the negative log-likelihood.

        Parameters
        ----------
        X_dur : ndarray, shape (n, k_dur)
            Duration design matrix including intercept column.
        Z_risk : ndarray, shape (n, k_risk)
            Risk design matrix including intercept column.
        y : ndarray, shape (n,)
            Binary event indicator (1=event, 0=censored).
        duration : ndarray, shape (n,)
            Spell-end time (left endpoint + 1 in add_duration() convention).
        t0 : ndarray, shape (n,)
            Left-truncation time (spell-start time).
        start : ndarray, shape (n_params,), optional
            Starting values.  If None, uses zeros with beta[0]=2, gamma[0]=-1.
        silent : bool
            Suppress optimizer output.
        compute_vcov : bool
            Compute VCV from numerical Hessian (~30s on bscoup).
            Set False when VCV is not needed (e.g., training-set-only fits).
        dur_names : list of str, optional
            Names for duration parameters (for summary()).
        risk_names : list of str, optional
            Names for risk parameters (for summary()).

        Returns
        -------
        self
        """
        X_dur    = np.asarray(X_dur,    dtype=float)
        Z_risk   = np.asarray(Z_risk,   dtype=float)
        y        = np.asarray(y,        dtype=int)
        duration = np.asarray(duration, dtype=float)
        t0       = np.asarray(t0,       dtype=float)

        n_b = X_dur.shape[1]
        n_g = Z_risk.shape[1]
        n_p = n_b + n_g + 1

        if start is None:
            start      = np.zeros(n_p)
            start[0]   = 2.0
            start[n_b] = -1.0

        lnl_fn = self._weibull_lnl if self.dist == "weibull" else self._loglog_lnl

        result = minimize(
            lnl_fn,
            start,
            args    = (X_dur, Z_risk, y, duration, t0),
            method  = "L-BFGS-B",
            options = {"maxiter": 5000, "maxfun": 100000,
                       "ftol": 1e-14, "gtol": 1e-9,
                       "disp": False}
        )

        if not result.success and not silent:
            print(f"  WARNING: Optimizer: {result.message}")

        self._params    = result.x
        self._loglik    = -result.fun
        self._n_beta    = n_b
        self._n_gamma   = n_g
        self._X         = X_dur
        self._Z         = Z_risk
        self._y         = y
        self._duration  = duration
        self._t0        = t0
        self._converged = result.success

        if dur_names is None:
            dur_names = [f"dur_x{i}" for i in range(n_b)]
        if risk_names is None:
            risk_names = [f"risk_x{i}" for i in range(n_g)]
        self._dur_names  = list(dur_names)
        self._risk_names = list(risk_names)

        if compute_vcov:
            fn_neg = lambda p: lnl_fn(p, X_dur, Z_risk, y, duration, t0)
            H = self._num_hessian(fn_neg, self._params)
            try:
                self._vcv = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                self._vcv = None
                if not silent:
                    print("  WARNING: Hessian singular; VCV not available")

        return self

    def coef(self, model="full"):
        """
        Return fitted coefficients.

        Replicates spduration:::coef.spdur().

        Parameters
        ----------
        model : {"full", "duration", "risk", "distr"}
            "full"     -> flat array [beta, gamma, p]
            "duration" -> beta vector
            "risk"     -> gamma vector
            "distr"    -> array of length 1 containing p = -log(alpha)
        """
        self._check_fitted()
        n_b = self._n_beta
        n_g = self._n_gamma

        if model == "duration":
            return self._params[:n_b].copy()
        elif model == "risk":
            return self._params[n_b:n_b + n_g].copy()
        elif model == "distr":
            return self._params[n_b + n_g:].copy()
        else:  # "full"
            return self._params.copy()

    def loglik(self):
        """
        Log-likelihood at convergence.

        Replicates object$logL from spdur() return value.
        """
        self._check_fitted()
        return self._loglik

    def vcov(self, model="full"):
        """
        Variance-covariance matrix from numerical Hessian.

        Replicates spduration:::vcov.spdur().  Returns the uncapped VCV;
        eigenvalue capping for CI simulation is applied internally inside
        plot_hazard().

        Parameters
        ----------
        model : {"full", "duration", "risk", "distr"}
        """
        self._check_fitted()
        if self._vcv is None:
            return None
        V   = self._vcv
        n   = len(self._params)
        n_b = self._n_beta

        if model == "full":
            return V.copy()
        elif model == "duration":
            return V[:n_b, :n_b].copy()
        elif model == "risk":
            # Replicates vcov.spdur: remove duration rows/cols and last (distr) row/col
            keep = np.array([i for i in range(n) if i >= n_b and i < n - 1])
            if len(keep) == 0:
                return None
            return V[np.ix_(keep, keep)].copy()
        else:  # "distr"
            return V[n-1:n, n-1:n].copy()

    def summary(self):
        """
        Print formatted model summary.

        Replicates spduration:::print.summary.spdur() output layout:
        Duration equation, Risk equation, and Distribution tables with
        Estimate / Std. Error / t value / Pr(>|t|).
        """
        self._check_fitted()
        n   = len(self._params)
        n_b = self._n_beta
        n_g = self._n_gamma

        se = (np.sqrt(np.diag(self._vcv))
              if self._vcv is not None else np.full(n, np.nan))
        zstat = self._params / np.where(se > 0, se, np.nan)
        pval  = 2.0 * (1.0 - norm.cdf(np.abs(zstat)))

        def _stars(p):
            if p < 0.001: return "***"
            if p < 0.01:  return "**"
            if p < 0.05:  return "*"
            if p < 0.1:   return "."
            return ""

        def _block(title, names, coefs, se_v, z_v, p_v):
            print(title)
            print(f"  {'':25s} {'Estimate':>10} {'Std. Error':>11} "
                  f"{'t value':>9} {'Pr(>|t|)':>10}")
            for nm, c, s, z, p in zip(names, coefs, se_v, z_v, p_v):
                print(f"  {nm:<25s} {c:10.4f} {s:11.4f} {z:9.4f} "
                      f"{p:10.4f} {_stars(p)}")

        _block("Duration equation:",
               self._dur_names,
               self._params[:n_b], se[:n_b], zstat[:n_b], pval[:n_b])
        print()
        _block("Risk equation:",
               self._risk_names,
               self._params[n_b:n_b+n_g],
               se[n_b:n_b+n_g], zstat[n_b:n_b+n_g], pval[n_b:n_b+n_g])
        print()
        _block("Distribution (log(alpha) = p):",
               ["log(alpha)"],
               self._params[-1:], se[-1:], zstat[-1:], pval[-1:])
        alpha_val = float(np.exp(-self._params[-1]))
        print(f"  (alpha = exp(-p) = {alpha_val:.4f})")
        print("---")
        print("Signif. codes: *** = 0.001, ** = 0.01, * = 0.05, . = 0.1")
        print(f"\nLog-likelihood: {self._loglik:.4f}")
        print(f"Distribution:   {self.dist}")
        print(f"Observations:   {len(self._y)}")
        print(f"Converged:      {self._converged}")

    def predict(self, X_dur_new=None, Z_risk_new=None,
                duration_new=None, t0_new=None,
                type="response", truncate=True):
        """
        Predicted probabilities or hazard values.

        Replicates spduration:::predict.spdur() with all supported type= values:
          "response" / "conditional hazard" (default):
              atrisk_t * ft / max(p_min, cure_t + atrisk_t * S(t))
          "hazard":
              atrisk * ft / max(p_min, cure + atrisk * S(t))
          "failure":
              atrisk * ft / max(p_min, cure + atrisk * S(t0))
          "conditional failure":
              atrisk_t * ft / max(p_min, cure_t + atrisk_t * S(t0))
          "unconditional risk":  plogis(Z @ gamma)
          "unconditional cure":  1 - plogis(Z @ gamma)
          "conditional risk":    atrisk_t
          "conditional cure":    cure_t

        Parameters
        ----------
        X_dur_new : ndarray, optional
            New duration design matrix (with intercept).  Uses fitted data if None.
        Z_risk_new : ndarray, optional
            New risk design matrix (with intercept).  Uses fitted data if None.
        duration_new : ndarray, optional
            Duration values.  Uses fitted data if None.
        t0_new : ndarray, optional
            Left-truncation values.  Uses fitted data if None.
        type : str
        truncate : bool
            Cap at 1.0, matching predict.spdur(truncate=TRUE).
        """
        self._check_fitted()

        X  = self._X        if X_dur_new   is None else np.asarray(X_dur_new,   dtype=float)
        Z  = self._Z        if Z_risk_new  is None else np.asarray(Z_risk_new,  dtype=float)
        ti = self._duration if duration_new is None else np.asarray(duration_new, dtype=float)
        t0 = self._t0       if t0_new       is None else np.asarray(t0_new,      dtype=float)

        n_b = self._n_beta
        n_g = self._n_gamma

        beta  = self._params[:n_b]
        gamma = self._params[n_b:n_b + n_g]
        p_val = self._params[n_b + n_g]
        alpha = float(np.exp(-p_val))

        lam    = np.maximum(_P_MIN, np.exp(-X @ beta))
        atrisk = expit(Z @ gamma)
        cure   = 1.0 - atrisk

        if self.dist == "weibull":
            st = np.exp(-(lam * ti) ** alpha)
            s0 = np.exp(-(lam * t0) ** alpha)
            ft = lam * alpha * (lam * ti) ** (alpha - 1.0) * np.exp(-(lam * ti) ** alpha)
        else:  # loglog
            st = 1.0 / (1.0 + (lam * ti) ** alpha)
            s0 = 1.0 / (1.0 + (lam * t0) ** alpha)
            ft = ((lam * alpha * (lam * ti) ** (alpha - 1.0))
                  / (1.0 + (lam * ti) ** alpha) ** 2)

        cure_t   = cure / np.maximum(_P_MIN, st + cure * (1.0 - st))
        atrisk_t = 1.0 - cure_t

        t_lo = type.lower()
        if t_lo == "unconditional cure":
            res = cure
        elif t_lo == "unconditional risk":
            res = atrisk
        elif t_lo == "conditional cure":
            res = cure_t
        elif t_lo == "conditional risk":
            res = atrisk_t
        elif t_lo == "failure":
            res = atrisk * ft / np.maximum(_P_MIN, cure + atrisk * s0)
        elif t_lo == "hazard":
            res = atrisk * ft / np.maximum(_P_MIN, cure + atrisk * st)
        elif t_lo == "conditional failure":
            res = atrisk_t * ft / np.maximum(_P_MIN, cure_t + atrisk_t * s0)
        else:  # "response" / "conditional hazard"
            res = atrisk_t * ft / np.maximum(_P_MIN, cure_t + atrisk_t * st)

        if truncate:
            res = np.minimum(res, 1.0)
        return res.astype(float)

    def hazard(self, t, xvals=None, zvals=None):
        """
        Conditional split-population hazard at given time points.

        Replicates spduration:::hazard(ti, lambda, cure, alpha, out, dist).
        Uses column means of fitted design matrices when xvals/zvals are None,
        matching apply(X, 2, mean) / apply(Z, 2, mean) in plot_hazard().

        Parameters
        ----------
        t : array-like
            Time points.
        xvals : array-like, shape (k_dur,), optional
            Duration covariate vector with intercept.
        zvals : array-like, shape (k_risk,), optional
            Risk covariate vector with intercept.

        Returns
        -------
        ndarray, shape (len(t),)
        """
        self._check_fitted()
        t  = np.asarray(t, dtype=float)
        xv = self._X.mean(axis=0) if xvals is None else np.asarray(xvals, dtype=float)
        zv = self._Z.mean(axis=0) if zvals is None else np.asarray(zvals, dtype=float)

        n_b = self._n_beta
        n_g = self._n_gamma
        beta  = self._params[:n_b]
        gamma = self._params[n_b:n_b + n_g]
        alpha = float(np.exp(-self._params[n_b + n_g]))

        lam  = float(np.exp(-xv @ beta))
        cure = float(1.0 / (1.0 + np.exp(zv @ gamma)))

        return _hazard_fn(t, lam, cure, alpha, self.dist)

    def plot_hazard(self, t=None, ci=True, n=1000,
                   xvals=None, zvals=None, ax=None):
        """
        Plot conditional hazard curve with optional 90% CI bands.

        Replicates spduration:::plot_hazard() exactly:
          - t defaults to seq(1, round(max_dur * 1.2), length.out=100)
          - xvals/zvals default to apply(X, 2, mean) / apply(Z, 2, mean)
          - CI from MASS::mvrnorm(n, mu=coef(x,"full"), Sigma=vcov(x,"full"))
          - Bands at quantile(0.05) and quantile(0.95)
          - For log-logistic, eigenvalues of VCV are capped at 100 before
            MVN simulation to stabilize CI (milreg near-separation ridge)

        Parameters
        ----------
        t : array-like, optional
        ci : bool
        n : int
            Number of MVN draws for CI bands.
        xvals : array-like, shape (k_dur,), optional
        zvals : array-like, shape (k_risk,), optional
        ax : matplotlib.axes.Axes, optional

        Returns
        -------
        ax : matplotlib.axes.Axes
        """
        self._check_fitted()

        if t is None:
            max_t = round(float(self._duration.max()) * 1.2)
            t = np.linspace(1.0, max_t, 100)
        t = np.asarray(t, dtype=float)

        xv = self._X.mean(axis=0) if xvals is None else np.asarray(xvals, dtype=float)
        zv = self._Z.mean(axis=0) if zvals is None else np.asarray(zvals, dtype=float)

        n_b = self._n_beta
        n_g = self._n_gamma
        alpha = float(np.exp(-self._params[n_b + n_g]))

        lam  = float(np.exp(-xv @ self._params[:n_b]))
        cure = float(1.0 / (1.0 + np.exp(zv @ self._params[n_b:n_b + n_g])))
        ht   = _hazard_fn(t, lam, cure, alpha, self.dist)

        if ax is None:
            _, ax = plt.subplots()

        do_ci = ci and self._vcv is not None

        if do_ci:
            vcv_sim = self._vcv.copy()
            if self.dist == "loglog":
                # Cap eigenvalues at 100 (std <= 10 per direction) so that
                # MVN draws stay near the optimum and cure stays in (0,1).
                # Weibull VCV is better conditioned and does not need this.
                evals, evecs = np.linalg.eigh(vcv_sim)
                vcv_sim = evecs @ np.diag(np.clip(evals, 0.0, 100.0)) @ evecs.T

            # Replicates MASS::mvrnorm(n, mu=coef(x,"full"), Sigma=vcov(x,"full"))
            draws = np.random.multivariate_normal(self._params, vcv_sim, size=n)
            sims  = np.full((n, len(t)), np.nan)

            for i, d in enumerate(draws):
                b   = d[:n_b]
                g   = d[n_b:n_b + n_g]
                pp  = d[-1]
                lam_i  = float(np.exp(-xv @ b))
                cure_i = float(expit(-float(zv @ g)))  # 1/(1+exp(zv@g)); avoids overflow
                alpha_i = float(np.exp(-pp))
                if lam_i > 0.0 and alpha_i > 0.0 and 0.0 < cure_i < 1.0:
                    sims[i] = _hazard_fn(t, lam_i, cure_i, alpha_i, self.dist)

            q05 = np.nanquantile(sims, 0.05, axis=0)
            q95 = np.nanquantile(sims, 0.95, axis=0)

            ax.plot(t, ht, linewidth=1.5, color="black")
            ax.plot(t, q05, linestyle="--", linewidth=0.8, color="black")
            ax.plot(t, q95, linestyle="--", linewidth=0.8, color="black")
            ax.set_ylim(0, float(np.nanmax(q95)))
        else:
            ax.plot(t, ht, linewidth=1.5, color="black")
            ax.set_ylim(0, float(np.max(ht)) * 1.2)

        ax.set_xlabel("Time")
        ax.set_ylabel("Conditional Hazard")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return ax

    def separation_plot(self, pred_probs, observed, ax=None, heading=""):
        """
        Separation plot for model evaluation.

        Replicates spduration:::sepplot() visualization (which wraps
        separationplot::separationplot() in R).  Observations are sorted by
        predicted probability; events shown in dark grey, non-events in light grey.

        Parameters
        ----------
        pred_probs : array-like, shape (n,)
            Predicted event probabilities.
        observed : array-like, shape (n,)
            Binary observed outcomes (1=event).
        ax : matplotlib.axes.Axes, optional
        heading : str
            Panel title.

        Returns
        -------
        ax : matplotlib.axes.Axes
        """
        pred  = np.asarray(pred_probs, dtype=float)
        obs   = np.asarray(observed,   dtype=int)
        order = np.argsort(pred)
        pred_s = pred[order]
        obs_s  = obs[order]
        n      = len(pred_s)

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 1.5))

        for i in range(n):
            color = "dimgrey" if obs_s[i] == 1 else "lightgrey"
            ax.barh(0, 1.0 / n, left=i / n, height=1,
                    color=color, edgecolor="none")

        ax.set_xlim(0, 1)
        ax.set_yticks([])
        if heading:
            ax.set_title(heading, fontsize=9, loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        return ax

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _check_fitted(self):
        if self._params is None:
            raise RuntimeError("Call fit() before using this method.")


# ── Module-level hazard function (shared by hazard() and plot_hazard()) ────────

def _hazard_fn(t, lam, cure, alpha, dist):
    """
    Replicates spduration:::hazard(ti, lambda, cure, alpha, out, dist).

    Scalar (lam, cure, alpha) applied to array t.
    p_min = 1e-16 matches the R source guard.
    """
    t  = np.asarray(t, dtype=float)
    lt = lam * t
    if dist == "weibull":
        st     = np.exp(-lt ** alpha)
        cure_t = cure / np.maximum(_P_MIN, st + cure * (1.0 - st))
        atrisk = 1.0 - cure_t
        ft     = lam * alpha * lt ** (alpha - 1.0) * np.exp(-lt ** alpha)
        return atrisk * ft / np.maximum(_P_MIN, cure_t + atrisk * st)
    else:  # loglog
        st     = 1.0 / (1.0 + lt ** alpha)
        cure_t = cure / np.maximum(_P_MIN, st + cure * (1.0 - st))
        atrisk = 1.0 - cure_t
        ft     = (lam * alpha * lt ** (alpha - 1.0)) / (1.0 + lt ** alpha) ** 2
        return atrisk * ft / np.maximum(_P_MIN, cure_t + atrisk * st)
