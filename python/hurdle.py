#!/usr/bin/env python3
"""
python/hurdle.py — Two-part hurdle model with zero-truncated NB2 count component.

Replicates pscl::hurdle with dist='negbin', zero.dist='binomial', link='logit',
and the default separate=TRUE control option (components estimated independently).

Reference: Zeileis, Kleiber & Jackman (2008), "Regression Models for Count Data
in R", Journal of Statistical Software 27(8). http://www.jstatsoft.org/v27/i08/

Import: from hurdle import HurdleNegBin
"""

import numpy as np
from scipy.optimize import minimize, approx_fprime
from scipy.stats import nbinom
from scipy.special import expit
import statsmodels.api as sm


class HurdleNegBin:
    """
    Two-part hurdle model: logit zero component + zero-truncated NB2 count component.

    Replicates pscl::hurdle with dist='negbin', zero.dist='binomial', link='logit'.

    NB2 parameterization (same as MASS::glm.nb / pscl):
        Var[Y | X] = mu + mu^2 / theta
    where theta (self.theta_) is the size parameter stored in log-scale during
    optimization to guarantee positivity: log_theta = log(theta).

    Separate=TRUE (pscl default): count and zero components are optimized
    independently, producing a block-diagonal variance-covariance matrix.
    """

    # ── Internal log-likelihood functions (match pscl source exactly) ─────────

    @staticmethod
    def _count_negbin_ll(parms, X, y, mask):
        """
        Log-likelihood for the zero-truncated NB2 count component.
        Replicates pscl:::hurdle countNegBin().

        Parameters
        ----------
        parms : (kx + 1,) array — [beta_count (kx), log_theta]
        X     : (N, kx) design matrix (all rows)
        y     : (N,) non-negative integer response
        mask  : boolean array, True for Y > 0 rows  (Y1 in pscl source)
        """
        kx    = X.shape[1]
        beta  = parms[:kx]
        theta = np.exp(parms[kx])           # size parameter > 0

        mu    = np.exp(X[mask] @ beta)      # conditional mean for positive obs
        y1    = y[mask].astype(int)
        p_vec = theta / (theta + mu)        # success probability for nbinom

        # NB2 log-PMF: matches R's dnbinom(y, size=theta, mu=mu, log=TRUE)
        log_p0 = nbinom.logpmf(0,  n=theta, p=p_vec)  # log P(Y=0 | mu, theta)
        log_py = nbinom.logpmf(y1, n=theta, p=p_vec)  # log P(Y=y | mu, theta)

        # Truncated log-likelihood: sum[ log P(Y=y) - log(1 - P(Y=0)) ]
        # Equivalent to sum log P(Y=y | Y>0), matching pscl's countNegBin formula:
        #   loglik = sum(loglik1) - sum(log(1 - exp(loglik0)))
        ll = np.sum(log_py) - np.sum(np.log(np.maximum(1.0 - np.exp(log_p0), 1e-300)))
        return ll

    @staticmethod
    def _zero_binom_ll(parms, Z, y):
        """
        Log-likelihood for the binomial (logit) zero/hurdle component.
        Replicates pscl:::hurdle zeroBinom() with logit link.

        mu = P(Y > 0 | Z, parms) = expit(Z @ parms)  [linkinv with logit link]
        For Y = 0: log(1 - mu)
        For Y > 0: log(mu)
        """
        mu    = expit(Z @ parms)
        mask0 = y <= 0
        mask1 = y > 0
        ll = (np.sum(np.log(np.maximum(1.0 - mu[mask0], 1e-300))) +
              np.sum(np.log(np.maximum(mu[mask1],        1e-300))))
        return ll

    # ── Fitting ────────────────────────────────────────────────────────────────

    def fit(self, X, Z, y, method="BFGS", maxiter=10000):
        """
        Fit the hurdle model with separate component estimation.

        Replicates pscl::hurdle(dist='negbin', zero.dist='binomial',
                                 control=hurdle.control(separate=TRUE, method='BFGS')).

        Parameters
        ----------
        X      : (N, kx) array-like — count-component design matrix (with intercept)
        Z      : (N, kz) array-like — zero-component design matrix
        y      : (N,)    array-like — non-negative integer response
        method : str     — scipy optimizer; 'BFGS' matches pscl's default
        maxiter: int     — max iterations (pscl default: 10 000)

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        Z = np.asarray(Z, dtype=float)
        y = np.asarray(y, dtype=float)

        mask1 = y > 0    # Y1 in pscl source
        mask0 = y <= 0   # Y0 in pscl source

        # ── Starting values: mirror pscl's default strategy ───────────────────
        # Count component: Poisson GLM on all obs for beta; log_theta = 0 (theta=1)
        #   pscl: model_count <- glm.fit(X, Y, family=poisson(), ...)
        pois_start = sm.Poisson(y, X).fit(method="bfgs", maxiter=300, disp=False)
        start_count = np.append(pois_start.params, 0.0)   # log(1) = 0

        # Zero component: logit GLM on I(Y > 0)
        #   pscl: model_zero <- glm.fit(Z, factor(Y>0), family=binomial(link=linkstr), ...)
        logit_start = sm.Logit((y > 0).astype(float), Z).fit(
            method="bfgs", maxiter=300, disp=False)
        start_zero = logit_start.params.copy()

        # ── Optimize each component independently (separate=TRUE) ─────────────
        def nll_count(parms):
            return -self._count_negbin_ll(parms, X, y, mask1)

        res_count = minimize(nll_count, start_count, method=method,
                             options={"maxiter": maxiter})

        def nll_zero(parms):
            return -self._zero_binom_ll(parms, Z, y)

        res_zero = minimize(nll_zero, start_zero, method=method,
                            options={"maxiter": maxiter})

        # ── Store results ──────────────────────────────────────────────────────
        kx = X.shape[1]
        kz = Z.shape[1]

        self.coef_count_   = res_count.x[:kx]
        self.log_theta_    = res_count.x[kx]
        self.theta_        = np.exp(self.log_theta_)    # size parameter
        self.coef_zero_    = res_zero.x

        self.loglik_count_ = -res_count.fun
        self.loglik_zero_  = -res_zero.fun
        self.loglik_       = self.loglik_count_ + self.loglik_zero_

        # k = (kx betas + log_theta) + kz betas  — matches pscl df.residual formula
        self.n_params_ = kx + 1 + kz
        self.aic_      = -2 * self.loglik_ + 2 * self.n_params_

        self.converged_ = res_count.success and res_zero.success

        # ── VCV: numerical Hessian at optimum (matches pscl hessian=TRUE) ─────
        self._compute_vcov(nll_count, nll_zero, res_count.x, res_zero.x, kx, kz)

        return self

    def _compute_vcov(self, nll_count, nll_zero, par_count, par_zero, kx, kz):
        """
        Finite-difference Hessian → block-diagonal VCV.
        Matches pscl's optim(..., hessian=TRUE) then vc = -solve(hessian).
        """
        # Step size matching R's finite-difference default (~sqrt(machine eps))
        eps = np.sqrt(np.finfo(float).eps)

        def hess_fd(fun, par):
            n = len(par)
            H = np.zeros((n, n))
            g0 = approx_fprime(par, fun, eps)
            for j in range(n):
                pj = par.copy()
                pj[j] += eps
                H[j] = (approx_fprime(pj, fun, eps) - g0) / eps
            return H

        H_count = hess_fd(nll_count, par_count)
        H_zero  = hess_fd(nll_zero,  par_zero)

        try:
            vc_count = np.linalg.inv(H_count)
        except np.linalg.LinAlgError:
            vc_count = np.full((kx + 1, kx + 1), np.nan)

        try:
            vc_zero = np.linalg.inv(H_zero)
        except np.linalg.LinAlgError:
            vc_zero = np.full((kz, kz), np.nan)

        # SE for log_theta (last diagonal element of count VCV)
        self.se_log_theta_ = float(np.sqrt(max(vc_count[kx, kx], 0.0)))

        # Drop log_theta row/col: match pscl's coef/vcov extraction where
        # theta is reported separately and excluded from the beta VCV
        vc_count_beta = vc_count[:kx, :kx]

        # Block-diagonal (separate estimation → zero off-diagonal blocks)
        self.vcov_ = np.block([
            [vc_count_beta,        np.zeros((kx, kz))],
            [np.zeros((kz, kx)),   vc_zero            ]
        ])

    # ── Display ────────────────────────────────────────────────────────────────

    def summary(self, count_names=None, zero_names=None):
        """Print a summary resembling R's print.summary.hurdle()."""
        kx = len(self.coef_count_)
        kz = len(self.coef_zero_)

        se_count = np.sqrt(np.maximum(np.diag(self.vcov_[:kx, :kx]), 0.0))
        se_zero  = np.sqrt(np.maximum(np.diag(self.vcov_[kx:, kx:]), 0.0))

        if count_names is None:
            count_names = [f"x{i}" for i in range(kx)]
        if zero_names is None:
            zero_names  = [f"z{i}" for i in range(kz)]

        print("\nCount component (zero-truncated NB2):"
              "  # Replicates pscl:::hurdle countNegBin()")
        print(f"  {'Variable':<28} {'Coef':>10} {'SE':>10} {'z':>8}")
        print("  " + "-" * 60)
        for name, c, s in zip(count_names, self.coef_count_, se_count):
            z = c / s if s > 0 else np.nan
            print(f"  {name:<28} {c:10.4f} {s:10.4f} {z:8.3f}")
        print(f"  {'Log(theta)':<28} {self.log_theta_:10.4f}"
              f"  (theta={self.theta_:.4f}, SE_log={self.se_log_theta_:.4f})")

        print("\nZero component (logit):"
              "  # Replicates pscl:::hurdle zeroBinom()")
        print(f"  {'Variable':<28} {'Coef':>10} {'SE':>10} {'z':>8}")
        print("  " + "-" * 60)
        for name, c, s in zip(zero_names, self.coef_zero_, se_zero):
            z = c / s if s > 0 else np.nan
            print(f"  {name:<28} {c:10.4f} {s:10.4f} {z:8.3f}")

        print(f"\nLog-likelihood: {self.loglik_:.4f}"
              f"  (count: {self.loglik_count_:.4f}, zero: {self.loglik_zero_:.4f})")
        print(f"AIC:            {self.aic_:.4f}")
        print(f"Converged:      {self.converged_}")
