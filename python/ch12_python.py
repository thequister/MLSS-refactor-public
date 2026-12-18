#!/usr/bin/env python3
"""
Chapter 12: Missing Data and Multiple Imputation -- Python Edition

Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.

Python translation of original_r/chapter_12-13.R (and ch12_tidyverse.R).

REQUIRED FIRST STEP -- run the R script before this one:
    Rscript r_tidyverse/ch12_tidyverse.R
  That script builds the 2015 country cross-section used for Figure 12.5 and
  writes it to output/ch12_cross_section_2015.csv, which this script reads.
  The R step needs an internet connection (World Bank data via wbstats) and
  the cshapes package; there is no offline Python equivalent.

Chapter 12 discusses three multiple-imputation approaches:
  (A) Amelia (Honaker, King & Blackwell) -- bootstrapped EMB imputation under a
      multivariate normal model.  In the R code, the Amelia package is also used
      for its missmap() missingness visualization (Figures 12.1 and 12.3).
  (B) MICE -- Multiple Imputation by Chained Equations (van Buuren 2011).
  (C) sbgcop -- semiparametric Bayesian Gaussian copula (Hoff 2007); this is the
      method actually demonstrated for imputation in Code 12.1 / Figure 12.5,
      via sbgcop::sbgcop.mcmc().

Python analogues implemented here:
  - Figures 12.1-12.3 (missingness maps): the R code uses Amelia::missmap() and
    VIM::aggr().  Python uses the missingno package (msno.matrix), which produces
    equivalent matrix-style missingness visualizations.  See Section 2.
  - MICE: sklearn IterativeImputer + BayesianRidge (Section 4A).
  - Gaussian copula: gcimpute's GaussianCopula -- a frequentist EM Gaussian
    copula imputer, the closest Python analogue to sbgcop (Section 4B):
        - Both estimate a Gaussian copula to model multivariate dependence.
        - sbgcop: Bayesian MCMC, produces posterior draws (multiple imputations
          with uncertainty quantification).
        - gcimpute: frequentist EM, produces point estimates (single imputation).
        - Imputed values will not match sbgcop exactly; the underlying statistical
          model is similar but the estimation approaches and outputs differ.

Translation notes:
  haven::read_dta()          -> pyreadstat.read_dta()
  readxl::read_excel()       -> pandas.read_excel()
  ggplot2 graphics           -> matplotlib
  base R matrix operations   -> numpy array operations

NOTE on data source: The imputation cross-section (Figure 12.5) is the SAME data
used by ch12_tidyverse.R.  R assembles the 2015 cross-section from
cshapes::cshp() (country area) + wbstats::wb_data() (World Bank GDP) + p5.csv
(democ/autoc); neither cshapes nor wbstats has an offline Python equivalent.
The R script therefore exports the assembled cross-section to
output/ch12_cross_section_2015.csv, and this script reads that file so Python
imputes IDENTICAL data.  Only the imputation ALGORITHM differs (MICE / gcimpute
vs sbgcop).  Run r_tidyverse/ch12_tidyverse.R before this script.

Numerical notes:
  - Missingness counts (Table 12.1): identical to R (deterministic)
  - Polity IV 1991 data (Figure 12.4): identical to R (same raw polity column)
  - Observed polity values (2015 cross-section): identical to R (same data)
  - Imputed polity values differ from R: MICE and gcimpute (EM) are different
    algorithms from sbgcop (MCMC)
  - Added-missingness simulation differs from R (different random number generators)

Run from the project root directory.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import missingno as msno  # matrix-style missingness maps (analogue to Amelia::missmap / VIM::aggr)
import pyreadstat
from scipy.stats import gaussian_kde

# MICE: Multiple Imputation by Chained Equations via sklearn IterativeImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

# Gaussian copula imputation via gcimpute (frequentist EM, analogous to sbgcop)
# gcimpute and sbgcop both fit a Gaussian copula but differ in estimation:
#   - sbgcop: Bayesian MCMC (posterior draws, multiple imputations)
#   - gcimpute: frequentist EM (point estimates, single imputation)
# Compatibility shim: gcimpute 0.0.4 (latest release) calls np.round_, which
# NumPy 2.0 removed.  Restore it as an alias so gcimpute runs under NumPy >= 2.
if not hasattr(np, "round_"):
    np.round_ = np.round
from gcimpute.gaussian_copula import GaussianCopula

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(123)

# ── Output directory ───────────────────────────────────────────────────────────
os.makedirs("output", exist_ok=True)

print("=" * 70)
print("Chapter 12: Missing Data and Multiple Imputation")
print("=" * 70)

# ── Data paths ─────────────────────────────────────────────────────────────────
p4_path      = os.path.join("data", "ch12data", "p4v2010.xls")
p5_path      = os.path.join("data", "ch12data", "p5.csv")
ilwu_path    = os.path.join("data", "ch12data", "ILWUworkstoppages072310dispatcherOnly.csv")
aw_path      = os.path.join("data", "ch12data", "AhlquistWibbelsData.csv")
bronset_path = os.path.join("data", "ch12data", "bronset6.dta")
outisq_path  = os.path.join("data", "ch12data", "outisq1.dta")

for fp in [p4_path, p5_path, ilwu_path, aw_path, bronset_path, outisq_path]:
    if not os.path.exists(fp):
        raise FileNotFoundError(f"Data file not found: {fp}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Data preparation -- Polity IV (p4v2010.xls)
# ══════════════════════════════════════════════════════════════════════════════
# The Polity IV dataset records regime characteristics for countries from
# 1800 to 2010.  Scores range from -10 (full autocracy) to +10 (full
# democracy).  Special codes indicate non-standard polity situations:
#   -88 = transition (interregnum / anarchy)
#   -77 = foreign interruption (occupation)
#   -66 = interregnum (no central authority)
# These special codes are not substantive regime scores and are treated as
# missing for distributional analysis.

p4_raw = pd.read_excel(p4_path)

print(f"\nPolity IV dataset: {len(p4_raw)} rows, {p4_raw.shape[1]} columns")
print(f"Year range: {int(p4_raw['year'].min())} to {int(p4_raw['year'].max())}")

# Subset to 1991.  The special codes flag non-substantive polity situations:
#   -88 = transition, -77 = foreign interruption, -66 = interregnum
SPECIAL_CODES = [-88, -77, -66]
p4_1991 = p4_raw[p4_raw["year"] == 1991].copy()

print(f"\nPolity IV 1991 subset: N = {len(p4_1991)} countries")
print(f"polity range (raw, special codes included): "
      f"{int(p4_1991['polity'].min())} to {int(p4_1991['polity'].max())}")
print(f"Observations with special codes: "
      f"{int(p4_1991['polity'].isin(SPECIAL_CODES).sum())}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2A: Figures 12.1-12.3 -- Missingness maps (missingno)
# ══════════════════════════════════════════════════════════════════════════════
# The R code produces these with Amelia::missmap() (12.1, 12.3) and VIM::aggr()
# (12.2).  Python has no Amelia/VIM, but the missingno package
# (pip install missingno) produces similar matrix-style missingness maps.
# We use the SAME data and subsetting as ch12_tidyverse.R Section 2.

# ── Figure 12.1: ILWU work stoppages ────────────────────────────────────────
# R: ilwu[, c(1:20, 31:44, 56:66)]  (1-indexed) -> Python iloc 0:20, 30:44, 55:66
ilwu = pd.read_csv(ilwu_path)
ilwu_cols = list(range(0, 20)) + list(range(30, 44)) + list(range(55, 66))
ilwu_sub = ilwu.iloc[:, ilwu_cols]
print(f"\nILWU data: {len(ilwu_sub)} rows, {ilwu_sub.shape[1]} columns for Figure 12.1")

fig, ax = plt.subplots(figsize=(10, 7))
msno.matrix(ilwu_sub, ax=ax, sparkline=False, fontsize=8)
ax.set_title("Figure 12.1: Missingness in ILWU Work Stoppages Data", fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join("output", "fig12_1_py.pdf"))
plt.close(fig)
print("Saved output/fig12_1_py.pdf")

# ── Shared prep for Figures 12.2 and 12.3 ───────────────────────────────────
# R: filter(country.existence == 1, year > 1959, WB.code != "ZAR")
aw_raw = pd.read_csv(aw_path, low_memory=False)
aw_sub = aw_raw[
    (aw_raw["country.existence"] == 1)
    & (aw_raw["year"] > 1959)
    & (aw_raw["WB.code"] != "ZAR")
].copy()
print(f"Ahlquist-Wibbels subset: {len(aw_sub)} rows, {aw_sub.shape[1]} columns")

# Column positions R samples from: sample(34:256) is 1-indexed -> Python iloc 33:255
aw_pos = np.arange(33, 256)

# ── Figure 12.2: 15 randomly sampled columns (positions 34-256) ─────────────
# NOTE: Original code did not set a seed. Book figure reflects one particular
# random draw. We add seed=123 for reproducibility but exact columns will differ.
np.random.seed(123)
cols_fig2 = np.random.choice(aw_pos, size=15, replace=False)
aw_fig2 = aw_sub.iloc[:, cols_fig2]
print(f"\nFigure 12.2: missingno.matrix on {aw_fig2.shape[1]} columns")

fig, ax = plt.subplots(figsize=(10, 7))
msno.matrix(aw_fig2, ax=ax, sparkline=False, fontsize=8)
ax.set_title("Figure 12.2: Missingness in Ahlquist-Wibbels TSCS Data (15 variables)",
             fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join("output", "fig12_2_py.pdf"))
plt.close(fig)
print("Saved output/fig12_2_py.pdf")

# ── Figure 12.3: 10 countries x (15 variables + WB.code + year), sorted ──────
# NOTE: Original code did not set a seed. Book figure reflects one particular
# random draw. We add seed=123 for reproducibility but exact columns will differ.
np.random.seed(123)
sampled_countries = np.random.choice(aw_sub["WB.code"].unique(), size=10, replace=False)
np.random.seed(123)
cols_fig3 = np.random.choice(aw_pos, size=15, replace=False)
var_names_fig3 = aw_sub.columns[cols_fig3].tolist()
aw_fig3 = (
    aw_sub[aw_sub["WB.code"].isin(sampled_countries)]
    .loc[:, ["WB.code", "year"] + var_names_fig3]
    .sort_values(["WB.code", "year"])
)
print(f"Figure 12.3: TSCS subset -- {len(aw_fig3)} rows, {aw_fig3.shape[1]} columns "
      f"(10 countries, 15+2 vars)")

fig, ax = plt.subplots(figsize=(10, 7))
msno.matrix(aw_fig3, ax=ax, sparkline=False, fontsize=8)
ax.set_title("Figure 12.3: Missingness in Ahlquist-Wibbels TSCS Data (10 Countries)",
             fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join("output", "fig12_3_py.pdf"))
plt.close(fig)
print("Saved output/fig12_3_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2B: Figure 12.4 -- Distribution of Polity IV scores, 1991
# ══════════════════════════════════════════════════════════════════════════════
# The ORIGINAL R plots the RAW polity column with all values included:
#     df <- subset(pdat, year==1991)
#     truehist(df$polity, nbins=50, ...)
# No filtering, no recoding.  The special codes (-88, -77, -66) appear in the
# histogram as if they were real scores.  This is the pedagogical point of the
# figure: it shows what the distribution looks like when special codes are
# naively treated as measurements, motivating the chapter's discussion of why
# missing-data handling matters.  We replicate this exactly -- all values kept.
polity_raw = p4_1991["polity"].dropna()   # truehist/geom_histogram drop NA only

# Density histogram with unit-width bins spanning the full data range,
# mirroring ch12_tidyverse.R's geom_histogram(binwidth = 1, after_stat(density)).
bins = np.arange(np.floor(polity_raw.min()) - 0.5, np.ceil(polity_raw.max()) + 1.5, 1)

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(
    polity_raw,
    bins=bins,
    density=True,
    color="grey",
    edgecolor="white",
    linewidth=0.3
)
ax.set_xlabel("Polity IV Score, 1991", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title(
    "Figure 12.4: Distribution of Polity IV Scores, 1991\n"
    f"N = {len(polity_raw)} countries (raw polity; special codes -88/-77/-66 included)",
    fontsize=9
)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join("output", "fig12_4_py.pdf"))
plt.close(fig)
print("Saved output/fig12_4_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Data preparation -- 2015 cross-section for imputation
# ══════════════════════════════════════════════════════════════════════════════
# The imputation demonstration (Code 12.1 / Figure 12.5) uses the SAME data as
# ch12_tidyverse.R: the 2015 cross-section that R assembles from
#   cshapes::cshp()    -- country geometry  -> area_km2
#   wbstats::wb_data() -- World Bank GDP per capita (log)
#   p5.csv             -- Polity V democ/autoc -> polity = democ - autoc
# Neither cshapes nor wbstats has an offline Python equivalent, so the R script
# exports the assembled cross-section to output/ch12_cross_section_2015.csv and
# this script reads it directly.  The imputed data are therefore IDENTICAL to
# R's input; only the imputation ALGORITHM differs (MICE / gcimpute vs sbgcop).
# Missingness is intrinsic to the cross-section (countries with no p5 match, or
# no World Bank GDP), exactly as in R.
#
# Variables (columns of md_df):
#   area_km2 -- country area in sq km (from cshapes geometry)
#   gdp      -- log GDP per capita, 2015 (World Bank)
#   democ    -- democracy score (0-10, from p5.csv)
#   autoc    -- autocracy score (0-10, from p5.csv)
#   polity   -- democ - autoc

cross_path = os.path.join("output", "ch12_cross_section_2015.csv")
if not os.path.exists(cross_path):
    raise FileNotFoundError(
        f"{cross_path} not found. Run r_tidyverse/ch12_tidyverse.R first to build "
        "the 2015 cross-section (needs cshapes + World Bank network access)."
    )

cross = pd.read_csv(cross_path)
impute_cols = ["area_km2", "gdp", "democ", "autoc", "polity"]
md_df = cross[impute_cols].copy()

print(f"\n2015 cross-section for imputation: N = {len(md_df)} countries")
print("Missingness per variable:")
print(md_df.isna().sum().to_frame("missing").T)

md_array = md_df.values.astype(float)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4A: MICE imputation (Multiple Imputation by Chained Equations)
# ══════════════════════════════════════════════════════════════════════════════
# MICE (van Buuren & Groothuis-Oudshoorn 2011) is one of the three imputation
# methods discussed in Chapter 12.  It iteratively regresses each variable with
# missing data on all other variables, cycling through until convergence.
#
# Implementation: sklearn IterativeImputer with BayesianRidge estimator.
#   - BayesianRidge captures uncertainty in regression coefficients
#   - max_iter=10 cycles through all variables 10 times
#   - Returns a single imputed dataset (equivalent to Y.pmean from sbgcop)
#
# Imputed values differ from R's sbgcop because:
#   - MICE uses sequential univariate regressions; sbgcop uses joint MCMC
#   - Different treatment of the multivariate dependence structure

print("\n--- Section 4A: MICE (IterativeImputer / BayesianRidge) ---")

mice_imputer = IterativeImputer(
    estimator=BayesianRidge(),
    max_iter=10,
    random_state=123,
    verbose=0
)
mice_imputed_array = mice_imputer.fit_transform(md_array)
mice_imputed_df = pd.DataFrame(
    mice_imputed_array,
    columns=["area.mice", "gdp.mice", "democ.mice", "autoc.mice", "polity.mice"]
)

print(f"MICE imputation completed: {len(mice_imputed_df)} rows")

# Combine observed and MICE-imputed data
mi_df_mice = pd.concat([
    cross[["gwcode", "country_name"]].reset_index(drop=True),
    md_df.reset_index(drop=True),
    mice_imputed_df.reset_index(drop=True)
], axis=1)

print("\nObserved polity summary (MICE):")
print(mi_df_mice["polity"].describe())
print("\nMICE imputed polity summary:")
print(mi_df_mice["polity.mice"].describe())

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4B: Gaussian copula imputation (gcimpute)
# ══════════════════════════════════════════════════════════════════════════════
# The Gaussian copula is the second imputation method discussed in Chapter 12.
# R uses sbgcop::sbgcop.mcmc() (Hoff 2007).  Here we use gcimpute's
# GaussianCopula.
#
# How sbgcop and gcimpute relate:
#   - Both model the joint distribution of variables via a Gaussian copula,
#     which separates the marginal distributions from the dependence structure.
#   - sbgcop (R): fully Bayesian MCMC estimation.  Each MCMC iteration produces
#     a draw of the copula correlation matrix and a complete imputed dataset.
#     The posterior mean Y.pmean averages imputed values over all MCMC samples,
#     providing uncertainty-aware imputation.
#   - gcimpute (Python): frequentist EM estimation.  The EM algorithm finds the
#     MLE of the copula correlation matrix and returns a single imputed dataset
#     (no posterior distribution, no uncertainty quantification).
#   - The underlying statistical model (Gaussian copula) is similar; the
#     estimation approach and output are fundamentally different.
#   - Imputed values from gcimpute will not match sbgcop exactly.

print("\n--- Section 4B: Gaussian Copula imputation (gcimpute) ---")

# GaussianCopula() uses EM to fit the copula correlation matrix and impute
# Replicates sbgcop's Gaussian copula model structure but NOT the MCMC estimation
# Replicates gcimpute.gaussian_copula.GaussianCopula (Yuxuan Zhao, gcimpute package)
gc_model = GaussianCopula(random_state=123, tol=1e-4, max_iter=50)
gc_imputed_array = gc_model.fit_transform(md_array)
gc_imputed_df = pd.DataFrame(
    gc_imputed_array,
    columns=["area.gc", "gdp.gc", "democ.gc", "autoc.gc", "polity.gc"]
)

print(f"Gaussian copula (gcimpute) imputation completed: {len(gc_imputed_df)} rows")

# Combine observed and GC-imputed data
mi_df_gc = pd.concat([
    cross[["gwcode", "country_name"]].reset_index(drop=True),
    md_df.reset_index(drop=True),
    gc_imputed_df.reset_index(drop=True)
], axis=1)

print("\nGaussian copula (gcimpute) imputed polity summary:")
print(mi_df_gc["polity.gc"].describe())

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Figure 12.5 -- Observed vs imputed polity score density
# ══════════════════════════════════════════════════════════════════════════════
# Figure 12.5 overlays kernel density curves for:
#   (1) Observed polity scores (excluding NaN) -- solid black line
#   (2) MICE imputed polity scores             -- dashed black line
#   (3) Gaussian copula (gcimpute) polity      -- dotted gray line
#
# Showing both MICE and gcimpute allows the reader to compare how the two
# methods fill in missing values and whether the imputed distributions differ.
# The R version (Figure 12.5) shows sbgcop (Bayesian) imputation of this same
# 2015 cross-section.

obs_polity    = mi_df_mice["polity"].dropna().values
mice_polity   = mi_df_mice["polity.mice"].values
gc_polity     = mi_df_gc["polity.gc"].values

x_grid = np.linspace(-15, 15, 500)

kde_obs  = gaussian_kde(obs_polity,  bw_method="silverman")
kde_mice = gaussian_kde(mice_polity, bw_method="silverman")
kde_gc   = gaussian_kde(gc_polity,   bw_method="silverman")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x_grid, kde_obs(x_grid),  color="black",  linewidth=1.5, linestyle="solid",
        label="Observed polity")
ax.plot(x_grid, kde_mice(x_grid), color="black",  linewidth=1.5, linestyle="dashed",
        label="MICE imputed")
ax.plot(x_grid, kde_gc(x_grid),   color="gray",   linewidth=1.5, linestyle="dotted",
        label="Gaussian copula (gcimpute)")
ax.set_xlim(-15, 15)
ax.set_xlabel("Polity Score", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title(
    "Figure 12.5: Observed vs imputed polity scores, 2015 cross-section\n"
    "Solid: observed; Dashed: MICE; Dotted: Gaussian copula (gcimpute)",
    fontsize=9
)
ax.legend(fontsize=9)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join("output", "fig12_5_py.pdf"))
plt.close(fig)
print("Saved output/fig12_5_py.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Table 12.1 -- Missingness audit (bronset6 + outisq1)
# ══════════════════════════════════════════════════════════════════════════════

# NOTE: pyreadstat reads Stata .dta files
sr_data_raw, sr_meta = pyreadstat.read_dta(bronset_path)
outisq_raw, out_meta = pyreadstat.read_dta(outisq_path)

sr_data = sr_data_raw.copy()
outisq  = outisq_raw.copy()

print(f"\nbronset6: {len(sr_data)} rows, {sr_data.shape[1]} columns")
print(f"outisq1:  {len(outisq)} rows, {outisq.shape[1]} columns")

# Variable set: outisq1 columns + polity2 - cname
imp_vars = list(outisq.columns) + ["polity2"]
imp_vars = [v for v in imp_vars if v != "cname"]

print(f"\nImputation variable set ({len(imp_vars)} vars): {', '.join(imp_vars)}")

# Subset bronset6 to the imputation variables, years >= 1975, excl. ccode 817
imp_data = (
    sr_data[imp_vars]
    .pipe(lambda df: df[df["year"] >= 1975])
    .pipe(lambda df: df[df["ccode"] != 817])
    .reset_index(drop=True)
)

# Remove nwstate
imp_vars_final = [v for v in imp_vars if v != "nwstate"]
imp_data = imp_data[imp_vars_final].reset_index(drop=True)

print(f"\nSubset for imputation: {len(imp_data)} rows, {imp_data.shape[1]} columns")

# Count initial missingness per variable
initial_miss = imp_data.isna().sum()
miss_vars = initial_miss[initial_miss > 0].index.tolist()

print(f"\nVariables with initial missingness ({len(miss_vars)}):")
print(initial_miss[miss_vars].to_frame("initial_missing"))

# Simulate added missingness (matches R's rbinom logic with same seed)
np.random.seed(123)

miss_mask = pd.DataFrame(
    np.ones((len(imp_data), len(imp_data.columns)), dtype=float),
    columns=imp_data.columns
)
for v in miss_vars:
    keep_flags = np.random.binomial(1, 0.90, size=len(imp_data))
    miss_mask[v] = keep_flags  # 1 = keep, 0 = set NA

# for_check: 1 where new NA was added (mask was 0), NaN otherwise
for_check = miss_mask.copy()
for_check[for_check == 1] = np.nan
for_check[for_check == 0] = 1.0

check_sr = imp_data.values * for_check.values
check_sr_df = pd.DataFrame(check_sr, columns=imp_data.columns)
xtra_miss = check_sr_df.notna().sum()

miss_tab = pd.DataFrame({
    "variable":        miss_vars,
    "initial_missing": initial_miss[miss_vars].values.astype(int),
    "added_missing":   xtra_miss[miss_vars].values.astype(int)
}).sort_values("variable").reset_index(drop=True)

print("\n### Table 12.1: Missingness in bronset6 (S&R variable set) ###")
print("Initial Missingness = original NAs in data")
print("Added Missingness   = randomly introduced NAs (10% of observed, seed=123)")
print()
print(miss_tab.to_string(index=False))


print("\nChapter 12 (Python) complete.")
