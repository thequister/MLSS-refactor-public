# Chapter 12: Missing Data and Multiple Imputation — Tidyverse Edition
#
# Ward, M.D. & Ahlquist, J.S. (2018). Maximum Likelihood for Social Science:
# Strategies for Analysis. Cambridge University Press. ISBN 9781107185821.
#
# This is a modernized rewrite of original_r/chapter_12-13.R using the
# tidyverse ecosystem.  Chapter 12 covers the problem of missing data in
# political science research and methods for handling it:
#
#   (A) Cross-sectional country dataset assembled from:
#         - cshapes: country shape/map data (Weidmann & Gleditsch 2010)
#         - wbstats: World Bank GDP per capita (log)
#         - p5.csv:  Polity V democracy/autocracy scores
#       polity is computed as democ - autoc (original: raw.df$polity <- raw.df$democ - raw.df$autoc)
#
#   (B) Visualization of missing data patterns (Amelia::missmap)
#       Figures 12.1–12.3 — Missingness maps for the 2015 cross-section
#
#   (C) Figure 12.4 — Distribution of Polity IV scores in 1991
#       Uses polity column from p4v2010.xls (raw democ - autoc; special codes included)
#
#   (D) Semiparametric Bayesian imputation via Gaussian copula (sbgcop)
#       Code 12.1 / Figure 12.5 — Density comparison of observed vs imputed polity scores
#
#   (E) Table 12.1 — Missingness audit: initial and added missingness across
#       14 variables in the Sorens & Ruger (2012) dataset (bronset6.dta),
#       restricted to the variable set they imputed (outisq1.dta)
#
#   (F) Table 12.2 — NOTE: omitted — original authors note that it involves
#       intensive simulation; no replication code exists in this repository.
#
# Data pipeline (mirrors original_r/chapter_12-13.R):
#   cshapes::cshp(date="2015-01-01")         — country shapes as sf object
#   cshapes::distmatrix(date="2015-01-01")    — bilateral distance matrix (km)
#   wbstats::wb_data("NY.GDP.PCAP.CD", ...)  — GDP per capita (renamed from wb())
#   data/ch12data/p5.csv                      — Polity V democ/autoc scores
#   data/ch12data/p4v2010.xls                — Polity IV 1800–2010 (for Fig 12.4)
#   data/ch12data/bronset6.dta               — Sorens & Ruger (2012) data
#   data/ch12data/outisq1.dta               — Sorens & Ruger imputation variable set
#
# NOTE: cshapes v2.0 returns an sf object (not S4 SpatialPolygonsDataFrame).
# The ISO code columns (ISO1AL2, ISO1AL3) were removed in v2.0; we recover
# ISO codes via countrycode::countrycode(gwcode, "gwn", "iso2c"/"iso3c").
# Area is computed from the sf geometry with sf::st_area().
# wbstats: wb() renamed to wb_data(); argument names changed (startdate->start_date).
#
# Run from the project root directory.

rm(list = ls()); gc()

# ── Libraries ──────────────────────────────────────────────────────────────────
suppressPackageStartupMessages({
  library(tidyverse)    # dplyr, ggplot2, tidyr, purrr, readr
  library(readxl)       # read_excel()
  library(haven)        # read_dta()
  library(cshapes)      # cshp(), distmatrix()
  library(sf)           # st_area(), st_drop_geometry()
  library(countrycode)  # countrycode() — gwcode -> iso2c/iso3c
  library(wbstats)      # wb_data()
  library(sbgcop)       # sbgcop.mcmc() — semiparametric Bayesian Gaussian copula
  library(Amelia)       # missmap() — missingness visualization (Figs 12.1, 12.3)
  library(VIM)          # aggr() — missingness aggregation plot (Fig 12.2)
})

library(conflicted)
conflict_prefer("select", "dplyr")
conflict_prefer("filter", "dplyr")
conflict_prefer("rename", "dplyr")
conflict_prefer("lag", "dplyr")

set.seed(123)

# ── Output directory ───────────────────────────────────────────────────────────
if (!dir.exists("output")) dir.create("output")

# ── Data paths ─────────────────────────────────────────────────────────────────
p4_path      <- file.path("data", "ch12data", "p4v2010.xls")
p5_path      <- file.path("data", "ch12data", "p5.csv")
ilwu_path    <- file.path("data", "ch12data", "ILWUworkstoppages072310dispatcherOnly.csv")
aw_path      <- file.path("data", "ch12data", "AhlquistWibbelsData.csv")
bronset_path <- file.path("data", "ch12data", "bronset6.dta")
outisq_path  <- file.path("data", "ch12data", "outisq1.dta")

for (fp in c(p4_path, p5_path, ilwu_path, aw_path, bronset_path, outisq_path)) {
  if (!file.exists(fp)) stop("Data file not found: ", fp)
}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Build 2015 cross-section (cshapes + wbstats + p5.csv)
# ══════════════════════════════════════════════════════════════════════════════
# Mirrors the original script's data pipeline:
#   wmap.dist <- distmatrix(date = as.Date("2015-01-01"))
#   wmap <- cshp(date = as.Date("2015-01-01"))
#   raw.df <- wmap@data
#   gdp <- wb(indicator = "NY.GDP.PCAP.CD", startdate = 2015, enddate = 2015)
#   ...
#   raw.df$polity <- raw.df$democ - raw.df$autoc
#
# cshapes v2.0 changes:
#   - cshp() returns sf object instead of SpatialPolygonsDataFrame
#   - No ISO code columns; recovered via countrycode()
#   - Area computed from geometry with st_area()
#   - distmatrix() still works and returns gwcode-labelled distance matrix
#
# wbstats v1.1 changes:
#   - wb() renamed to wb_data()
#   - startdate/enddate renamed to start_date/end_date
#   - Indicator value column named by indicator code (not "value")
#   - No need to drop first 47 rows; we join by iso2c to cshapes countries only

cat("Building 2015 cross-section from cshapes + wbstats + p5.csv...\n")

# Get bilateral distance matrix (in km) ordered by GW code
wmap_dist <- distmatrix(date = as.Date("2015-01-01"))
cat(sprintf("Distance matrix: %d x %d countries\n", nrow(wmap_dist), ncol(wmap_dist)))

# Get country shapes for 2015 from cshapes
wmap <- cshp(date = as.Date("2015-01-01"))
cat(sprintf("cshapes 2015: %d countries\n", nrow(wmap)))

# Build data frame: drop sf geometry, compute area in sq km
# st_make_valid() repairs any degenerate polygon edges before computing area
# st_area() returns area in m² using the s2 spherical geometry engine
wmap_valid <- st_make_valid(wmap)
raw_df <- wmap_valid |>
  mutate(area_km2 = as.numeric(st_area(wmap_valid)) / 1e6) |>
  st_drop_geometry() |>
  # Recover ISO-2 and ISO-3 codes from GW codes for joining
  mutate(
    iso2c = countrycode(gwcode, "gwn", "iso2c", warn = FALSE),
    iso3c = countrycode(gwcode, "gwn", "iso3c", warn = FALSE)
  ) |>
  arrange(gwcode)

cat(sprintf("raw_df: %d rows; %d with iso2c, %d with iso3c\n",
            nrow(raw_df),
            sum(!is.na(raw_df$iso2c)),
            sum(!is.na(raw_df$iso3c))))

# GDP per capita (log) from World Bank via wbstats
# wb_data() replaces wb(); start_date/end_date replace startdate/enddate
# Returned column NY.GDP.PCAP.CD replaces old "value" column
gdp_raw <- wb_data(
  indicator  = "NY.GDP.PCAP.CD",
  start_date = 2015,
  end_date   = 2015
)

gdp <- gdp_raw |>
  transmute(iso2c, log_gdp = log(NY.GDP.PCAP.CD))

# Polity data from p5.csv (ISO-3 scode → democ, autoc)
p5 <- read_csv(p5_path, show_col_types = FALSE)
cat(sprintf("p5.csv: %d countries\n", nrow(p5)))

# Join GDP and polity into raw_df; compute polity = democ - autoc
# (Original: raw.df$democ <- p5$democ[match(raw.df$ISO1AL3, p5$scode)];
#            raw.df$autoc <- p5$autoc[match(raw.df$ISO1AL3, p5$scode)];
#            raw.df$polity <- raw.df$democ - raw.df$autoc)
raw_df <- raw_df |>
  left_join(gdp, by = "iso2c") |>
  rename(gdp = log_gdp) |>
  mutate(
    democ  = p5$democ[match(iso3c, p5$scode)],
    autoc  = p5$autoc[match(iso3c, p5$scode)],
    polity = democ - autoc
  )

cat("\nMissingness in assembled cross-section:\n")
raw_df |>
  select(area_km2, gdp, democ, autoc, polity) |>
  summarise(across(everything(), ~ sum(is.na(.x)))) |>
  print()

# Build missingness data frame (5 variables: area, gdp, democ, autoc, polity)
# Mirrors original: md.df <- raw.df[, c(2, 25:28)]
# where col 2 = AREA, cols 25-28 = gdp, democ, autoc, polity
md_df <- raw_df |>
  select(area_km2, gdp, democ, autoc, polity)

# Binary distance indicator (< 550 km); mirrors original w.dist <- wmap.dist
# (Created here for completeness; not used in subsequent analyses shown in book)
w_dist <- wmap_dist

cat(sprintf("\nmd_df: %d countries x %d variables\n", nrow(md_df), ncol(md_df)))

# Export the assembled 2015 cross-section (with its real cshapes/wbstats-induced
# missingness) so python/ch12_python.py can impute the IDENTICAL data.  cshapes
# (country geometry/area) and wbstats (World Bank GDP) have no offline Python
# equivalent, so Python consumes this R-built cross-section directly rather than
# reconstructing it.  Columns match md_df plus country identifiers.
cross_section_2015 <- bind_cols(
  raw_df |> select(gwcode, country_name),
  md_df
)
write_csv(cross_section_2015, file.path("output", "ch12_cross_section_2015.csv"))
cat("Saved output/ch12_cross_section_2015.csv\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Figures 12.1–12.3 — Missingness visualizations
# ══════════════════════════════════════════════════════════════════════════════
# The original script notes: "use library(Amelia); missmap(df)" and refers to
# the blog repository at github.com/andybega/mireg-blogs/tree/master/data-management.
# The three figures use distinct datasets and visualization functions:
#   Figure 12.1: Amelia::missmap()  — ILWU work stoppages
#   Figure 12.2: VIM::aggr()        — Ahlquist-Wibbels TSCS data
#   Figure 12.3: Amelia::missmap()  — Ahlquist-Wibbels TSCS data (csvar/tsvar)

# ── Figure 12.1: ILWU work stoppages ─────────────────────────────────────────
# Data: ILWU quarterly dispatcher work stoppages, 1934–2010
# Columns 1–20, 31–44, 56–66 (as in the original repository)
ilwu <- read_csv(ilwu_path, show_col_types = FALSE)
ilwu_sub <- ilwu[, c(1:20, 31:44, 56:66)]

cat(sprintf("\nILWU data: %d rows, %d columns selected for Figure 12.1\n",
            nrow(ilwu_sub), ncol(ilwu_sub)))

pdf(file.path("output", "fig12_1_r.pdf"), width = 10, height = 7)
missmap(
  as.data.frame(ilwu_sub),
  main   = "Figure 12.1: Missingness in ILWU Work Stoppages Data",
  col    = c("gray80", "gray20"),
  legend = TRUE
)
invisible(dev.off())
cat("Saved output/fig12_1_r.pdf\n")

# ── Shared data prep for Figures 12.2 and 12.3 ───────────────────────────────
# Data: Ahlquist & Wibbels cross-national TSCS panel
# Subset: country.existence==1 & year > 1959 & WB.code != "ZAR"
aw_raw <- read_csv(aw_path, show_col_types = FALSE)
aw_sub <- aw_raw |>
  filter(country.existence == 1, year > 1959, WB.code != "ZAR")

cat(sprintf("Ahlquist-Wibbels subset: %d rows, %d columns\n", nrow(aw_sub), ncol(aw_sub)))

# ── Figure 12.2: VIM::aggr() — missingness combination plot ──────────────────
# Randomly sample 15 columns from positions 34–256 of the TSCS data.
# NOTE: The original code did not set a seed before sample(). The book figure
# reflects one particular random draw. We add set.seed(123) for reproducibility
# but the exact columns shown will differ from the published figure.
set.seed(123)
aw_cols_fig2 <- sample(34:256, 15)
aw_fig2 <- as.data.frame(aw_sub[, aw_cols_fig2])

cat(sprintf("\nFigure 12.2: VIM::aggr() on %d columns\n", ncol(aw_fig2)))

pdf(file.path("output", "fig12_2_r.pdf"), width = 10, height = 7)
VIM::aggr(
  aw_fig2,
  cex.axis    = 0.6,
  cex.lab     = 1,
  sortVars    = TRUE,
  numbers     = TRUE,
  cex.numbers = 0.6,
  prop        = c(TRUE, FALSE)
)
invisible(dev.off())
cat("Saved output/fig12_2_r.pdf\n")

# ── Figure 12.3: Amelia::missmap() — TSCS missingness map ────────────────────
# Randomly sample 10 countries and 15 variables (+ WB.code + year as csvar/tsvar).
# NOTE: The original code did not set a seed before sample(). The book figure
# reflects one particular random draw. We add set.seed(123) for reproducibility
# but the exact countries and columns shown will differ from the published figure.
set.seed(123)
sampled_countries <- sample(unique(aw_sub$WB.code), 10)
set.seed(123)
aw_cols_fig3 <- sample(34:256, 15)
aw_fig3 <- aw_sub |>
  filter(WB.code %in% sampled_countries) |>
  select(WB.code, year, all_of(names(aw_sub)[aw_cols_fig3]))

cat(sprintf("Figure 12.3: TSCS subset — %d rows, %d columns (10 countries, 15+2 vars)\n",
            nrow(aw_fig3), ncol(aw_fig3)))

pdf(file.path("output", "fig12_3_r.pdf"), width = 10, height = 7)
missmap(
  as.data.frame(aw_fig3),
  main   = "Figure 12.3: Missingness in Ahlquist-Wibbels TSCS Data (10 Countries)",
  col    = c("gray80", "gray20"),
  csvar  = "WB.code",
  tsvar  = "year",
  legend = TRUE
)
invisible(dev.off())
cat("Saved output/fig12_3_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Figure 12.4 — Distribution of Polity IV scores, 1991
# ══════════════════════════════════════════════════════════════════════════════
# The histogram of Polity IV scores in 1991 reveals the bimodal distribution
# characteristic of the post–Cold War period: many countries cluster at the
# extremes of autocracy (-10) and democracy (+10), with a notable trough in
# the middle range.  This bimodality motivates why ordinary regression
# imputation is inadequate — it would pull imputed values toward the center.
#
# Variable: polity = democ - autoc (raw difference, special codes kept as-is)
#   -88 = transition (interregnum / anarchy)
#   -77 = foreign interruption (occupation)
#   -66 = interregnum (no central authority)
# The original uses truehist(df$polity, nbins=50) without filtering special codes.
# We replicate this with ggplot2::geom_histogram().

p4_raw <- read_excel(p4_path)
p4_1991 <- p4_raw |> filter(year == 1991)

cat(sprintf("\nPolity IV dataset: %d rows, %d columns\n", nrow(p4_raw), ncol(p4_raw)))
cat(sprintf("1991 subset: N = %d countries\n", nrow(p4_1991)))
cat(sprintf("polity range: %d to %d\n",
            min(p4_1991$polity, na.rm = TRUE),
            max(p4_1991$polity, na.rm = TRUE)))
cat(sprintf("Observations with special codes: %d\n",
            sum(p4_1991$polity %in% c(-88L, -77L, -66L), na.rm = TRUE)))

fig12_4 <- ggplot(p4_1991, aes(x = polity, y = after_stat(density))) +
  geom_histogram(
    binwidth  = 1,
    fill      = "grey50",
    colour    = "white",
    linewidth = 0.2
  ) +
  labs(
    x     = "Polity IV Score, 1991",
    y     = "Density",
    title = "Figure 12.4: Distribution of Polity IV Scores, 1991"
  ) +
  theme_classic(base_size = 11)

print(fig12_4)
ggsave(file.path("output", "fig12_4_r.pdf"), plot = fig12_4, width = 6, height = 4)
cat("Saved output/fig12_4_r.pdf\n")

# Descriptive stats on valid polity scores (excluding special codes)
p4_1991_valid <- p4_1991 |>
  filter(!polity %in% c(-88L, -77L, -66L), !is.na(polity))

polity91_mean <- mean(p4_1991_valid$polity)
polity91_sd   <- sd(p4_1991_valid$polity)
polity91_n    <- nrow(p4_1991_valid)

cat(sprintf("\nPolity 1991 (valid scores only, N=%d): mean=%.3f, SD=%.3f\n",
            polity91_n, polity91_mean, polity91_sd))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Code 12.1 — sbgcop.mcmc() semiparametric Bayesian imputation
# ══════════════════════════════════════════════════════════════════════════════
# sbgcop.mcmc() fits a semiparametric Bayesian Gaussian copula model using
# Markov chain Monte Carlo (MCMC) sampling.  The model:
#   (a) Estimates the rank-based Gaussian copula to capture multivariate
#       dependence without assuming multivariate normality
#   (b) Uses the posterior predictive distribution to impute missing values
#   (c) Returns Y.pmean: posterior mean of the imputed data matrix
#       (averaged over MCMC samples)
#
# Input: md_df with [area_km2, gdp, democ, autoc, polity] (N=174 countries)
# Missing values arise where cshapes countries have no match in p5 or wbstats.
#
# Parameters: nsamp=1000, seed=123 (same as original Code 12.1)

cat("\nRunning sbgcop.mcmc() with nsamp=1000 (this may take ~30 seconds)...\n")
sbgcop_fit <- sbgcop.mcmc(as.data.frame(md_df), nsamp = 1000, seed = 123)

# Rename imputed columns to match original:
# colnames(new.df$Y.pmean) <- c("area.mi","gdp.mi","democ.mi","autoc.mi","polity.mi")
colnames(sbgcop_fit$Y.pmean) <- c("area.mi", "gdp.mi", "democ.mi", "autoc.mi", "polity.mi")

mi_df <- bind_cols(
  raw_df  |> select(gwcode, country_name),
  md_df,
  as_tibble(sbgcop_fit$Y.pmean)
)

cat(sprintf("sbgcop completed: imputed dataset has %d rows\n", nrow(mi_df)))
cat("\nObserved polity summary:\n")
print(summary(mi_df$polity))
cat("\nImputed polity (Y.pmean) summary:\n")
print(summary(mi_df$polity.mi))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Figure 12.5 — Observed vs sbgcop-imputed polity density
# ══════════════════════════════════════════════════════════════════════════════
# Figure 12.5 overlays two kernel density curves:
#   (1) Observed polity scores (excluding NA) — solid line
#   (2) sbgcop posterior mean imputed polity scores — dashed line
#
# The comparison shows how Bayesian imputation preserves the bimodal structure
# of the polity distribution while filling in the missing observations.
# Unlike mean imputation (which creates a spike at the mean), the copula model
# respects the marginal distribution.
#
# NOTE: This approximates but does not identically replicate Figure 12.5 in
# the book.  The original script's own comment acknowledges this:
#   "This approximates but does not identically replicate figure from book."

density_obs <- density(mi_df$polity,    na.rm = TRUE, adjust = 1)
density_imp <- density(mi_df$polity.mi, na.rm = TRUE, adjust = 1)

density_df <- bind_rows(
  tibble(x = density_obs$x, y = density_obs$y, series = "Observed polity"),
  tibble(x = density_imp$x, y = density_imp$y, series = "sbgcop imputed")
)

fig12_5 <- ggplot(density_df, aes(x = x, y = y, linetype = series)) +
  geom_line(linewidth = 1.1) +
  scale_linetype_manual(
    values = c("Observed polity" = "solid", "sbgcop imputed" = "dashed"),
    name   = NULL
  ) +
  labs(
    x     = "Polity Score",
    y     = "Density",
    title = "Figure 12.5: Observed vs sbgcop-imputed polity scores, 2015 cross-section",
    subtitle = "Solid: observed (polity = democ − autoc); Dashed: posterior mean after Bayesian Gaussian copula"
  ) +
  theme_classic(base_size = 11) +
  theme(legend.position = c(0.78, 0.85))

print(fig12_5)
ggsave(file.path("output", "fig12_5_r.pdf"), plot = fig12_5, width = 6, height = 4)
cat("Saved output/fig12_5_r.pdf\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Table 12.1 — Missingness audit (bronset6 + outisq1 variables)
# ══════════════════════════════════════════════════════════════════════════════
# Table 12.1 audits missing data in the Sorens & Ruger (2012) dataset
# (bronset6.dta) using the variable set they imputed (outisq1.dta).
#
# Steps:
#   1. Read bronset6 — the full Sorens & Ruger dataset
#   2. Read outisq1 — the Sorens & Ruger imputation variable set (provides names)
#   3. Construct impVars: variables in outisq1 plus polity2 (mistakenly omitted
#      by S&R) minus 'cname' and 'nwstate'
#   4. Subset bronset6 to impVars, years >= 1975, excluding ccode 817
#   5. Count "Initial Missingness" — NAs per variable in the original data
#   6. Simulate "Added Missingness" by randomly setting 10% of observed values
#      to NA (rbinom(n, 1, 0.90): 1=keep, 0=set NA)

sr_data <- read_dta(bronset_path)
outisq  <- read_dta(outisq_path)

cat(sprintf("\nbronset6: %d rows, %d columns\n", nrow(sr_data), ncol(sr_data)))
cat(sprintf("outisq1:  %d rows, %d columns\n", nrow(outisq), ncol(outisq)))

# Variable set: outisq1 column names + polity2 (which S&R omitted), minus cname
imp_vars <- c(names(outisq), "polity2")
imp_vars <- imp_vars[imp_vars != "cname"]

cat(sprintf("\nImputation variable set (%d vars): %s\n",
            length(imp_vars), paste(imp_vars, collapse = ", ")))

# Subset bronset6 to the imputation variables
imp_data <- sr_data |>
  select(all_of(imp_vars)) |>
  filter(year >= 1975) |>
  filter(!(ccode %in% 817))

# Remove nwstate after filtering
imp_vars_final <- imp_vars[imp_vars != "nwstate"]
imp_data <- imp_data |> select(all_of(imp_vars_final))

cat(sprintf("\nSubset for imputation: %d rows, %d columns\n",
            nrow(imp_data), ncol(imp_data)))

# Count initial missingness per variable
miss_stats <- imp_data |>
  summarise(across(everything(), ~ sum(is.na(.x)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "initial_missing")

miss_vars <- miss_stats |>
  filter(initial_missing > 0) |>
  pull(variable)

cat(sprintf("\nVariables with initial missingness (%d):\n", length(miss_vars)))
print(miss_stats |> filter(variable %in% miss_vars))

# Simulate added missingness
set.seed(123)
miss_mat <- matrix(
  1L,
  nrow     = nrow(imp_data),
  ncol     = ncol(imp_data),
  dimnames = list(NULL, names(imp_data))
)
for (v in miss_vars) {
  miss_mat[, v] <- rbinom(nrow(imp_data), 1L, 0.90)
}
miss_mat[miss_mat == 0L] <- NA_integer_

for_check <- ifelse(is.na(miss_mat), 1L, NA_integer_)
# purrr::map2_dfc() replaces base-R mapply(): multiply imp_data by for_check column-wise
check_sr <- map2_dfc(
  as.list(as.data.frame(imp_data)),
  as.list(as.data.frame(for_check)),
  \(x, y) x * y
)
xtra_miss_stats <- check_sr |>
  summarise(across(everything(), ~ sum(!is.na(.x)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "added_missing")

miss_tab <- miss_stats |>
  inner_join(xtra_miss_stats, by = "variable") |>
  filter(variable %in% miss_vars) |>
  arrange(variable)

cat("\n### Table 12.1: Missingness in bronset6 (S&R variable set) ###\n")
cat("Initial Missingness = original NAs in data\n")
cat("Added Missingness   = randomly introduced NAs (10% of observed, seed=123)\n\n")
print(miss_tab, n = nrow(miss_tab))



cat("\nChapter 12 (tidyverse) complete.\n")
