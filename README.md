# Maximum Likelihood for Social Science: Modernized R and Python Code

Companion code for Michael D. Ward and John S. Ahlquist (2018),
*Maximum Likelihood for Social Science: Strategies for Analysis*
(Cambridge University Press).

This repository contains the book's examples rewritten in **modern R**
(tidyverse, ggplot2) and in **Python 3**. Each script reproduces the tables
and figures of one chapter.

The R and Python code was modernized by John S. Ahlquist with Claude Code
(Anthropic), using Claude Sonnet and Claude Opus. Each script was checked
against the tables and figures in the published book.

The original base-R code and the data are on the book website:
**http://www.maxlikebook.com/**

> **Note: four data files are still pending.** A book-website update will
> upload four files that some scripts need: `wdi2010.csv` (Chapters 1–2),
> `BKMatrocitiesSimplified.RData` (Chapter 10), and
> `ILWUworkstoppages072310dispatcherOnly.csv` and `AhlquistWibbelsData.csv`
> (Chapter 12). Until then, those parts of the code will stop with a
> "file not found" message. See [`data/README.md`](data/README.md).

## Chapters

| Ch. | Topic | R script | Python script |
|---|---|---|---|
| 1 | Introduction to Maximum Likelihood | `r_tidyverse/ch01_tidyverse.R` | `python/ch01_python.py` |
| 2 | Theory and Properties of Maximum Likelihood Estimators | `r_tidyverse/ch02_tidyverse.R` | `python/ch02_python.py` |
| 3 | Maximum Likelihood for Binary Outcomes | `r_tidyverse/ch03_tidyverse.R` | `python/ch03_python.py` |
| 4 | Implementing MLE | `r_tidyverse/ch04_tidyverse.R` | `python/ch04_python.py` |
| 5 | Model Evaluation and Selection | `r_tidyverse/ch05_tidyverse.R` | `python/ch05_python.py` |
| 6 | Inference and Interpretation | `r_tidyverse/ch06_tidyverse.R` | `python/ch06_python.py` |
| 7 | The Generalized Linear Model | — | — |
| 8 | Ordered Categorical Variable Models | `r_tidyverse/ch08_tidyverse.R` | `python/ch08_python.py` |
| 9 | Models for Nominal Data | `r_tidyverse/ch09_tidyverse.R` | `python/ch09_python.py` |
| 10 | Strategies for Analyzing Count Data | `r_tidyverse/ch10_tidyverse.R` | `python/ch10_python.py` |
| 11 | Strategies for Temporal Dependence: Duration Models | `r_tidyverse/ch11_tidyverse.R` | `python/ch11_python.py` |
| 12 | Strategies for Missing Data | `r_tidyverse/ch12_tidyverse.R` | `python/ch12_python.py` |

Chapter 7 has no code in the book, so it has no scripts here.

The `python/` folder also contains two helper modules that the chapter
scripts import: `spdur.py` (split-population duration models, Chapter 11)
and `hurdle.py` (hurdle negative binomial model, Chapter 10).

## Setup

### R
Tested with **R 4.6.1**. From the repository root, install the required
packages once:

```
Rscript install_packages.R
```

All packages come from CRAN. The tested package versions are listed at the
top of `install_packages.R`.

### Python
Tested with **Python 3.13**. We recommend a virtual environment. From the
repository root:

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Getting the data

The data are not included in this repository. Download them from
**http://www.maxlikebook.com/** ("Book Materials") and put them in the
`data/` folder as described in [`data/README.md`](data/README.md), which lists
every file each chapter needs and where it goes.

## Running the code

Run every script **from the repository root**, the folder that contains
`data/` and `output/`:

```
Rscript r_tidyverse/ch03_tidyverse.R
python python/ch03_python.py
```

Replace `03` with any chapter number (01–06, 08–12). Tables and other results
are printed to the screen. Figures are saved as PDF files in `output/`, named
by figure number, for example `output/fig3_1_r.pdf` (R) and
`output/fig3_1_py.pdf` (Python).

Order matters in two places:

- **Chapter 2 (R):** run `ch01_tidyverse.R` first; it writes the cleaned
  data file that `ch02_tidyverse.R` reads.
- **Chapter 12 (Python):** run `Rscript r_tidyverse/ch12_tidyverse.R` first.
  It builds a 2015 country cross-section from the `cshapes` package and
  World Bank data, which have no Python equivalent, and saves it to
  `output/ch12_cross_section_2015.csv` for the Python script. This R step
  needs an internet connection.

Some models take a while: Chapters 5, 9, 10 and 11 can each take up to a
minute or two.

## Where Python differs from R

The Python scripts follow the R scripts as closely as possible. Known
differences:

- **Random numbers.** R and Python use different random number generators,
  so simulation-based results (for example Figures 1.2, 8.3, 9.5 and 10.2,
  cross-validation splits in Chapters 5 and 6, and the added-missingness
  example in Chapter 12) differ in detail, though not in substance.
- **Chapter 3.** The heteroskedastic probit (`glmx::hetglm()`) has no Python
  equivalent and is skipped.
- **Chapter 9.** Figure 9.2 (3-D simplex) and Figure 9.3 (ternary plot) are
  R only. The conditional and mixed multinomial logits (Tables 9.5–9.7,
  `mlogit`) have no direct Python equivalent and are R only.
- **Chapter 10.** statsmodels has no quasi-Poisson family, so the script
  builds it from the Poisson fit with dispersion-scaled standard errors. The
  rootogram is drawn with matplotlib rather than `vcd::rootogram()`. For
  the zero-inflated negative binomial on the atrocities data (97% zeros),
  the Python optimizer converges to a different solution than
  `pscl::zeroinfl()`, so some estimates in Table 10.3 differ.
- **Chapter 11.** The Schoenfeld test of proportional hazards is computed
  with a correlation-based approximation (lifelines has no exact equivalent
  of `survival::cox.zph()`). In the split-population models, the risk
  coefficient on military regime is only weakly identified (the likelihood is
  almost flat in that direction), so Python and R stop at different values.
  As a result, that coefficient in Table 11.5, the log-logistic panel of
  Figure 11.5 and Figure 11.6 A differ from the book; the duration
  coefficients and other figures agree closely. See the comments in
  `python/ch11_python.py`.
- **Chapter 12.** Python has no equivalent of `sbgcop` (Bayesian Gaussian
  copula imputation). The Python script uses MICE (scikit-learn
  `IterativeImputer`) and a frequentist Gaussian copula (`gcimpute`)
  instead, so imputed values differ from the book. Missingness maps
  (Figures 12.1–12.3) use `missingno` instead of `Amelia` and `VIM`.

## Reporting problems

If something does not work or does not match the book, please
[open an Issue](../../issues/new/choose) and choose the **Problem report**
form. Include the full error message.

## How to cite

Please cite the book:

> Ward, Michael D., and John S. Ahlquist. 2018. *Maximum Likelihood for
> Social Science: Strategies for Analysis*. Analytical Methods for Social
> Research. Cambridge: Cambridge University Press.

If you use this code, please also cite this repository. On GitHub, use the
**"Cite this repository"** button, or see [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE).
