# Data

The data are **not** distributed in this repository. Download them from the
book website, **http://www.maxlikebook.com/** (section "Book Materials"),
which also hosts the original base-R code for each chapter.

All scripts are run from the repository root and look for data inside this
`data/` folder. Most chapters come as a zip file (`chNdata-13.zip`). Unzip
each one **inside `data/`**, so that it creates a `data/chNdata/` subfolder.
The scripts for Chapters 4, 5, 6 and 8 unzip their own file if you leave the
zip in `data/`.

> **Pending files.** Four files used by the scripts are not yet on the book
> website: `wdi2010.csv` (Chapters 1–2), `BKMatrocitiesSimplified.RData`
> (Chapter 10) and `ILWUworkstoppages072310dispatcherOnly.csv` and
> `AhlquistWibbelsData.csv` (Chapter 12). They will be added in a website
> update. Until then, the parts of those chapters that use them will stop
> with a "file not found" message.

After setup, the folder should look like this:

```
data/
├── README.md
├── wdi2010.csv                          (Ch 1–2, pending)
├── aes_2013_01259-13_uvaV3nh.sav        (Ch 9)
├── ch3data/   binlfp2.dta  coburn.dta  MilitaryRegimes_CS_JPR.dta
├── ch4data/   rauchhaus.dta
├── ch5data/   flmdw.csv  TGR2007.dta
├── ch6data/   AhlquistWibbelsRidingTheWaveAJPSdata.csv
├── ch8data/   anes_pilot_2016.csv  isq05.dta  politymortality.csv
├── ch10data/  mediation.csv  BKMatrocitiesSimplified.RData (pending)
├── ch11data/  coalum.dta  bscoup.rda
└── ch12data/  p4v2010.xls  p5.csv  bronset6.dta  outisq1.dta
               ILWUworkstoppages072310dispatcherOnly.csv (pending)
               AhlquistWibbelsData.csv (pending)
```

Extra files inside the zips (for example `coalum2.dta` or old `.R` files) are
harmless and can stay.

## Chapter by chapter

### Chapter 1 — Introduction to Maximum Likelihood
| File | Place at | Source |
|---|---|---|
| `wdi2010.csv` | `data/wdi2010.csv` | World Bank, World Development Indicators (2010). *Pending website upload.* |

### Chapter 2 — Theory and Properties of Maximum Likelihood Estimators
| File | Place at | Source |
|---|---|---|
| `wdi2010.csv` | `data/wdi2010.csv` | Same file as Chapter 1. *Pending website upload.* |

The R script for Chapter 2 reads `output/wdi_data.csv`, which the Chapter 1
R script creates, so run Chapter 1 first. The Python script reads
`data/wdi2010.csv` directly.

### Chapter 3 — Maximum Likelihood for Binary Outcomes
Download `ch3data-13.zip` and unzip it in `data/`.
| File | Place at | Source |
|---|---|---|
| `binlfp2.dta` | `data/ch3data/` | Women's labor force participation; Long (1997) re-examination of Mroz (1987) |
| `coburn.dta` | `data/ch3data/` | US Senate votes on the 2009 Coburn amendment |
| `MilitaryRegimes_CS_JPR.dta` | `data/ch3data/` | Cook and Savun (2016) |

### Chapter 4 — Implementing MLE
Download `ch4data-13.zip` and put it in `data/` (the scripts unzip it).
| File | Place at | Source |
|---|---|---|
| `rauchhaus.dta` | `data/ch4data/` | Rauchhaus (2009), nuclear weapons and dyadic conflict |

### Chapter 5 — Model Evaluation and Selection
Download `ch5data-13.zip` and put it in `data/` (the scripts unzip it).
| File | Place at | Source |
|---|---|---|
| `flmdw.csv` | `data/ch5data/` | Civil war onset; replication of Fearon and Laitin (2003) |
| `TGR2007.dta` | `data/ch5data/` | Bilateral trade, 1948–99; Tomz, Goldstein and Rivers (2007) |

### Chapter 6 — Inference and Interpretation
Download `ch6data-13.zip` and put it in `data/` (the scripts unzip it).
| File | Place at | Source |
|---|---|---|
| `AhlquistWibbelsRidingTheWaveAJPSdata.csv` | `data/ch6data/` | Ahlquist and Wibbels (2012), "Riding the Wave" |

### Chapter 7 — The Generalized Linear Model
No code in the book; nothing to download.

### Chapter 8 — Ordered Categorical Variable Models
Download `ch8data-13.zip` and put it in `data/` (the scripts unzip it).
| File | Place at | Source |
|---|---|---|
| `anes_pilot_2016.csv` | `data/ch8data/` | American National Election Studies, 2016 Pilot Study |
| `isq05.dta` | `data/ch8data/` | Krain (2005), genocide severity |
| `politymortality.csv` | `data/ch8data/` | Polity IV executive constraints and child mortality |

### Chapter 9 — Models for Nominal Data
| File | Place at | Source |
|---|---|---|
| `aes_2013_01259-13_uvaV3nh.sav` | `data/aes_2013_01259-13_uvaV3nh.sav` | 2013 Australian Election Study (downloaded directly, not zipped) |

### Chapter 10 — Strategies for Analyzing Count Data
Download `ch10data-13.zip` and unzip it in `data/`.
| File | Place at | Source |
|---|---|---|
| `mediation.csv` | `data/ch10data/` | International mediation; Bercovitch and Schneider |
| `BKMatrocitiesSimplified.RData` | `data/ch10data/` | Drought and atrocities; Bagozzi et al. (2017). *Pending website upload.* |

### Chapter 11 — Strategies for Temporal Dependence: Duration Models
Download `ch11data-13.zip` and unzip it in `data/`.
| File | Place at | Source |
|---|---|---|
| `coalum.dta` | `data/ch11data/` | Cabinet durations; King et al. (1990) |
| `bscoup.rda` | `data/ch11data/` | Coups; Belkin and Schofer (2003), as distributed with the R package `spduration` |

The R script loads `bscoup` from the `spduration` package, so it needs no
file. The **Python** script needs `bscoup.rda`. It is in the `spduration`
source package on CRAN: download
https://cran.r-project.org/src/contrib/spduration_0.17.3.tar.gz, extract it,
and copy `spduration/data/bscoup.rda` to `data/ch11data/`. The same file is
also at https://github.com/andybega/spduration/raw/master/data/bscoup.rda.
(If a newer version of `spduration` has been released, older versions are
under https://cran.r-project.org/src/contrib/Archive/spduration/.)

### Chapter 12 — Strategies for Missing Data
Download `ch12data-13.zip` and unzip it in `data/`.
| File | Place at | Source |
|---|---|---|
| `p4v2010.xls` | `data/ch12data/` | Polity IV (Marshall et al.) |
| `p5.csv` | `data/ch12data/` | Polity democracy/autocracy scores |
| `bronset6.dta`, `outisq1.dta` | `data/ch12data/` | Sorens and Ruger (2012) |
| `ILWUworkstoppages072310dispatcherOnly.csv` | `data/ch12data/` | ILWU work stoppages (Figure 12.1). *Pending website upload.* |
| `AhlquistWibbelsData.csv` | `data/ch12data/` | Ahlquist and Wibbels cross-national panel (Figures 12.2–12.3). *Pending website upload.* |

The Chapter 12 R script also downloads World Bank GDP data over the internet,
and builds `output/ch12_cross_section_2015.csv`, which the Python script reads.
Run the R script first.
