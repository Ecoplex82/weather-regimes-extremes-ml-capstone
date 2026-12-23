# Decoding Weather Patterns & Forecasting Extremes

**An End-to-End Supervised & Unsupervised Machine Learning Capstone on NOAA GSOD Weather Station Data**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Purpose](https://img.shields.io/badge/Purpose-Educational%20Capstone-2ea44f)

> **Educational Purpose Disclaimer:** This repository, its code, notebook, and companion write-up are created strictly for **educational purposes** as part of the **AltSchool Africa Data Science Track (Baraka Cohort) — 3rd Semester Capstone Project**. It is **not** intended for operational meteorological forecasting, safety-critical decision-making, or commercial energy-grid dispatch.

---

## Executive Summary

Meteorological agencies and energy grid operators depend on daily weather station logs to recognize broad atmospheric regimes, flag faulty sensors or extreme weather events, and anticipate temperature shifts and precipitation.

Using **1,000 daily observations across 205 weather stations** (January 1 – August 23, 2025) from the **NOAA Global Surface Summary of the Day (GSOD)** dataset (`data/nooa -1.csv`), this project delivers a reproducible, **leakage-free** end-to-end workflow combining:

1. **Data Hygiene & Sentinel Auditing** — cross-checking `count_*` columns to decode NOAA sentinels accurately without corrupting valid atmospheric pressure readings.
2. **Unsupervised Learning** — K-Means (Elbow + Silhouette), DBSCAN (`k`-distance + sweep), 2D PCA (scree plot, loadings & biplot), and multi-detector anomaly triage (**Isolation Forest**, **cluster-distance threshold**, and **GMM log-density**).
3. **Supervised Regression (Chronological Forecasting)** — predicting daily mean temperature (`temp`) from strictly prior station observations (`_lag1`) and cyclical calendar features using `TimeSeriesSplit(5)` + `GridSearchCV` across **Ridge**, **Random Forest**, and **Gradient Boosting**, benchmarked against a **Naive Persistence** baseline.
4. **Supervised Classification (Imbalanced Events)** — predicting `rain_drizzle` (**8.0% positive**) and benchmarking `snow_ice_pellets` (**8.2% positive**) across **Logistic Regression**, **Random Forest**, and **RBF SVC** with a `DummyClassifier` comparison, **train-OOF-only F1 threshold tuning**, and ROC / PR / Confusion Matrix diagnostics.
5. **Bonus Unsupervised Integration** — a custom Scikit-Learn transformer (`UnsupervisedFeatureExtractor`) that fits imputation, scaling, 2D PCA, and K-Means centroid distances **strictly inside each training fold** to test whether regime features improve supervised performance.

---

## Companion Blog Post

Read the non-technical story and visual walkthrough here: **[blog/capstone_blog_post.md](blog/capstone_blog_post.md)**

---

## Key Verified Data-Audit Findings

Before modeling, auditing `data/nooa -1.csv` uncovered critical real-world quirks:

| Feature / Check | Verified Finding | Handling Strategy |
|---|---|---|
| Dataset scope | **1,000 rows × 33 columns**, **205 unique stations**, `2025-01-01` to `2025-08-23`, `0` duplicate `(stn, date)` pairs | Parsed `dt = pd.to_datetime(date)` |
| `slp` (sea-level pressure) | `333` rows missing (`count_slp == 0`, `9999.9`); **667 valid readings** (`972.1–1051.2 hPa`) | Filter `>= 9999.0` or `count_slp == 0` (**avoids wiping out 603 valid rows**!) |
| `stp` (station pressure) | Wrapped **modulo 1,000** when `count_stp > 0`; `2` rows have **real `999.9 hPa`** (`count_stp == 4`) | Trust `count_stp == 0` for missingness; unwrap diagnostic column `stp_unwrapped` |
| `dewp`, `visib`, `wdsp` | Sentinels: `82` (`9999.9`), `548` (`999.9`), `185` (`999.9`) | Decode to `NaN` using `count_* == 0` & exact thresholds |
| `mxpsd`, `gust`, `sndp`, `prcp` | Sentinels: `209` (`999.9`), `904` (`999.9`), `813` (`999.9`), `32` (`99.99`) | Decode to `NaN`; exclude >50%-missing (`gust`, `sndp`, `visib`) from primary models |
| Constant / empty columns | `wban` is 100% `99999`; `hail` and `tornado_funnel_cloud` are 100% `0` | Excluded from modeling |
| Physical consistency | **0 violations** (`dewp > temp`, `temp > max`, `temp < min`, `min > max`) after decoding | Verified extreme tails are real weather (e.g., `-55 °F`, `1051.2 hPa`, `972.1 hPa`, `39.7 kt`, `100.8 °F`) |
| Station lag sparsity | **66 / 205 stations** have only 1 reading; median lag gap is **13 days** (mean `21.4`, max `165`); only **48 / 795** pairs are 1 day apart | Added `days_since_prev` feature & strict date-based chronological split |
| Target imbalance | `rain_drizzle`: **80 / 1,000 (8.0%)**; `snow_ice_pellets`: **82 / 1,000 (8.2%)** (`fog`: 18, `thunder`: 10) | Excluded `prcp` to prevent leakage; avoid raw accuracy; report ROC AUC, PR AUC, Precision, Recall, F1 & Confusion Matrix |

---

## Repository Structure

```text
weather-regimes-extremes-ml-capstone/
├── data/
│   └── nooa -1.csv                       # Raw NOAA GSOD sample (1,000 rows, 205 stations)
├── notebooks/
│   └── EMMANUEL_BRIGHT_CHETACHI_ALTSCHOOLAFRICA_THIRD_SEMESTER_EXAMINATION.ipynb
│                                         # Complete reproducible end-to-end capstone notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                  # Sentinel audit/decoding, feature engineering & leakage-free pipelines
│   ├── clustering.py                     # K-Means, DBSCAN, 2D PCA & multi-detector anomaly triage
│   ├── supervised.py                     # Chronological regression & imbalanced classification benchmarks
│   └── run_pipeline.py                   # CLI entrypoint to run the full pipeline end-to-end
├── reports/
│   └── figures/                          # Exported PNG charts (01_–12_) generated on execution
├── blog/
│   └── capstone_blog_post.md             # Stakeholder-friendly companion blog post
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart & Reproducibility

### 1. Clone and install dependencies
```bash
git clone https://github.com/Ecoplex82/weather-regimes-extremes-ml-capstone.git
cd weather-regimes-extremes-ml-capstone

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the modular Python pipeline
```bash
python -m src.run_pipeline
```

### 3. Run the Jupyter Notebook (Local or Google Colab)
- **Local:** Open `notebooks/EMMANUEL_BRIGHT_CHETACHI_ALTSCHOOLAFRICA_THIRD_SEMESTER_EXAMINATION.ipynb` in Jupyter / VS Code and click **Run All**.
- **Google Colab:** Upload the notebook (and `nooa -1.csv` to your working directory or Google Drive root as `/content/drive/MyDrive/nooa -1.csv`) and select **Runtime → Run all**.

All plots (`01_eda_distributions_cleaned.png` through `12_classification_rain_diagnostics.png`) are automatically exported to `reports/figures/`. All random seeds are fixed at `RANDOM_STATE = 42`.

---

## Modeling & Results Summary

> **Note on Pending Execution:** The refactored, bug-fixed pipeline (after fixing the `slp >= 999.0` sentinel bug and removing same-day regression leakage) has not yet been executed in this build environment because Python/Jupyter is not installed locally here. Run `python -m src.run_pipeline` or **Runtime → Run all** in Colab/Jupyter to populate the exact post-fix metrics below (no placeholder scores are fabricated).

### Task 3A — Chronological Temperature Regression (`temp`, °F)

| Model | CV RMSE (`TimeSeriesSplit=5`) | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Persistence Baseline (`temp_lag1`) | — | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ |
| Tuned `Ridge` | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ |
| Tuned `Ridge` + Unsupervised (`PCA + K-Means`) | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ |
| Tuned `RandomForestRegressor` | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ |
| Tuned `RandomForestRegressor` + Unsupervised | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ |
| Tuned `GradientBoostingRegressor` | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ |
| Tuned `GradientBoostingRegressor` + Unsupervised | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ | _Run pipeline_ |

### Task 3B — Imbalanced Classification (`rain_drizzle`, 8.0% positive)

| Model | CV ROC AUC | OOF Threshold | Test Acc | Test ROC AUC | Test PR AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| `DummyClassifier` (always `0`) | `0.500` | `0.50` | `~0.920` | `0.500` | `~0.080` | `0.000` | `0.000` | `0.000` |
| Tuned `LogisticRegression` (balanced) | _Run pipeline_ | _OOF_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ |
| Tuned `RandomForestClassifier` (balanced) | _Run pipeline_ | _OOF_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ |
| Tuned `SVC (RBF)` (balanced) | _Run pipeline_ | _OOF_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ |
| Best Classifier + Unsupervised (`PCA + K-Means`) | _Run pipeline_ | _OOF_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ | _Run_ |

*(A secondary benchmark table for `snow_ice_pellets` — 8.2% positive — is produced by both the notebook and `src/run_pipeline.py`.)*

---

## Limitations & Future Work

- **Dataset window:** 1,000 rows over 8 months (Jan–Aug 2025) cannot capture a full annual cycle or seasonal transitions back into autumn/winter.
- **Sparse temporal lags:** A 13-day median lag between consecutive observations at the same station makes true next-day forecasting challenging.
- **Missingness & imputation:** `gust` (90.4%), `sndp` (81.3%), and `visib` (54.8%) are dropped from primary modeling; median imputation ignores potential missing-not-at-random sensor gaps.
- **Small minority class:** With 80 `rain_drizzle` positives (~16 in a 20% test split), test precision/recall carry meaningful sampling variance.

---

## Author

- **Name:** Emmanuel Bright Chetachi (`ALT/SOD/BAR/026/0105`)
- **Program:** AltSchool Africa — Data Science Track (Baraka Cohort)
- **Email:** emmanuelchetachibright@gmail.com
- **Repository:** [Ecoplex82/weather-regimes-extremes-ml-capstone](https://github.com/Ecoplex82/weather-regimes-extremes-ml-capstone)

---

*Built for **educational purposes** only. Dataset sourced from NOAA Global Surface Summary of the Day (GSOD) coursework materials.*
