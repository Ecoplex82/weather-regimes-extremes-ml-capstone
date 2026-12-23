# Decoding Weather Patterns & Forecasting Extremes: Lessons from Real-World Sensor Data

> **Disclaimer:** *This project and article are created strictly for **educational purposes** as part of the AltSchool Africa Data Science Track (Baraka Cohort) 3rd Semester Capstone.*

---

## Why Does Predicting Weather Regimes and Anomalies Matter?

Energy grid operators and meteorological teams don't just care about "what's tomorrow's temperature?" They also need to know **which broad weather regime** they're entering (a calm deep freeze vs. a storm system), **whether a rare event like drizzle or snow is coming**, and **whether an extreme reading is real weather or a broken sensor**.

A single corrupted thermometer reading can distort demand forecasts, trigger false alerts, and quietly degrade downstream machine learning models. This capstone combines **unsupervised discovery** with **supervised prediction** on **1,000 daily observations across 205 weather stations** (January 1 – August 23, 2025) from the NOAA Global Surface Summary of the Day (GSOD) dataset.

---

## The Hidden Trap Inside the Raw Data

Before training a single model, we ran a data-hygiene audit—and immediately caught two real-world traps that naive scripts miss:

1. **Sentinel codes masquerading as extreme numbers:** NOAA doesn't leave missing measurements blank. Instead, it writes fake placeholder codes like `999.9`, `9999.9`, and `99.99` (and `99999` for all 1,000 `wban` IDs).
2. **A blanket filter ruins real pressure readings:** If you blindly replace every value `>= 999.0` with missing, you accidentally wipe out **603 valid sea-level pressure (`slp`) readings**, because normal Earth sea-level pressure hovers right around `972–1051 hPa`! Worse still, station pressure (`stp`) wraps modulo `1,000` when observations exist—so **2 rows where `stp == 999.9` are actually real measurements**, confirmed by `count_stp == 4`.

Cross-checking each measurement against NOAA's authoritative `count_*` columns turned noisy placeholders into trustworthy signals with **zero physical violations** (`dewp <= temp`, `min <= temp <= max`, `min <= max`).

![Raw SLP Sentinel Spike vs. Missingness](../reports/figures/02_eda_raw_slp_and_missingness.png)

---

## Finding Structure Without Labels (Unsupervised Learning)

Think of **clustering** like sorting a pile of unmarked postcards from different seasons into neat stacks using only clues on the front—temperature, humidity, wind, and air pressure—without anyone telling you the season names.

- **K-Means & DBSCAN:** Grouping stations reveals distinct atmospheric regimes (cold/high-pressure vs. milder/breezier patterns), while density-based DBSCAN pushes rare tails (deep Arctic cold and fierce Atlantic winds) into a natural "outlier/noise" group.
- **PCA (Compressing 6 Measurements Into 2D):** Instead of staring at six correlated numbers at once, Principal Component Analysis summarizes them like a weather map with two axes: a **thermal/moisture axis** and a **wind/pressure axis**.
- **Spotting Extremes vs. Broken Sensors:** By cross-checking **three independent anomaly detectors** (Isolation Forest, distance from the nearest cluster center, and Gaussian Mixture density), we verified that flagged outliers are **genuine extreme weather events**—such as Siberian deep freezes (`-55 °F`, `1051.2 hPa`), North Atlantic gales (`972.1 hPa`, `39.7 kt` sustained wind), and peak summer heat (`max = 100.8 °F`)—rather than sensor glitches.

![2D PCA Clusters and Flagged Anomalies](../reports/figures/09_unsupervised_anomalies_pca.png)

---

## Forecasting Temperature & Catching Rare Weather Events

### 1. Temperature Forecasting (Chronological Regression)
We predict daily mean temperature (`temp`) using **strictly past observations (`_lag1`)** and calendar cycles, with a **chronological train/test split** so the model never peeks into the future. A key discovery from the data: **66 of the 205 stations appear only once**, and the median gap between consecutive readings at the same station is **13 days** (only **48 of 795 pairs** are truly 1 day apart). Adding `days_since_prev` lets tree ensembles know when a prior reading is stale—and testing Ridge, Random Forest, and Gradient Boosting against a naive persistence baseline (`temp_lag1`) keeps the benchmark honest.

![Regression Diagnostics](../reports/figures/10_regression_diagnostics.png)

### 2. Predicting `rain_drizzle` (Why 92% Accuracy Can Be Useless)
Only **80 out of 1,000 days (8.0%)** report `rain_drizzle` (and **82/1,000 = 8.2%** report `snow_ice_pellets`). Imagine a lazy forecaster who always says *"No rain today."* They would be **92% accurate**—and miss **100% of every actual rainy day**.

That's why we judge classifiers with:
- **Precision** (*"When we raise a rain umbrella alert, how often does it actually rain?"*)
- **Recall** (*"Out of all rainy days, how many did we actually catch?"*)
- **F1-score**, **ROC AUC**, and **Precision-Recall AUC**, with decision thresholds tuned strictly on out-of-fold training predictions rather than the held-out test set.

![rain_drizzle Classification Diagnostics](../reports/figures/12_classification_rain_diagnostics.png)

### 3. Avoiding Overfitting (The Memorization Trap)
**Overfitting** is like a student who memorizes exact past exam questions instead of learning the underlying subject: they ace the practice test and stumble on new questions. We guard against it by keeping every imputer, scaler, PCA projection, clusterer, and threshold **strictly inside training folds**, comparing models via cross-validation (`TimeSeriesSplit` for forecasting, `StratifiedKFold` for rare events), and touching the held-out test set **once** at the end.

---

## Honest Limitations

No honest data-science story hides its boundaries:
- **Small, short snapshot:** 1,000 observations across 205 stations over 8 months (Jan–Aug 2025) cannot capture a full annual climate cycle or autumn/early-winter transitions.
- **Irregular time gaps:** With a 13-day median lag between readings at the same station, true day-ahead forecasting requires denser daily station series.
- **Sparse columns & imputation assumptions:** `gust` (90.4% missing), `sndp` (81.3%), and `visib` (54.8%) are too sparse for reliable imputation. Median imputation assumes missing values behave similarly to typical readings, whereas real sensor outages often correlate with specific stations or harsh weather.
- **Class imbalance variance:** Only ~80 positive `rain_drizzle` examples (16 in the 20% test split) means small shifts in a single prediction can move test precision/recall noticeably.

---

## Next Steps

1. Run the notebook (`notebooks/EMMANUEL_BRIGHT_CHETACHI_ALTSCHOOLAFRICA_THIRD_SEMESTER_EXAMINATION.ipynb`) end-to-end to export final charts into `reports/figures/` and plug exact final metrics into this post and the root `README.md`.
2. Expand to a full multi-year GSOD archive with dense daily coverage for true lag-1, lag-7, and rolling-window forecasting.
3. Add explicit missingness indicator flags (`add_indicator=True`) and richer meteorological context (cloud cover, radar, station elevation/coordinates).
