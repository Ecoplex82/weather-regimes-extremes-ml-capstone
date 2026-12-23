"""Leakage-free NOAA GSOD sentinel auditing, cleaning, and feature pipelines."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

COUNT_MAP = {
    "temp": "count_temp",
    "dewp": "count_dewp",
    "slp": "count_slp",
    "stp": "count_stp",
    "visib": "count_visib",
    "wdsp": "count_wdsp",
}

ALL_NUM_COLS = [
    "temp", "dewp", "slp", "stp", "visib", "wdsp",
    "mxpsd", "gust", "max", "min", "prcp", "sndp",
]

UNSUP_COLS = ["temp", "dewp", "max", "min", "wdsp", "slp"]

REG_NUM_COLS = [
    "temp_lag1", "dewp_lag1", "wdsp_lag1", "slp_lag1",
    "max_lag1", "min_lag1", "days_since_prev", "mo_sin", "mo_cos",
]
REG_BIN_COLS = ["fog_lag1", "rain_drizzle_lag1", "snow_ice_pellets_lag1"]
REG_UNSUP_COLS = [f"{c}_lag1" for c in UNSUP_COLS]
REG_BASE_FEATS = REG_NUM_COLS + REG_BIN_COLS

CLF_NUM_COLS = [
    "temp", "dewp", "slp", "wdsp", "max", "min",
    "dewpoint_depression", "diurnal_range", "mo_sin", "mo_cos",
]


def load_raw_data(path=None):
    """Load the NOAA GSOD CSV from an explicit path or common repository locations."""
    if path is not None:
        return pd.read_csv(path)

    candidates = [
        Path("data/nooa -1.csv"),
        Path("nooa -1.csv"),
        Path("../data/nooa -1.csv"),
        Path("data/nooa.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return pd.read_csv(candidate)

    raise FileNotFoundError(
        "Could not locate 'nooa -1.csv'. Place it in 'data/nooa -1.csv'."
    )


def audit_sentinels(df):
    """Return a sentinel audit table cross-checking raw values with count_* columns."""
    rows = []
    for col in ALL_NUM_COLS:
        cnt_col = COUNT_MAP.get(col)
        cnt_zero = int((df[cnt_col] == 0).sum()) if cnt_col else None
        valid_mask = df[cnt_col] > 0 if cnt_col else pd.Series(True, index=df.index)
        ge_999_pos = int((df.loc[valid_mask, col] >= 999.0).sum()) if cnt_col else None

        rows.append({
            "column": col,
            "raw_min": round(float(df[col].min()), 2),
            "raw_max": round(float(df[col].max()), 2),
            "ge_99.9": int((df[col] >= 99.9).sum()),
            "ge_999": int((df[col] >= 999.0).sum()),
            "ge_9999": int((df[col] >= 9999.0).sum()),
            "count_eq_0": cnt_zero,
            "ge_999_with_count_gt_0": ge_999_pos,
        })
    return pd.DataFrame(rows).set_index("column")


def _unwrap_stp(row):
    """Recover modulo-1000 wrapped station pressure using sea-level pressure."""
    stp, slp = row["stp"], row["slp"]
    if pd.isna(stp) or pd.isna(slp):
        return np.nan
    candidate = stp + 1000.0
    return candidate if abs(candidate - slp) < abs(stp - slp) else stp


def clean_noaa_sentinels(df):
    """Decode NOAA GSOD missing-value sentinels to NaN without imputing.

    All imputation and scaling are deferred to Scikit-Learn Pipelines fit
    strictly inside training splits / cross-validation folds.
    """
    df_clean = df.copy()
    df_clean["dt"] = pd.to_datetime(df_clean["date"])

    # Use count_* columns + exact NOAA sentinel thresholds so valid slp (>= 999 hPa)
    # and genuine stp == 999.9 hPa readings are preserved.
    df_clean.loc[(df_clean["count_dewp"] == 0) | (df_clean["dewp"] >= 9999.0), "dewp"] = np.nan
    df_clean.loc[(df_clean["count_slp"] == 0) | (df_clean["slp"] >= 9999.0), "slp"] = np.nan
    df_clean.loc[df_clean["count_stp"] == 0, "stp"] = np.nan
    df_clean.loc[(df_clean["count_visib"] == 0) | (df_clean["visib"] >= 999.9), "visib"] = np.nan
    df_clean.loc[(df_clean["count_wdsp"] == 0) | (df_clean["wdsp"] >= 999.9), "wdsp"] = np.nan

    for col in ("mxpsd", "gust", "sndp"):
        df_clean.loc[df_clean[col] >= 999.9, col] = np.nan

    df_clean.loc[df_clean["prcp"] >= 99.99, "prcp"] = np.nan
    df_clean["stp_unwrapped"] = df_clean.apply(_unwrap_stp, axis=1)

    return df_clean.reset_index(drop=True)


def check_physical_consistency(df_clean):
    """Verify atmospheric ordering rules after sentinel decoding."""
    return {
        "dewp > temp": int((df_clean["dewp"] > df_clean["temp"]).sum()),
        "temp > max": int((df_clean["temp"] > df_clean["max"]).sum()),
        "temp < min": int((df_clean["temp"] < df_clean["min"]).sum()),
        "min > max": int((df_clean["min"] > df_clean["max"]).sum()),
    }


def build_lagged_regression_frame(df_clean):
    """Sort chronologically and create strictly prior-observation (_lag1) features."""
    df_ts = df_clean.sort_values(["dt", "stn"]).copy()
    lag_sources = ["temp", "dewp", "max", "min", "wdsp", "slp", "fog", "rain_drizzle", "snow_ice_pellets"]
    for col in lag_sources:
        df_ts[f"{col}_lag1"] = df_ts.groupby("stn")[col].shift(1)

    df_ts["days_since_prev"] = df_ts.groupby("stn")["dt"].diff().dt.days
    df_ts["mo_sin"] = np.sin(2 * np.pi * df_ts["mo"] / 12.0)
    df_ts["mo_cos"] = np.cos(2 * np.pi * df_ts["mo"] / 12.0)

    return df_ts.dropna(subset=["temp", "temp_lag1"]).reset_index(drop=True)


def build_classification_frame(df_clean):
    """Engineer physical atmospheric proxies for binary weather classification."""
    df_clf = df_clean.copy()
    df_clf["dewpoint_depression"] = df_clf["temp"] - df_clf["dewp"]
    df_clf["diurnal_range"] = df_clf["max"] - df_clf["min"]
    df_clf["mo_sin"] = np.sin(2 * np.pi * df_clf["mo"] / 12.0)
    df_clf["mo_cos"] = np.cos(2 * np.pi * df_clf["mo"] / 12.0)
    return df_clf


class UnsupervisedFeatureExtractor(BaseEstimator, TransformerMixin):
    """Leakage-free transformer adding PCA coordinates and K-Means centroid distances."""

    def __init__(self, n_components=2, n_clusters=2, add_all_distances=True, random_state=RANDOM_STATE):
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.add_all_distances = add_all_distances
        self.random_state = random_state

    def fit(self, X, y=None):
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        X_scl = self.scaler_.fit_transform(self.imputer_.fit_transform(X))
        n_comp = min(self.n_components, X_scl.shape[1])
        self.pca_ = PCA(n_components=n_comp, random_state=self.random_state).fit(X_scl)
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, n_init=20, random_state=self.random_state
        ).fit(X_scl)
        return self

    def transform(self, X):
        X_scl = self.scaler_.transform(self.imputer_.transform(X))
        pca_feats = self.pca_.transform(X_scl)
        dists = self.kmeans_.transform(X_scl)
        if self.add_all_distances:
            return np.hstack([pca_feats, dists])
        return np.hstack([pca_feats, np.min(dists, axis=1, keepdims=True)])


def make_preprocessor(num_cols, bin_cols, unsup_cols=None, use_unsup=False, n_clusters=2):
    """Construct a leakage-free ColumnTransformer for supervised models."""
    transformers = [
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
        ]), num_cols),
        ("bin", SimpleImputer(strategy="most_frequent"), bin_cols),
    ]
    if use_unsup and unsup_cols:
        transformers.append((
            "unsup", Pipeline([
                ("u", UnsupervisedFeatureExtractor(
                    n_components=2,
                    n_clusters=n_clusters,
                    add_all_distances=True,
                    random_state=RANDOM_STATE,
                )),
                ("scl", StandardScaler()),
            ]), unsup_cols,
        ))
    return ColumnTransformer(transformers)
