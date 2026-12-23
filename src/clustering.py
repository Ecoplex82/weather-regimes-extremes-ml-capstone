"""Unsupervised learning: K-Means, DBSCAN, PCA, and multi-detector anomaly triage."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import RANDOM_STATE, UNSUP_COLS


def run_unsupervised_analysis(df_clean, cols=None, k_range=range(2, 9), contamination=0.03):
    """Run exploratory K-Means, DBSCAN, 2D PCA, and multi-method anomaly detection."""
    cols = cols or UNSUP_COLS
    df_out = df_clean.copy()

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_u = pipe.fit_transform(df_out[cols])

    # K-Means sweep (inertia + silhouette)
    km_rows = []
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km_tmp.fit_predict(X_u)
        km_rows.append({
            "k": int(k),
            "inertia": round(float(km_tmp.inertia_), 1),
            "silhouette": round(float(silhouette_score(X_u, labels)), 4),
        })
    km_eval = pd.DataFrame(km_rows)
    best_k = int(km_eval.loc[km_eval["silhouette"].idxmax(), "k"])

    km = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
    df_out["cluster"] = km.fit_predict(X_u)
    df_out["cluster_dist"] = np.min(km.transform(X_u), axis=1)

    # DBSCAN baseline
    db = DBSCAN(eps=1.4, min_samples=15)
    df_out["dbscan_label"] = db.fit_predict(X_u)

    # 2D PCA & loadings
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_u)
    loadings = pd.DataFrame(
        pca.components_.T,
        index=cols,
        columns=["PC1_loading", "PC2_loading"],
    ).round(3)

    # Multi-detector anomaly triage (3% tail each)
    iso = IsolationForest(contamination=contamination, random_state=RANDOM_STATE)
    df_out["iso_anomaly"] = (iso.fit_predict(X_u) == -1).astype(int)
    df_out["iso_score"] = -iso.decision_function(X_u)

    dist_thr = float(np.quantile(df_out["cluster_dist"], 1.0 - contamination))
    df_out["dist_anomaly"] = (df_out["cluster_dist"] >= dist_thr).astype(int)

    gmm = GaussianMixture(
        n_components=best_k, covariance_type="full", n_init=5, random_state=RANDOM_STATE
    ).fit(X_u)
    df_out["gmm_log_density"] = gmm.score_samples(X_u)
    gmm_thr = float(np.quantile(df_out["gmm_log_density"], contamination))
    df_out["gmm_anomaly"] = (df_out["gmm_log_density"] <= gmm_thr).astype(int)

    df_out["n_detectors_flagged"] = (
        df_out["iso_anomaly"] + df_out["dist_anomaly"] + df_out["gmm_anomaly"]
    )

    profile = build_cluster_profile(df_out, "cluster")

    return {
        "df": df_out,
        "X_u": X_u,
        "X_pca": X_pca,
        "pca": pca,
        "loadings": loadings,
        "km_eval": km_eval,
        "best_k": best_k,
        "profile": profile,
    }


def build_cluster_profile(frame, cluster_col="cluster"):
    """Summarize clusters in physical weather units with dynamic regime labels."""
    t_med = frame["temp"].median()
    w_med = frame["wdsp"].median()
    p_med = frame["slp"].median()

    prof = frame.groupby(cluster_col).agg(
        count=("temp", "count"),
        pct=("temp", lambda s: round(len(s) / len(frame) * 100, 1)),
        temp_mean=("temp", "mean"),
        dewp_mean=("dewp", "mean"),
        max_mean=("max", "mean"),
        min_mean=("min", "mean"),
        wdsp_mean=("wdsp", "mean"),
        slp_mean=("slp", "mean"),
        rain_pct=("rain_drizzle", lambda s: s.mean() * 100),
        snow_pct=("snow_ice_pellets", lambda s: s.mean() * 100),
        fog_pct=("fog", lambda s: s.mean() * 100),
        mode_mo=("mo", lambda s: int(s.mode().iloc[0])),
    ).round(2)

    labels = []
    for _, row in prof.iterrows():
        t_lbl = "Warm" if row["temp_mean"] >= t_med + 5 else ("Freezing/Cold" if row["temp_mean"] < 32 else "Cool/Moderate")
        w_lbl = "Windy" if row["wdsp_mean"] > w_med + 1.0 else "Calm/Light Wind"
        p_lbl = "High-Pressure" if row["slp_mean"] > p_med + 2.0 else ("Low-Pressure" if row["slp_mean"] < p_med - 2.0 else "Avg-Pressure")
        labels.append(f"{t_lbl}, {w_lbl}, {p_lbl}")

    prof.insert(0, "regime_label", labels)
    return prof
