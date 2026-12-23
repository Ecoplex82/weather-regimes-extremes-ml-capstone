"""Supervised regression (temp) and imbalanced classification (rain/snow)."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessing import (
    CLF_NUM_COLS,
    RANDOM_STATE,
    REG_BASE_FEATS,
    REG_BIN_COLS,
    REG_NUM_COLS,
    REG_UNSUP_COLS,
    UNSUP_COLS,
    build_classification_frame,
    build_lagged_regression_frame,
    make_preprocessor,
)


def rmse(y_true, y_pred):
    """Root Mean Squared Error compatible across scikit-learn versions."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def find_best_f1_threshold(y_true, proba, grid=None):
    """Pick the F1-maximizing probability threshold strictly on training OOF."""
    if grid is None:
        grid = np.linspace(0.05, 0.90, 86)
    best_t, best_f1 = 0.50, -1.0
    for thr in grid:
        score = f1_score(y_true, (proba >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(thr)
    return best_t, best_f1


def run_regression_benchmark(df_clean, n_clusters=2):
    """Run chronological lag-based temperature forecasting with TimeSeriesSplit CV."""
    df_reg = build_lagged_regression_frame(df_clean)

    # Date-based ~80/20 split with zero same-day overlap
    cutoff_date = df_reg["dt"].iloc[int(len(df_reg) * 0.8)]
    tr = df_reg[df_reg["dt"] < cutoff_date].copy().reset_index(drop=True)
    te = df_reg[df_reg["dt"] >= cutoff_date].copy().reset_index(drop=True)
    assert tr["dt"].max() < te["dt"].min(), "Chronological leakage detected!"

    tscv = TimeSeriesSplit(n_splits=5)
    rows = [{
        "Model": "Persistence Baseline (temp_lag1)",
        "CV_RMSE": np.nan,
        "Test_RMSE": round(rmse(te["temp"], te["temp_lag1"]), 3),
        "Test_MAE": round(float(mean_absolute_error(te["temp"], te["temp_lag1"])), 3),
        "Test_R2": round(float(r2_score(te["temp"], te["temp_lag1"])), 3),
        "Best_Params": {},
    }]

    specs = {
        "Ridge": (
            Ridge(random_state=RANDOM_STATE),
            {"m__alpha": [0.1, 1.0, 10.0, 50.0, 100.0, 300.0]},
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "m__n_estimators": [200, 300],
                "m__max_depth": [4, 6, 10, None],
                "m__min_samples_leaf": [1, 3, 5],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "m__n_estimators": [100, 200],
                "m__learning_rate": [0.03, 0.05, 0.1],
                "m__max_depth": [2, 3, 4],
            },
        ),
    }

    for use_unsup in (False, True):
        suffix = " + Unsup (PCA+KMeans)" if use_unsup else ""
        for name, (est, param_grid) in specs.items():
            pipe = Pipeline([
                ("pre", make_preprocessor(
                    REG_NUM_COLS, REG_BIN_COLS, REG_UNSUP_COLS,
                    use_unsup=use_unsup, n_clusters=n_clusters,
                )),
                ("m", est),
            ])
            gs = GridSearchCV(
                pipe, param_grid=param_grid, cv=tscv,
                scoring="neg_root_mean_squared_error", n_jobs=-1,
            )
            gs.fit(tr[REG_BASE_FEATS], tr["temp"])
            preds = gs.best_estimator_.predict(te[REG_BASE_FEATS])
            rows.append({
                "Model": f"{name}{suffix}",
                "CV_RMSE": round(-float(gs.best_score_), 3),
                "Test_RMSE": round(rmse(te["temp"], preds), 3),
                "Test_MAE": round(float(mean_absolute_error(te["temp"], preds)), 3),
                "Test_R2": round(float(r2_score(te["temp"], preds)), 3),
                "Best_Params": {k.replace("m__", ""): v for k, v in gs.best_params_.items()},
            })

    return pd.DataFrame(rows).sort_values("Test_RMSE").reset_index(drop=True)


def run_classification_benchmark(df_clean, target_col="rain_drizzle", bin_cols=None, n_clusters=2):
    """Run stratified imbalanced classification with train-OOF threshold tuning."""
    if bin_cols is None:
        bin_cols = ["fog", "snow_ice_pellets"] if target_col == "rain_drizzle" else ["fog"]

    df_clf = build_classification_frame(df_clean)
    feats = CLF_NUM_COLS + bin_cols
    X = df_clf[feats]
    y = df_clf[target_col].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    d_pred = dummy.predict(X_te)
    rows = [{
        "Model": "Dummy (always 0)",
        "CV_ROC_AUC": 0.500,
        "OOF_Thr": 0.50,
        "Test_Acc": round(accuracy_score(y_te, d_pred), 3),
        "Test_ROC_AUC": 0.500,
        "Test_PR_AUC": round(float(y_te.mean()), 3),
        "Test_Prec": round(precision_score(y_te, d_pred, zero_division=0), 3),
        "Test_Rec": round(recall_score(y_te, d_pred, zero_division=0), 3),
        "Test_F1": round(f1_score(y_te, d_pred, zero_division=0), 3),
        "CM": confusion_matrix(y_te, d_pred).tolist(),
    }]

    specs = {
        "LogisticRegression": (
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
            {"m__C": [0.05, 0.2, 1.0, 5.0, 10.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {
                "m__n_estimators": [200, 300],
                "m__max_depth": [4, 6, 10, None],
                "m__min_samples_leaf": [1, 3, 5],
            },
        ),
        "SVC (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
            {"m__C": [0.1, 1.0, 5.0, 10.0], "m__gamma": ["scale", "auto"]},
        ),
    }

    for use_unsup in (False, True):
        suffix = " + Unsup" if use_unsup else ""
        for name, (est, param_grid) in specs.items():
            pipe = Pipeline([
                ("pre", make_preprocessor(
                    CLF_NUM_COLS, bin_cols, UNSUP_COLS,
                    use_unsup=use_unsup, n_clusters=n_clusters,
                )),
                ("m", est),
            ])
            gs = GridSearchCV(pipe, param_grid=param_grid, cv=skf, scoring="roc_auc", n_jobs=-1)
            gs.fit(X_tr, y_tr)
            best_est = gs.best_estimator_

            oof_tr = cross_val_predict(
                best_est, X_tr, y_tr, cv=skf, method="predict_proba", n_jobs=-1
            )[:, 1]
            frozen_thr, _ = find_best_f1_threshold(y_tr, oof_tr)

            proba_te = best_est.predict_proba(X_te)[:, 1]
            pred_te = (proba_te >= frozen_thr).astype(int)

            rows.append({
                "Model": f"{name}{suffix}",
                "CV_ROC_AUC": round(float(gs.best_score_), 3),
                "OOF_Thr": round(frozen_thr, 2),
                "Test_Acc": round(accuracy_score(y_te, pred_te), 3),
                "Test_ROC_AUC": round(roc_auc_score(y_te, proba_te), 3),
                "Test_PR_AUC": round(average_precision_score(y_te, proba_te), 3),
                "Test_Prec": round(precision_score(y_te, pred_te, zero_division=0), 3),
                "Test_Rec": round(recall_score(y_te, pred_te, zero_division=0), 3),
                "Test_F1": round(f1_score(y_te, pred_te, zero_division=0), 3),
                "CM": confusion_matrix(y_te, pred_te).tolist(),
            })

    return pd.DataFrame(rows).sort_values("Test_ROC_AUC", ascending=False).reset_index(drop=True)
