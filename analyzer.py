from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

FEATURES = [
    "login_count",
    "failed_logins",
    "files_accessed",
    "bytes_downloaded_mb",
    "bytes_uploaded_mb",
    "session_minutes",
    "off_hours_actions",
    "privilege_events",
    "countries_count",
    "new_device",
]

REQUIRED_COLUMNS = [
    "timestamp",
    "user_id",
    "department",
    *FEATURES,
]

@dataclass
class AnalysisResult:
    summary: Dict[str, float]
    metrics: Dict[str, float] | None
    metrics_base: Dict[str, float] | None
    anomalies: pd.DataFrame
    scored: pd.DataFrame
    threshold: float

def validate_dataframe(df: pd.DataFrame) -> List[str]:
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    for c in FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out[c] = out.groupby("user_id")[c].transform(lambda s: s.fillna(s.median()))
        out[c] = out[c].fillna(out[c].median())
    out["department"] = out["department"].fillna("unknown").astype(str)
    return out

def _metric_table(y_true: pd.Series, y_pred: pd.Series, scores: pd.Series | None = None) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    out = {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "FPR": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "Accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "ROC_AUC": None,
        "PR_AUC": None,
    }
    if scores is not None:
        try:
            out["ROC_AUC"] = float(roc_auc_score(y_true, scores))
            out["PR_AUC"] = float(average_precision_score(y_true, scores))
        except Exception:
            pass
    return out

def score_dataset(df: pd.DataFrame, calibration_days: int = 14, initial_q: float = 0.92) -> Tuple[pd.DataFrame, float]:
    df = prepare_features(df)
    cutoff = df["timestamp"].min() + pd.Timedelta(days=calibration_days)
    calibration = df[df["timestamp"] < cutoff]
    stats = {}
    for c in FEATURES:
        med = calibration.groupby("user_id")[c].median()
        mad = calibration.groupby("user_id")[c].apply(lambda s: np.median(np.abs(s - np.median(s))) + 1e-3)
        stats[c] = (med, mad)

    score = pd.Series(0.0, index=df.index)
    weights = {
        "login_count": 0.5,
        "failed_logins": 1.25,
        "files_accessed": 0.75,
        "bytes_downloaded_mb": 1.15,
        "bytes_uploaded_mb": 0.9,
        "session_minutes": 0.4,
        "off_hours_actions": 1.35,
        "privilege_events": 1.25,
        "countries_count": 1.2,
        "new_device": 0.8,
    }

    for c in FEATURES:
        med, mad = stats[c]
        u_med = df["user_id"].map(med).fillna(df[c].median())
        u_mad = df["user_id"].map(mad).fillna(np.median(np.abs(df[c] - df[c].median())) + 1e-3)
        z = np.abs(df[c] - u_med) / (1.4826 * u_mad + 1e-3)
        z = z.clip(0, 10)
        df[f"z_{c}"] = z
        score += weights[c] * z

    median_download = df.groupby("user_id")["bytes_downloaded_mb"].transform("median")
    median_files = df.groupby("user_id")["files_accessed"].transform("median")
    score += 1.0 * ((df["off_hours_actions"] > 1) & (df["new_device"] == 1)).astype(int)
    score += 1.0 * ((df["bytes_downloaded_mb"] > median_download * 2) & (df["files_accessed"] > median_files * 1.6)).astype(int)

    iso = IsolationForest(n_estimators=120, contamination=0.08, random_state=42)
    iso.fit(calibration[FEATURES].astype(float))
    iso_score = -iso.decision_function(df[FEATURES].astype(float))
    iso_score = (iso_score - iso_score.min()) / (iso_score.max() - iso_score.min() + 1e-9)

    rs = (score - score.min()) / (score.max() - score.min() + 1e-9) * 0.72 + iso_score * 0.28
    df["risk_score"] = rs

    threshold = rs[df["timestamp"] < cutoff].quantile(initial_q)
    df["pred_base"] = (rs >= threshold).astype(int)

    strong = (
        (df["z_failed_logins"] > 2.5).astype(int)
        + (df["z_off_hours_actions"] > 2.5).astype(int)
        + (df["z_bytes_downloaded_mb"] > 2.7).astype(int)
        + (df["z_privilege_events"] > 2.5).astype(int)
        + (df["z_countries_count"] > 1.5).astype(int)
        + ((df["new_device"] == 1) & (df["z_login_count"] > 1.5)).astype(int)
    )
    df["strong_signals"] = strong

    dep_tau = df[df["timestamp"] < cutoff].groupby("department")["risk_score"].quantile(0.94).to_dict()
    dep_threshold = df["department"].map(dep_tau).fillna(threshold)

    df["is_anomaly"] = (
        ((df["risk_score"] >= dep_threshold) & (strong >= 2))
        | ((df["risk_score"] >= threshold) & (strong >= 1) & (df["risk_score"] >= dep_threshold * 0.98))
    ).astype(int)

    def assign_reason(row: pd.Series) -> str:
        reasons = []
        if row["z_off_hours_actions"] > 2.5:
            reasons.append("нетипичная активность вне рабочего времени")
        if row["z_failed_logins"] > 2.5:
            reasons.append("аномальное число ошибок входа")
        if row["z_bytes_downloaded_mb"] > 2.7:
            reasons.append("аномально большой объём скачивания")
        if row["z_privilege_events"] > 2.5:
            reasons.append("нетипичные привилегированные действия")
        if row["z_countries_count"] > 1.5:
            reasons.append("нетипичная география доступа")
        if row["new_device"] == 1:
            reasons.append("новое устройство")
        return "; ".join(reasons) if reasons else "комбинированное отклонение профиля"

    df["reason"] = df.apply(assign_reason, axis=1)
    return df, float(threshold)

def analyze_dataframe(df: pd.DataFrame) -> AnalysisResult:
    missing = validate_dataframe(df)
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {', '.join(missing)}")

    scored, threshold = score_dataset(df)
    anomalies = (
        scored[scored["is_anomaly"] == 1]
        .sort_values(["risk_score", "timestamp"], ascending=[False, True])
        .loc[:, ["timestamp", "user_id", "department", "risk_score", "reason"]]
        .head(200)
        .copy()
    )
    anomalies["risk_score"] = anomalies["risk_score"].round(4)

    summary = {
        "rows_total": int(len(scored)),
        "users_total": int(scored["user_id"].nunique()),
        "anomalies_total": int(scored["is_anomaly"].sum()),
        "anomaly_share": float(scored["is_anomaly"].mean()),
        "avg_score": float(scored["risk_score"].mean()),
        "threshold": float(threshold),
    }

    metrics = None
    metrics_base = None
    if "label" in scored.columns and scored["label"].notna().all():
        y = scored["label"].astype(int)
        metrics_base = _metric_table(y, scored["pred_base"], scored["risk_score"])
        metrics = _metric_table(y, scored["is_anomaly"], scored["risk_score"])

    return AnalysisResult(summary, metrics, metrics_base, anomalies, scored, threshold)
