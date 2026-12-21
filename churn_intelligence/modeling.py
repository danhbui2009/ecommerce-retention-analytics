"""Conservative temporal model training, evaluation, approval, and local scoring."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ModelQualityGates
from .security import EncryptedWorkspace


LEAKAGE_TOKENS = ("churn", "cancel", "outcome", "label", "future", "termination", "closed_after")


@dataclass
class TrainingResult:
    approved: bool
    status: str
    reasons: list[str]
    metrics: dict[str, Any]
    model: Pipeline | None
    feature_columns: list[str]
    model_version: str = "lr-0.1.0"
    technical_gate_passed: bool = False
    approval_state: str = "MODEL_NOT_APPROVED"
    client_id: str = ""


def temporal_split(df: pd.DataFrame, date_col: str, entity_col: str) -> tuple[pd.Index, pd.Index, pd.Index]:
    dates = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError("Invalid observation dates block temporal evaluation")
    # Hold out entities completely: each entity is assigned by its first snapshot date.
    work = pd.DataFrame({"entity": df[entity_col].astype(str), "date": dates}, index=df.index)
    entity_dates = work.groupby("entity")["date"].min().sort_values(kind="stable")
    n = len(entity_dates)
    a, b = max(1, int(n * .6)), max(2, int(n * .8))
    if n < 10 or a >= b or b >= n:
        raise ValueError("Insufficient unique entities for train/validation/test temporal split")
    train_entities = set(entity_dates.iloc[:a].index)
    valid_entities = set(entity_dates.iloc[a:b].index)
    test_entities = set(entity_dates.iloc[b:].index)
    return (work.index[work.entity.isin(train_entities)], work.index[work.entity.isin(valid_entities)], work.index[work.entity.isin(test_entities)])


def _pipeline(X: pd.DataFrame) -> Pipeline:
    numeric = list(X.select_dtypes(include=["number", "bool"]).columns)
    categorical = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ], remainder="drop")
    return Pipeline([("preprocess", prep), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=41))])


def train_and_evaluate(df: pd.DataFrame, features: list[str], label_col: str = "_label", date_col: str = "observation_date", entity_col: str = "customer_id", capacity_fraction: float = .20, gates: ModelQualityGates | None = None, *, dataset_classification: str = "synthetic_demo", data_authorized: bool = False, client_id: str = "") -> TrainingResult:
    gates = gates or ModelQualityGates()
    if dataset_classification == "personal_sensitive":
        raise PermissionError("Personal or sensitive data cannot be used by this local MVP.")
    if dataset_classification == "deidentified_client" and not data_authorized:
        raise PermissionError("Client data processing requires current documented owner authorization.")
    if dataset_classification not in {"synthetic_demo", "deidentified_client"}:
        raise PermissionError("Unknown dataset classification; training fails closed.")
    reasons: list[str] = []
    absent = [c for c in features if c not in df.columns]
    leakage = [c for c in features if any(token in c.lower() for token in LEAKAGE_TOKENS)]
    if absent: reasons.append(f"Unavailable required features: {absent}")
    if leakage: reasons.append(f"Leakage candidate features blocked: {leakage}")
    if label_col not in df: reasons.append(f"Historical target '{label_col}' is unavailable")
    if entity_col not in df or date_col not in df: reasons.append("Entity or observation date is unavailable")
    if reasons:
        return TrainingResult(False, "NOT APPROVED", reasons, {}, None, [])
    work = df.dropna(subset=[label_col]).copy()
    work[label_col] = pd.to_numeric(work[label_col], errors="coerce")
    work = work[work[label_col].isin([0, 1])]
    if work[entity_col].duplicated().any():
        # Multiple snapshots per entity are not silently treated as independent labels.
        reasons.append("Repeated entity snapshots found. This MVP requires one matured snapshot per entity for approval.")
        return TrainingResult(False, "NOT APPROVED", reasons, {"labeled_rows": len(work), "unique_entities": int(work[entity_col].nunique())}, None, [])
    y = work[label_col].astype(int)
    if len(work) < gates.minimum_matured_rows: reasons.append(f"Only {len(work)} matured labeled rows; at least {gates.minimum_matured_rows} are required.")
    counts = y.value_counts()
    if counts.get(1, 0) < gates.minimum_per_class or counts.get(0, 0) < gates.minimum_per_class: reasons.append(f"At least {gates.minimum_per_class} positive and negative outcomes are required.")
    if reasons:
        return TrainingResult(False, "NOT APPROVED", reasons, {"labeled_rows": len(work), "positive_count": int(counts.get(1,0)), "negative_count": int(counts.get(0,0))}, None, [])
    train_idx, valid_idx, test_idx = temporal_split(work, date_col, entity_col)
    X = work[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X_train, X_valid, X_test = X.loc[train_idx], X.loc[valid_idx], X.loc[test_idx]
    y_train, y_valid, y_test = y.loc[train_idx], y.loc[valid_idx], y.loc[test_idx]
    if y_train.nunique() < 2 or y_valid.nunique() < 2 or y_test.nunique() < 2:
        return TrainingResult(False, "NOT APPROVED", ["Each temporal split must contain both outcome classes."], {}, None, features)
    pipe = _pipeline(X_train)
    pipe.fit(X_train, y_train)
    pred = pipe.predict_proba(X_test)[:, 1]
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    base_pred = baseline.predict_proba(X_test)[:, 1]
    threshold = .5
    binary = (pred >= threshold).astype(int)
    k = max(1, int(len(test_idx) * capacity_fraction))
    top = np.argsort(-pred)[:k]
    precision_k = float(y_test.iloc[top].mean())
    prevalence = float(y_test.mean())
    metrics: dict[str, Any] = {
        "labeled_rows": int(len(work)), "positive_count": int(y.sum()), "negative_count": int(len(y)-y.sum()), "prevalence": float(y.mean()),
        "train_rows": len(train_idx), "validation_rows": len(valid_idx), "test_rows": len(test_idx),
        "roc_auc": float(roc_auc_score(y_test, pred)), "pr_auc": float(average_precision_score(y_test, pred)),
        "precision": float(precision_score(y_test, binary, zero_division=0)), "recall": float(recall_score(y_test, binary, zero_division=0)),
        "precision_at_k": precision_k, "lift_at_k": precision_k / prevalence if prevalence else None,
        "brier_score": float(brier_score_loss(y_test, pred)), "threshold": threshold,
        "confusion_matrix": confusion_matrix(y_test, binary, labels=[0,1]).tolist(),
        "baseline_roc_auc": float(roc_auc_score(y_test, base_pred)), "baseline_pr_auc": float(average_precision_score(y_test, base_pred)),
        "capacity_fraction": capacity_fraction, "capacity_count": k,
    }
    if metrics["roc_auc"] < gates.minimum_roc_auc: reasons.append(f"Test ROC-AUC is below configured gate {gates.minimum_roc_auc:.2f}.")
    if gates.require_pr_auc_above_prevalence and metrics["pr_auc"] <= prevalence: reasons.append("Test PR-AUC does not exceed test prevalence.")
    if metrics["lift_at_k"] is None or metrics["lift_at_k"] <= gates.minimum_lift_at_k: reasons.append(f"Precision@K lift does not exceed configured gate {gates.minimum_lift_at_k:.2f}.")
    if metrics["brier_score"] > gates.maximum_brier_score: reasons.append(f"Brier score exceeds configured gate {gates.maximum_brier_score:.2f}.")
    technical_passed = not reasons
    synthetic_approval = technical_passed and dataset_classification == "synthetic_demo"
    status = "MODEL APPROVED FOR LOCAL DEMO" if synthetic_approval else ("PILOT REVIEW REQUIRED" if technical_passed else "NOT APPROVED")
    approval_state = "LOCAL_DEMO_APPROVED" if synthetic_approval else "MODEL_NOT_APPROVED"
    return TrainingResult(synthetic_approval, status, reasons, metrics, pipe, features, technical_gate_passed=technical_passed, approval_state=approval_state, client_id=client_id)


def score_customers(result: TrainingResult, df: pd.DataFrame, config_version: str, horizon: int, entity_col: str = "customer_id", value_col: str | None = None, expected_client_id: str | None = None) -> pd.DataFrame:
    if not result.approved or result.model is None:
        raise ValueError("Risk scoring is blocked because the model is not approved")
    if result.approval_state not in {"LOCAL_DEMO_APPROVED", "PILOT_APPROVED_BY_OWNER"}:
        raise ValueError("The model approval state does not authorize scoring.")
    if expected_client_id and result.client_id != expected_client_id:
        raise PermissionError("Model is bound to a different client workspace.")
    scores = result.model.predict_proba(df[result.feature_columns])[:, 1]
    out = pd.DataFrame({"customer_id": df[entity_col].astype(str), "observation_date": df["observation_date"], "prediction_horizon": horizon, "predicted_risk": scores, "risk_segment": pd.cut(scores, [-.001, .3, .6, 1.001], labels=["Low", "Medium", "High"]).astype(str), "business_value": pd.to_numeric(df[value_col], errors="coerce") if value_col and value_col in df else np.nan, "model_version": result.model_version, "configuration_version": config_version})
    out["risk_priority"] = out["predicted_risk"] * out["business_value"].fillna(1)
    out = out.sort_values("risk_priority", ascending=False, kind="stable")
    return out


def save_model(result: TrainingResult, path: str | Path, metadata: dict[str, Any], secure_store: EncryptedWorkspace | None = None) -> Path:
    if not result.approved or result.model is None:
        raise ValueError("Only approved models can be persisted")
    if result.client_id and metadata.get("client_id") != result.client_id:
        raise PermissionError("Model metadata must match the model's bound client workspace.")
    if metadata.get("configuration_version") is None:
        raise ValueError("Model metadata must include its configuration version.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Local artifacts are trusted only if generated by this application; never load user-supplied joblib files.
    buffer = BytesIO()
    joblib.dump({"model": result.model, "metadata": metadata, "model_version": result.model_version}, buffer)
    if secure_store:
        return secure_store.write_bytes(target, buffer.getvalue())
    target.write_bytes(buffer.getvalue())
    return target


def load_model(path: str | Path, *, secure_store: EncryptedWorkspace, expected_config_version: str, expected_client_id: str) -> dict[str, Any]:
    """Load only Fernet-authenticated artifacts made by this application."""
    payload = secure_store.read_bytes(path)
    try:
        artifact = joblib.load(BytesIO(payload))
    except Exception as exc:
        raise ValueError("Authenticated model artifact could not be decoded.") from exc
    if not isinstance(artifact, dict) or not isinstance(artifact.get("model"), Pipeline):
        raise ValueError("Model artifact has an unsupported format.")
    if artifact.get("model_version") != "lr-0.1.0":
        raise ValueError("Model version is incompatible with this application.")
    metadata = artifact.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("configuration_version") != expected_config_version:
        raise ValueError("Model and active configuration versions do not match.")
    if not isinstance(metadata.get("client_id"), str):
        raise ValueError("Model artifact has no client binding.")
    if metadata.get("client_id") != expected_client_id:
        raise PermissionError("Model artifact belongs to a different client workspace.")
    return artifact
