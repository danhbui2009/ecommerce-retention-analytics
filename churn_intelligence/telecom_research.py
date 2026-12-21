"""Research-only workflow for UCI Iranian Churn (one-row customer snapshot)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


UCI_SOURCE_URL = "https://archive.ics.uci.edu/dataset/563/iranian+churn"
UCI_DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
DOI = "10.24432/C5JW3Z"
LICENSE = "CC BY 4.0"
ARCHIVE_SHA256 = "696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66"
CSV_SHA256 = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
EXPECTED_COLUMNS = [
    "Call  Failure", "Complains", "Subscription  Length", "Charge  Amount",
    "Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers",
    "Age Group", "Tariff Plan", "Status", "Age", "Customer Value", "Churn",
]
# Status is an end-state-like field and Customer Value has undocumented calculation timing.
# Age duplicates the age-band signal; the documented age band is retained instead.
FEATURE_COLUMNS = [
    "Call  Failure", "Complains", "Subscription  Length", "Charge  Amount",
    "Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers",
    "Age Group", "Tariff Plan",
]
LEAKAGE_EXCLUSIONS = {
    "Status": "current active/non-active state; timing relative to outcome is not documented",
    "Customer Value": "calculation definition and availability time are undocumented",
    "Age": "redundant with the documented ordinal Age Group field",
    "Churn": "target only",
}
PROTOCOL = {
    "evaluation": "stratified random entity-row holdout; not out-of-time",
    "test_fraction": 0.20,
    "random_seed": 563,
    "development_cv_folds": 5,
    "capacity_fraction": 0.10,
    "threshold": 0.50,
    "model": "StandardScaler + LogisticRegression(C=1, class_weight=None, max_iter=2000)",
    "baseline": "rank complaints first, then descending call failures; deterministic row-order tie break",
}


def load_telecom_csv(path: str | Path) -> pd.DataFrame:
    """Load an official downloaded CSV and enforce the documented 14-column contract."""
    frame = pd.read_csv(path)
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError("Iranian Churn CSV columns do not match the frozen UCI schema.")
    return frame


def validate_telecom(frame: pd.DataFrame) -> dict[str, Any]:
    missing = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing:
        return {"status": "DATA_QUALITY_FAILED", "missing_columns": missing,
                "rows": int(len(frame)), "training_allowed": False}
    numeric = frame[EXPECTED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    nonnumeric_count = int(numeric.isna().sum().sum() - frame[EXPECTED_COLUMNS].isna().sum().sum())
    null_cells = int(frame[EXPECTED_COLUMNS].isna().sum().sum())
    label_values = sorted(pd.to_numeric(frame["Churn"], errors="coerce").dropna().unique().tolist())
    invalid_label_rows = int((~pd.to_numeric(frame["Churn"], errors="coerce").isin([0, 1])).sum())
    nonfinite_cells = int((~np.isfinite(numeric.to_numpy(dtype=float))).sum())
    negatives = {c: int((numeric[c] < 0).sum()) for c in FEATURE_COLUMNS}
    duplicates = int(frame.duplicated().sum())
    failures = []
    if len(frame) == 0: failures.append("empty dataset")
    if nonnumeric_count: failures.append("nonnumeric cells in documented numeric schema")
    if null_cells: failures.append("missing source values")
    if invalid_label_rows or label_values != [0, 1]: failures.append("target must contain both binary values 0 and 1")
    if nonfinite_cells: failures.append("nonfinite values")
    if any(negatives.values()): failures.append("negative values in nonnegative feature fields")
    if (not numeric["Complains"].dropna().isin([0, 1]).all()
            or not numeric["Tariff Plan"].dropna().isin([1, 2]).all()
            or not numeric["Age Group"].dropna().between(1, 5).all()):
        failures.append("categorical code outside documented value range")
    return {
        "status": "DATA_QUALITY_FAILED" if failures else "DATA_QUALITY_PASSED_WITH_WARNINGS",
        "rows": int(len(frame)), "columns": int(len(frame.columns)), "missing_cells": null_cells,
        "nonnumeric_cells": nonnumeric_count, "nonfinite_cells": nonfinite_cells,
        "invalid_label_rows": invalid_label_rows, "label_values": label_values,
        "exact_duplicate_rows_after_first": duplicates,
        "duplicate_identity_auditable": False,
        "negative_feature_counts": negatives,
        "churn_count": int(pd.to_numeric(frame["Churn"], errors="coerce").eq(1).sum()),
        "retained_count": int(pd.to_numeric(frame["Churn"], errors="coerce").eq(0).sum()),
        "churn_prevalence": float(pd.to_numeric(frame["Churn"], errors="coerce").mean()),
        "warnings": ["Source has no customer identifier; unique entity identity cannot be independently checked.",
                     "300 exact duplicate feature rows are present; they are retained because source documents one row per customer but omits IDs.",
                     "No source timestamps exist; chronological and out-of-time validation are impossible."] if duplicates or len(frame) else [],
        "failures": failures, "training_allowed": not failures,
    }


def _pipeline() -> Pipeline:
    prep = ColumnTransformer([("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
    ]), FEATURE_COLUMNS)], remainder="drop")
    return Pipeline([("preprocess", prep),
                     ("model", LogisticRegression(C=1.0, max_iter=2000, random_state=563))])


def describe_telecom(frame: pd.DataFrame) -> dict[str, Any]:
    """Return aggregate-only, non-identifying feature and target summaries."""
    quality = validate_telecom(frame)
    if not quality["training_allowed"]:
        raise ValueError("Descriptive profile blocked: " + "; ".join(quality["failures"]))
    features = {}
    for name in FEATURE_COLUMNS:
        values = pd.to_numeric(frame[name], errors="coerce")
        features[name] = {"count": int(values.notna().sum()), "mean": float(values.mean()),
                          "median": float(values.median()), "p90": float(values.quantile(.90)),
                          "min": float(values.min()), "max": float(values.max())}
    groups = {}
    for column, label in [("Tariff Plan", "tariff_plan"), ("Complains", "complaint_flag")]:
        grouped = frame.groupby(column, dropna=False)["Churn"].agg(["size", "sum", "mean"])
        groups[label] = [{"group": str(index), "rows": int(row["size"]),
                          "churn_count": int(row["sum"]), "churn_prevalence": float(row["mean"])}
                         for index, row in grouped.iterrows()]
    return {"scope": "aggregate_only_no_customer_identifiers_or_rows", "rows": int(len(frame)),
            "churn_count": quality["churn_count"], "retained_count": quality["retained_count"],
            "churn_prevalence": quality["churn_prevalence"],
            "feature_distributions": features, "segment_summary": groups}


def holdout_metrics_table(result: dict[str, Any]) -> pd.DataFrame:
    """UI-safe scalar table; deliberately excludes nested metadata and row-level data."""
    rows = []
    for key, label in [("logistic_regression", "Logistic Regression"),
                       ("business_baseline", "Complaints / call-failure baseline")]:
        metric = result["holdout"][key]
        rows.append({"Approach": label, "Test rows": int(metric["population"]),
            "Churn count": int(metric["positive_count"]), "Prevalence": float(metric["prevalence"]),
            "ROC-AUC": metric["roc_auc"], "PR-AUC": metric["pr_auc"],
            "Precision@10%": metric["precision_at_k"], "Recall@10%": metric["recall_at_k"],
            "Lift@10%": metric["lift_at_k"], "Brier score": metric["brier_score"]})
    return pd.DataFrame(rows)


def _top_metrics(y: np.ndarray, score: np.ndarray, fraction: float) -> dict[str, Any]:
    n = len(y)
    k = max(1, int(np.ceil(n * fraction)))
    selected = np.argsort(-score, kind="stable")[:k]
    positives = int(np.asarray(y).sum())
    hit_count = int(np.asarray(y)[selected].sum())
    prevalence = float(np.mean(y))
    return {"population": n, "positive_count": positives, "prevalence": prevalence,
            "capacity_fraction": fraction, "capacity_count": k,
            "precision_at_k": hit_count / k,
            "recall_at_k": hit_count / positives if positives else None,
            "lift_at_k": (hit_count / k / prevalence) if prevalence else None}


def _metrics(y: np.ndarray, score: np.ndarray, *, probability: bool = True) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(score) >= PROTOCOL["threshold"]).astype(int)
    result = _top_metrics(y, score, float(PROTOCOL["capacity_fraction"]))
    result.update({"roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
                   "pr_auc": float(average_precision_score(y, score)) if y.sum() else None,
                   "precision_at_threshold": float(precision_score(y, pred, zero_division=0)) if probability else None,
                   "recall_at_threshold": float(recall_score(y, pred, zero_division=0)) if probability else None,
                   "brier_score": float(brier_score_loss(y, score)) if probability else None,
                   "calibration_note": ("Brier score is reported; reliability curves are descriptive and not evidence of calibrated deployment probabilities."
                       if probability else "Rank-only business heuristic has no probability output; calibration metrics are not applicable.")})
    if probability:
        bins = pd.qcut(pd.Series(score), q=min(10, len(np.unique(score))), duplicates="drop")
        calibration = pd.DataFrame({"bin": bins, "observed": y, "predicted": score}).groupby(
            "bin", observed=True).agg(count=("observed", "size"),
                mean_predicted_probability=("predicted", "mean"), observed_event_rate=("observed", "mean"))
        result["calibration_bins"] = [{"count": int(row.count),
            "mean_predicted_probability": float(row.mean_predicted_probability),
            "observed_event_rate": float(row.observed_event_rate)} for row in calibration.itertuples()]
    return result


def _bootstrap_uncertainty(y: np.ndarray, model_score: np.ndarray, baseline_score: np.ndarray,
                           draws: int = 500) -> dict[str, Any]:
    """Paired, class-stratified bootstrap intervals; descriptive only, not significance tests."""
    rng = np.random.default_rng(PROTOCOL["random_seed"])
    y = np.asarray(y, dtype=int)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(positive) or not len(negative):
        return {"method": "unavailable: holdout lacks both classes", "draws": 0}
    values: dict[str, list[float]] = {"lr_roc_auc": [], "baseline_roc_auc": [],
        "lr_pr_auc": [], "baseline_pr_auc": [], "delta_roc_auc": [], "delta_pr_auc": []}
    for _ in range(draws):
        idx = np.concatenate([rng.choice(positive, len(positive), replace=True),
                              rng.choice(negative, len(negative), replace=True)])
        by = y[idx]
        lr_auc, base_auc = roc_auc_score(by, model_score[idx]), roc_auc_score(by, baseline_score[idx])
        lr_pr, base_pr = average_precision_score(by, model_score[idx]), average_precision_score(by, baseline_score[idx])
        for name, val in [("lr_roc_auc", lr_auc), ("baseline_roc_auc", base_auc),
                          ("lr_pr_auc", lr_pr), ("baseline_pr_auc", base_pr),
                          ("delta_roc_auc", lr_auc-base_auc), ("delta_pr_auc", lr_pr-base_pr)]:
            values[name].append(float(val))
    return {"method": "paired class-stratified row bootstrap; descriptive percentile intervals, not significance tests",
        "draws": draws, "interval": "95% percentile", "metrics": {
            name: {"lower": float(np.quantile(vals, .025)), "upper": float(np.quantile(vals, .975))}
            for name, vals in values.items()}}


def run_telecom_research(frame: pd.DataFrame) -> dict[str, Any]:
    """Evaluate one frozen primary model and business baseline on the same holdout rows."""
    quality = validate_telecom(frame)
    if not quality["training_allowed"]:
        raise ValueError("Telecom model training blocked: " + "; ".join(quality["failures"]))
    X = frame[FEATURE_COLUMNS].copy()
    y = frame["Churn"].astype(int).to_numpy()
    row_id = np.arange(len(frame))
    train_rows, test_rows = train_test_split(row_id, test_size=PROTOCOL["test_fraction"],
        random_state=PROTOCOL["random_seed"], stratify=y)
    X_dev, X_test = X.iloc[train_rows], X.iloc[test_rows]
    y_dev, y_test = y[train_rows], y[test_rows]
    model = _pipeline()
    folds = StratifiedKFold(n_splits=PROTOCOL["development_cv_folds"], shuffle=True,
                            random_state=PROTOCOL["random_seed"])
    cv = cross_validate(model, X_dev, y_dev, cv=folds,
                        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision",
                                 "brier_neg": "neg_brier_score"}, return_train_score=False)
    model.fit(X_dev, y_dev)
    model_scores = model.predict_proba(X_test)[:, 1]
    # Business rule is frozen and transparent; it uses only fields documented available in the 9-month aggregate.
    baseline_score = (frame.iloc[test_rows]["Complains"].to_numpy(dtype=float) *
                      (float(frame["Call  Failure"].max()) + 1) +
                      frame.iloc[test_rows]["Call  Failure"].to_numpy(dtype=float))
    baseline = _metrics(y_test, baseline_score, probability=False)
    lr = _metrics(y_test, model_scores)
    uncertainty = _bootstrap_uncertainty(y_test, model_scores, baseline_score)
    dev_prevalence = float(y_dev.mean())
    decision = "INSUFFICIENT_EVIDENCE"
    decision_reasons = ["Single anonymized snapshot supports only a stratified holdout, not temporal generalization.",
                        "Source omits customer identifiers, so true entity uniqueness cannot be checked.",
                        "No external telecom validation or intervention evidence is available."]
    if lr["roc_auc"] > baseline["roc_auc"] and lr["precision_at_k"] >= baseline["precision_at_k"]:
        decision_reasons.append("Logistic Regression did not establish a confirmatory advantage; holdout is one exploratory comparison.")
    elif baseline["roc_auc"] >= lr["roc_auc"] or baseline["precision_at_k"] >= lr["precision_at_k"]:
        decision = "BASELINE_PREFERRED"
        decision_reasons.append("The simple business rule is at least as strong on a holdout decision metric; use it as research comparator only.")
    cv_summary = {}
    for metric, key in [("roc_auc", "test_roc_auc"), ("pr_auc", "test_pr_auc"), ("brier_score", "test_brier_neg")]:
        values = -cv[key] if key == "test_brier_neg" else cv[key]
        cv_summary[metric] = {"fold_mean": float(np.mean(values)), "fold_std": float(np.std(values, ddof=1)),
                              "fold_values": [float(v) for v in values]}
    return {
        "dataset": "Iranian Churn (UCI dataset 563)", "classification": "REAL_PUBLIC_RESEARCH",
        "source_provenance": {"provider": "UCI Machine Learning Repository", "source_url": UCI_SOURCE_URL,
            "official_download_url": UCI_DOWNLOAD_URL, "license": LICENSE, "doi": DOI,
            "archive_sha256": ARCHIVE_SHA256, "archive_bytes": 41943,
            "extracted_filename": "Customer Churn.csv", "extracted_csv_sha256": CSV_SHA256,
            "acquisition_date": "2026-11-20"},
        "license": LICENSE, "doi": DOI, "target": "UCI churn label measured at month 12; not a contractual or current client churn label.",
        "feature_window": "UCI describes aggregated features from months 1-9; a three-month planning gap is designated.",
        "validation_method": "stratified entity-row holdout; NOT out-of-time; source row is the documented one-customer unit, but no ID is provided for identity audit.",
        "protocol": PROTOCOL, "feature_columns": FEATURE_COLUMNS, "excluded_columns": LEAKAGE_EXCLUSIONS,
        "quality": quality, "descriptive": describe_telecom(frame),
        "split": {"development_rows": int(len(train_rows)), "test_rows": int(len(test_rows)),
           "development_positive": int(y_dev.sum()), "test_positive": int(y_test.sum()),
           "development_prevalence": dev_prevalence, "test_prevalence": float(y_test.mean()),
           "development_source_row_ids_sha256": __import__("hashlib").sha256(np.sort(train_rows).tobytes()).hexdigest(),
           "test_source_row_ids_sha256": __import__("hashlib").sha256(np.sort(test_rows).tobytes()).hexdigest(),
           "row_ids_disjoint": not bool(set(train_rows).intersection(test_rows))},
        "development_cv": cv_summary,
        "holdout": {"logistic_regression": lr, "business_baseline": baseline,
            "uncertainty": uncertainty,
            "baseline_definition": PROTOCOL["baseline"],
            "metrics_are_aggregate_only": True,
            "model_minus_baseline": {"roc_auc": lr["roc_auc"] - baseline["roc_auc"],
             "pr_auc": lr["pr_auc"] - baseline["pr_auc"],
             "precision_at_k": lr["precision_at_k"] - baseline["precision_at_k"],
             "brier_score": None}},
        "decision": decision, "decision_reasons": decision_reasons,
        "approval_state": "RESEARCH_ONLY_NOT_APPROVED_FOR_CUSTOMER_INTERVENTION",
        "customer_level_scores_exported": False,
    }


def compare_business_scenarios(result: dict[str, Any], *, capacity_fraction: float = 0.10,
                               contact_cost: float = 3.0, contribution_margin: float = 50.0,
                               assumed_effect: float = 0.10) -> dict[str, Any]:
    """Paired retrospective scenarios; treatment effect and economics are explicit assumptions."""
    for name, value in [("capacity_fraction", capacity_fraction), ("contact_cost", contact_cost),
                        ("contribution_margin", contribution_margin), ("assumed_effect", assumed_effect)]:
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 < capacity_fraction <= 1 or contact_cost < 0 or contribution_margin < 0 or not 0 <= assumed_effect <= 1:
        raise ValueError("Scenario inputs are outside allowed ranges")
    holdout = result["holdout"]
    model = holdout["logistic_regression"]
    baseline = holdout["business_baseline"]
    population = model["population"]
    contacts = min(population, int(np.ceil(population * capacity_fraction)))
    if contacts != baseline["capacity_count"] and capacity_fraction != model["capacity_fraction"]:
        # Metric concentration is only available for the frozen 10% capacity. Refuse silently mismatched use.
        raise ValueError("Re-evaluate the ranking metrics for the requested contact capacity before calculating scenarios")
    if contacts != model["capacity_count"]:
        raise ValueError("Scenario contact count must match the evaluated holdout capacity")
    scenarios = {}
    for name, metrics in [("logistic_regression", model), ("business_baseline", baseline)]:
        expected_proxy_events = contacts * metrics["precision_at_k"]
        expected_incremental_saves = expected_proxy_events * assumed_effect
        costs = contacts * contact_cost
        benefit = expected_incremental_saves * contribution_margin
        scenarios[name] = {
            "evaluated_holdout_contacts": contacts,
            "observed_holdout_proxy_events_among_selected": expected_proxy_events,
            "assumed_treatment_effect": assumed_effect,
            "expected_incremental_retained_customers_assumption": expected_incremental_saves,
            "assumed_incremental_contribution_margin_per_retained": contribution_margin,
            "assumed_contact_cost": contact_cost,
            "campaign_cost_assumption": costs,
            "expected_net_benefit_assumption": benefit - costs,
            "break_even_treatment_effect": (costs / (expected_proxy_events * contribution_margin)
                                             if expected_proxy_events and contribution_margin else None),
        }
    return {"status": "ILLUSTRATIVE_ASSUMPTION_ONLY", "observed": {
            "evaluated_population": population, "equal_capacity_contacts": contacts,
            "model_holdout_precision_at_k": model["precision_at_k"],
            "baseline_holdout_precision_at_k": baseline["precision_at_k"]},
        "assumptions": {"capacity_fraction": capacity_fraction, "contact_cost": contact_cost,
            "contribution_margin": contribution_margin, "hypothetical_treatment_effect": assumed_effect},
        "scenarios": scenarios,
        "interpretation": "Predictive concentration is not causal treatment effect. Financial outputs are hypothetical arithmetic, not realized ROI or verified saved customers."}


def write_aggregate_outputs(result: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Write only aggregate JSON/Markdown (never customer-level scores or rows)."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "telecom_metrics.json"
    md_path = root / "TELECOM_MODEL_VALIDATION.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    (root / "telecom_data_quality.json").write_text(
        json.dumps(result["quality"], indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    (root / "telecom_descriptive_summary.json").write_text(
        json.dumps(result["descriptive"], indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    lr, base = result["holdout"]["logistic_regression"], result["holdout"]["business_baseline"]
    md_path.write_text("\n".join([
        "# UCI Iranian Churn — Telecom Snapshot Research", "",
        "**REAL_PUBLIC_RESEARCH · research only · no customer targeting authorized.**", "",
        f"Decision: **{result['decision']}**", "",
        f"Dataset: {result['quality']['rows']:,} source rows; churn {result['quality']['churn_count']:,}, retained {result['quality']['retained_count']:,}; prevalence {result['quality']['churn_prevalence']:.3%}.",
        f"Quality: {result['quality']['missing_cells']} missing cells; {result['quality']['exact_duplicate_rows_after_first']} exact duplicate feature rows. Source IDs are omitted; entity identity cannot be independently audited.",
        f"Development: {result['split']['development_rows']:,} rows / {result['split']['development_positive']:,} churn. Test: {result['split']['test_rows']:,} rows / {result['split']['test_positive']:,} churn.",
        "Evaluation is a stratified row/entity holdout, not out-of-time. Development-only 5-fold CV summary and paired bootstrap uncertainty are available in `telecom_metrics.json`.",
        "Status and Customer Value are excluded due target-timing/calculation uncertainty. Age is omitted as redundant with Age Group.", "",
        "| Holdout metric | Logistic Regression | Complaints / call-failure rule |", "|---|---:|---:|",
        f"| ROC-AUC | {lr['roc_auc']:.4f} | {base['roc_auc']:.4f} |",
        f"| PR-AUC | {lr['pr_auc']:.4f} | {base['pr_auc']:.4f} |",
        f"| Precision@10% | {lr['precision_at_k']:.4f} | {base['precision_at_k']:.4f} |",
        f"| Recall@10% | {lr['recall_at_k']:.4f} | {base['recall_at_k']:.4f} |",
        f"| Lift@10% | {lr['lift_at_k']:.4f} | {base['lift_at_k']:.4f} |",
        f"| Brier score | {lr['brier_score']:.4f} | N/A (rank only) |", "",
        f"Exploratory 5-fold development CV ROC-AUC: {result['development_cv']['roc_auc']['fold_mean']:.4f} (SD {result['development_cv']['roc_auc']['fold_std']:.4f}); PR-AUC: {result['development_cv']['pr_auc']['fold_mean']:.4f} (SD {result['development_cv']['pr_auc']['fold_std']:.4f}).",
        f"Paired class-stratified bootstrap 95% descriptive CI for ROC-AUC delta: {result['holdout']['uncertainty']['metrics']['delta_roc_auc']['lower']:.4f} to {result['holdout']['uncertainty']['metrics']['delta_roc_auc']['upper']:.4f}; this is not a significance test.",
        "The holdout is a single exploratory benchmark. There is no independent external or chronological validation. Risk ranking is not causal treatment effect; scenario analysis requires human-supplied assumptions.",
        "Source: Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. CC BY 4.0. https://doi.org/10.24432/C5JW3Z",
    ]) + "\n", encoding="utf-8")
    scenario = compare_business_scenarios(result)
    (root / "telecom_business_scenarios.json").write_text(
        json.dumps(scenario, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    (root / "TELECOM_BUSINESS_SCENARIOS.md").write_text("\n".join([
        "# Telecom business scenarios", "",
        "**Illustrative only. The intervention effect, contact cost, and contribution margin are explicit hypothetical inputs.**", "",
        f"Observed holdout universe: {scenario['observed']['evaluated_population']}; equal 10% capacity: {scenario['observed']['equal_capacity_contacts']}.",
        "| Approach | Observed proxy events among selected | Assumed incremental retained | Campaign cost assumption | Expected net benefit assumption | Break-even effect |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {name} | {entry['observed_holdout_proxy_events_among_selected']:.2f} | {entry['expected_incremental_retained_customers_assumption']:.2f} | {entry['campaign_cost_assumption']:.2f} | {entry['expected_net_benefit_assumption']:.2f} | {entry['break_even_treatment_effect']:.3%} |" for name, entry in scenario["scenarios"].items()], "",
        scenario["interpretation"], "No realized ROI or customer outreach is represented.",
        "Source: Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. CC BY 4.0. https://doi.org/10.24432/C5JW3Z",
    ]) + "\n", encoding="utf-8")
    return json_path, md_path
