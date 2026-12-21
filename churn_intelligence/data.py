"""File loading, rule evaluation, data checks, labels, and descriptive metrics."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import ClientConfig, Rule


def load_table(source: str | Path | Any) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if hasattr(source, "read") and hasattr(source, "name"):
        suffix = Path(source.name).suffix.lower()
        source.seek(0)
        if suffix == ".csv":
            return pd.read_csv(source)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(source)
        raise ValueError("Supported files are CSV and XLSX")
    path = Path(source)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Supported files are CSV and XLSX")


def map_columns(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """mapping maps canonical field names to source column names."""
    rename = {source: canonical for canonical, source in mapping.items() if source in df.columns}
    return df.rename(columns=rename).copy()


def _rule_mask(df: pd.DataFrame, rule: Rule) -> pd.Series:
    if rule.field not in df.columns:
        raise ValueError(f"Rule field is unavailable: {rule.field}")
    series = df[rule.field]
    op, value = rule.operator, rule.value
    return {
        "eq": lambda: series.eq(value), "ne": lambda: series.ne(value),
        "gt": lambda: series.gt(value), "gte": lambda: series.ge(value),
        "lt": lambda: series.lt(value), "lte": lambda: series.le(value),
        "in": lambda: series.isin(value), "not_in": lambda: ~series.isin(value),
        "is_missing": lambda: series.isna(), "contains": lambda: series.astype(str).str.contains(str(value), regex=False, na=False),
    }[op]().fillna(False)


def apply_rules(df: pd.DataFrame, rules: list[Rule]) -> pd.Series:
    if not rules:
        return pd.Series(True, index=df.index)
    mask = pd.Series(True, index=df.index)
    for rule in rules:
        mask &= _rule_mask(df, rule)
    return mask


def build_labels(df: pd.DataFrame, config: ClientConfig, as_of: str | pd.Timestamp | None = None) -> tuple[pd.DataFrame, str | None]:
    """Build historical labels only when the outcome horizon is explicitly observable."""
    out = df.copy()
    obs_col = config.event_date_column
    if obs_col not in out:
        return out, f"Observation date column '{obs_col}' is missing."
    out[obs_col] = pd.to_datetime(out[obs_col], errors="coerce", utc=True, format="mixed")
    cutoff = as_of or config.observation_date
    maturity_date = pd.Timestamp(cutoff, tz="UTC") if cutoff and pd.Timestamp(cutoff).tzinfo is None else (pd.Timestamp(cutoff).tz_convert("UTC") if cutoff else pd.to_datetime(out[obs_col], utc=True).max())
    try:
        eligible = apply_rules(out, config.eligibility_rules)
        excluded = apply_rules(out, config.exclusion_rules) if config.exclusion_rules else pd.Series(False, index=out.index)
    except ValueError as exc:
        return out, f"Configured eligibility or exclusion rule cannot be evaluated: {exc}"
    out["_eligible"] = eligible
    out["_excluded"] = excluded
    allowed = eligible & ~excluded
    definition = config.churn_definition
    if definition.kind == "explicit_historical_label":
        col = definition.label_column
        if not col or col not in out:
            return out, f"Explicit historical label column '{col}' is unavailable; descriptive analytics only."
        matured = out[obs_col] + pd.to_timedelta(config.prediction_horizon_days, unit="D") <= maturity_date
        positive = out[col].isin(definition.churn_values)
        negative = out[col].isin(definition.non_churn_values)
        valid = out[col].notna() & (positive | negative) & matured & allowed
        if not valid.any():
            return out, "No rows have both a known label and a matured outcome window."
        out["_label"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
        out.loc[valid & positive, "_label"] = 1
        out.loc[valid & negative, "_label"] = 0
    else:
        col = definition.outcome_date_column
        if not col or col not in out:
            return out, f"Churn event date column '{col}' is unavailable; descriptive analytics only."
        out[col] = pd.to_datetime(out[col], errors="coerce", utc=True, format="mixed")
        matured = out[obs_col] + pd.to_timedelta(config.prediction_horizon_days, unit="D") <= maturity_date
        valid = matured & allowed
        inside = out[col].notna() & out[col].ge(out[obs_col]) & out[col].le(out[obs_col] + pd.to_timedelta(config.prediction_horizon_days, unit="D"))
        out["_label"] = inside.astype("Int64")
        out.loc[~valid, "_label"] = pd.NA
    return out, None


def validate_data(df: pd.DataFrame, config: ClientConfig) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    def add(name: str, severity: str, affected: int, detail: str) -> None:
        checks.append({"check": name, "severity": severity, "affected_records": int(affected), "detail": detail})
    missing = [c for c in [config.entity_id_column, config.event_date_column] if c not in df]
    add("required_columns", "critical" if missing else "pass", len(df) if missing else 0, f"Missing: {missing}" if missing else "Required entity and observation date fields are present.")
    if config.entity_id_column in df:
        n = int(df[config.entity_id_column].isna().sum())
        add("missing_entity_ids", "critical" if n else "pass", n, "Entity identifiers must be present.")
    if config.event_date_column in df:
        dates = pd.to_datetime(df[config.event_date_column], errors="coerce", utc=True, format="mixed")
        n = int(dates.isna().sum())
        add("invalid_timestamps", "critical" if n else "pass", n, "Observation timestamps must parse.")
        if config.entity_id_column in df:
            ndup = int(df.assign(_date=dates).duplicated([config.entity_id_column, "_date"], keep=False).sum())
            add("duplicate_entity_observation", "critical" if ndup else "pass", ndup, "Duplicate entity and observation-date keys.")
        if config.churn_definition.kind == "event_within_horizon" and config.churn_definition.outcome_date_column in df:
            outcome_dates = pd.to_datetime(df[config.churn_definition.outcome_date_column], errors="coerce", utc=True, format="mixed")
            invalid_outcomes = int((df[config.churn_definition.outcome_date_column].notna() & outcome_dates.isna()).sum())
            add("invalid_outcome_timestamps", "critical" if invalid_outcomes else "pass", invalid_outcomes, "Nonblank churn event timestamps must parse.")
            inconsistent = int((outcome_dates.notna() & dates.notna() & outcome_dates.lt(dates)).sum())
            add("outcome_before_observation", "critical" if inconsistent else "pass", inconsistent, "A churn outcome cannot precede its observation snapshot.")
    for col in df.select_dtypes(include="number").columns:
        if any(part in col.lower() for part in ("value", "revenue", "premium", "amount")):
            n = int((df[col] < 0).fillna(False).sum())
            add(f"invalid_monetary_values:{col}", "warning" if n else "pass", n, "Negative values should be reviewed.")
    outcome = config.churn_definition.label_column if config.churn_definition.kind == "explicit_historical_label" else config.churn_definition.outcome_date_column
    if outcome and outcome not in df:
        add("outcome_history", "warning", len(df), f"Outcome field '{outcome}' unavailable; modeling will be descriptive only.")
    if config.churn_definition.kind == "explicit_historical_label" and config.churn_definition.label_column in df:
        label_values = df[config.churn_definition.label_column]
        allowed_states = config.churn_definition.churn_values + config.churn_definition.non_churn_values
        invalid_states = int((label_values.notna() & ~label_values.isin(allowed_states)).sum())
        add("inconsistent_churn_states", "critical" if invalid_states else "pass", invalid_states, "Nonblank label values must match the configured churn or non-churn allowlists.")
    if config.eligibility_rules or config.exclusion_rules:
        try:
            eligible = apply_rules(df, config.eligibility_rules)
            excluded = apply_rules(df, config.exclusion_rules) if config.exclusion_rules else pd.Series(False, index=df.index)
            excluded_count = int((~eligible | excluded).sum())
            add("eligibility_and_exclusions", "warning" if excluded_count else "pass", excluded_count, "Excluded records remain in the source view and are not labeled for model use.")
        except ValueError as exc:
            add("eligibility_and_exclusions", "critical", len(df), str(exc))
    for col in config.allowed_feature_columns:
        if col not in df:
            add(f"required_feature:{col}", "warning", len(df), "Configured feature is not present in the input.")
        elif float(df[col].isna().mean()) > config.warning_thresholds.maximum_missing_feature_fraction:
            pct = config.warning_thresholds.maximum_missing_feature_fraction * 100
            add(f"missing_values:{col}", "warning", int(df[col].isna().sum()), f"More than {pct:g}% of values are missing.")
    return {"total_records": len(df), "checks": checks, "critical_failures": sum(x["severity"] == "critical" for x in checks), "warnings": sum(x["severity"] == "warning" for x in checks), "status": "DATA QUALITY FAILED" if any(x["severity"] == "critical" for x in checks) else "PASS"}


def descriptive_metrics(df: pd.DataFrame, config: ClientConfig) -> dict[str, Any]:
    result: dict[str, Any] = {"records": int(len(df)), "entities": int(df[config.entity_id_column].nunique()) if config.entity_id_column in df else 0}
    if "_label" in df:
        labels = pd.to_numeric(df["_label"], errors="coerce").dropna()
        result.update({"labeled_snapshots": int(len(labels)), "churned_snapshots": int(labels.sum()), "observed_churn_rate": float(labels.mean()) if len(labels) else None})
    else:
        result.update({"labeled_snapshots": 0, "churned_snapshots": 0, "observed_churn_rate": None})
    return result
