"""Configurable, rights-gated transaction adapter for local research fixtures.

No source-specific code is executed. Callers explicitly map columns through
validated configuration; this module never downloads or persists raw records.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResearchRights(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_name: str
    source_url: str
    terms_url: str | None = None
    dataset_specific_terms_verified: bool = False
    intended_use: Literal["noncommercial_research", "commercial_product_research", "unknown", "prohibited"] = "unknown"
    local_processing_permitted: bool = False
    commercial_use_permitted: bool = False
    redistribution_permitted: bool = False
    evidence_reference: str | None = None


def assert_research_processing_allowed(rights: ResearchRights) -> None:
    """Fail closed unless dataset-specific terms affirm this exact local use."""
    if not rights.dataset_specific_terms_verified or not rights.local_processing_permitted:
        raise PermissionError("Dataset-specific local processing permission is not verified.")
    if rights.intended_use in {"unknown", "prohibited"}:
        raise PermissionError("The intended use is not verified as permitted by dataset-specific terms.")
    if rights.intended_use == "commercial_product_research" and not rights.commercial_use_permitted:
        raise PermissionError("Commercial product research is not verified as permitted.")


def assess_transport_eligibility(*, frozen_model_available: bool, schema_mapping_verified: bool,
                                 target_compatible: bool, preprocessing_frozen: bool) -> dict:
    blockers = []
    for condition, reason in (
        (frozen_model_available, "no eligible frozen source model artifact is available"),
        (schema_mapping_verified, "independent source schema mapping is not verified"),
        (target_compatible, "target definition/cadence compatibility is not established"),
        (preprocessing_frozen, "source preprocessing compatibility is not established"),
    ):
        if not condition:
            blockers.append(reason)
    return {"status": "TRANSPORT_EVALUABLE" if not blockers else "TRANSPORT_NOT_EVALUABLE",
            "blockers": blockers, "customer_intervention_authorized": False}


class TransactionAdapterSpec(BaseModel):
    """Allowlisted source-to-canonical column mapping; no expressions or SQL."""
    model_config = ConfigDict(extra="forbid")
    entity_id_column: str
    transaction_id_column: str
    event_time_column: str
    event_time_kind: Literal["timestamp", "elapsed_days"] = "timestamp"
    event_day_origin: date | None = None
    event_day_scale: float = Field(default=1.0, gt=0, le=1)
    quantity_column: str
    transaction_value_column: str | None = None
    unit_price_column: str | None = None
    product_id_column: str | None = None
    cancellation_column: str | None = None
    cancellation_values: tuple[str, ...] = ("true", "1", "yes", "cancelled", "canceled")
    cancellation_prefix: str | None = None
    currency_code: str | None = None

    @model_validator(mode="after")
    def validate_mapping(self):
        if bool(self.transaction_value_column) == bool(self.unit_price_column):
            raise ValueError("Map exactly one of transaction_value_column or unit_price_column.")
        if not self.currency_code or not self.currency_code.strip():
            raise ValueError("currency_code must be explicit for transaction value/price mappings.")
        if self.event_time_kind == "elapsed_days" and self.event_day_origin is None:
            raise ValueError("elapsed_days mapping requires a documented event_day_origin.")
        if self.event_time_kind == "timestamp" and self.event_day_origin is not None:
            raise ValueError("event_day_origin applies only to elapsed_days mappings.")
        required = [self.entity_id_column, self.transaction_id_column, self.event_time_column, self.quantity_column]
        if len(set(required)) != len(required):
            raise ValueError("Entity, transaction, time, and quantity columns must be distinct.")
        return self


CANONICAL_COLUMNS = ["entity_id", "transaction_id", "event_timestamp", "product_id", "quantity",
                     "transaction_value", "currency_code", "is_cancellation", "is_return",
                     "has_valid_identity_time", "is_valid_purchase", "invalid_reason"]


def _required_columns(spec: TransactionAdapterSpec) -> list[str]:
    return [name for name in [spec.entity_id_column, spec.transaction_id_column, spec.event_time_column,
        spec.quantity_column, spec.transaction_value_column, spec.unit_price_column,
        spec.product_id_column, spec.cancellation_column] if name is not None]


def adapt_transactions(raw: pd.DataFrame, spec: TransactionAdapterSpec) -> pd.DataFrame:
    """Map source rows to a canonical transaction frame, retaining invalid rows with flags."""
    missing = sorted(set(_required_columns(spec)) - set(raw.columns))
    if missing:
        raise ValueError(f"Mapped source columns are missing: {missing}")
    out = pd.DataFrame(index=raw.index)
    out["entity_id"] = raw[spec.entity_id_column].astype("string").str.strip().replace("", pd.NA)
    out["transaction_id"] = raw[spec.transaction_id_column].astype("string").str.strip().replace("", pd.NA)
    if spec.event_time_kind == "timestamp":
        out["event_timestamp"] = pd.to_datetime(raw[spec.event_time_column], errors="coerce", format="mixed")
    else:
        elapsed = pd.to_numeric(raw[spec.event_time_column], errors="coerce")
        finite = elapsed.notna() & np.isfinite(elapsed)
        out["event_timestamp"] = pd.NaT
        origin = pd.Timestamp(spec.event_day_origin)
        out.loc[finite, "event_timestamp"] = origin + pd.to_timedelta(elapsed.loc[finite] * spec.event_day_scale, unit="D")
    out["quantity"] = pd.to_numeric(raw[spec.quantity_column], errors="coerce")
    if spec.transaction_value_column:
        out["transaction_value"] = pd.to_numeric(raw[spec.transaction_value_column], errors="coerce")
    else:
        unit_price = pd.to_numeric(raw[spec.unit_price_column], errors="coerce")
        out["transaction_value"] = out["quantity"] * unit_price
    out["product_id"] = raw[spec.product_id_column].astype("string").str.strip().replace("", pd.NA) if spec.product_id_column else pd.Series(pd.NA, index=raw.index, dtype="string")
    cancellation = pd.Series(False, index=raw.index)
    if spec.cancellation_column:
        values = raw[spec.cancellation_column].astype("string").str.strip().str.lower()
        allowed = {value.strip().lower() for value in spec.cancellation_values}
        cancellation |= values.isin(allowed).fillna(False)
    if spec.cancellation_prefix:
        cancellation |= out["transaction_id"].str.startswith(spec.cancellation_prefix, na=False)
    out["is_cancellation"] = cancellation.astype(bool)
    out["is_return"] = out["quantity"].lt(0) & ~out["is_cancellation"]
    out["currency_code"] = spec.currency_code
    out["has_valid_identity_time"] = out["entity_id"].notna() & out["transaction_id"].notna() & out["event_timestamp"].notna()
    out["is_valid_purchase"] = (out["has_valid_identity_time"] & ~out["is_cancellation"] &
                                out["quantity"].gt(0) & out["transaction_value"].gt(0))
    reasons = []
    for i in out.index:
        row_reasons = []
        if pd.isna(out.at[i, "entity_id"]): row_reasons.append("missing_entity_id")
        if pd.isna(out.at[i, "transaction_id"]): row_reasons.append("missing_transaction_id")
        if pd.isna(out.at[i, "event_timestamp"]): row_reasons.append("invalid_event_time")
        if pd.isna(out.at[i, "quantity"]): row_reasons.append("invalid_quantity")
        elif out.at[i, "quantity"] <= 0 and not out.at[i, "is_cancellation"]: row_reasons.append("nonpurchase_quantity")
        if spec.transaction_value_column or spec.unit_price_column:
            if pd.isna(out.at[i, "transaction_value"]): row_reasons.append("invalid_transaction_value")
            elif out.at[i, "transaction_value"] <= 0 and out.at[i, "quantity"] > 0: row_reasons.append("nonpositive_transaction_value")
        if out.at[i, "is_cancellation"]: row_reasons.append("cancellation")
        reasons.append(";".join(row_reasons))
    out["invalid_reason"] = reasons
    return out[CANONICAL_COLUMNS].reset_index(drop=True)


def profile_adapted_transactions(transactions: pd.DataFrame) -> dict:
    """Aggregate-only profile; never returns entity identifiers or source rows."""
    dates = transactions["event_timestamp"].dropna()
    return {
        "rows": int(len(transactions)),
        "valid_purchase_rows": int(transactions["is_valid_purchase"].sum()),
        "missing_entity_id_rows": int(transactions["entity_id"].isna().sum()),
        "missing_transaction_id_rows": int(transactions["transaction_id"].isna().sum()),
        "invalid_event_time_rows": int(transactions["event_timestamp"].isna().sum()),
        "invalid_quantity_rows": int(transactions["quantity"].isna().sum()),
        "invalid_transaction_value_rows": int(transactions["transaction_value"].isna().sum()),
        "nonpositive_transaction_value_rows": int(transactions["transaction_value"].le(0).sum()),
        "cancellation_rows": int(transactions["is_cancellation"].sum()),
        "return_rows": int(transactions["is_return"].sum()),
        "entity_transaction_pairs_repeated_across_lines": int(transactions.duplicated(["entity_id", "transaction_id"]).sum()),
        "unique_entities": int(transactions["entity_id"].nunique()),
        "coverage_start": dates.min().isoformat() if len(dates) else None,
        "coverage_end": dates.max().isoformat() if len(dates) else None,
        "customer_level_rows_in_profile": False,
    }


def build_adapter_cohorts(transactions: pd.DataFrame, *, observation_days: int = 180,
                          followup_days: int = 90, cutoff_dates: list[pd.Timestamp],
                          one_snapshot_per_entity: bool = True, minimum_orders: int = 2) -> pd.DataFrame:
    """Construct generic mature/unknown non-repeat cohorts using canonical transactions."""
    if observation_days <= 0 or followup_days <= 0 or minimum_orders < 1:
        raise ValueError("Window lengths and minimum_orders must be positive.")
    required = {"entity_id", "transaction_id", "event_timestamp", "product_id", "transaction_value", "is_valid_purchase"}
    if not required.issubset(transactions.columns):
        raise ValueError(f"Canonical transactions missing fields: {sorted(required-set(transactions.columns))}")
    purchases = transactions.loc[transactions["is_valid_purchase"]].copy()
    if purchases.empty:
        raise ValueError("No valid purchases available for cohort construction.")
    coverage_end = purchases["event_timestamp"].max()
    orders = purchases.groupby(["entity_id", "transaction_id"], as_index=False).agg(
        event_timestamp=("event_timestamp", "min"), transaction_value=("transaction_value", "sum"))
    seen: set[str] = set()
    result = []
    for cutoff in map(pd.Timestamp, cutoff_dates):
        start = cutoff - pd.Timedelta(days=observation_days)
        history = purchases.loc[purchases["event_timestamp"].ge(start) & purchases["event_timestamp"].lt(cutoff)]
        counts = history.groupby("entity_id")["transaction_id"].nunique()
        eligible = set(counts[counts >= minimum_orders].index.astype(str))
        selected_entities = eligible - seen if one_snapshot_per_entity else eligible
        seen.update(selected_entities if one_snapshot_per_entity else set())
        for entity in sorted(selected_entities):
            hist = history.loc[history["entity_id"].astype(str).eq(entity)]
            entity_orders = orders.loc[orders["entity_id"].astype(str).eq(entity) & orders["event_timestamp"].ge(start) & orders["event_timestamp"].lt(cutoff)].sort_values("event_timestamp")
            unique_order_dates = entity_orders["event_timestamp"].drop_duplicates().sort_values()
            gaps = unique_order_dates.diff().dt.total_seconds().div(86400).dropna()
            future = orders.loc[orders["entity_id"].astype(str).eq(entity) & orders["event_timestamp"].ge(cutoff) & orders["event_timestamp"].lt(cutoff + pd.Timedelta(days=followup_days))]
            matured = cutoff + pd.Timedelta(days=followup_days) <= coverage_end
            repeated = not future.empty
            values = hist["transaction_value"].dropna()
            order_count = int(entity_orders["transaction_id"].nunique())
            value_sum = float(values.sum()) if len(values) else None
            result.append({"entity_id":entity,"observation_cutoff":cutoff,"observation_start":start,
                "feature_max_event_time":hist["event_timestamp"].max(),"recency_days":(cutoff-hist["event_timestamp"].max()).total_seconds()/86400,
                "purchase_frequency":order_count,"monetary_value_180d":value_sum,
                "average_transaction_value":value_sum/order_count if value_sum is not None else None,
                "product_diversity":int(hist["product_id"].nunique()),
                "mean_purchase_gap_days":float(gaps.mean()) if len(gaps) else None,
                "label":(0 if repeated else 1) if matured else pd.NA,
                "label_status":"matured" if matured else "unknown_insufficient_followup"})
    if not result:
        raise ValueError("No eligible entity snapshots were constructed.")
    frame=pd.DataFrame(result)
    frame["label"]=pd.array(frame["label"],dtype="Int64")
    return frame.sort_values(["observation_cutoff","entity_id"]).reset_index(drop=True)
