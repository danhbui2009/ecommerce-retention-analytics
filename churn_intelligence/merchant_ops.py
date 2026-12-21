"""Transparent, order-level operational analytics for one locally hosted merchant."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .security import EncryptedWorkspace


class MerchantAuthorization(BaseModel):
    """Operator attestation recorded before merchant data is accepted."""
    model_config = ConfigDict(extra="forbid")
    client_id: str
    owner_name: str = Field(min_length=2, max_length=120)
    authorization_reference: str = Field(min_length=3, max_length=200)
    authorized_use: str = Field(min_length=8, max_length=500)
    permission_confirmed: bool
    pseudonymous_ids_confirmed: bool
    no_direct_identifiers_confirmed: bool
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime

    @field_validator("client_id")
    @classmethod
    def validate_workspace_id(cls, value: str) -> str:
        from .workspace import validate_client_id
        return validate_client_id(value)

    @field_validator("created_at", "expires_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Authorization timestamps must include a timezone.")
        return value.astimezone(timezone.utc)

    def assert_current(self, client_id: str) -> None:
        if self.client_id != client_id:
            raise PermissionError("Authorization is bound to a different merchant workspace.")
        if self.expires_at <= datetime.now(timezone.utc):
            raise PermissionError("Merchant data-use authorization has expired.")
        if not (self.permission_confirmed and self.pseudonymous_ids_confirmed and self.no_direct_identifiers_confirmed):
            raise PermissionError("Authorization, pseudonymization, and no-direct-identifiers confirmations are required.")


def new_merchant_authorization(*, client_id: str, owner_name: str, reference: str, use: str, permission: bool, pseudonymous: bool, no_identifiers: bool, validity_days: int = 90) -> MerchantAuthorization:
    if not 1 <= validity_days <= 365:
        raise ValueError("Authorization validity must be 1-365 days.")
    return MerchantAuthorization(client_id=client_id, owner_name=owner_name.strip(), authorization_reference=reference.strip(), authorized_use=use.strip(), permission_confirmed=permission, pseudonymous_ids_confirmed=pseudonymous, no_direct_identifiers_confirmed=no_identifiers, expires_at=datetime.now(timezone.utc) + timedelta(days=validity_days))


def save_merchant_authorization(workspace_root: str | Path, store: EncryptedWorkspace, record: MerchantAuthorization) -> Path:
    target = Path(workspace_root) / "merchant" / "authorization.json"
    return store.write_bytes(target, record.model_dump_json(indent=2).encode())


def load_merchant_authorization(workspace_root: str | Path, store: EncryptedWorkspace) -> MerchantAuthorization | None:
    target = Path(workspace_root) / "merchant" / "authorization.json"
    if not Path(str(target) + ".cipenc").exists():
        return None
    return MerchantAuthorization.model_validate_json(store.read_bytes(target))


def customer_export_authorized(record: MerchantAuthorization | None, *, client_id: str, export_intent: bool, operator_confirmed: bool) -> bool:
    """Require current client-bound permission and both explicit export confirmations."""
    if record is None or not export_intent or not operator_confirmed:
        return False
    try:
        record.assert_current(client_id)
    except PermissionError:
        return False
    return True


REQUIRED_FIELDS = ("customer_id", "order_id", "order_timestamp", "order_status", "order_amount")
OPTIONAL_FIELDS = ("product_id", "product_category", "refund_amount", "currency", "customer_segment")
SENSITIVE_HEADER = re.compile(r"(^|[^a-z])(name|email|e-mail|phone|mobile|address|postcode|postal|street)([^a-z]|$)", re.I)
PURCHASE_STATUSES = {"paid", "complete", "completed", "shipped", "delivered", "fulfilled", "successful", "success"}
CANCEL_STATUSES = {"cancelled", "canceled", "void", "voided"}
REFUND_STATUSES = {"refunded", "returned", "return", "partially_refunded", "partial_refund"}


def load_merchant_file(source: Any) -> pd.DataFrame:
    """Read CSV with common encoding fallback or XLSX; never execute workbook content."""
    name = getattr(source, "name", str(source))
    suffix = Path(name).suffix.lower()
    if hasattr(source, "seek"):
        source.seek(0)
    payload = source.getvalue() if hasattr(source, "getvalue") else None
    if payload is None and hasattr(source, "read"):
        payload = source.read()
    if payload is None:
        payload = Path(source).read_bytes()
    if len(payload) > 25 * 1024 * 1024:
        raise ValueError("Import exceeds the 25 MiB limit.")
    if suffix == ".csv":
        last_error: Exception | None = None
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                frame = pd.read_csv(io.BytesIO(payload), encoding=encoding, on_bad_lines="error", dtype=str)
                if len(frame) > 500_000:
                    raise ValueError("CSV exceeds the 500,000-row safety limit.")
                return frame
            except (UnicodeDecodeError, pd.errors.ParserError) as exc:
                last_error = exc
        raise ValueError(f"CSV could not be parsed safely: {last_error}")
    if suffix == ".xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members = archive.infolist()
                if sum(member.file_size for member in members) > 250 * 1024 * 1024:
                    raise ValueError("Expanded XLSX workbook exceeds the 250 MiB safety limit.")
                if any(member.filename.lower().startswith("xl/externallinks/") or member.filename.lower().endswith("vbaproject.bin") for member in members):
                    raise ValueError("XLSX files with external links or embedded macros are not accepted.")
                if any(member.compress_size == 0 and member.file_size > 1024 or member.compress_size and member.file_size / member.compress_size > 200 for member in members):
                    raise ValueError("XLSX compression ratio exceeds the safety limit.")
            frame = pd.read_excel(io.BytesIO(payload), engine="openpyxl", dtype=str)
            if len(frame) > 500_000:
                raise ValueError("XLSX exceeds the 500,000-row safety limit.")
            return frame
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("XLSX workbook could not be parsed safely.") from exc
    raise ValueError("Only CSV and XLSX files are supported.")


def field_mapping(raw: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Map canonical names to source headers, rejecting PII-shaped source headers."""
    sensitive = [str(c) for c in raw.columns if SENSITIVE_HEADER.search(str(c).strip().lower())]
    if sensitive:
        raise PermissionError("Sensitive-looking source columns are not accepted; remove names, email, phone, and address fields before import.")
    missing = [name for name in REQUIRED_FIELDS if mapping.get(name) not in raw.columns]
    if missing:
        raise ValueError(f"Missing mapped required fields: {missing}")
    sources = [mapping[name] for name in REQUIRED_FIELDS]
    if len(sources) != len(set(sources)):
        raise ValueError("Each required field must map to a different source column.")
    result = pd.DataFrame(index=raw.index)
    for name in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS):
        source = mapping.get(name)
        if source and source in raw.columns:
            result[name] = raw[source]
    return result.reset_index(drop=True)


def normalize_orders(raw: pd.DataFrame, mapping: dict[str, str], *, as_of: str | pd.Timestamp | None = None, status_map: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate an order-level import and return canonical orders plus reconciliation."""
    frame = field_mapping(raw, mapping)
    for col in REQUIRED_FIELDS:
        frame[col] = frame[col].astype("string").str.strip()
    if frame[list(REQUIRED_FIELDS)].isna().any().any() or frame[list(REQUIRED_FIELDS)].eq("").any().any():
        raise ValueError("Required fields contain blank values.")
    ids = frame["customer_id"].astype(str)
    if ids.str.contains("@", regex=False).any() or ids.str.fullmatch(r"\+?[0-9(). -]{7,}").fillna(False).any():
        raise PermissionError("Customer IDs resemble direct contact details; provide stable pseudonymous IDs.")
    frame["order_timestamp"] = pd.to_datetime(frame["order_timestamp"], errors="coerce", utc=True, format="mixed")
    if frame["order_timestamp"].isna().any():
        raise ValueError("One or more order timestamps are invalid.")
    frame["order_amount"] = pd.to_numeric(frame["order_amount"], errors="coerce")
    if frame["order_amount"].isna().any() or (~frame["order_amount"].map(math.isfinite)).any() or frame["order_amount"].lt(0).any():
        raise ValueError("Order amounts must be non-negative numeric values.")
    statuses = frame["order_status"].str.lower().str.replace(r"[ -]+", "_", regex=True)
    defaults = {**{status: "purchase" for status in PURCHASE_STATUSES}, **{status: "cancelled" for status in CANCEL_STATUSES}, **{status: "refunded" for status in REFUND_STATUSES}}
    overrides = {re.sub(r"[ -]+", "_", str(key).strip().lower()): value for key, value in (status_map or {}).items()}
    if any(value not in {"purchase", "cancelled", "refunded"} for value in overrides.values()):
        raise ValueError("Status mappings must use purchase, cancelled, or refunded.")
    defaults.update(overrides)
    unknown = sorted(set(statuses) - set(defaults))
    if unknown:
        raise ValueError(f"Unmapped order statuses require operator mapping: {unknown[:10]}")
    frame["status_group"] = statuses.map(defaults)
    if "refund_amount" in frame:
        frame["refund_amount"] = pd.to_numeric(frame["refund_amount"], errors="coerce").fillna(0.0)
        if (~frame["refund_amount"].map(math.isfinite)).any() or frame["refund_amount"].lt(0).any() or (frame["refund_amount"] > frame["order_amount"]).any():
            raise ValueError("Refund amounts must be between zero and order amount.")
    else:
        frame["refund_amount"] = 0.0
    if "currency" in frame:
        frame["currency"] = frame["currency"].astype("string").str.strip().str.upper().replace("", pd.NA).fillna("UNSPECIFIED")
    else:
        frame["currency"] = "UNSPECIFIED"
    currencies = frame["currency"].dropna().unique()
    if len(currencies) > 1:
        raise ValueError("Multiple currencies in one import must be separated before revenue is aggregated.")
    frame["net_revenue"] = (frame["order_amount"] - frame["refund_amount"]).where(frame["status_group"].eq("purchase"), 0.0)
    frame["refunded_flag"] = frame["status_group"].eq("refunded") | frame["refund_amount"].gt(0)
    frame["cancelled_flag"] = frame["status_group"].eq("cancelled")
    frame["import_row_hash"] = pd.util.hash_pandas_object(frame.astype(str), index=False).astype(str)
    # One row per order: exact repeats are removed; conflicting repeats must be reconciled upstream.
    duplicates = frame.duplicated("order_id", keep=False)
    identity_columns = [col for col in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS, "refund_amount", "currency") if col in frame]
    conflicts = frame.loc[duplicates].groupby("order_id", dropna=False)[identity_columns].nunique(dropna=False).max(axis=1).gt(1)
    if conflicts.any():
        raise ValueError(f"Conflicting rows exist for order IDs: {list(conflicts[conflicts].index[:10])}")
    duplicate_count = int(frame.duplicated("order_id", keep="first").sum())
    frame = frame.drop_duplicates("order_id", keep="first").drop(columns="import_row_hash").reset_index(drop=True)
    cutoff = pd.Timestamp(as_of) if as_of is not None else frame["order_timestamp"].max()
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    future = frame["order_timestamp"].gt(cutoff)
    frame["future_excluded"] = future
    frame["eligible_purchase"] = frame["status_group"].eq("purchase") & frame["net_revenue"].gt(0) & ~future
    valid = frame.loc[frame["eligible_purchase"]]
    report = {
        "source_rows": int(len(raw)), "unique_orders": int(len(frame)), "exact_duplicate_rows_removed": duplicate_count,
        "excluded_future_orders": int(future.sum()), "purchase_orders": int(frame["eligible_purchase"].sum()),
        "cancelled_orders": int((frame["cancelled_flag"] & ~future).sum()), "refunded_orders": int((frame["refunded_flag"] & ~future).sum()),
        "source_cancelled_orders": int(frame["cancelled_flag"].sum()), "source_refunded_orders": int(frame["refunded_flag"].sum()),
        "gross_purchase_amount": round(float(valid["order_amount"].sum()), 2),
        "refund_amount": round(float(valid["refund_amount"].sum()), 2),
        "net_revenue": round(float(valid["net_revenue"].sum()), 2),
        "currency_values": sorted(frame["currency"].dropna().astype(str).unique().tolist()) if "currency" in frame else [],
        "coverage_start": frame["order_timestamp"].min().isoformat(), "coverage_end": frame["order_timestamp"].max().isoformat(),
        "as_of": cutoff.isoformat(),
    }
    return frame, report


def merge_orders(existing: pd.DataFrame | None, incoming: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Idempotently append orders; conflicting order IDs fail closed."""
    if existing is None or existing.empty:
        return incoming.copy(), len(incoming)
    combined = pd.concat([existing, incoming], ignore_index=True)
    conflict = combined.duplicated("order_id", keep=False)
    key_cols = [col for col in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS, "refund_amount", "currency") if col in combined]
    if conflict.any():
        rows = combined.loc[conflict]
        if (rows.groupby("order_id")[key_cols].nunique(dropna=False).max(axis=1) > 1).any():
            raise ValueError("An imported order ID conflicts with an existing order; no data was changed.")
    if "currency" in combined and combined["currency"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().str.upper().nunique() > 1:
        raise ValueError("Order history mixes currencies; no cross-currency revenue total was created.")
    prior_count = len(existing)
    combined = combined.drop_duplicates("order_id", keep="first").reset_index(drop=True)
    return combined, len(combined) - prior_count


def save_order_ledger(workspace_root: str | Path, store: EncryptedWorkspace, orders: pd.DataFrame, snapshots: list[dict[str, Any]]) -> Path:
    root = Path(workspace_root)
    payload = {"orders": orders.to_json(orient="records", date_format="iso"), "snapshots": snapshots, "version": 1}
    return store.write_bytes(root / "merchant" / "order_ledger.json", json.dumps(payload, separators=(",", ":")).encode())


def load_order_ledger(workspace_root: str | Path, store: EncryptedWorkspace) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    path = Path(workspace_root) / "merchant" / "order_ledger.json"
    if not Path(str(path) + ".cipenc").exists():
        return pd.DataFrame(), []
    payload = json.loads(store.read_bytes(path))
    orders = pd.DataFrame(json.loads(payload["orders"])) if payload.get("orders") else pd.DataFrame()
    if "order_timestamp" in orders:
        orders["order_timestamp"] = pd.to_datetime(orders["order_timestamp"], utc=True)
    return orders, payload.get("snapshots", [])


def add_import_snapshot(snapshots: list[dict[str, Any]], file_bytes: bytes, report: dict[str, Any], new_orders: int) -> list[dict[str, Any]]:
    digest = hashlib.sha256(file_bytes).hexdigest()
    if any(item.get("sha256") == digest for item in snapshots):
        return snapshots
    return [*snapshots, {"sha256": digest, "imported_at": datetime.now(timezone.utc).isoformat(), "source_rows": report["source_rows"], "unique_orders": report["unique_orders"], "new_orders": new_orders, "coverage_start": report["coverage_start"], "coverage_end": report["coverage_end"], "as_of": report["as_of"]}]


def customer_360(orders: pd.DataFrame, *, as_of: str | pd.Timestamp, inactive_days: int = 90) -> pd.DataFrame:
    if inactive_days < 1 or orders.empty:
        raise ValueError("A non-empty order ledger and positive inactivity threshold are required.")
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    data = orders.loc[orders["eligible_purchase"] & orders["order_timestamp"].le(cutoff)].copy()
    if data.empty:
        return pd.DataFrame()
    data["first_purchase"] = data.groupby("customer_id")["order_timestamp"].transform("min")
    data["last_purchase"] = data.groupby("customer_id")["order_timestamp"].transform("max")
    grouped = data.groupby("customer_id").agg(frequency=("order_id", "nunique"), monetary_value=("net_revenue", "sum"), average_order_value=("net_revenue", "mean"), first_purchase=("order_timestamp", "min"), last_purchase=("order_timestamp", "max"))
    all_history = orders.loc[orders.order_timestamp.le(cutoff)]
    signals = all_history.groupby("customer_id").agg(refunded_orders=("refunded_flag", "sum"), cancelled_orders=("cancelled_flag", "sum"))
    grouped = grouped.join(signals, how="left").fillna({"refunded_orders": 0, "cancelled_orders": 0})
    grouped["recency_days"] = (cutoff - grouped["last_purchase"]).dt.total_seconds().div(86400).clip(lower=0).round().astype(int)
    grouped["tenure_days"] = (grouped["last_purchase"] - grouped["first_purchase"]).dt.total_seconds().div(86400).clip(lower=0).round().astype(int)
    grouped["active_status"] = grouped["recency_days"].le(inactive_days).map({True: "active", False: "inactive"})
    if "product_id" in data:
        products = data[["customer_id", "product_id"]].dropna().copy()
        products["product_id"] = products.product_id.astype(str).str.split("|")
        grouped["product_diversity"] = products.explode("product_id").groupby("customer_id").product_id.nunique()
    else:
        grouped["product_diversity"] = pd.NA
    if "customer_segment" in all_history:
        latest_segments = all_history.sort_values("order_timestamp").groupby("customer_id")["customer_segment"].last().rename("customer_segment")
        grouped = grouped.join(latest_segments)
    ordered = data.sort_values(["customer_id", "order_timestamp"])
    gaps = ordered.groupby("customer_id")["order_timestamp"].diff().dt.total_seconds().div(86400)
    cadence = gaps.groupby(ordered["customer_id"]).median().rename("median_purchase_cadence_days")
    grouped = grouped.join(cadence)
    grouped["overdue_vs_cadence"] = (grouped["median_purchase_cadence_days"].notna() & grouped["recency_days"].gt(grouped["median_purchase_cadence_days"])).astype(bool)
    grouped["repeat_customer"] = grouped["frequency"].ge(2)
    grouped["declining_frequency"] = [
        (lambda recent, prior: prior >= 2 and recent < prior * 0.5)(
            int(g.loc[g["order_timestamp"].gt(cutoff - pd.Timedelta(days=90)), "order_id"].nunique()),
            int(g.loc[g["order_timestamp"].gt(cutoff - pd.Timedelta(days=180)) & g["order_timestamp"].le(cutoff - pd.Timedelta(days=90)), "order_id"].nunique()))
        for _, g in data.groupby("customer_id")
    ]
    # RFM scores use percentile ranks so small or tied populations remain well-defined.
    for column, ascending in (("recency_days", False), ("frequency", True), ("monetary_value", True)):
        pct = grouped[column].rank(method="average", pct=True, ascending=ascending)
        grouped[f"{column[0].upper()}_score"] = (pct.mul(5).apply(lambda x: min(5, max(1, int(__import__("math").ceil(x)))))).astype(int)
    grouped["rfm_score"] = grouped[["R_score", "F_score", "M_score"]].sum(axis=1)
    conditions = [grouped.R_score.ge(4) & grouped.F_score.ge(4) & grouped.M_score.ge(4), grouped.M_score.ge(4) & grouped.active_status.eq("inactive"), grouped.recency_days.gt(inactive_days), grouped.F_score.le(2)]
    grouped["rfm_segment"] = pd.Series(pd.NA, index=grouped.index, dtype="string")
    for condition, label in zip(conditions, ("Champions", "High-value inactive", "Inactive", "Needs nurturing")):
        grouped.loc[grouped.rfm_segment.isna() & condition, "rfm_segment"] = label
    grouped["rfm_segment"] = grouped.rfm_segment.fillna("Loyal / regular")
    return grouped.reset_index()


def retention_metrics(orders: pd.DataFrame, *, as_of: str | pd.Timestamp, inactive_days: int = 90) -> dict[str, Any]:
    c360 = customer_360(orders, as_of=as_of, inactive_days=inactive_days)
    if c360.empty:
        return {"repeat_purchase_rate": None, "eligible_customer_count": 0, "repeat_customer_count": 0, "cohorts": [], "segment_summary": []}
    base = orders.loc[orders.eligible_purchase & orders.order_timestamp.le(pd.Timestamp(as_of))].copy()
    base["cohort_month"] = base.groupby("customer_id")["order_timestamp"].transform("min").dt.tz_convert(None).dt.to_period("M").astype(str)
    base["order_month"] = base["order_timestamp"].dt.tz_convert(None).dt.to_period("M").astype(str)
    customers = base[["customer_id", "cohort_month"]].drop_duplicates()
    active = base[["customer_id", "cohort_month", "order_month"]].drop_duplicates()
    cohorts = []
    for month, members in customers.groupby("cohort_month"):
        cohort_ids = set(members.customer_id)
        months = pd.period_range(pd.Period(month, freq="M"), pd.Period(pd.Timestamp(as_of).strftime("%Y-%m"), freq="M"), freq="M").astype(str)
        cohort_size = len(cohort_ids)
        for active_month in months:
            retained = int(active.loc[active.customer_id.isin(cohort_ids) & active.order_month.eq(active_month), "customer_id"].nunique())
            cohorts.append({"cohort_month": month, "activity_month": active_month, "cohort_size": cohort_size, "retained_customers": retained, "retention_rate": retained / cohort_size})
    business_segments = []
    if "customer_segment" in c360:
        business_segments = c360.groupby("customer_segment", dropna=False, as_index=False).agg(customers=("customer_id", "nunique"), revenue=("monetary_value", "sum")).to_dict("records")
    return {
        "repeat_purchase_rate": float(c360.repeat_customer.mean()),
        "eligible_customer_count": int(len(c360)), "repeat_customer_count": int(c360.repeat_customer.sum()),
        "repeat_rate_definition": "Customers with at least two unique eligible purchase orders divided by all customers with at least one eligible purchase order by the as-of date.",
        "cohort_denominator": "All customers whose first eligible purchase is in that cohort month; denominator is fixed for every activity month.",
        "cohorts": cohorts,
        "segment_summary": c360.groupby("rfm_segment", as_index=False).agg(customers=("customer_id", "nunique"), revenue=("monetary_value", "sum"), average_recency_days=("recency_days", "mean")).to_dict("records"),
        "business_segment_summary": business_segments,
        "high_value_inactive_count": int((c360.active_status.eq("inactive") & c360.monetary_value.ge(c360.monetary_value.quantile(.8))).sum()),
        "overdue_customer_count": int(c360.overdue_vs_cadence.sum()),
        "declining_frequency_count": int(c360.declining_frequency.sum()),
        "inactivity_threshold_days": inactive_days,
    }


def monthly_summary(orders: pd.DataFrame) -> pd.DataFrame:
    valid = orders.loc[orders.eligible_purchase].copy()
    if valid.empty:
        return pd.DataFrame(columns=["month", "orders", "customers", "revenue"])
    valid["month"] = valid.order_timestamp.dt.tz_convert(None).dt.to_period("M").astype(str)
    return valid.groupby("month", as_index=False).agg(orders=("order_id", "nunique"), customers=("customer_id", "nunique"), revenue=("net_revenue", "sum"))


def uci_online_retail_orders(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Adapt UCI Online Retail II line items into order-level rows for descriptive demos."""
    from .retail_pilot import SOURCE_COLUMNS, normalize_transactions

    missing = sorted(set(SOURCE_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"UCI Online Retail II fields missing: {missing}")
    tx = normalize_transactions(raw)
    tx = tx.loc[tx.customer_id.notna() & tx.invoice_date.notna() & tx.invoice_no.notna()].copy()
    tx["line_gross"] = (tx.quantity * tx.unit_price_gbp).clip(lower=0)
    tx["line_refund"] = (-tx.quantity * tx.unit_price_gbp).clip(lower=0)
    tx["order_status"] = tx.invoice_no.str.startswith("C").map({True: "cancelled", False: "completed"})
    grouped = tx.groupby(["invoice_no", "customer_id"], as_index=False).agg(
        order_timestamp=("invoice_date", "min"), order_status=("order_status", "first"),
        order_amount=("line_gross", "sum"), refund_amount=("line_refund", "sum"),
        product_id=("stock_code", lambda s: "|".join(sorted(set(s.dropna().astype(str))))),
        country=("country", "first"))
    grouped["refund_amount"] = grouped[["refund_amount", "order_amount"]].min(axis=1)
    grouped["currency"] = "GBP"
    grouped = grouped.rename(columns={"invoice_no": "order_id", "country": "customer_segment"})
    orders, report = normalize_orders(grouped, {name: name for name in (*REQUIRED_FIELDS, "refund_amount", "product_id", "currency", "customer_segment")})
    report["source_line_rows"] = int(len(raw))
    report["missing_customer_source_rows_excluded"] = int(raw["Customer ID"].isna().sum())
    report["source_credit_lines"] = int(tx["line_refund"].gt(0).sum())
    report["source_cancellation_invoices"] = int(tx.loc[tx["invoice_no"].str.startswith("C"), "invoice_no"].nunique())
    report["source_attribution"] = "UCI Online Retail II, dataset 502, CC BY 4.0; pseudonymous Customer ID"
    return orders, report
