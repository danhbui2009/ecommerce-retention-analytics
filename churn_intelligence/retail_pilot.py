"""Reproducible, transaction-to-customer UCI Online Retail II proxy-label study."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SOURCE_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
NUMERIC_FEATURES = ["recency_days", "orders_180d", "gross_sales_180d_gbp", "average_order_value_gbp",
                    "product_diversity_180d", "mean_order_gap_days", "return_invoices_180d", "cancellation_invoices_180d"]
CATEGORICAL_FEATURES = ["country"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
OBSERVATION_DAYS = 180
PRIMARY_HORIZON_DAYS = 90
SENSITIVITY_HORIZONS = (60, 90, 120)
CONTACT_CAPACITY_FRACTION = 0.10


def normalize_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [name for name in SOURCE_COLUMNS if name not in raw.columns]
    if missing:
        raise ValueError(f"UCI source is missing expected fields: {missing}")
    out = raw[SOURCE_COLUMNS].copy()
    out["invoice_no"] = out["Invoice"].astype("string").str.strip().str.upper()
    out["stock_code"] = out["StockCode"].astype("string").str.strip()
    out["invoice_date"] = pd.to_datetime(out["InvoiceDate"], errors="coerce", format="mixed")
    customer_numeric = pd.to_numeric(out["Customer ID"], errors="coerce")
    valid_customer = customer_numeric.notna() & customer_numeric.gt(0) & np.isclose(customer_numeric.fillna(0) % 1, 0)
    out["customer_id"] = customer_numeric.where(valid_customer).astype("Int64").astype("string")
    out["quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["unit_price_gbp"] = pd.to_numeric(out["Price"], errors="coerce")
    out["country"] = out["Country"].astype("string").str.strip()
    out["is_cancellation_invoice"] = out["invoice_no"].str.startswith("C", na=False)
    out["is_return_line"] = out["quantity"].lt(0) & ~out["is_cancellation_invoice"]
    out["gross_purchase_value_gbp"] = (out["quantity"] * out["unit_price_gbp"]).where(
        out["quantity"].gt(0) & out["unit_price_gbp"].gt(0), 0.0
    )
    out["has_valid_identity_date_invoice"] = (
        out["customer_id"].notna() & out["invoice_date"].notna() & out["invoice_no"].notna()
    )
    out["is_valid_purchase"] = (
        out["has_valid_identity_date_invoice"] & ~out["is_cancellation_invoice"]
        & out["quantity"].gt(0) & out["unit_price_gbp"].gt(0) & out["stock_code"].notna()
    )
    return out


def profile_transactions(raw: pd.DataFrame, transactions: pd.DataFrame, sheet_rows: dict[str, int]) -> dict[str, Any]:
    purchase = transactions.loc[transactions["is_valid_purchase"]]
    invoice_dates = purchase.groupby(["customer_id", "invoice_no"], as_index=False)["invoice_date"].min()
    invoice_dates = invoice_dates.sort_values(["customer_id", "invoice_date"])
    gaps = invoice_dates.groupby("customer_id")["invoice_date"].diff().dt.total_seconds().div(86400).dropna()
    numeric_qty = transactions["quantity"]
    numeric_price = transactions["unit_price_gbp"]
    source_dates = transactions["invoice_date"]
    return {
        "source_rows_by_sheet": sheet_rows,
        "source_rows_total": int(len(raw)),
        "source_columns": list(raw.columns),
        "coverage_start": source_dates.min().isoformat() if source_dates.notna().any() else None,
        "coverage_end": source_dates.max().isoformat() if source_dates.notna().any() else None,
        "source_days": int((source_dates.max().normalize() - source_dates.min().normalize()).days + 1),
        "missing_customer_id_rows": int(transactions["customer_id"].isna().sum()),
        "invalid_or_missing_invoice_date_rows": int(source_dates.isna().sum()),
        "missing_invoice_number_rows": int(transactions["invoice_no"].isna().sum()),
        "cancellation_line_rows": int(transactions["is_cancellation_invoice"].sum()),
        "return_line_rows_non_cancellation": int(transactions["is_return_line"].sum()),
        "nonpositive_or_missing_quantity_rows": int(numeric_qty.isna().sum() + numeric_qty.le(0).sum()),
        "nonpositive_or_missing_unit_price_rows": int(numeric_price.isna().sum() + numeric_price.le(0).sum()),
        "exact_duplicate_source_rows_after_first": int(raw.duplicated().sum()),
        "valid_purchase_line_rows": int(transactions["is_valid_purchase"].sum()),
        "valid_purchase_invoice_count": int(purchase["invoice_no"].nunique()),
        "valid_customer_count": int(purchase["customer_id"].nunique()),
        "gross_valid_purchase_value_gbp": round(float(purchase["gross_purchase_value_gbp"].sum()), 2),
        "repeat_purchase_gap_days": {
            "gap_count": int(len(gaps)),
            "median": float(gaps.median()) if len(gaps) else None,
            "p75": float(gaps.quantile(.75)) if len(gaps) else None,
            "p90": float(gaps.quantile(.90)) if len(gaps) else None,
            "share_gaps_at_most_60_days": float((gaps <= 60).mean()) if len(gaps) else None,
            "share_gaps_at_most_90_days": float((gaps <= 90).mean()) if len(gaps) else None,
            "share_gaps_over_90_days": float((gaps > 90).mean()) if len(gaps) else None,
        },
        "exclusion_policy": {
            "missing_or_noninteger_customer_id": "excluded from customer cohort modeling; counted in profile",
            "invalid_invoice_date_or_invoice_number": "excluded from customer cohort modeling; counted in profile",
            "cancellation_invoice": "Invoice value beginning C, excluded as a purchase and outcome; separately counted in history features",
            "return_line": "negative quantity on non-C invoice; excluded as a purchase and repeat event; separately counted in history features",
            "nonpositive_quantity_or_price": "excluded from valid purchase amount/order features; counted in profile",
            "exact_duplicate_source_rows": "retained as delivered because no source line ID is supplied; disclosed and possible gross-value inflation",
        },
    }


def _first_cutoff(min_date: pd.Timestamp) -> pd.Timestamp:
    earliest_full_lookback = min_date.normalize() + pd.Timedelta(days=OBSERVATION_DAYS)
    month_start = earliest_full_lookback.normalize().replace(day=1)
    if month_start < earliest_full_lookback:
        month_start += pd.offsets.MonthBegin(1)
    return pd.Timestamp(month_start)


def build_customer_cohorts(transactions: pd.DataFrame, horizons: tuple[int, ...] = SENSITIVITY_HORIZONS,
                           cutoff_dates: list[pd.Timestamp] | None = None,
                           one_snapshot_per_customer: bool = True) -> pd.DataFrame:
    """One first-eligible snapshot/customer; only past-window data defines eligibility/features."""
    sales = transactions.loc[transactions["is_valid_purchase"]].copy()
    if sales.empty:
        raise ValueError("No valid customer purchase rows remain after the stated exclusions.")
    coverage_end = sales["invoice_date"].max()
    first_cutoff = _first_cutoff(sales["invoice_date"].min())
    final_month = coverage_end.normalize().replace(day=1)
    cutoffs = cutoff_dates if cutoff_dates is not None else pd.date_range(first_cutoff, final_month, freq="MS")
    invoice_dates = sales.groupby(["customer_id", "invoice_no"], as_index=False).agg(
        invoice_date=("invoice_date", "min"),
    )
    seen: set[str] = set()
    cohort_rows: list[dict[str, Any]] = []

    for cutoff in cutoffs:
        start = cutoff - pd.Timedelta(days=OBSERVATION_DAYS)
        history_sales = sales.loc[sales["invoice_date"].ge(start) & sales["invoice_date"].lt(cutoff)]
        order_counts = history_sales.groupby("customer_id")["invoice_no"].nunique()
        eligible_ids = set(order_counts[order_counts >= 2].index.astype(str))
        new_ids = eligible_ids - seen if one_snapshot_per_customer else eligible_ids
        if not new_ids:
            continue
        if one_snapshot_per_customer:
            seen.update(new_ids)
        selected = history_sales.loc[history_sales["customer_id"].isin(new_ids)].copy()
        order_table = selected.groupby(["customer_id", "invoice_no"], as_index=False).agg(
            invoice_date=("invoice_date", "min"),
        ).sort_values(["customer_id", "invoice_date", "invoice_no"])
        product_counts = selected.groupby("customer_id")["stock_code"].nunique()
        sales_sums = selected.groupby("customer_id")["gross_purchase_value_gbp"].sum()
        latest = selected.sort_values("invoice_date").groupby("customer_id", as_index=False).tail(1).set_index("customer_id")
        customer_order_stats = order_table.groupby("customer_id")["invoice_date"].agg(["min", "max", "count"])
        gaps = order_table.groupby("customer_id")["invoice_date"].apply(
            lambda dates: dates.sort_values().diff().dt.total_seconds().div(86400).dropna().mean()
        )
        line_history = transactions.loc[
            transactions["has_valid_identity_date_invoice"]
            & transactions["invoice_date"].ge(start) & transactions["invoice_date"].lt(cutoff)
            & transactions["customer_id"].isin(new_ids)
        ]
        cancels = line_history.loc[line_history["is_cancellation_invoice"]].groupby("customer_id")["invoice_no"].nunique()
        returns = line_history.loc[line_history["is_return_line"]].groupby("customer_id")["invoice_no"].nunique()
        customer_orders = invoice_dates.loc[invoice_dates["customer_id"].isin(new_ids)]
        future_first_order = customer_orders.loc[customer_orders["invoice_date"].ge(cutoff)].groupby("customer_id")["invoice_date"].min()
        for customer_id in sorted(new_ids):
            stats = customer_order_stats.loc[customer_id]
            order_count = int(stats["count"])
            gross = float(sales_sums.loc[customer_id])
            recency = float((cutoff - stats["max"]).total_seconds() / 86400)
            row: dict[str, Any] = {
                "customer_id": customer_id,
                "observation_cutoff": cutoff,
                "observation_start": start,
                "feature_max_transaction_date": stats["max"],
                "recency_days": recency,
                "orders_180d": order_count,
                "gross_sales_180d_gbp": gross,
                "average_order_value_gbp": gross / order_count,
                "product_diversity_180d": int(product_counts.loc[customer_id]),
                "mean_order_gap_days": float(gaps.loc[customer_id]) if pd.notna(gaps.loc[customer_id]) else 0.0,
                "return_invoices_180d": int(returns.get(customer_id, 0)),
                "cancellation_invoices_180d": int(cancels.get(customer_id, 0)),
                "country": str(latest.loc[customer_id, "country"]) if pd.notna(latest.loc[customer_id, "country"]) else "Unknown",
                "cohort_month": cutoff.strftime("%Y-%m"),
            }
            first_future_order = future_first_order.get(customer_id)
            for horizon in horizons:
                mature = cutoff + pd.Timedelta(days=horizon) <= coverage_end
                repeated = first_future_order is not None and first_future_order < cutoff + pd.Timedelta(days=horizon)
                repeat_count = int(bool(repeated)) if mature else None
                row[f"repeat_within_{horizon}d"] = repeat_count
                row[f"proxy_label_{horizon}d"] = int(repeat_count == 0) if mature else pd.NA
                row[f"label_status_{horizon}d"] = "matured" if mature else "unknown_insufficient_followup"
            cohort_rows.append(row)

    if not cohort_rows:
        raise ValueError("No eligible repeat-customer snapshots were built from the observed period.")
    result = pd.DataFrame(cohort_rows).sort_values(["observation_cutoff", "customer_id"]).reset_index(drop=True)
    result["proxy_label_90d"] = pd.array(result["proxy_label_90d"], dtype="Int64")
    return result


def assign_temporal_split(cohorts: pd.DataFrame) -> pd.Series:
    cutoff = pd.to_datetime(cohorts["observation_cutoff"])
    split = pd.Series("outside_primary_split", index=cohorts.index, dtype="string")
    # Require the preceding partition's 90-day outcome window to mature
    # before the next partition's first observation cutoff.
    split.loc[cutoff.le(pd.Timestamp("2010-09-01"))] = "train"
    split.loc[cutoff.between(pd.Timestamp("2011-01-01"), pd.Timestamp("2011-03-01"))] = "validation"
    split.loc[cutoff.between(pd.Timestamp("2011-07-01"), pd.Timestamp("2011-09-01"))] = "test"
    split.loc[cutoff.ge(pd.Timestamp("2011-10-01"))] = "unknown_scoring"
    return split


def _make_pipeline(train: pd.DataFrame) -> Pipeline:
    numeric = train[NUMERIC_FEATURES].select_dtypes(include=["number"]).columns.tolist()
    categorical = CATEGORICAL_FEATURES
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ], remainder="drop")
    return Pipeline([("preprocess", prep), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=41))])


def _rank_metrics(y: pd.Series, score: np.ndarray, capacity_fraction: float = CONTACT_CAPACITY_FRACTION) -> dict[str, Any]:
    y = pd.Series(y, dtype=int).reset_index(drop=True)
    score = np.asarray(score, dtype=float)
    prevalence = float(y.mean()) if len(y) else None
    out: dict[str, Any] = {"rows": int(len(y)), "positive_count": int(y.sum()), "negative_count": int(len(y) - y.sum()), "prevalence": prevalence}
    out["roc_auc"] = float(roc_auc_score(y, score)) if y.nunique() == 2 else None
    out["pr_auc"] = float(average_precision_score(y, score)) if y.nunique() == 2 else None
    k = max(1, int(math.ceil(len(y) * capacity_fraction))) if len(y) else 0
    top = np.argsort(-score, kind="stable")[:k] if k else np.array([], dtype=int)
    p_at_k = float(y.iloc[top].mean()) if k else None
    out.update({
        "precision_at_k": p_at_k,
        "recall_at_k": float(y.iloc[top].sum() / y.sum()) if k and y.sum() else None,
        "lift_at_k": p_at_k / prevalence if p_at_k is not None and prevalence else None,
        "capacity_fraction": capacity_fraction,
        "capacity_count": int(k),
    })
    return out


def calibration_diagnostic(y: pd.Series, probabilities: np.ndarray, min_rows: int = 50, min_positives: int = 30) -> dict[str, Any]:
    y = pd.Series(y, dtype=int).reset_index(drop=True)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y) < min_rows or int(y.sum()) < min_positives or int((1-y).sum()) < min_positives:
        return {"available": False, "reason": f"Requires at least {min_rows} rows and {min_positives} examples per class."}
    bins = min(10, max(2, len(y) // min_rows))
    frame = pd.DataFrame({"observed": y, "probability": probabilities})
    frame["bin"] = pd.qcut(frame["probability"], q=bins, duplicates="drop")
    grouped = frame.groupby("bin", observed=True).agg(rows=("observed", "size"), observed_rate=("observed", "mean"), mean_probability=("probability", "mean"))
    ece = float((grouped["rows"] / len(frame) * (grouped["observed_rate"] - grouped["mean_probability"]).abs()).sum())
    return {"available": True, "method": "equal-frequency reliability table; descriptive only", "expected_calibration_error": ece, "bins": [{"rows": int(r.rows), "observed_rate": float(r.observed_rate), "mean_probability": float(r.mean_probability)} for r in grouped.itertuples()]}


def evaluate_model(train: pd.DataFrame, evaluate: pd.DataFrame) -> tuple[Pipeline, dict[str, Any]]:
    train = train.dropna(subset=["proxy_label_90d"])
    evaluate = evaluate.dropna(subset=["proxy_label_90d"])
    if train.empty or evaluate.empty or train["proxy_label_90d"].nunique() != 2:
        raise ValueError("Training partition must contain both matured proxy classes and evaluation rows.")
    model = _make_pipeline(train)
    model.fit(train[FEATURE_COLUMNS], train["proxy_label_90d"].astype(int))
    return model, evaluate_fitted_model(model, evaluate)


def evaluate_fitted_model(model: Pipeline, evaluate: pd.DataFrame) -> dict[str, Any]:
    evaluate = evaluate.dropna(subset=["proxy_label_90d"])
    y = evaluate["proxy_label_90d"].astype(int).reset_index(drop=True)
    probabilities = model.predict_proba(evaluate[FEATURE_COLUMNS])[:, 1]
    fixed_decisions = (probabilities >= 0.5).astype(int)
    lr = _rank_metrics(y, probabilities)
    lr.update({
        "precision_at_fixed_0_5": float(precision_score(y, fixed_decisions, zero_division=0)),
        "recall_at_fixed_0_5": float(recall_score(y, fixed_decisions, zero_division=0)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "fixed_threshold": 0.5,
        "calibration": calibration_diagnostic(y, probabilities),
    })
    # Transparent rule-based baseline: highest days since last valid purchase first.
    recency = _rank_metrics(y, evaluate["recency_days"].to_numpy())
    return {"logistic_regression": lr, "recency_business_baseline": recency}


def segment_metrics(evaluate: pd.DataFrame, probabilities: np.ndarray, minimum_rows: int = 100, minimum_positives: int = 10) -> dict[str, Any]:
    scored = evaluate.dropna(subset=["proxy_label_90d"]).copy().reset_index(drop=True)
    scored["probability"] = probabilities
    report: dict[str, Any] = {}
    for segment in sorted(scored["country"].fillna("Unknown").astype(str).unique()):
        group = scored.loc[scored["country"].fillna("Unknown").astype(str).eq(segment)]
        positives = int(group["proxy_label_90d"].sum())
        if len(group) < minimum_rows or positives < minimum_positives or positives == len(group):
            continue
        report[segment] = {"rows": int(len(group)), "positive_count": positives, "prevalence": float(group["proxy_label_90d"].mean()), "roc_auc": float(roc_auc_score(group["proxy_label_90d"].astype(int), group["probability"]))}
    return {"minimum_rows": minimum_rows, "minimum_positives": minimum_positives, "reported_segments": report, "suppressed_small_segments": True}

