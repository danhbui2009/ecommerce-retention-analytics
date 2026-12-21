from datetime import datetime, timedelta, timezone
from io import BytesIO
import zipfile

import pandas as pd
import pytest
from cryptography.fernet import Fernet

from churn_intelligence.merchant_ops import (
    MerchantAuthorization, add_import_snapshot, customer_360, load_merchant_file, load_order_ledger,
    customer_export_authorized, merge_orders, new_merchant_authorization, normalize_orders, retention_metrics,
    save_merchant_authorization, save_order_ledger,
)
from churn_intelligence.security import EncryptedWorkspace
from churn_intelligence.workspace import ClientWorkspace


def source_rows():
    return pd.DataFrame({
        "Customer": ["cust-A", "cust-A", "cust-B", "cust-B", "cust-C"],
        "Invoice": ["o1", "o2", "o3", "o4", "o5"],
        "Date": ["2024-01-01", "2024-02-01", "2024-01-05", "2024-03-01", "2024-04-01"],
        "Status": ["paid", "completed", "paid", "cancelled", "refunded"],
        "Total": [100, 50, 10, 20, 30],
        "SKU": ["x", "y", "x", "z", "z"],
    })


MAPPING = {"customer_id": "Customer", "order_id": "Invoice", "order_timestamp": "Date", "order_status": "Status", "order_amount": "Total", "product_id": "SKU"}


def test_csv_encoding_mapping_status_and_reconciliation():
    payload = BytesIO("Customer,Invoice,Date,Status,Total\r\nabc-1,0001,2024-01-01,paid,10\r\n".encode("cp1252"))
    payload.name = "orders.csv"
    raw = load_merchant_file(payload)
    assert raw.loc[0, "Invoice"] == "0001"
    orders, report = normalize_orders(raw, {"customer_id": "Customer", "order_id": "Invoice", "order_timestamp": "Date", "order_status": "Status", "order_amount": "Total"})
    assert report["purchase_orders"] == 1
    assert report["net_revenue"] == 10
    assert orders.loc[0, "status_group"] == "purchase"


def test_xlsx_import_and_file_limit():
    raw = source_rows()
    payload = BytesIO()
    raw.to_excel(payload, index=False)
    payload.name = "orders.xlsx"
    assert len(load_merchant_file(payload)) == len(raw)
    huge = BytesIO(b"0" * (25 * 1024 * 1024 + 1))
    huge.name = "orders.csv"
    with pytest.raises(ValueError, match="25 MiB"):
        load_merchant_file(huge)
    archive_buffer = BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        archive.writestr("xl/vbaProject.bin", b"macro")
    macro_book = BytesIO(archive_buffer.getvalue())
    macro_book.name = "unsafe.xlsx"
    with pytest.raises(ValueError, match="macros"):
        load_merchant_file(macro_book)


def test_sensitive_headers_and_contact_like_customer_ids_rejected():
    raw = source_rows().assign(Email="a@example.test")
    with pytest.raises(PermissionError, match="Sensitive-looking"):
        normalize_orders(raw, MAPPING)
    raw = source_rows()
    raw.loc[0, "Customer"] = "555-123-4567"
    with pytest.raises(PermissionError, match="pseudonymous"):
        normalize_orders(raw, MAPPING)


def test_required_schema_invalid_dates_unknown_status_and_negative_amount_block():
    raw = source_rows()
    with pytest.raises(ValueError, match="mapped required"):
        normalize_orders(raw, {"customer_id": "Customer"})
    for column, value in (("Date", "not-a-date"), ("Status", "mystery"), ("Total", -3), ("Total", "inf")):
        bad = source_rows()
        if column == "Total":
            bad[column] = bad[column].astype(object)
        bad.loc[0, column] = value
        with pytest.raises(ValueError):
            normalize_orders(bad, MAPPING)
    custom = source_rows().iloc[[0]].assign(Status="in progress")
    mapped, _ = normalize_orders(custom, MAPPING, status_map={"in progress": "purchase"})
    assert mapped.loc[0, "status_group"] == "purchase"


def test_exact_duplicate_rows_removed_and_conflicts_rejected():
    raw = pd.concat([source_rows().iloc[[0]], source_rows().iloc[[0]]], ignore_index=True)
    orders, report = normalize_orders(raw, MAPPING)
    assert len(orders) == 1 and report["exact_duplicate_rows_removed"] == 1
    conflict = pd.concat([source_rows().iloc[[0]], source_rows().iloc[[0]].assign(Total=101)], ignore_index=True)
    with pytest.raises(ValueError, match="Conflicting rows"):
        normalize_orders(conflict, MAPPING)
    conflicting_product = pd.concat([source_rows().iloc[[0]], source_rows().iloc[[0]].assign(SKU="different")], ignore_index=True)
    with pytest.raises(ValueError, match="Conflicting rows"):
        normalize_orders(conflicting_product, MAPPING)


def test_currency_mixing_blocks_revenue_aggregation():
    raw = source_rows().iloc[:1].assign(Currency="USD")
    mapping = {**MAPPING, "currency": "Currency"}
    orders, _ = normalize_orders(raw, mapping)
    no_currency, _ = normalize_orders(source_rows().iloc[1:2], MAPPING)
    with pytest.raises(ValueError, match="currencies"):
        merge_orders(orders, no_currency)


def test_as_of_excludes_future_orders_and_only_valid_purchases_count_revenue():
    orders, report = normalize_orders(source_rows(), MAPPING, as_of="2024-02-15")
    assert report["purchase_orders"] == 3
    assert report["cancelled_orders"] == 0
    assert report["refunded_orders"] == 0
    assert report["source_cancelled_orders"] == 1
    assert report["source_refunded_orders"] == 1
    assert report["excluded_future_orders"] == 2
    assert report["net_revenue"] == 160
    assert orders.future_excluded.sum() == 2


def test_idempotent_merge_and_conflicting_refresh():
    orders, _ = normalize_orders(source_rows(), MAPPING)
    first_import, first_added = merge_orders(None, orders)
    assert len(first_import) == len(orders) and first_added == len(orders)
    merged, added = merge_orders(orders, orders.copy())
    assert len(merged) == len(orders) and added == 0
    changed = orders.iloc[[0]].copy()
    changed["order_amount"] = 200
    with pytest.raises(ValueError, match="conflicts"):
        merge_orders(orders, changed)


def test_customer_360_repeat_rfm_cadence_and_cohort_denominator():
    orders, _ = normalize_orders(source_rows(), MAPPING)
    as_of = pd.Timestamp("2024-04-30", tz="UTC")
    c360 = customer_360(orders, as_of=as_of, inactive_days=60).set_index("customer_id")
    assert c360.loc["cust-A", "frequency"] == 2
    assert c360.loc["cust-A", "monetary_value"] == 150
    assert c360.loc["cust-A", "median_purchase_cadence_days"] == 31
    assert c360.loc["cust-A", "tenure_days"] == 31
    assert c360.loc["cust-B", "frequency"] == 1
    metrics = retention_metrics(orders, as_of=as_of, inactive_days=60)
    assert metrics["repeat_customer_count"] == 1
    assert metrics["eligible_customer_count"] == 2
    assert metrics["repeat_purchase_rate"] == 0.5
    january = [row for row in metrics["cohorts"] if row["cohort_month"] == "2024-01"]
    assert january[0]["cohort_size"] == 2
    assert any(row["activity_month"] == "2024-03" and row["retained_customers"] == 0 for row in january)


def test_encrypted_authorization_and_order_ledger_are_bound_and_recoverable(tmp_path):
    workspace = ClientWorkspace(tmp_path, "merchant-a")
    workspace.ensure()
    store = EncryptedWorkspace(workspace.root, Fernet.generate_key())
    record = new_merchant_authorization(client_id="merchant-a", owner_name="Owner Person", reference="PERM-123", use="Local retention analysis", permission=True, pseudonymous=True, no_identifiers=True)
    record.assert_current("merchant-a")
    path = save_merchant_authorization(workspace.root, store, record)
    assert path.read_bytes() != record.model_dump_json(indent=2).encode()
    with pytest.raises(PermissionError, match="different merchant"):
        record.assert_current("merchant-b")
    with pytest.raises(ValueError, match="timezone"):
        MerchantAuthorization.model_validate({**record.model_dump(), "expires_at": datetime.now()})
    orders, report = normalize_orders(source_rows(), MAPPING)
    snapshots = add_import_snapshot([], b"file-one", report, len(orders))
    snapshots = add_import_snapshot(snapshots, b"file-one", report, len(orders))
    assert len(snapshots) == 1
    saved = save_order_ledger(workspace.root, store, orders, snapshots)
    assert saved.read_bytes() != orders.to_json(orient="records", date_format="iso").encode()
    loaded, loaded_snapshots = load_order_ledger(workspace.root, store)
    assert len(loaded) == len(orders) and loaded_snapshots == snapshots
    zero_padded, _ = normalize_orders(source_rows().iloc[[0]].assign(Invoice="00001"), MAPPING)
    save_order_ledger(workspace.root, store, zero_padded, snapshots)
    recovered, _ = load_order_ledger(workspace.root, store)
    assert recovered.loc[0, "order_id"] == "00001"


def test_inactive_threshold_is_configurable_and_bad_values_rejected():
    orders, _ = normalize_orders(source_rows(), MAPPING)
    as_of = pd.Timestamp("2024-04-30", tz="UTC")
    with pytest.raises(ValueError):
        customer_360(orders, as_of=as_of, inactive_days=0)
    assert customer_360(orders, as_of=as_of, inactive_days=20).active_status.eq("inactive").all()


def test_customer_level_export_requires_current_merchant_auth_and_both_operator_confirmations():
    record = new_merchant_authorization(client_id="merchant-a", owner_name="Owner Person", reference="PERM-123", use="Local retention analysis", permission=True, pseudonymous=True, no_identifiers=True)
    allowed = dict(client_id="merchant-a", export_intent=True, operator_confirmed=True)
    assert customer_export_authorized(record, **allowed)
    assert not customer_export_authorized(None, **allowed)
    assert not customer_export_authorized(record, **{**allowed, "export_intent": False})
    assert not customer_export_authorized(record, **{**allowed, "operator_confirmed": False})
    assert not customer_export_authorized(record, **{**allowed, "client_id": "merchant-b"})
    expired = record.model_copy(update={"expires_at": datetime.now(timezone.utc) - timedelta(days=1)})
    assert not customer_export_authorized(expired, **allowed)
