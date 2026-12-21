"""Single-client, loopback-only Streamlit application."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from churn_intelligence.actions import recommend_actions
from churn_intelligence.audit import dataframe_hash, write_manifest
from churn_intelligence.backup import create_encrypted_backup
from churn_intelligence.config import PRESETS, ChurnDefinition, ClientConfig, preset, save_config
from churn_intelligence.data import build_labels, descriptive_metrics, load_table, map_columns, validate_data
from churn_intelligence.exports import export_run, render_export_files
from churn_intelligence.governance import ApprovalState, approve_pilot_model, production_state, risk_scoring_allowed, validate_feature_governance
from churn_intelligence.industry_research import INDUSTRY_RESEARCH, get_industry_research_contract
from churn_intelligence.modeling import save_model, score_customers, train_and_evaluate
from churn_intelligence.merchant_ops import (OPTIONAL_FIELDS, REQUIRED_FIELDS, add_import_snapshot,
    customer_360, customer_export_authorized, load_merchant_authorization, load_merchant_file, load_order_ledger,
    merge_orders, monthly_summary, new_merchant_authorization, normalize_orders,
    retention_metrics, save_merchant_authorization, save_order_ledger, uci_online_retail_orders)
from churn_intelligence.onboarding import (OnboardingRecord, assert_processing_allowed, authorize_deidentified_pilot,
                                           load_onboarding, readiness, save_onboarding)
from churn_intelligence.retention import RetentionPolicy, plan_expired_artifact_purge, purge_expired_artifacts
from churn_intelligence.security import EncryptedWorkspace, append_safe_audit_event, configured_access_token, verify_access_token
from churn_intelligence.synthetic import make_demo
from churn_intelligence.telecom_research import (compare_business_scenarios, load_telecom_csv,
    describe_telecom, holdout_metrics_table, run_telecom_research, write_aggregate_outputs)
from churn_intelligence.workspace import ClientWorkspace, active_client_id


ROOT = Path(__file__).parent
st.set_page_config(page_title="Churn Intelligence Platform", page_icon="📊", layout="wide")
st.title("Churn Intelligence Platform")
st.caption("Single-client local workspace · human review required · production use is not authorized")


def _stop_with_setup(message: str) -> None:
    st.error(message)
    st.stop()


try:
    access_token = configured_access_token()
    client_id = active_client_id()
except (RuntimeError, ValueError) as exc:
    _stop_with_setup(str(exc) + " Configure the environment before starting this local app.")

if not access_token:
    _stop_with_setup("AUTH NOT CONFIGURED · set a 32+ character CIP_ACCESS_TOKEN in this PowerShell process. No client data is loaded.")

if not st.session_state.get("authenticated", False):
    st.subheader("Local operator sign-in")
    candidate = st.text_input("Local access token", type="password", key="access_token_input")
    if st.button("Sign in", type="primary"):
        if verify_access_token(access_token, candidate):
            st.session_state.authenticated = True
            st.session_state.pop("access_token_input", None)
            st.rerun()
        else:
            st.error("Access denied. Check the token configured for this local process.")
    st.caption("The token is supplied through the process environment; it is not saved in the project or client workspace.")
    st.stop()

workspace = ClientWorkspace(ROOT / "local_data" / "instances", client_id)
try:
    workspace.ensure()
    secure_store = EncryptedWorkspace.from_environment(workspace.root)
except (ValueError, OSError) as exc:
    secure_store = None
    encryption_error = str(exc)
else:
    encryption_error = None

if st.session_state.get("bound_client_id") != client_id:
    st.session_state.clear()
    st.session_state.authenticated = True
    st.session_state.bound_client_id = client_id
    st.session_state.config = preset("saas", client_id)
    st.session_state.raw = None
    st.session_state.source_data = None
    st.session_state.dataset_classification = None
    st.session_state.trained = None
    st.session_state.risk = None
    st.session_state.actions = None

if "config" not in st.session_state:
    st.session_state.config = preset("saas", client_id)
if "raw" not in st.session_state:
    st.session_state.raw = None
if "trained" not in st.session_state:
    st.session_state.trained = None

try:
    onboarding = st.session_state.get("onboarding") or load_onboarding(str(workspace.root), secure_store)
except (ValueError, OSError):
    onboarding = None
    st.warning("Saved onboarding evidence could not be opened with the configured encryption key. Client processing remains blocked.")
if onboarding is not None:
    st.session_state.onboarding = onboarding

config: ClientConfig = st.session_state.config
if config.client_id != client_id:
    st.session_state.clear()
    st.session_state.authenticated = True
    st.session_state.bound_client_id = client_id
    st.session_state.config = preset("saas", client_id)
    st.session_state.raw = None
    st.session_state.trained = None
    st.session_state.risk = None
    st.session_state.actions = None
    st.rerun()

if st.sidebar.button("Sign out"):
    st.session_state.clear()
    st.rerun()
st.sidebar.caption(f"Client workspace: `{client_id}`")
st.sidebar.caption("Bound to 127.0.0.1 · one client per app process")
if encryption_error:
    st.sidebar.error("Encryption key is invalid. De-identified client processing is disabled.")

pages = ["Overview", "Merchant Operations", "Public Data Operations Demo", "Industry Research", "Data Import and Mapping", "Client Onboarding & Readiness", "Business Configuration", "Data Quality", "Churn Analysis", "Model Training and Evaluation", "Risk Dashboard", "Retention Action Queue", "Export and Run History", "Security & Retention"]
page = st.sidebar.radio("Navigate", pages)


def current_record() -> OnboardingRecord | None:
    return st.session_state.get("onboarding")


def processing_block_reason() -> str | None:
    classification = st.session_state.get("dataset_classification")
    if not classification:
        return "DATA NOT LOADED"
    try:
        assert_processing_allowed(current_record(), st.session_state.config, classification, encryption_available=secure_store is not None)
    except PermissionError as exc:
        return str(exc)
    return None


def clear_model_state() -> None:
    for key in ("trained", "risk", "actions", "human_model_approval"):
        st.session_state.pop(key, None)


def _save_config(updated: ClientConfig) -> Path:
    config_dir = workspace.path("configs")
    config_dir.mkdir(parents=True, exist_ok=True)
    return save_config(updated, workspace.root, secure_store if st.session_state.get("dataset_classification") == "deidentified_client" else None)


if "merchant_orders" not in st.session_state:
    try:
        st.session_state.merchant_orders, st.session_state.merchant_snapshots = load_order_ledger(workspace.root, secure_store) if secure_store else (pd.DataFrame(), [])
    except (ValueError, OSError):
        st.session_state.merchant_orders, st.session_state.merchant_snapshots = pd.DataFrame(), []
        st.session_state.merchant_ledger_error = True


if page == "Public Data Operations Demo":
    st.subheader("Public Data Operations Demo · UCI Online Retail II")
    st.caption("REAL PUBLIC DATA · historical transactions · UCI dataset 502 · CC BY 4.0 · not merchant/live data · no rows leave this local process")
    st.info("This public demo runs order-level retention analytics in memory and does not require a merchant authorization record. It does not write data into the active merchant workspace or prove intervention utility.")
    source_path = ROOT / "data" / "raw_public" / "uci" / "online_retail_II.xlsx"
    if not source_path.exists():
        st.error("UCI workbook unavailable. Use `python tools\\download_uci_online_retail_ii.py` after reviewing DATA_PROVENANCE.md.")
    elif st.button("Load UCI historical transactions and calculate operational metrics", type="primary"):
        try:
            with st.spinner("Reading the two licensed workbook sheets and aggregating historical orders in memory…"):
                sheets = [pd.read_excel(source_path, sheet_name=name, engine="openpyxl") for name in ("Year 2009-2010", "Year 2010-2011")]
                public_orders, public_report = uci_online_retail_orders(pd.concat(sheets, ignore_index=True))
                st.session_state.public_ops_orders, st.session_state.public_ops_report = public_orders, public_report
            st.success("UCI records loaded in memory. No public rows were written to merchant storage.")
        except (ValueError, OSError, FileNotFoundError):
            st.error("UCI workbook failed validation; no merchant workspace data was changed.")
    if st.session_state.get("public_ops_orders") is not None:
        public_orders = st.session_state.public_ops_orders
        public_report = st.session_state.public_ops_report
        threshold = st.number_input("Inactivity threshold (days)", min_value=1, max_value=3650, value=90, key="public_ops_threshold")
        public_as_of = public_orders.order_timestamp.max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        public_metrics = retention_metrics(public_orders, as_of=public_as_of, inactive_days=int(threshold))
        st.caption(f"Source coverage {public_report['coverage_start']} to {public_report['coverage_end']} · as-of {public_as_of.date()} · historical only")
        st.write({"source_line_rows": public_report["source_line_rows"], "eligible_order_rows": public_report["purchase_orders"], "cancelled_order_rows": public_report["cancelled_orders"], "missing_customer_source_rows_excluded": public_report["missing_customer_source_rows_excluded"], "gross_purchase_amount_GBP": public_report["gross_purchase_amount"], "net_revenue_GBP": public_report["net_revenue"], "customers": public_metrics["eligible_customer_count"], "repeat_customers": public_metrics["repeat_customer_count"], "repeat_purchase_rate": public_metrics["repeat_purchase_rate"], "high_value_inactive": public_metrics["high_value_inactive_count"], "overdue_vs_cadence": public_metrics["overdue_customer_count"], "declining_frequency": public_metrics["declining_frequency_count"], "cohort_rows": len(public_metrics["cohorts"])})
        st.markdown("#### Aggregate customer-segment value")
        st.dataframe(pd.DataFrame(public_metrics["segment_summary"]), width="stretch", hide_index=True)
        st.markdown("#### Aggregate source country counts and value")
        st.dataframe(pd.DataFrame(public_metrics["business_segment_summary"]), width="stretch", hide_index=True)
        cohort_export = pd.DataFrame(public_metrics["cohorts"])
        st.download_button("Download aggregate UCI cohort table", cohort_export.to_csv(index=False).encode("utf-8-sig"), file_name="uci_online_retail_ii_operational_cohorts.csv", mime="text/csv")
        st.caption("UCI provenance: DATA_PROVENANCE.md. Customer IDs are provider pseudonyms, not proof of anonymity. These historical descriptive rules are not a model approval, churn label, or causal treatment estimate.")

elif page == "Merchant Operations":
    st.subheader("Merchant Operations · order history and retention rules")
    st.caption(f"MERCHANT-OWNED DATA MODE · workspace `{client_id}` · local only · unvalidated for external customer use until authorized merchant acceptance")
    st.warning("Use only order-level files you are authorized to process. Customer IDs must already be pseudonymous. The app blocks direct-identifier column names, stores accepted order history encrypted, and does not send outreach or write to a CRM.")
    if secure_store is None:
        st.error("Merchant data is disabled until CIP_ENCRYPTION_KEY is a valid Fernet key held outside this project. No merchant upload is accepted.")
    else:
        try:
            auth = st.session_state.get("merchant_authorization") or load_merchant_authorization(workspace.root, secure_store)
            st.session_state.merchant_authorization = auth
        except (ValueError, OSError):
            auth = None
            st.error("Saved merchant authorization cannot be opened with this key. Imports remain blocked.")
        with st.expander("Data-use authorization record", expanded=auth is None):
            st.caption("Record the permission reference and named owner before import. This local record is an operator attestation; it is not legal advice or independent verification.")
            with st.form("merchant_authorization_form"):
                owner_name = st.text_input("Authorized data owner")
                auth_reference = st.text_input("Permission / agreement / ticket reference")
                authorized_use = st.text_area("Authorized purpose (for example, local retention analysis by the merchant's operations team)")
                permission_confirmed = st.checkbox("I have authority to process this merchant's transaction history for the purpose above")
                pseudonymous_confirmed = st.checkbox("Customer IDs are stable pseudonymous identifiers and do not encode contact details")
                no_identifiers_confirmed = st.checkbox("The file contains no customer names, email, phone, postal address, or other direct identifiers")
                validity_days = st.number_input("Authorization validity (days)", min_value=1, max_value=365, value=90)
                save_authorization = st.form_submit_button("Save encrypted authorization record")
            if save_authorization:
                try:
                    record = new_merchant_authorization(client_id=client_id, owner_name=owner_name, reference=auth_reference, use=authorized_use, permission=permission_confirmed, pseudonymous=pseudonymous_confirmed, no_identifiers=no_identifiers_confirmed, validity_days=int(validity_days))
                    record.assert_current(client_id)
                    path = save_merchant_authorization(workspace.root, secure_store, record)
                    st.session_state.merchant_authorization = record
                    st.success(f"Authorization saved encrypted as {path.name}; valid through {record.expires_at.date()}.")
                except (ValueError, PermissionError):
                    st.error("Authorization record is incomplete or invalid; no merchant data was accepted.")
        auth = st.session_state.get("merchant_authorization")
        authorized = False
        if auth:
            try:
                auth.assert_current(client_id)
                authorized = True
                st.success(f"Current authorization · owner: {auth.owner_name} · reference: {auth.authorization_reference} · expires: {auth.expires_at.date()}")
            except PermissionError as exc:
                st.error(str(exc))
        if st.session_state.get("merchant_ledger_error"):
            st.error("Encrypted order history could not be opened. Check the configured key; the app did not overwrite the saved ledger.")
        uploaded = st.file_uploader("Authorized order-level CSV or XLSX (maximum 25 MiB)", type=["csv", "xlsx"], disabled=not authorized or bool(st.session_state.get("merchant_ledger_error")), key="merchant_order_upload")
        if uploaded and authorized:
            try:
                upload_bytes = uploaded.getvalue()
                source = load_merchant_file(uploaded)
                st.write("Source columns:", list(map(str, source.columns)))
                mapping: dict[str, str] = {}
                for canonical in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS):
                    candidates = {"customer_id": ["customer_id", "customer id", "customer", "client_id", "merchant_customer_key", "customer_key"], "order_id": ["order_id", "order id", "invoice", "invoice_no", "transaction_id", "order_reference"], "order_timestamp": ["order_timestamp", "order date", "order_date", "timestamp", "invoicedate", "ordered_at"], "order_status": ["order_status", "status", "state", "fulfillment_state"], "order_amount": ["order_amount", "amount", "total", "revenue", "order value", "total_gbp", "total_value"], "product_id": ["product_id", "sku", "stockcode", "item_sku"], "product_category": ["product_category", "category"], "refund_amount": ["refund_amount", "refund", "returned_gbp"], "currency": ["currency", "order_currency"], "customer_segment": ["customer_segment", "segment", "merchant_tier"]}.get(canonical, [])
                    normalized = {str(col).strip().lower(): str(col) for col in source.columns}
                    default = next((normalized[c] for c in candidates if c in normalized), None)
                    choices = list(map(str, source.columns))
                    if canonical in OPTIONAL_FIELDS:
                        choices = ["— Do not map —", *choices]
                        selected = st.selectbox(f"Optional: map {canonical}", choices, index=(choices.index(default) if default else 0), key=f"merchant_map_{canonical}")
                        if selected != "— Do not map —":
                            mapping[canonical] = selected
                    else:
                        selected = st.selectbox(f"Map {canonical}", choices, index=choices.index(default) if default else 0, key=f"merchant_map_{canonical}")
                        mapping[canonical] = selected
                st.caption("Map every observed order status explicitly. Unknown or blocked values stop the import.")
                status_map = {}
                observed_statuses = sorted(source[mapping["order_status"]].dropna().astype(str).str.strip().str.lower().unique())
                for observed in observed_statuses:
                    normalized_status = observed.replace("-", "_").replace(" ", "_")
                    default_group = "purchase" if normalized_status in {"paid", "complete", "completed", "shipped", "delivered", "fulfilled", "successful", "success"} else "cancelled" if normalized_status in {"cancelled", "canceled", "void", "voided"} else "refunded" if normalized_status in {"refunded", "returned", "return", "partially_refunded", "partial_refund"} else "block import"
                    choice = st.selectbox(f"Status `{observed}` means", ["purchase", "cancelled", "refunded", "block import"], index=["purchase", "cancelled", "refunded", "block import"].index(default_group), key=f"merchant_status_{normalized_status}")
                    status_map[observed] = choice
                import_clicked = st.button("Validate and import orders", type="primary", key="merchant_import_button")
                if import_clicked:
                    auth.assert_current(client_id)
                    incoming, report = normalize_orders(source, mapping, status_map=status_map)
                    merged, added = merge_orders(st.session_state.merchant_orders, incoming)
                    st.session_state.pending_merchant_import = {"incoming": incoming, "merged": merged, "added": added, "report": report, "file_bytes": upload_bytes, "source_hash": __import__("hashlib").sha256(upload_bytes).hexdigest()}
            except (ValueError, PermissionError, OSError):
                st.error("Import blocked by schema, privacy, reconciliation, or workspace validation. Existing order history was not changed.")
        pending = st.session_state.get("pending_merchant_import")
        if pending:
            if uploaded and pending["source_hash"] != __import__("hashlib").sha256(uploaded.getvalue()).hexdigest():
                st.session_state.pop("pending_merchant_import", None)
                pending = None
        if pending:
            st.markdown("#### Review before encrypted ledger commit")
            st.write({**pending["report"], "new_orders_to_add": pending["added"], "ledger_orders_after_commit": len(pending["merged"])})
            reviewed = st.checkbox("I reviewed field mapping, status mapping, duplicate handling, currency, and order/revenue reconciliation")
            if st.button("Commit reviewed import to encrypted merchant history", type="primary", disabled=not reviewed, key="merchant_import_commit"):
                try:
                    auth.assert_current(client_id)
                    snapshots = add_import_snapshot(st.session_state.merchant_snapshots, pending["file_bytes"], pending["report"], pending["added"])
                    save_order_ledger(workspace.root, secure_store, pending["merged"], snapshots)
                    st.session_state.merchant_orders, st.session_state.merchant_snapshots = pending["merged"], snapshots
                    st.session_state.pop("pending_merchant_import", None)
                    append_safe_audit_event(workspace.root, "merchant_import", client_id)
                    st.success(f"Reviewed import committed · {pending['added']:,} new orders · {pending['report']['exact_duplicate_rows_removed']:,} exact duplicate rows removed.")
                    st.rerun()
                except (ValueError, PermissionError, OSError):
                    st.error("Import commit failed closed. Existing encrypted order history was not overwritten.")
        orders = st.session_state.merchant_orders
        if not orders.empty:
            st.markdown("### Operational analysis")
            max_order_date = orders.order_timestamp.max().date()
            as_of_date = st.date_input("Reporting as-of date (future orders excluded)", value=max_order_date, max_value=max_order_date, key="merchant_as_of")
            as_of = pd.Timestamp(as_of_date).tz_localize("UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            inactive_days = st.number_input("Inactivity threshold (days)", min_value=1, max_value=3650, value=90, key="merchant_inactive_days")
            c360 = customer_360(orders, as_of=as_of, inactive_days=int(inactive_days))
            metrics = retention_metrics(orders, as_of=as_of, inactive_days=int(inactive_days))
            st.caption(f"Coverage: {orders.order_timestamp.min().date()} to {orders.order_timestamp.max().date()} · reporting as-of: {as_of_date} · {len(st.session_state.merchant_snapshots)} source snapshot(s). Inactivity is a configurable business rule, not contractual churn.")
            with st.expander("Encrypted source import history"):
                st.dataframe(pd.DataFrame(st.session_state.merchant_snapshots), width="stretch", hide_index=True)
            st.write({"eligible_customers": metrics["eligible_customer_count"], "repeat_customers": metrics["repeat_customer_count"], "repeat_purchase_rate": metrics["repeat_purchase_rate"], "high_value_inactive": metrics["high_value_inactive_count"], "overdue_vs_cadence": metrics["overdue_customer_count"], "declining_frequency": metrics["declining_frequency_count"], "repeat_rate_denominator": metrics["repeat_rate_definition"]})
            st.markdown("#### Customer 360 and RFM")
            st.dataframe(pd.DataFrame(metrics["segment_summary"]), width="stretch", hide_index=True)
            if metrics["business_segment_summary"]:
                st.markdown("#### Merchant customer segment counts and value")
                st.dataframe(pd.DataFrame(metrics["business_segment_summary"]), width="stretch", hide_index=True)
            segment_filter = st.multiselect("RFM segment filter", sorted(c360.rfm_segment.unique()))
            shown = c360.loc[c360.rfm_segment.isin(segment_filter)] if segment_filter else c360
            st.dataframe(shown, width="stretch", hide_index=True)
            st.markdown("#### Cohort retention")
            cohort_frame = pd.DataFrame(metrics["cohorts"])
            if not cohort_frame.empty:
                st.dataframe(cohort_frame, width="stretch", hide_index=True)
            else:
                st.info("No eligible cohort periods in the current reporting window.")
            st.markdown("#### Monthly trend and imported-period comparison")
            trends = monthly_summary(orders)
            st.line_chart(trends.set_index("month")["revenue"], width="stretch")
            st.caption("Monthly order counts, customers, and revenue are historical aggregates. Partial months and seasonal change are not adjusted.")
            st.dataframe(trends, width="stretch", hide_index=True)
            if len(trends) >= 2:
                current, previous = trends.iloc[-1], trends.iloc[-2]
                st.write({"latest_month": current["month"], "previous_month": previous["month"], "order_change": int(current.orders - previous.orders), "revenue_change": round(float(current.revenue - previous.revenue), 2), "customer_change": int(current.customers - previous.customers)})
            st.markdown("#### Controlled exports")
            from churn_intelligence.exports import _spreadsheet_safe
            st.download_button("Download aggregate monthly report", trends.to_csv(index=False).encode("utf-8-sig"), file_name="merchant_monthly_aggregate.csv", mime="text/csv")
            export_intent = st.checkbox("I intend to export pseudonymous customer-level 360 data under the recorded authorization")
            export_confirm = st.checkbox("I confirm I am an authorized operator and will protect the downloaded file")
            if customer_export_authorized(auth, client_id=client_id, export_intent=export_intent, operator_confirmed=export_confirm):
                safe = _spreadsheet_safe(shown)
                payload = safe.to_csv(index=False).encode("utf-8-sig")
                if st.download_button("Download customer-level CSV", payload, file_name="merchant_customer_360.csv", mime="text/csv"):
                    append_safe_audit_event(workspace.root, "customer_export", client_id)
            if st.button("Use actual UCI Online Retail II for public-data operational demo"):
                source_path = ROOT / "data" / "raw_public" / "uci" / "online_retail_II.xlsx"
                try:
                    sheets = [pd.read_excel(source_path, sheet_name=name, engine="openpyxl") for name in ("Year 2009-2010", "Year 2010-2011")]
                    public_orders, public_report = uci_online_retail_orders(pd.concat(sheets, ignore_index=True))
                    st.session_state.public_ops_orders, st.session_state.public_ops_report = public_orders, public_report
                    st.success("UCI Online Retail II loaded for an in-memory public-data operational demo. This is not merchant live data; no public rows were written to the merchant ledger.")
                except (ValueError, OSError, FileNotFoundError):
                    st.error("UCI workbook is unavailable or failed validation. The merchant order ledger was not changed.")
            if st.session_state.get("public_ops_orders") is not None:
                st.caption("REAL PUBLIC DATA · UCI Online Retail II · CC BY 4.0 · historical transaction records · not live merchant data")
                st.json(st.session_state.public_ops_report)
                public_orders = st.session_state.public_ops_orders
                public_as_of = public_orders.order_timestamp.max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
                public_metrics = retention_metrics(public_orders, as_of=public_as_of, inactive_days=int(inactive_days))
                st.write({"public_repeat_purchase_rate": public_metrics["repeat_purchase_rate"], "public_customers": public_metrics["eligible_customer_count"], "public_cohort_rows": len(public_metrics["cohorts"]), "source_license": "CC BY 4.0"})
                st.dataframe(pd.DataFrame(public_metrics["segment_summary"]), width="stretch", hide_index=True)


if page == "Overview":
    st.subheader("Local workspace")
    st.info("DATA NOT LOADED" if st.session_state.raw is None else f"Loaded {len(st.session_state.raw):,} rows · class: {st.session_state.dataset_classification}")
    st.markdown("Synthetic examples are labeled **SYNTHETIC DEMO**. Personal/sensitive uploads are blocked. De-identified client processing requires current documented authorization and encrypted storage.")
    st.write("One local process is bound to one client ID. Use a separate process, token, encryption key, and workspace for each client.")
    st.caption("No customer outreach, CRM writes, account changes, or production decisions are performed or authorized.")
    st.write("Production authorization:", production_state().value)

elif page == "Industry Research":
    st.subheader("Industry Research · public evidence and readiness")
    st.caption("Public research datasets are separately labeled. They are not client production data and do not authorize customer decisions.")
    industry = st.selectbox("Industry", ["ecommerce", "telecom", "saas", "insurance"],
                            format_func=lambda x: {"ecommerce":"E-commerce", "telecom":"Telecom", "saas":"SaaS / Subscription", "insurance":"Insurance"}[x])
    contract = get_industry_research_contract(industry)
    st.info(f"Source status: **{contract.source_status}** · {contract.source_name}")
    st.write("Permission:", contract.permission_status)
    if contract.source_url:
        st.markdown(f"Source: [{contract.source_url}]({contract.source_url})")
    st.write("Business target:", contract.target)
    st.write("Observation contract:", contract.observation_contract)
    with st.expander("Feature dictionary and time-availability contract"):
        st.json(contract.feature_dictionary)
        st.write(contract.time_availability_rules)
        st.write("Quality gates:", contract.quality_gates)
        st.write("Baseline:", contract.baseline)
        st.write("Evaluation:", contract.evaluation_strategy)
    st.warning("Human review only. This view does not approve outreach, CRM writes, account changes, or production intervention.")
    if industry == "ecommerce":
        historical_dir = ROOT / "reports" / "public_data_pilot"
        research_dir = ROOT / "reports" / "industry_research" / "ecommerce"
        workbook_path = ROOT / "data" / "raw_public" / "uci" / "online_retail_II.xlsx"
        if workbook_path.exists():
            st.caption("Official local workbook found; the original Pilot-01/02 reports remain unchanged by the rerun action below.")
            if st.button("Run e-commerce transaction research", type="primary"):
                env = os.environ.copy()
                env.pop("CIP_ACCESS_TOKEN", None)
                env.pop("CIP_ENCRYPTION_KEY", None)
                try:
                    with st.spinner("Processing the public transaction workbook and writing aggregate reports…"):
                        completed = subprocess.run([sys.executable, str(ROOT / "tools" / "run_public_retail_pilot.py"),
                            "--output-dir", str(research_dir)], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=900, check=False)
                    if completed.returncode == 0:
                        st.success("E-commerce research completed. Historical Pilot-01/02 evidence was preserved.")
                    else:
                        st.error("Research run failed validation or processing. Existing historical reports remain unchanged.")
                except (OSError, subprocess.TimeoutExpired):
                    st.error("Research run did not complete. Existing historical reports remain unchanged.")
        metrics_path = research_dir / "public_data_model_metrics.json" if (research_dir / "public_data_model_metrics.json").exists() else historical_dir / "public_data_model_metrics.json"
        quality_path = research_dir / "data_quality_summary.json" if (research_dir / "data_quality_summary.json").exists() else historical_dir / "data_quality_summary.json"
        if metrics_path.exists() and quality_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            quality = json.loads(quality_path.read_text(encoding="utf-8"))
            st.success("REAL_PUBLIC_RESEARCH · UCI Online Retail II · historical Pilot-01 results")
            st.write(f"Target: {metrics['target']}")
            st.write("Historical sample counts:", metrics["sample_counts"]["rows"])
            profile = quality.get("profile", {})
            st.write("Source quality summary:", {key: profile.get(key) for key in ("source_rows_total", "valid_purchase_line_rows", "valid_customer_count", "coverage_start", "coverage_end")})
            st.write("Primary outcome:", metrics["test_metrics"])
            st.download_button("Download aggregate e-commerce metrics JSON", metrics_path.read_bytes(),
                               file_name="uci_online_retail_ii_aggregate_metrics.json", mime="application/json")
            st.download_button("Download aggregate e-commerce quality JSON", quality_path.read_bytes(),
                               file_name="uci_online_retail_ii_aggregate_quality.json", mime="application/json")
            monthly_path = metrics_path.parent / "aggregate_cohort_monthly.csv"
            if monthly_path.exists():
                st.download_button("Download aggregate e-commerce cohorts CSV", monthly_path.read_bytes(),
                                   file_name="uci_online_retail_ii_aggregate_cohorts.csv", mime="text/csv")
            attribution_path = metrics_path.parent / "DATA_PROVENANCE.md"
            if attribution_path.exists():
                st.download_button("Download attributed e-commerce report", attribution_path.read_bytes(),
                                   file_name="uci_online_retail_ii_data_provenance.md", mime="text/markdown")
            st.caption("This 90-day non-repeat proxy is not contractual churn. Results are historical evidence and the previously inspected final test is not a fresh blind holdout.")
        else:
            st.error("REAL_PUBLIC_RESEARCH report is unavailable. The local UCI Online Retail II data and historical outputs are required.")
    elif industry == "telecom":
        source_path = ROOT / "data" / "raw_public" / "uci_iranian_churn" / "source" / "Customer Churn.csv"
        out_dir = ROOT / "reports" / "industry_research" / "telecom"
        st.write("Telecom contract:", contract.observation_contract)
        if not source_path.exists():
            st.error("DATA_NOT_AVAILABLE · place the official UCI CSV in the ignored local data/raw_public/uci_iranian_churn/source/ folder after verifying the source page and checksum.")
        else:
            st.success("REAL_PUBLIC_RESEARCH · official UCI file found locally; no customer-level rows are shown or exported.")
            if st.button("Run telecom snapshot research", type="primary"):
                try:
                    source = load_telecom_csv(source_path)
                    report = run_telecom_research(source)
                    write_aggregate_outputs(report, out_dir)
                    st.session_state.telecom_research_report = report
                    st.success(f"Aggregate research complete · {report['approval_state']}")
                except (ValueError, OSError):
                    st.error("Research workflow blocked by schema or data-quality validation. No customer rows were exported.")
            report = st.session_state.get("telecom_research_report")
            if report:
                st.write("Quality:", report["quality"])
                descriptive = report.get("descriptive") or describe_telecom(load_telecom_csv(source_path))
                st.write("Aggregate descriptive profile:", descriptive)
                st.write("Holdout split:", report["split"])
                st.write("Development CV:", report["development_cv"])
                st.write("Holdout metrics:")
                st.dataframe(holdout_metrics_table(report), width="stretch", hide_index=True)
                st.warning(f"Governance decision: {report['decision']} · not suitable for live customer intervention.")
                st.markdown("### Illustrative retention economics")
                st.caption("Holdout risk concentration is observed for comparison; treatment effect and unit economics are hypothetical. This is not ROI or causal evidence.")
                contact_cost = st.number_input("Assumed contact cost", min_value=0.0, value=3.0, step=0.5, key="telecom_contact_cost")
                contribution_margin = st.number_input("Assumed contribution margin per retained customer", min_value=0.0, value=50.0, step=5.0, key="telecom_margin")
                treatment_effect = st.slider("Hypothetical treatment effect", min_value=0.0, max_value=1.0, value=0.10, step=0.01, key="telecom_effect")
                try:
                    scenario = compare_business_scenarios(report, contact_cost=contact_cost,
                        contribution_margin=contribution_margin, assumed_effect=treatment_effect)
                    st.json(scenario)
                    st.caption("Human review required: reviewer, date, rationale, assumptions, and authorization must be recorded outside this research-only view.")
                except ValueError as exc:
                    st.error(str(exc))
                st.write("Aggregate report files:", [str(p.relative_to(ROOT)) for p in (out_dir / "telecom_metrics.json", out_dir / "telecom_data_quality.json", out_dir / "telecom_descriptive_summary.json", out_dir / "TELECOM_MODEL_VALIDATION.md", out_dir / "telecom_business_scenarios.json", out_dir / "TELECOM_BUSINESS_SCENARIOS.md") if p.exists()])
                for filename, label, mime in [
                    ("telecom_metrics.json", "Download aggregate telecom metrics JSON", "application/json"),
                    ("telecom_data_quality.json", "Download aggregate telecom quality JSON", "application/json"),
                    ("telecom_descriptive_summary.json", "Download telecom descriptive summary", "application/json"),
                    ("TELECOM_MODEL_VALIDATION.md", "Download telecom model validation", "text/markdown"),
                    ("telecom_business_scenarios.json", "Download telecom scenario JSON", "application/json"),
                    ("TELECOM_BUSINESS_SCENARIOS.md", "Download telecom business scenario report", "text/markdown"),
                ]:
                    file_path = out_dir / filename
                    if file_path.exists():
                        st.download_button(label, file_path.read_bytes(), file_name=filename, mime=mime, key=f"telecom_dl_{filename}")
    else:
        st.warning("DATA_NOT_AVAILABLE · this industry has a schema/readiness contract only. No observed dataset or predictive performance is supplied.")
        st.write("Expected fields:", contract.feature_dictionary)
        st.write("Missing readiness:", contract.quality_gates)
        contract_filename = "SAAS_DATA_CONTRACT.md" if industry == "saas" else "INSURANCE_DATA_CONTRACT.md"
        contract_path = ROOT / "reports" / "industry_research" / contract_filename
        if contract_path.exists():
            st.download_button("Download readiness data contract", contract_path.read_bytes(),
                               file_name=contract_filename, mime="text/markdown")

elif page == "Data Import and Mapping":
    st.subheader("Data Import and Mapping")
    industry_options = list(PRESETS)
    current_industry = config.industry_id if config.industry_id in industry_options else "saas"
    industry = st.selectbox("Industry preset", industry_options, index=industry_options.index(current_industry))
    n = st.number_input("Synthetic demo rows", min_value=200, max_value=10000, value=900, step=100)
    st.caption("Synthetic demo is the recommended first workflow. Imported files are never labeled synthetic by this uploader.")
    if st.button("Load synthetic SaaS / industry demo", type="primary"):
        if industry != config.industry_id:
            config = preset(industry, client_id)
            st.session_state.config = config
        st.session_state.source_data = make_demo(industry, int(n))
        st.session_state.raw = st.session_state.source_data.copy()
        st.session_state.dataset_classification = "synthetic_demo"
        st.session_state.uploaded_source_hash = None
        clear_model_state()
        st.rerun()

    upload_class = st.selectbox("Uploaded file classification", ["unclassified_blocked", "deidentified_client", "personal_sensitive"], format_func=lambda x: {"unclassified_blocked":"Unclassified (blocked)", "deidentified_client":"De-identified client fixture", "personal_sensitive":"Personal/sensitive (blocked)"}[x])
    if st.session_state.get("last_upload_class") != upload_class:
        if st.session_state.raw is not None and st.session_state.dataset_classification != "synthetic_demo":
            st.session_state.raw = None
            st.session_state.source_data = None
            st.session_state.dataset_classification = None
            clear_model_state()
        st.session_state.last_upload_class = upload_class
    can_upload = upload_class == "deidentified_client" and secure_store is not None and current_record() is not None and current_record().dataset_classification == "deidentified_client" and readiness(current_record(), config)["state"] == "PILOT_APPROVED_BY_OWNER"
    if encryption_error:
        st.error(encryption_error)
    if upload_class == "personal_sensitive":
        st.error("Personal/sensitive uploads are disabled in this local candidate. The app will not accept or process them.")
    elif upload_class == "unclassified_blocked":
        st.info("Choose a data class. Unclassified files are not accepted.")
    elif not can_upload:
        st.warning("Upload blocked until matching onboarding/owner evidence is current and CIP_ENCRYPTION_KEY is configured.")
    upload = st.file_uploader("Upload an authorized de-identified CSV/XLSX fixture", type=["csv", "xlsx"], disabled=not can_upload, max_upload_size=25)
    if upload is not None and can_upload:
        try:
            payload_hash = __import__("hashlib").sha256(upload.getvalue()).hexdigest()
            if payload_hash != st.session_state.get("uploaded_source_hash"):
                assert_processing_allowed(current_record(), config, "deidentified_client", encryption_available=True)
                frame = load_table(upload)
                st.session_state.source_data = frame.copy()
                st.session_state.raw = map_columns(frame, config.input_column_mapping)
                st.session_state.dataset_classification = "deidentified_client"
                st.session_state.uploaded_source_hash = payload_hash
                clear_model_state()
                append_safe_audit_event(workspace.root, "login_success", client_id)  # event contains no upload details
        except (ValueError, PermissionError, OSError):
            st.error("File import failed validation. No filename, row values, or exception details were written to the audit log.")
    if st.session_state.raw is not None:
        st.write(f"Rows: {len(st.session_state.raw):,} · columns: {len(st.session_state.raw.columns)}")
        if st.session_state.dataset_classification == "synthetic_demo":
            st.success("SYNTHETIC DEMO · generated with a fixed seed")
        else:
            st.info("DE-IDENTIFIED CLIENT DATA · in-memory processing; persisted artifacts are encrypted")
        st.dataframe(st.session_state.raw.head(20), use_container_width=True)

elif page == "Client Onboarding & Readiness":
    st.subheader("Client Onboarding & Readiness")
    st.caption("Authorization must be backed by a document/ticket reference and a named owner. A checkbox alone is not sufficient evidence.")
    old = current_record()
    class_options = ["synthetic_demo", "deidentified_client", "personal_sensitive"]
    klass = st.selectbox("Dataset classification", class_options, index=class_options.index(old.dataset_classification) if old and old.dataset_classification in class_options else 1, format_func=lambda x: {"synthetic_demo":"Synthetic demo", "deidentified_client":"De-identified client", "personal_sensitive":"Personal/sensitive (processing disabled)"}[x])
    objective = st.text_area("Business objective", old.business_objective if old else "")
    use_case = st.text_input("Authorized use case", old.authorized_use_case if old else "")
    source_desc = st.text_area("Dataset source and ownership description", old.dataset_source_description if old else "")
    churn_text = st.text_area("Business churn definition", old.churn_definition if old else "")
    label_provenance = st.text_area("Label provenance / event source", old.label_provenance if old else "")
    observation_window = st.text_input("Observation window / as-of rule", old.observation_window if old else "")
    known_limitations = st.text_area("Known data limitations (enter 'None known' if appropriate)", old.known_data_limitations if old else "")
    horizon = st.number_input("Prediction horizon (days)", min_value=1, max_value=3650, value=old.prediction_horizon_days if old else config.prediction_horizon_days)
    feature_dict_text = st.text_area("Feature dictionary (one `feature = definition` per line)", "\n".join(f"{k} = {v}" for k,v in (old.feature_dictionary.items() if old else [])))
    time_review = st.multiselect("Reviewed as available at observation time", config.allowed_feature_columns, default=[x for x in (old.point_in_time_features_reviewed if old else []) if x in config.allowed_feature_columns])
    capacity = st.number_input("Retention review capacity per cycle", min_value=0, max_value=100000, value=old.retention_capacity if old else 0)
    reviewer = st.text_input("Responsible human reviewer", old.responsible_reviewer if old else "")
    retention_days = st.number_input("Artifact retention (days)", min_value=1, max_value=3650, value=old.retention_days if old else 30)
    owner = st.text_input("Data owner / authorizing person", old.data_owner_name if old else "")
    auth_ref = st.text_input("Reference to documented permission (agreement/ticket ID)", old.authorization_reference if old else "")
    owner_permission = st.checkbox("I reviewed the referenced data-use permission", value=old.data_owner_permission_confirmed if old else False)
    deid_reviewed = st.checkbox("I confirm the fixture was de-identified before this local app received it", value=old.deidentification_reviewed if old else False)
    label_reviewed = st.checkbox("I reviewed the label definition and provenance", value=old.label_contract_reviewed if old else False)
    expiry_days = st.number_input("Authorization validity (days)", min_value=1, max_value=365, value=30)
    if st.button("Save onboarding draft"):
        features = {}
        for line in feature_dict_text.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                features[key.strip()] = value.strip()
        draft = OnboardingRecord(client_id=client_id, industry_id=config.industry_id, business_objective=objective, authorized_use_case=use_case, dataset_source_description=source_desc, dataset_classification=klass, data_owner_name=owner, authorization_reference=auth_ref, churn_definition=churn_text, label_provenance=label_provenance, observation_window=observation_window, known_data_limitations=known_limitations, prediction_horizon_days=int(horizon), feature_dictionary=features, point_in_time_features_reviewed=time_review, retention_capacity=int(capacity), responsible_reviewer=reviewer, retention_days=int(retention_days), data_owner_permission_confirmed=owner_permission, deidentification_reviewed=deid_reviewed, label_contract_reviewed=label_reviewed)
        if klass == "deidentified_client" and secure_store is None:
            st.error("Onboarding evidence is not saved because CIP_ENCRYPTION_KEY is required for de-identified client workspaces.")
        else:
            saved = save_onboarding(draft, str(workspace.root), secure_store if klass == "deidentified_client" else None)
            st.session_state.onboarding = draft
            st.success(f"Onboarding draft saved inside the active workspace: {saved.name}")
    record = current_record()
    if record:
        readiness_report = readiness(record, config)
        st.write("Onboarding state:", readiness_report["state"])
        st.json(readiness_report)
        if record.dataset_classification == "deidentified_client" and readiness_report["state"] == "PILOT_ELIGIBLE_PENDING_AUTHORIZATION":
            if st.button("Record documented owner authorization", type="primary"):
                try:
                    approved_record = authorize_deidentified_pilot(record, config, owner_name=owner, evidence_reference=auth_ref, expiry_days=int(expiry_days), data_owner_permission_confirmed=owner_permission, deidentification_reviewed=deid_reviewed, label_contract_reviewed=label_reviewed)
                    if secure_store is None:
                        raise PermissionError("CIP_ENCRYPTION_KEY is required to persist authorization evidence.")
                    save_onboarding(approved_record, str(workspace.root), secure_store)
                    st.session_state.onboarding = approved_record
                    append_safe_audit_event(workspace.root, "pilot_authorized", client_id)
                    st.success("PILOT_APPROVED_BY_OWNER · local attestation recorded; legal validity was not independently verified.")
                except (ValueError, PermissionError) as exc:
                    st.error(str(exc))

elif page == "Business Configuration":
    st.subheader("Business Configuration")
    st.caption(f"This process is bound to `{client_id}`. Change CIP_CLIENT_ID and use a separate process/workspace to switch clients.")
    industries = list(PRESETS)
    current_industry = config.industry_id if config.industry_id in industries else "saas"
    industry_options = industries + ["custom"]
    industry = st.selectbox("Industry", industry_options, index=industry_options.index(current_industry))
    custom_industry = st.text_input("Custom industry ID", config.industry_id if config.industry_id not in PRESETS else "") if industry == "custom" else ""
    if st.session_state.source_data is not None:
        source_columns = list(st.session_state.source_data.columns)
        old_map = config.input_column_mapping
        entity_source = st.selectbox("Map source entity ID", source_columns, index=source_columns.index(old_map.get("customer_id", config.entity_id_column)) if old_map.get("customer_id", config.entity_id_column) in source_columns else 0)
        date_source = st.selectbox("Map source observation date", source_columns, index=source_columns.index(old_map.get("observation_date", config.event_date_column)) if old_map.get("observation_date", config.event_date_column) in source_columns else min(1, len(source_columns)-1))
        label_mode = st.selectbox("Churn label construction", ["Explicit matured historical label", "Churn event date within horizon", "No valid outcome label (descriptive only)"], index=0 if config.churn_definition.kind == "explicit_historical_label" and config.churn_definition.label_column else (1 if config.churn_definition.kind == "event_within_horizon" else 2))
        label_options = ["(no valid historical label)"] + source_columns
        old_label = config.input_column_mapping.get("churn_within_horizon", config.churn_definition.label_column)
        if label_mode == "Churn event date within horizon":
            outcome_source = st.selectbox("Source churn event date", source_columns, index=source_columns.index(config.churn_definition.outcome_date_column) if config.churn_definition.outcome_date_column in source_columns else 0)
            label_source = "(event date)"
        else:
            outcome_source = None
            label_source = st.selectbox("Map source historical label", label_options, index=label_options.index(old_label) if old_label in source_columns else 0)
        map_json_default = json.dumps(config.input_column_mapping, indent=2)
    else:
        label_mode = "Explicit matured historical label" if config.churn_definition.label_column else "No valid outcome label (descriptive only)"
        entity_source = config.input_column_mapping.get("customer_id", "customer_id")
        date_source = config.input_column_mapping.get("observation_date", "observation_date")
        label_source = config.input_column_mapping.get("churn_within_horizon", config.churn_definition.label_column or "")
        outcome_source = config.churn_definition.outcome_date_column or ""
        map_json_default = json.dumps(config.input_column_mapping, indent=2)
    if st.session_state.source_data is None:
        map_json_text = st.text_area("Canonical field → source column mapping (JSON; no code is executed)", map_json_default, height=140)
    else:
        map_json_text = ""
    horizon = st.number_input("Prediction horizon (days)", min_value=1, max_value=3650, value=config.prediction_horizon_days)
    value_col = st.text_input("Business value column", config.value_metric or "")
    candidates = list(st.session_state.raw.columns) if st.session_state.raw is not None else config.allowed_feature_columns
    features = st.multiselect("Allowed point-in-time feature columns", candidates, default=[f for f in config.allowed_feature_columns if f in candidates])
    excluded_candidates = list(st.session_state.raw.columns) if st.session_state.raw is not None else sorted(set(config.excluded_feature_columns) | set(config.allowed_feature_columns))
    excluded_features = st.multiselect("Explicitly excluded columns", excluded_candidates, default=[f for f in config.excluded_feature_columns if f in excluded_candidates])
    segment_candidates = list(st.session_state.raw.columns) if st.session_state.raw is not None else sorted(set(config.business_segment_columns) | set(config.allowed_feature_columns))
    segment_columns = st.multiselect("Optional business segment columns", segment_candidates, default=[f for f in config.business_segment_columns if f in segment_candidates])
    st.checkbox("Require matured outcome windows before training (mandatory model safeguard)", value=True, disabled=True)
    matured_required = True
    version = st.text_input("Configuration version", config.configuration_version)
    if st.button("Validate and save configuration"):
        try:
            chosen_industry = custom_industry.strip().lower() if industry == "custom" else industry
            updated = preset(industry, client_id) if industry != "custom" else ClientConfig(industry_id=chosen_industry, client_id=client_id)
            if st.session_state.source_data is not None:
                mapping = dict(config.input_column_mapping)
                mapping.update({"customer_id": entity_source, "observation_date": date_source})
                if label_source and label_source not in {"(no valid historical label)", "(event date)"}:
                    mapping["churn_within_horizon"] = label_source
            else:
                mapping = json.loads(map_json_text or "{}")
                if not isinstance(mapping, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not k or not v for k,v in mapping.items()):
                    raise ValueError("Mapping must be a JSON object of nonempty string column names.")
            updated.input_column_mapping = mapping
            updated.entity_id_column = "customer_id"
            updated.event_date_column = "observation_date"
            updated.prediction_horizon_days = int(horizon)
            if label_mode == "Churn event date within horizon":
                if st.session_state.source_data is None:
                    outcome_col = "churn_event_date"
                    mapping[outcome_col] = outcome_source
                else:
                    outcome_col = "churn_event_date"
                    mapping[outcome_col] = outcome_source
                updated.churn_definition = ChurnDefinition(kind="event_within_horizon", outcome_date_column=outcome_col)
            else:
                updated.churn_definition = ChurnDefinition(kind="explicit_historical_label", label_column="churn_within_horizon" if label_source and label_source != "(no valid historical label)" else None)
            updated.allowed_feature_columns = features
            updated.excluded_feature_columns = excluded_features
            updated.business_segment_columns = segment_columns
            updated.matured_outcome_required = matured_required
            updated.value_metric = value_col or None
            updated.configuration_version = version
            if st.session_state.source_data is not None:
                st.session_state.raw = map_columns(st.session_state.source_data, mapping)
            path = _save_config(updated)
            st.session_state.config = updated
            clear_model_state()
            st.success(f"Validated configuration saved: {path}")
        except Exception:
            st.error("Configuration is incomplete or invalid. Review the selected columns and JSON mapping.")

elif page == "Data Quality":
    st.subheader("Data Quality")
    if st.session_state.raw is None:
        st.warning("DATA NOT LOADED")
    elif reason := processing_block_reason():
        st.error(f"PROCESSING BLOCKED · {reason}")
    else:
        quality = validate_data(st.session_state.raw, config)
        _, label_reason = build_labels(st.session_state.raw, config)
        quality["label_construction"] = {"status": "READY" if label_reason is None else "DESCRIPTIVE ONLY", "reason": label_reason}
        if quality["critical_failures"]:
            st.error("DATA QUALITY FAILED · critical failures block training and scoring")
        else:
            st.success("Data checks passed; inspect warnings before use.")
        st.json(quality)

elif page == "Churn Analysis":
    st.subheader("Historical Churn Analysis")
    if st.session_state.raw is None:
        st.warning("DATA NOT LOADED")
    elif reason := processing_block_reason():
        st.error(f"PROCESSING BLOCKED · {reason}")
    else:
        labeled, reason = build_labels(st.session_state.raw, config)
        if reason:
            st.warning(f"DESCRIPTIVE ONLY · {reason}")
        else:
            st.json(descriptive_metrics(labeled, config))
            if "_label" in labeled:
                chart = labeled.dropna(subset=["_label"]).assign(_month=pd.to_datetime(labeled[config.event_date_column], utc=True).dt.strftime("%Y-%m"))
                st.bar_chart(chart.groupby("_month")["_label"].mean(), width="stretch")
        st.caption("Historical rates describe configured labels and matured windows; they are not causal explanations.")

elif page == "Model Training and Evaluation":
    st.subheader("Model Training and Evaluation")
    if st.session_state.raw is None:
        st.warning("DATA NOT LOADED")
    elif reason := processing_block_reason():
        st.error(f"TRAINING BLOCKED · {reason}")
    else:
        quality = validate_data(st.session_state.raw, config)
        labeled, label_reason = build_labels(st.session_state.raw, config)
        record = current_record()
        feature_report = validate_feature_governance(config, list(st.session_state.raw.columns), dataset_is_synthetic=st.session_state.dataset_classification == "synthetic_demo", reviewed_point_in_time_features=record.point_in_time_features_reviewed if record else [])
        if quality["critical_failures"]:
            st.error("Training blocked by critical data-quality failures.")
        elif label_reason:
            st.warning(f"DESCRIPTIVE ONLY · {label_reason}")
        elif not feature_report["ready"]:
            st.error("Feature governance failed: " + "; ".join(feature_report["reasons"]))
        else:
            if st.button("Train baseline and Logistic Regression", type="primary"):
                try:
                    deid = st.session_state.dataset_classification == "deidentified_client"
                    result = train_and_evaluate(labeled, config.allowed_feature_columns, date_col=config.event_date_column, entity_col=config.entity_id_column, gates=config.model_quality_gates, dataset_classification=st.session_state.dataset_classification, data_authorized=(not deid or (record is not None and readiness(record, config)["state"] == "PILOT_APPROVED_BY_OWNER")), client_id=client_id)
                    st.session_state.trained = result
                    if result.approval_state == ApprovalState.LOCAL_DEMO_APPROVED.value:
                        save_model(result, workspace.path("models", f"{result.model_version}.joblib"), {"client_id": client_id, "configuration_version": config.configuration_version, "dataset_classification": "synthetic_demo", "input_sha256": dataframe_hash(st.session_state.raw), "metrics": result.metrics}, secure_store)
                except (PermissionError, ValueError):
                    st.error("Training blocked by data authorization or validation requirements.")
            result = st.session_state.get("trained")
            if result:
                st.write(result.status)
                st.json({"approval_state": result.approval_state, "technical_gate_passed": result.technical_gate_passed, "reasons": result.reasons, "metrics": result.metrics})
                st.caption("Baseline is a prior-probability DummyClassifier. Synthetic approval applies to LOCAL DEMO only. Production is not authorized.")
                if result.approval_state == ApprovalState.LOCAL_DEMO_APPROVED.value:
                    st.success("MODEL APPROVED FOR LOCAL DEMO")
                elif result.technical_gate_passed and st.session_state.dataset_classification == "deidentified_client":
                    st.warning("PILOT REVIEW REQUIRED · technical gates do not replace explicit owner approval")
                    with st.form("pilot_model_approval"):
                        approval_reviewer = st.text_input("Model approval reviewer")
                        approval_reference = st.text_input("Model review / approval reference")
                        submit_approval = st.form_submit_button("Approve model for this local pilot")
                    if submit_approval:
                        try:
                            record = current_record()
                            assert_processing_allowed(record, config, "deidentified_client", encryption_available=secure_store is not None)
                            review = approve_pilot_model(result, reviewer=approval_reviewer, reference=approval_reference, data_authorized=True)
                            st.session_state.human_model_approval = review
                            secure_store.write_bytes(workspace.path("models", "owner_model_approval.json"), review.model_dump_json(indent=2).encode())
                            save_model(result, workspace.path("models", f"{result.model_version}.joblib"), {"client_id": client_id, "configuration_version": config.configuration_version, "dataset_classification": "deidentified_client", "authorization_reference": record.authorization_reference, "model_approval_reference": review.approval_reference, "input_sha256": dataframe_hash(st.session_state.raw), "metrics": result.metrics}, secure_store)
                            append_safe_audit_event(workspace.root, "model_approved", client_id)
                            st.success("PILOT_APPROVED_BY_OWNER · one client, local scope; production is not authorized")
                        except (PermissionError, ValueError):
                            st.error("Model approval failed closed. Verify current authorization and provide a valid reviewer/reference.")
                elif not result.technical_gate_passed:
                    st.warning("MODEL TRAINED / NOT APPROVED")

elif page == "Risk Dashboard":
    st.subheader("Customer Risk Dashboard")
    result = st.session_state.get("trained")
    raw = st.session_state.raw
    if raw is None:
        st.warning("DATA NOT LOADED")
    elif reason := processing_block_reason():
        st.error(f"SCORING BLOCKED · {reason}")
    elif not result or not risk_scoring_allowed(ApprovalState(result.approval_state)):
        st.warning("DESCRIPTIVE ONLY · no model approval for this data scope; production-style risk estimates are suppressed.")
    else:
        labeled, _ = build_labels(raw, config)
        population = labeled[labeled["_label"].isna()].copy()
        if population.empty:
            st.warning("No scoring population with unknown outcomes is available.")
        else:
            risk = score_customers(result, population, config.configuration_version, config.prediction_horizon_days, config.entity_id_column, config.value_metric, expected_client_id=client_id)
            st.caption("Estimated churn risk is separate from business value. Exposure is an estimate, not guaranteed revenue loss.")
            st.dataframe(risk, width="stretch")
            st.session_state.risk = risk

elif page == "Retention Action Queue":
    st.subheader("Retention Action Queue")
    if reason := processing_block_reason():
        st.error(f"ACTION QUEUE BLOCKED · {reason}")
    elif st.session_state.get("risk") is None:
        st.info("Create an approved local/demo or owner-approved pilot scoring list first.")
    else:
        actions = recommend_actions(st.session_state.risk, config.retention_action_rules)
        st.dataframe(actions, width="stretch")
        st.caption("Suggestions only. They are not sent automatically; a responsible operator reviews them before any customer contact.")
        st.session_state.actions = actions

elif page == "Export and Run History":
    st.subheader("Export and Run History")
    if st.session_state.raw is None:
        st.warning("DATA NOT LOADED")
    elif reason := processing_block_reason():
        st.error(f"EXPORT BLOCKED · {reason}")
    elif st.button("Export reports and create audit manifest"):
        quality = validate_data(st.session_state.raw, config)
        labeled, label_reason = build_labels(st.session_state.raw, config)
        if quality["critical_failures"]:
            st.error("Export blocked by critical data-quality failures.")
        else:
            descriptive = descriptive_metrics(labeled, config)
            result = st.session_state.get("trained")
            risk = st.session_state.get("risk") if result and result.approved else None
            actions = st.session_state.get("actions") if risk is not None else None
            metrics = result.metrics if result else {"status": "DESCRIPTIVE ONLY", "reason": label_reason or "Model not trained"}
            export_payloads = render_export_files(descriptive=descriptive, quality=quality, metrics=metrics, config=config.model_dump(mode="json"), risks=risk, actions=actions)
            try:
                exports = export_run(workspace.root, descriptive=descriptive, quality=quality, metrics=metrics, config=config.model_dump(mode="json"), risks=risk, actions=actions, secure_store=secure_store if st.session_state.dataset_classification == "deidentified_client" else None)
                manifest = write_manifest(workspace.root, config_version=config.configuration_version, input_hash=dataframe_hash(st.session_state.raw), row_counts={"input": len(st.session_state.raw), "labeled": int(labeled["_label"].notna().sum()) if "_label" in labeled else 0}, validation=quality, metrics=metrics, exports=list(exports.values()), model_version=result.model_version if result else None, secure_store=secure_store if st.session_state.dataset_classification == "deidentified_client" else None)
                st.success(f"Run manifest saved: {manifest}")
                st.json(exports)
                for name, payload in export_payloads.items():
                    st.download_button(f"Download {name}", payload, file_name=name, mime="application/octet-stream", key=f"download_{name}")
            except (ValueError, PermissionError, OSError):
                st.error("Export failed closed. Verify the active client workspace and encryption configuration.")
        st.write("Local run history", [str(p.name) for p in workspace.path("runs").glob("manifest.json*")])

elif page == "Security & Retention":
    st.subheader("Security, Retention, Backup & Restore")
    st.write({"active_client": client_id, "server_binding": "127.0.0.1", "authentication": "operator token required", "production_authorization": production_state().value, "encrypted_workspace": secure_store is not None, "dataset_classification": st.session_state.get("dataset_classification")})
    st.info("Personal/sensitive customer data processing is disabled. De-identified client processing requires encrypted artifacts and current owner evidence. Uploaded tables are not written to disk by the app.")
    old_record = current_record()
    retention_days = old_record.retention_days if old_record else 30
    retention_ref = st.text_input("Retention policy reference", old_record.authorization_reference if old_record else "")
    retention = RetentionPolicy(retention_days=retention_days, owner_reference=retention_ref)
    if st.button("Preview expired artifact purge"):
        candidates = plan_expired_artifact_purge(workspace, retention)
        st.session_state.retention_candidates = [str(x.relative_to(workspace.root)) for x in candidates]
    if "retention_candidates" in st.session_state:
        st.write("Expired artifacts:", st.session_state.retention_candidates)
        confirmed = st.checkbox("I confirm deletion of only the listed expired artifacts from this client workspace")
        if st.button("Purge listed expired artifacts", disabled=not confirmed):
            deleted = purge_expired_artifacts(workspace, retention, confirmed=confirmed)
            st.session_state.pop("retention_candidates", None)
            append_safe_audit_event(workspace.root, "retention_purge", client_id)
            st.success(f"Purged {len(deleted)} expired artifacts from the active workspace.")
    if secure_store is None:
        st.warning("Encrypted backup/restore and de-identified client processing require a valid external CIP_ENCRYPTION_KEY.")
    else:
        if st.button("Create encrypted workspace backup"):
            try:
                name = f"backup-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.cipbackup"
                path = create_encrypted_backup(workspace, secure_store, name)
                append_safe_audit_event(workspace.root, "artifact_backup", client_id)
                st.success(f"Encrypted backup created: {path.name}")
            except (ValueError, OSError):
                st.error("Backup failed its workspace or integrity checks.")
        st.caption("Restore is a command-line operation restricted to an empty workspace with the same client ID and key; see OPERATIONS_RUNBOOK.md.")

st.sidebar.markdown("---")
st.sidebar.caption("LOCAL COMMERCIAL CANDIDATE · NOT RELEASE READY")
