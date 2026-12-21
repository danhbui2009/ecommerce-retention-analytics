import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from churn_intelligence.actions import recommend_actions
from churn_intelligence.audit import dataframe_hash, write_manifest
from churn_intelligence.config import ClientConfig, ChurnDefinition, ModelQualityGates, Rule, RetentionActionRule, load_config, preset, save_config
from churn_intelligence.data import build_labels, descriptive_metrics, load_table, map_columns, validate_data
from churn_intelligence.exports import export_run
from churn_intelligence.modeling import score_customers, temporal_split, train_and_evaluate
from churn_intelligence.synthetic import make_demo


def test_configuration_presets_and_overrides_roundtrip(tmp_path):
    cfg = preset("saas", "client-a")
    assert cfg.industry_id == "saas" and cfg.client_id == "client-a"
    assert preset("ecommerce").entity_type == "customer"
    assert load_config(save_config(cfg, tmp_path)) == cfg
    assert ClientConfig(industry_id="custom_retail", client_id="x").industry_id == "custom_retail"
    with pytest.raises(ValidationError):
        ClientConfig(industry_id="../outside", client_id="x")
    with pytest.raises(ValidationError):
        ClientConfig(industry_id="saas", client_id="x", matured_outcome_required=False)
    with pytest.raises(ValidationError):
        Rule(field="x", operator="exec", value="anything")


def test_column_mapping_and_duplicate_detection():
    frame = pd.DataFrame({"id": ["a", "a"], "date": ["2025-01-01", "2025-01-01"]})
    mapped = map_columns(frame, {"customer_id": "id", "observation_date": "date"})
    report = validate_data(mapped, preset("saas"))
    assert "customer_id" in mapped and report["status"] == "DATA QUALITY FAILED"
    assert any(c["check"] == "duplicate_entity_observation" for c in report["checks"])


def test_streamlit_uploaded_file_loading():
    upload = BytesIO(b"customer_id,observation_date\na,2025-01-01\n")
    upload.name = "fixture.csv"
    loaded = load_table(upload)
    assert loaded.iloc[0].to_dict() == {"customer_id": "a", "observation_date": "2025-01-01"}


def test_invalid_dates_and_required_columns():
    frame = pd.DataFrame({"customer_id": ["x"], "observation_date": ["bad"]})
    report = validate_data(frame, preset("saas"))
    assert report["critical_failures"] >= 1
    assert any(c["check"] == "invalid_timestamps" for c in report["checks"])


def test_label_maturity_and_descriptive_fallback():
    cfg = preset("saas")
    df = pd.DataFrame({"customer_id": ["a", "b"], "observation_date": ["2025-01-01", "2025-02-10"], "churn_within_horizon": [1, 0]})
    out, reason = build_labels(df, cfg, as_of="2025-03-20")
    assert reason is None and out["_label"].tolist() == [1, 0]
    fresh = df.assign(observation_date="2026-11-01")
    _, reason = build_labels(fresh, cfg, as_of="2026-11-20")
    assert reason is not None
    absent = preset("saas"); absent.churn_definition.label_column = "missing"
    _, reason = build_labels(df, absent)
    assert "unavailable" in reason


def test_event_date_labeling_observation_and_horizon_boundaries():
    cfg = preset("saas")
    cfg.churn_definition = ChurnDefinition(kind="event_within_horizon", outcome_date_column="cancelled_at")
    cfg.prediction_horizon_days = 30
    frame = pd.DataFrame({"customer_id": ["a", "b", "c", "d"], "observation_date": ["2025-01-01"]*4, "cancelled_at": ["2025-01-01", "2025-01-31", "2025-02-01", None]})
    out, reason = build_labels(frame, cfg, as_of="2025-03-01")
    assert reason is None
    assert out["_label"].tolist() == [1, 1, 0, 0]
    broken = frame.assign(cancelled_at=["2024-12-01", "bad", "2025-02-01", None])
    quality = validate_data(broken, cfg)
    assert quality["critical_failures"] >= 1
    assert any(c["check"] == "outcome_before_observation" for c in quality["checks"])


def test_temporal_split_keeps_entities_separate():
    df = make_demo(n=300)
    a, b, c = temporal_split(df, "observation_date", "customer_id")
    assert not (set(df.loc[a, "customer_id"]) & set(df.loc[b, "customer_id"]))
    assert not (set(df.loc[b, "customer_id"]) & set(df.loc[c, "customer_id"]))
    assert max(pd.to_datetime(df.loc[a, "observation_date"])) < min(pd.to_datetime(df.loc[b, "observation_date"]))


def test_pipeline_approval_gate_and_scoring_block():
    cfg = preset("saas")
    df = make_demo(n=900)
    df["_label"] = df["churn_within_horizon"]
    result = train_and_evaluate(df, cfg.allowed_feature_columns)
    assert result.metrics
    assert result.approved
    assert result.metrics["pr_auc"] > result.metrics["prevalence"]
    assert result.metrics["baseline_roc_auc"] <= result.metrics["roc_auc"]
    scoring = df[df["churn_within_horizon"].isna()]
    scored = score_customers(result, scoring, cfg.configuration_version, cfg.prediction_horizon_days, value_col=cfg.value_metric)
    assert len(scored) == len(scoring)
    assert scored.predicted_risk.between(0, 1).all()
    assert scored.risk_priority.notna().all()
    from churn_intelligence.modeling import temporal_split
    work = df.dropna(subset=["_label"])
    train_idx, _, _ = temporal_split(work, "observation_date", "customer_id")
    numeric = [c for c in cfg.allowed_feature_columns if c != "plan"]
    fitted_means = result.model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"].mean_
    assert np.allclose(fitted_means, work.loc[train_idx, numeric].mean().to_numpy())
    bad = train_and_evaluate(df, ["churn_within_horizon"])
    assert not bad.approved and any("Leakage" in reason for reason in bad.reasons)
    with pytest.raises(ValueError):
        score_customers(bad, df, "1", 30)


def test_no_positive_outcomes_blocked():
    cfg = preset("saas")
    df = make_demo(n=500).assign(churn_within_horizon=0)
    df["_label"] = df["churn_within_horizon"]
    r = train_and_evaluate(df, cfg.allowed_feature_columns)
    assert not r.approved and any("positive" in x.lower() or "classes" in x.lower() for x in r.reasons)


def test_configurable_quality_gates_can_block_model():
    cfg = preset("saas")
    cfg.model_quality_gates = ModelQualityGates(minimum_matured_rows=850)
    df = make_demo(n=900)
    df["_label"] = df["churn_within_horizon"]
    r = train_and_evaluate(df, cfg.allowed_feature_columns, gates=cfg.model_quality_gates)
    assert not r.approved and any("at least 850" in reason for reason in r.reasons)


def test_retention_rules_only_suggest_human_review():
    rules = [RetentionActionRule(name="high", conditions=[Rule(field="risk_segment", operator="eq", value="High")], action="Review account", priority=90)]
    out = recommend_actions(pd.DataFrame({"customer_id": ["a", "b"], "risk_segment": ["High", "Low"]}), rules)
    assert list(out.customer_id) == ["a"]
    assert out.review_status.iloc[0] == "Human review required"


def test_exports_and_input_hash_are_repeatable(tmp_path):
    frame = make_demo(n=10)
    assert dataframe_hash(frame) == dataframe_hash(frame.copy())
    exports = export_run(tmp_path, descriptive={"records": 10}, quality={"status": "PASS"}, metrics={}, config={"client_id": "demo"}, risks=frame.head(2))
    assert json.loads((tmp_path / "exports" / "descriptive_kpis.json").read_text())["records"] == 10
    assert len(pd.read_csv(exports["customer_risk.csv"])) == 2
    assert len(pd.read_excel(exports["customer_risk.xlsx"])) == 2
    manifest_path = write_manifest(tmp_path, config_version="1.0", input_hash=dataframe_hash(frame), row_counts={"input": len(frame)}, validation={"status": "PASS"})
    manifest = json.loads(manifest_path.read_text())
    assert manifest["row_counts"]["input"] == 10
    assert "customer_id" not in manifest


def test_spreadsheet_exports_escape_untrusted_formula_text():
    from io import BytesIO
    from openpyxl import load_workbook
    from churn_intelligence.exports import render_export_files

    risks = pd.DataFrame({"customer_id": ["=HYPERLINK(\"https://invalid\")", "ordinary"], "business_value": [-10.0, 20.0]})
    files = render_export_files(descriptive={}, quality={}, metrics={}, config={}, risks=risks)
    csv = pd.read_csv(BytesIO(files["customer_risk.csv"]))
    assert csv.customer_id.iloc[0].startswith("'=")
    assert csv.business_value.tolist() == [-10.0, 20.0]
    workbook = load_workbook(BytesIO(files["customer_risk.xlsx"]), data_only=False)
    cell = workbook.active["A2"]
    assert cell.data_type != "f" and cell.value.startswith("'=")


def test_synthetic_reproducibility_and_industry_isolation():
    a = make_demo("saas", 50)
    b = make_demo("saas", 50)
    assert a.equals(b)
    assert "annual_premium" not in a and "monthly_value" in a
    assert "annual_premium" in make_demo("insurance", 50)


def test_missing_label_does_not_fabricate():
    cfg = preset("saas")
    frame = make_demo(n=50).drop(columns="churn_within_horizon")
    _, reason = build_labels(frame, cfg)
    assert reason and "unavailable" in reason
    assert descriptive_metrics(frame, cfg)["observed_churn_rate"] is None
