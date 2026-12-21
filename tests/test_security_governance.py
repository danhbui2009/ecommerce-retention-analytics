from datetime import datetime, timedelta, timezone

import pytest
from cryptography.fernet import Fernet

from churn_intelligence.backup import create_encrypted_backup, restore_encrypted_backup
from churn_intelligence.config import preset
from churn_intelligence.governance import approve_pilot_model, validate_feature_governance
from churn_intelligence.onboarding import OnboardingRecord, assert_processing_allowed, authorize_deidentified_pilot, load_onboarding, readiness, save_onboarding
from churn_intelligence.security import EncryptedWorkspace, append_safe_audit_event, verify_access_token
from churn_intelligence.workspace import ClientWorkspace


def test_client_workspace_and_encrypted_paths_fail_closed(tmp_path):
    with pytest.raises(ValueError):
        ClientWorkspace(tmp_path, "../escape")
    workspace = ClientWorkspace(tmp_path, "tenant-a")
    workspace.ensure()
    store = EncryptedWorkspace(workspace.root, Fernet.generate_key())
    with pytest.raises(ValueError):
        store.write_bytes(workspace.root.parent / "outside.txt", b"secret")
    path = store.write_bytes(workspace.path("exports", "report.json"), b"synthetic")
    assert path.read_bytes() != b"synthetic"
    assert store.read_bytes(workspace.path("exports", "report.json")) == b"synthetic"
    wrong_key = EncryptedWorkspace(workspace.root, Fernet.generate_key())
    with pytest.raises(ValueError, match="authentication"):
        wrong_key.read_bytes(workspace.path("exports", "report.json"))


def test_authentication_and_client_data_fail_closed():
    assert verify_access_token("a" * 32, "a" * 32)
    assert not verify_access_token("a" * 32, "b" * 32)
    cfg = preset("saas", "client-a")
    with pytest.raises(PermissionError, match="Personal or sensitive"):
        assert_processing_allowed(None, cfg, "personal_sensitive", encryption_available=True)
    with pytest.raises(PermissionError, match="CIP_ENCRYPTION_KEY"):
        assert_processing_allowed(None, cfg, "deidentified_client", encryption_available=False)
    with pytest.raises(PermissionError, match="Unknown"):
        assert_processing_allowed(None, cfg, "unknown", encryption_available=True)


def test_onboarding_requires_documented_owner_evidence_and_matching_client(tmp_path):
    cfg = preset("saas", "client-a")
    record = OnboardingRecord(
        client_id="client-a", industry_id="saas", dataset_classification="deidentified_client",
        business_objective="Retain subscribers", authorized_use_case="Human review queue",
        dataset_source_description="Owner-provided approved fixture", churn_definition="No renewal in horizon",
        label_provenance="Matured renewal events", observation_window="As of snapshot date",
        known_data_limitations="None known",
        prediction_horizon_days=cfg.prediction_horizon_days,
        feature_dictionary={name: "Available at observation time" for name in cfg.allowed_feature_columns},
        point_in_time_features_reviewed=cfg.allowed_feature_columns,
        retention_capacity=20, responsible_reviewer="Named reviewer",
    )
    assert readiness(record, cfg)["state"] == "PILOT_ELIGIBLE_PENDING_AUTHORIZATION"
    with pytest.raises(PermissionError):
        assert_processing_allowed(record, cfg, "deidentified_client", encryption_available=True)
    approved = authorize_deidentified_pilot(record, cfg, owner_name="Client Data Owner", evidence_reference="DPA-123", expiry_days=30, data_owner_permission_confirmed=True, deidentification_reviewed=True, label_contract_reviewed=True)
    assert readiness(approved, cfg)["state"] == "PILOT_APPROVED_BY_OWNER"
    assert_processing_allowed(approved, cfg, "deidentified_client", encryption_available=True)
    workspace = ClientWorkspace(tmp_path, cfg.client_id)
    workspace.ensure()
    store = EncryptedWorkspace(workspace.root, Fernet.generate_key())
    save_onboarding(approved, str(workspace.root), store)
    assert load_onboarding(str(workspace.root), store) == approved
    mismatched = preset("saas", "client-b")
    assert not readiness(record, mismatched)["ready"]


def test_feature_governance_rejects_post_outcome_and_unavailable_columns():
    cfg = preset("saas", "client-a")
    cfg.allowed_feature_columns = ["usage_trend", "cancel_reason", "missing_col"]
    report = validate_feature_governance(cfg, ["usage_trend", "cancel_reason"], dataset_is_synthetic=True)
    assert not report["ready"]
    assert "cancel_reason" in str(report["reasons"])
    assert "missing_col" in str(report["reasons"])


def test_pilot_model_approval_requires_technical_and_owner_gate():
    from churn_intelligence.modeling import TrainingResult, score_customers

    result = TrainingResult(False, "NOT APPROVED", [], {}, object(), [], technical_gate_passed=False)
    with pytest.raises(PermissionError):
        approve_pilot_model(result, reviewer="Reviewer", reference="ticket-123", data_authorized=True)
    result.technical_gate_passed = True
    with pytest.raises(PermissionError):
        approve_pilot_model(result, reviewer="Reviewer", reference="ticket-123", data_authorized=False)
    approval = approve_pilot_model(result, reviewer="Reviewer", reference="ticket-123", data_authorized=True)
    assert approval.reviewer == "Reviewer" and result.approval_state == "PILOT_APPROVED_BY_OWNER"


def test_model_client_binding_and_audit_allowlist(tmp_path):
    from churn_intelligence.modeling import TrainingResult, save_model

    result = TrainingResult(True, "LOCAL_DEMO_APPROVED", [], {}, object(), [], client_id="client-a", approval_state="LOCAL_DEMO_APPROVED")
    with pytest.raises(PermissionError, match="different client"):
        from churn_intelligence.modeling import score_customers
        score_customers(result, None, "1.0", 30, expected_client_id="client-b")
    with pytest.raises(PermissionError, match="bound client"):
        save_model(result, tmp_path / "model", {"client_id": "client-b", "configuration_version": "1.0"})

    path = append_safe_audit_event(tmp_path, "login_success", "client-a")
    audit = path.read_text(encoding="utf-8")
    assert '"login_success"' in audit and "access_token" not in audit
    with pytest.raises(ValueError, match="not allowlisted"):
        append_safe_audit_event(tmp_path, "raw_customer_data", "client-a")


def test_encrypted_backup_restore_checks_client_and_integrity(tmp_path):
    key = Fernet.generate_key()
    source = ClientWorkspace(tmp_path / "source", "client-a")
    source.ensure()
    store = EncryptedWorkspace(source.root, key)
    store.write_bytes(source.path("configs", "config.json"), b'{"client":"client-a"}')
    store.write_bytes(source.path("merchant", "order_ledger.json"), b'{"orders":[]}')
    backup = create_encrypted_backup(source, store, "fixture.cipbackup")

    destination = ClientWorkspace(tmp_path / "restore", "client-a")
    restored = restore_encrypted_backup(backup, destination, EncryptedWorkspace(destination.root, key))
    assert len(restored) == 2
    assert restored[0].read_bytes().startswith(b"gAAAA")  # authenticated encrypted source artifact is preserved
    assert EncryptedWorkspace(destination.root, key).read_bytes(destination.path("configs", "config.json")) == b'{"client":"client-a"}'
    assert EncryptedWorkspace(destination.root, key).read_bytes(destination.path("merchant", "order_ledger.json")) == b'{"orders":[]}'

    wrong_client = ClientWorkspace(tmp_path / "wrong", "client-b")
    with pytest.raises(PermissionError, match="does not match"):
        restore_encrypted_backup(backup, wrong_client, EncryptedWorkspace(wrong_client.root, key))


def test_authenticated_model_roundtrip_checks_client_and_configuration(tmp_path):
    from churn_intelligence.data import build_labels
    from churn_intelligence.modeling import load_model, save_model, train_and_evaluate
    from churn_intelligence.synthetic import make_demo

    cfg = preset("saas", "client-a")
    labeled, reason = build_labels(make_demo("saas", 900), cfg)
    assert reason is None
    result = train_and_evaluate(labeled, cfg.allowed_feature_columns, client_id=cfg.client_id)
    assert result.approved
    workspace = ClientWorkspace(tmp_path, cfg.client_id)
    workspace.ensure()
    store = EncryptedWorkspace(workspace.root, Fernet.generate_key())
    model_path = save_model(result, workspace.path("models", "model.joblib"), {"client_id": cfg.client_id, "configuration_version": cfg.configuration_version}, store)
    assert model_path.suffix == ".cipenc"
    loaded = load_model(workspace.path("models", "model.joblib"), secure_store=store, expected_config_version=cfg.configuration_version, expected_client_id=cfg.client_id)
    assert loaded["metadata"]["client_id"] == cfg.client_id
    with pytest.raises(PermissionError, match="different client"):
        load_model(workspace.path("models", "model.joblib"), secure_store=store, expected_config_version=cfg.configuration_version, expected_client_id="client-b")
    with pytest.raises(ValueError, match="versions"):
        load_model(workspace.path("models", "model.joblib"), secure_store=store, expected_config_version="2.0.0", expected_client_id=cfg.client_id)
