"""Evidence-backed onboarding and data-use authorization gates."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import ClientConfig
from .security import EncryptedWorkspace


class OnboardingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_id: str
    industry_id: str
    business_objective: str = ""
    authorized_use_case: str = ""
    dataset_source_description: str = ""
    dataset_classification: Literal["synthetic_demo", "deidentified_client", "personal_sensitive"] = "synthetic_demo"
    data_owner_name: str = ""
    authorization_reference: str = ""
    authorization_status: Literal["draft", "PILOT_APPROVED_BY_OWNER", "revoked"] = "draft"
    authorization_date: datetime | None = None
    authorization_expires_at: datetime | None = None
    churn_definition: str = ""
    label_provenance: str = ""
    observation_window: str = ""
    known_data_limitations: str = ""
    prediction_horizon_days: int = Field(default=30, ge=1, le=3650)
    feature_dictionary: dict[str, str] = Field(default_factory=dict)
    point_in_time_features_reviewed: list[str] = Field(default_factory=list)
    retention_capacity: int = Field(default=0, ge=0)
    responsible_reviewer: str = ""
    retention_days: int = Field(default=30, ge=1, le=3650)
    data_owner_permission_confirmed: bool = False
    deidentification_reviewed: bool = False
    label_contract_reviewed: bool = False
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("client_id")
    @classmethod
    def nonempty_client(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("client_id is required")
        return value


def readiness(record: OnboardingRecord, config: ClientConfig) -> dict:
    core_missing: list[str] = []
    required = {
        "business_objective": record.business_objective,
        "authorized_use_case": record.authorized_use_case,
        "dataset_source_description": record.dataset_source_description,
        "churn_definition": record.churn_definition,
        "label_provenance": record.label_provenance,
        "observation_window": record.observation_window,
        "known_data_limitations": record.known_data_limitations,
        "responsible_reviewer": record.responsible_reviewer,
    }
    core_missing.extend(key for key, value in required.items() if not value.strip())
    core_missing.extend(f"feature_dictionary:{feature}" for feature in config.allowed_feature_columns if not record.feature_dictionary.get(feature, "").strip())
    core_missing.extend(f"point_in_time_review:{feature}" for feature in config.allowed_feature_columns if feature not in record.point_in_time_features_reviewed)
    if record.client_id != config.client_id:
        core_missing.append("client_id_matches_configuration")
    if record.industry_id != config.industry_id:
        core_missing.append("industry_matches_configuration")
    if record.prediction_horizon_days != config.prediction_horizon_days:
        core_missing.append("prediction_horizon_matches_configuration")
    if record.retention_capacity <= 0:
        core_missing.append("retention_capacity")
    authorization_missing: list[str] = []
    if record.dataset_classification == "deidentified_client":
        if not record.data_owner_name.strip(): authorization_missing.append("data_owner_name")
        if not record.authorization_reference.strip(): authorization_missing.append("authorization_reference_to_documented_permission")
        if not record.data_owner_permission_confirmed: authorization_missing.append("data_owner_permission_confirmation")
        if not record.deidentification_reviewed: authorization_missing.append("deidentification_review")
        if not record.label_contract_reviewed: authorization_missing.append("label_contract_review")
        if record.authorization_status != "PILOT_APPROVED_BY_OWNER": authorization_missing.append("owner_authorization_status")
        if not record.authorization_expires_at or record.authorization_expires_at <= datetime.now(timezone.utc): authorization_missing.append("current_authorization_expiry")
    if record.dataset_classification == "personal_sensitive":
        core_missing.append("personal_sensitive_data_processing_is_disabled")
    if record.dataset_classification == "synthetic_demo":
        state = "LOCAL_DEMO_READY"
        return {"state": state, "ready": True, "missing_evidence": [], "client_id": record.client_id, "data_classification": record.dataset_classification}
    elif not core_missing and authorization_missing:
        state = "PILOT_ELIGIBLE_PENDING_AUTHORIZATION"
    elif not core_missing and not authorization_missing:
        state = "PILOT_APPROVED_BY_OWNER"
    else:
        state = "PILOT_BLOCKED"
    missing = core_missing + authorization_missing
    return {"state": state, "ready": not missing, "missing_evidence": missing, "client_id": record.client_id, "data_classification": record.dataset_classification}


def authorize_deidentified_pilot(record: OnboardingRecord, config: ClientConfig, *, owner_name: str, evidence_reference: str, expiry_days: int, data_owner_permission_confirmed: bool, deidentification_reviewed: bool, label_contract_reviewed: bool) -> OnboardingRecord:
    candidate = record.model_copy(update={
        "data_owner_name": owner_name.strip(),
        "authorization_reference": evidence_reference.strip(),
        "authorization_status": "PILOT_APPROVED_BY_OWNER",
        "authorization_date": datetime.now(timezone.utc),
        "authorization_expires_at": datetime.now(timezone.utc) + timedelta(days=expiry_days),
        "data_owner_permission_confirmed": data_owner_permission_confirmed,
        "deidentification_reviewed": deidentification_reviewed,
        "label_contract_reviewed": label_contract_reviewed,
        "updated_at": datetime.now(timezone.utc),
    })
    report = readiness(candidate, config)
    if not report["ready"]:
        raise ValueError("Pilot authorization blocked; onboarding evidence is incomplete: " + ", ".join(report["missing_evidence"]))
    return candidate


def assert_processing_allowed(record: OnboardingRecord | None, config: ClientConfig, dataset_classification: str, *, encryption_available: bool) -> None:
    if dataset_classification == "synthetic_demo":
        return
    if dataset_classification == "personal_sensitive":
        raise PermissionError("Personal or sensitive dataset processing is disabled in this local MVP.")
    if dataset_classification != "deidentified_client":
        raise PermissionError("Unknown data classification; processing fails closed.")
    if not encryption_available:
        raise PermissionError("De-identified client processing requires an external CIP_ENCRYPTION_KEY.")
    if record is None or record.client_id != config.client_id:
        raise PermissionError("A matching client onboarding record is required.")
    report = readiness(record, config)
    if not report["ready"] or report["state"] != "PILOT_APPROVED_BY_OWNER":
        raise PermissionError("Client processing is blocked until owner authorization and onboarding evidence are current.")


def save_onboarding(record: OnboardingRecord, workspace_root: str, secure_store: EncryptedWorkspace | None = None):
    path = Path(workspace_root) / "onboarding" / "onboarding.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = record.model_dump_json(indent=2).encode("utf-8")
    if secure_store:
        return secure_store.write_bytes(path, contents)
    path.write_bytes(contents)
    return path


def load_onboarding(workspace_root: str, secure_store: EncryptedWorkspace | None = None) -> OnboardingRecord | None:
    path = Path(workspace_root) / "onboarding" / "onboarding.json"
    if not path.exists() and not (Path(str(path) + ".cipenc")).exists():
        return None
    contents = secure_store.read_bytes(path) if secure_store else path.read_bytes()
    return OnboardingRecord.model_validate_json(contents)
