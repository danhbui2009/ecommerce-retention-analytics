"""Separate technical gates from owner approval and production authorization."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from .modeling import TrainingResult
from .config import ClientConfig


class ApprovalState(str, Enum):
    MODEL_NOT_APPROVED = "MODEL_NOT_APPROVED"
    LOCAL_DEMO_APPROVED = "LOCAL_DEMO_APPROVED"
    PILOT_ELIGIBLE_PENDING_AUTHORIZATION = "PILOT_ELIGIBLE_PENDING_AUTHORIZATION"
    PILOT_APPROVED_BY_OWNER = "PILOT_APPROVED_BY_OWNER"
    PRODUCTION_NOT_AUTHORIZED = "PRODUCTION_NOT_AUTHORIZED"


class HumanModelApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reviewer: str = Field(min_length=2, max_length=100)
    approval_reference: str = Field(min_length=3, max_length=200)
    approved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    scope: str = "Local, single-client pilot using currently authorized de-identified data"


def approve_pilot_model(result: TrainingResult, *, reviewer: str, reference: str, data_authorized: bool) -> HumanModelApproval:
    if not result.technical_gate_passed or result.model is None:
        raise PermissionError("A failed technical model gate cannot be owner-approved.")
    if not data_authorized:
        raise PermissionError("Current client data-use authorization is required before model approval.")
    approval = HumanModelApproval(reviewer=reviewer.strip(), approval_reference=reference.strip())
    result.approved = True
    result.approval_state = ApprovalState.PILOT_APPROVED_BY_OWNER.value
    result.status = ApprovalState.PILOT_APPROVED_BY_OWNER.value
    return approval


def risk_scoring_allowed(state: ApprovalState) -> bool:
    return state in {ApprovalState.LOCAL_DEMO_APPROVED, ApprovalState.PILOT_APPROVED_BY_OWNER}


def approval_state_for(*, synthetic: bool, technical_gate_passed: bool, owner_approval: HumanModelApproval | None = None, data_authorized: bool = False) -> ApprovalState:
    if not technical_gate_passed:
        return ApprovalState.MODEL_NOT_APPROVED
    if synthetic:
        return ApprovalState.LOCAL_DEMO_APPROVED
    if owner_approval and data_authorized:
        return ApprovalState.PILOT_APPROVED_BY_OWNER
    if not data_authorized:
        return ApprovalState.PILOT_ELIGIBLE_PENDING_AUTHORIZATION
    return ApprovalState.MODEL_NOT_APPROVED


def production_state() -> ApprovalState:
    return ApprovalState.PRODUCTION_NOT_AUTHORIZED


def validate_feature_governance(config: ClientConfig, available_columns: list[str], *, dataset_is_synthetic: bool, reviewed_point_in_time_features: list[str] | None = None) -> dict:
    from .modeling import LEAKAGE_TOKENS
    prohibited = {config.entity_id_column, config.event_date_column, "_label"}
    if config.churn_definition.label_column:
        prohibited.add(config.churn_definition.label_column)
    if config.churn_definition.outcome_date_column:
        prohibited.add(config.churn_definition.outcome_date_column)
    absent = [name for name in config.allowed_feature_columns if name not in available_columns]
    unsafe = [name for name in config.allowed_feature_columns if name in prohibited or any(token in name.lower() for token in LEAKAGE_TOKENS)]
    excluded = [name for name in config.allowed_feature_columns if name in config.excluded_feature_columns]
    unreviewed = [] if dataset_is_synthetic else [name for name in config.allowed_feature_columns if name not in (reviewed_point_in_time_features or [])]
    reasons = []
    if absent: reasons.append(f"Unavailable configured features: {absent}")
    if unsafe: reasons.append(f"Target/post-outcome or identifier fields are prohibited as features: {unsafe}")
    if excluded: reasons.append(f"Features explicitly excluded by client configuration: {excluded}")
    if unreviewed: reasons.append(f"Client point-in-time evidence is missing for: {unreviewed}")
    return {"ready": not reasons, "reasons": reasons, "feature_count": len(config.allowed_feature_columns), "checked_features": list(config.allowed_feature_columns)}
