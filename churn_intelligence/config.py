"""Validated, local industry/client configuration contracts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .security import EncryptedWorkspace
from .workspace import validate_client_id


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    operator: Literal["eq", "ne", "gt", "gte", "lt", "lte", "in", "not_in", "is_missing", "contains"]
    value: Any = None
    description: str = ""


class ChurnDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["event_within_horizon", "explicit_historical_label"] = "event_within_horizon"
    outcome_date_column: str | None = None
    label_column: str | None = None
    churn_values: list[Any] = Field(default_factory=lambda: [1, True, "1", "true", "churned"])
    non_churn_values: list[Any] = Field(default_factory=lambda: [0, False, "0", "false", "active", "retained", "not churned"])


class RetentionActionRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    conditions: list[Rule] = Field(default_factory=list)
    action: str
    priority: int = Field(default=50, ge=1, le=100)


class ModelQualityGates(BaseModel):
    model_config = ConfigDict(extra="forbid")
    minimum_matured_rows: int = Field(default=200, ge=30)
    minimum_per_class: int = Field(default=20, ge=5)
    minimum_roc_auc: float = Field(default=0.55, ge=0.5, le=1)
    require_pr_auc_above_prevalence: bool = True
    minimum_lift_at_k: float = Field(default=1.0, ge=0.5, le=20)
    maximum_brier_score: float = Field(default=0.30, gt=0, le=1)


class DataWarningThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    maximum_missing_feature_fraction: float = Field(default=0.40, ge=0, le=1)
    minimum_eligible_rows_warning: int = Field(default=200, ge=1)


class ClientConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    industry_id: str = Field(min_length=1, max_length=64)
    client_id: str = Field(min_length=1, max_length=80)
    entity_type: str = "customer"
    entity_id_column: str = "customer_id"
    event_date_column: str = "observation_date"
    observation_date: str | None = None
    prediction_horizon_days: int = Field(default=30, ge=1, le=3650)
    churn_definition: ChurnDefinition = Field(default_factory=ChurnDefinition)
    eligibility_rules: list[Rule] = Field(default_factory=list)
    exclusion_rules: list[Rule] = Field(default_factory=list)
    input_column_mapping: dict[str, str] = Field(default_factory=dict)
    allowed_feature_columns: list[str] = Field(default_factory=list)
    excluded_feature_columns: list[str] = Field(default_factory=list)
    business_segment_columns: list[str] = Field(default_factory=list)
    matured_outcome_required: bool = True
    warning_thresholds: DataWarningThresholds = Field(default_factory=DataWarningThresholds)
    value_metric: str | None = None
    retention_action_rules: list[RetentionActionRule] = Field(default_factory=list)
    model_quality_gates: ModelQualityGates = Field(default_factory=ModelQualityGates)
    configuration_version: str = "1.0.0"

    @field_validator("client_id")
    @classmethod
    def safe_client_id(cls, value: str) -> str:
        return validate_client_id(value)

    @field_validator("industry_id")
    @classmethod
    def safe_industry_id(cls, value: str) -> str:
        return validate_client_id(value.lower())

    @field_validator("matured_outcome_required")
    @classmethod
    def require_matured_outcomes(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Matured outcome windows are mandatory for model training.")
        return value

    @field_validator("entity_type", "entity_id_column", "event_date_column")
    @classmethod
    def no_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


_ACTIONS = [
    RetentionActionRule(name="High risk review", conditions=[Rule(field="risk_segment", operator="eq", value="High")], action="Human customer success review", priority=90),
    RetentionActionRule(name="Renewal approaching", conditions=[Rule(field="days_to_renewal", operator="lte", value=30)], action="Review renewal plan with account owner", priority=80),
    RetentionActionRule(name="Support follow-up", conditions=[Rule(field="unresolved_support_issue", operator="eq", value=True)], action="Review open service issue", priority=85),
]

PRESETS: dict[str, ClientConfig] = {
    "saas": ClientConfig(industry_id="saas", client_id="demo-saas", entity_type="subscription", event_date_column="observation_date", prediction_horizon_days=30, churn_definition=ChurnDefinition(kind="explicit_historical_label", label_column="churn_within_horizon"), allowed_feature_columns=["tenure_days", "monthly_value", "usage_trend", "support_tickets", "plan"], value_metric="monthly_value", retention_action_rules=_ACTIONS),
    "ecommerce": ClientConfig(industry_id="ecommerce", client_id="demo-ecommerce", entity_type="customer", event_date_column="observation_date", prediction_horizon_days=60, churn_definition=ChurnDefinition(kind="explicit_historical_label", label_column="churn_within_horizon"), allowed_feature_columns=["tenure_days", "monthly_value", "orders_90d", "days_since_order", "support_tickets", "segment"], value_metric="monthly_value", retention_action_rules=_ACTIONS),
    "insurance": ClientConfig(industry_id="insurance", client_id="demo-insurance", entity_type="policy", event_date_column="observation_date", prediction_horizon_days=45, churn_definition=ChurnDefinition(kind="explicit_historical_label", label_column="churn_within_horizon"), allowed_feature_columns=["tenure_days", "annual_premium", "claims_12m", "days_to_renewal", "support_tickets", "product"], value_metric="annual_premium", retention_action_rules=_ACTIONS),
    "telecom": ClientConfig(industry_id="telecom", client_id="demo-telecom", entity_type="account", event_date_column="observation_date", prediction_horizon_days=30, churn_definition=ChurnDefinition(kind="explicit_historical_label", label_column="churn_within_horizon"), allowed_feature_columns=["tenure_days", "monthly_value", "usage_trend", "support_tickets", "plan"], value_metric="monthly_value", retention_action_rules=_ACTIONS),
}


def preset(industry_id: str, client_id: str | None = None) -> ClientConfig:
    if industry_id not in PRESETS:
        raise ValueError(f"Unknown industry preset: {industry_id}")
    result = PRESETS[industry_id].model_copy(deep=True)
    if client_id:
        result.client_id = client_id
    return result


def save_config(config: ClientConfig, directory: str | Path, secure_store: EncryptedWorkspace | None = None) -> Path:
    folder = Path(directory) / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in config.client_id)
    path = folder / f"{safe_id}-{config.configuration_version}.json"
    contents = config.model_dump_json(indent=2).encode("utf-8")
    if secure_store:
        return secure_store.write_bytes(path, contents)
    path.write_bytes(contents)
    return path


def load_config(path: str | Path, secure_store: EncryptedWorkspace | None = None) -> ClientConfig:
    source = Path(path)
    contents = secure_store.read_bytes(source) if secure_store else source.read_bytes()
    return ClientConfig.model_validate(json.loads(contents.decode("utf-8")))
