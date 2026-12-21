"""Research-only comparison and scenario helpers for Pilot-02."""
from __future__ import annotations

import math
from typing import Any


DEFAULT_RESEARCH_GATES = {
    "minimum_eligible_development_folds": 3,
    "minimum_rows_per_fold": 100,
    "minimum_examples_per_class_per_fold": 20,
    "minimum_mean_auc_gain": 0.03,
    "minimum_mean_precision_at_k_gain": 0.03,
    "minimum_folds_with_precision_gain": 2,
    "maximum_mean_expected_calibration_error": 0.08,
}


def _finite(name: str, value: float) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite.")
    return converted


def decide_model_utility(folds: dict[str, dict[str, Any]], gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a conservative research disposition; never an intervention approval."""
    limits = {**DEFAULT_RESEARCH_GATES, **(gates or {})}
    eligible: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    rejected: dict[str, str] = {}
    for name, fold in folds.items():
        model = fold.get("logistic_regression")
        baseline = fold.get("recency_business_baseline")
        if not model or not baseline:
            rejected[name] = "missing model or baseline metrics"
            continue
        n = int(model.get("rows", 0))
        positives = int(model.get("positive_count", 0))
        negatives = int(model.get("negative_count", 0))
        if n < limits["minimum_rows_per_fold"] or min(positives, negatives) < limits["minimum_examples_per_class_per_fold"]:
            rejected[name] = "below predeclared fold size or class-count threshold"
            continue
        required = ("roc_auc", "precision_at_k", "lift_at_k", "brier_score")
        if any(model.get(metric) is None for metric in required) or baseline.get("roc_auc") is None or baseline.get("precision_at_k") is None:
            rejected[name] = "required metrics unavailable"
            continue
        eligible.append((name, model, baseline))

    summary: dict[str, Any] = {
        "decision": "INSUFFICIENT_EVIDENCE",
        "eligible_fold_count": len(eligible),
        "folds_excluded_by_gates": rejected,
        "gates": limits,
        "intervention_authorized": False,
    }
    if len(eligible) < limits["minimum_eligible_development_folds"]:
        summary["rationale"] = "Too few development-only temporal folds meet the predeclared sample and class thresholds."
        return summary

    auc_gains = [float(m["roc_auc"]) - float(b["roc_auc"]) for _, m, b in eligible]
    p_k_gains = [float(m["precision_at_k"]) - float(b["precision_at_k"]) for _, m, b in eligible]
    eces = [float(m["calibration"]["expected_calibration_error"]) for _, m, _ in eligible
            if m.get("calibration", {}).get("available")]
    summary["comparison"] = {
        "fold_names": [name for name, _, _ in eligible],
        "mean_roc_auc_gain": sum(auc_gains) / len(auc_gains),
        "mean_precision_at_k_gain": sum(p_k_gains) / len(p_k_gains),
        "folds_model_precision_at_k_win": sum(gain > 0 for gain in p_k_gains),
        "mean_model_expected_calibration_error": sum(eces) / len(eces) if eces else None,
        "auc_gain_range": [min(auc_gains), max(auc_gains)],
        "precision_at_k_gain_range": [min(p_k_gains), max(p_k_gains)],
        "fold_variation_is_descriptive_not_a_confidence_interval": True,
    }
    model_recommended = (
        summary["comparison"]["mean_roc_auc_gain"] >= limits["minimum_mean_auc_gain"]
        and summary["comparison"]["mean_precision_at_k_gain"] >= limits["minimum_mean_precision_at_k_gain"]
        and summary["comparison"]["folds_model_precision_at_k_win"] >= limits["minimum_folds_with_precision_gain"]
        and summary["comparison"]["mean_model_expected_calibration_error"] is not None
        and summary["comparison"]["mean_model_expected_calibration_error"] <= limits["maximum_mean_expected_calibration_error"]
    )
    if model_recommended:
        summary["decision"] = "MODEL_RECOMMENDED_FOR_RESEARCH"
        summary["rationale"] = "The frozen discrimination, equal-capacity, and calibration gates pass on sufficient development folds."
    else:
        p_gain = summary["comparison"]["mean_precision_at_k_gain"]
        if p_gain <= -limits["minimum_mean_precision_at_k_gain"]:
            summary["decision"] = "BASELINE_PREFERRED"
            summary["rationale"] = "The baseline has a predeclared material equal-capacity precision advantage across sufficient development folds."
        else:
            summary["rationale"] = "The model did not meet all predeclared incremental-utility and calibration gates."
    return summary


def calculate_utility_scenario(*, available: int, capacity: int, historical_proxy_concentration: float,
                               assumed_treatment_effect: float, contribution_margin: float,
                               contact_cost: float) -> dict[str, float | int]:
    """Illustrate value using historical proxy concentration and explicit assumptions."""
    for name, value in (("available", available), ("capacity", capacity)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    available = int(available)
    capacity = int(capacity)
    if available < 0 or capacity < 0:
        raise ValueError("available and capacity must be nonnegative integers.")
    concentration = _finite("historical_proxy_concentration", historical_proxy_concentration)
    effect = _finite("assumed_treatment_effect", assumed_treatment_effect)
    margin = _finite("contribution_margin", contribution_margin)
    cost = _finite("contact_cost", contact_cost)
    if not 0 <= concentration <= 1 or not 0 <= effect <= 1:
        raise ValueError("proxy concentration and hypothetical treatment effect must be between 0 and 1.")
    if margin < 0 or cost < 0:
        raise ValueError("contribution margin and contact cost must be nonnegative.")
    contacts = min(available, capacity)
    expected_proxy_positive_contacts = contacts * concentration
    expected_incremental_retained = expected_proxy_positive_contacts * effect
    expected_margin = expected_incremental_retained * margin
    campaign_cost = contacts * cost
    return {
        "available_eligible": available,
        "contact_capacity": capacity,
        "contacts_assumed": contacts,
        "historical_proxy_concentration_assumption": concentration,
        "expected_proxy_positive_contacts_assumption": expected_proxy_positive_contacts,
        "assumed_treatment_effect": effect,
        "expected_incremental_retained_customers_assumption": expected_incremental_retained,
        "contribution_margin_per_incremental_retained_customer_assumption": margin,
        "expected_incremental_contribution_margin_assumption": expected_margin,
        "campaign_cost_per_contact_assumption": cost,
        "expected_campaign_cost_assumption": campaign_cost,
        "expected_net_benefit_assumption": expected_margin - campaign_cost,
        "break_even_treatment_effect": (cost / (concentration * margin)) if concentration > 0 and margin > 0 else None,
    }


def paired_scenario_delta(model: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | int]:
    """Compare scenarios with equal universe/capacity/cost/effect/margin assumptions."""
    shared = ("available_eligible", "contact_capacity", "contacts_assumed", "assumed_treatment_effect",
              "contribution_margin_per_incremental_retained_customer_assumption", "campaign_cost_per_contact_assumption")
    if any(model[key] != baseline[key] for key in shared):
        raise ValueError("Model and baseline scenarios must use identical eligible population and business assumptions.")
    return {
        "contacts_assumed": int(model["contacts_assumed"]),
        "model_minus_baseline_expected_proxy_positive_contacts": float(model["expected_proxy_positive_contacts_assumption"] - baseline["expected_proxy_positive_contacts_assumption"]),
        "model_minus_baseline_expected_net_benefit_assumption": float(model["expected_net_benefit_assumption"] - baseline["expected_net_benefit_assumption"]),
    }
