"""Industry-specific research contracts; status labels never imply client production data."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IndustryResearchContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    industry: str
    source_status: Literal["REAL_PUBLIC_RESEARCH", "SYNTHETIC_DEMO", "CLIENT_AUTHORIZED", "DATA_NOT_AVAILABLE"]
    source_name: str
    source_url: str | None = None
    permission_status: str
    target: str
    observation_contract: str
    feature_dictionary: dict[str, str] = Field(default_factory=dict)
    time_availability_rules: list[str] = Field(default_factory=list)
    quality_gates: list[str] = Field(default_factory=list)
    baseline: str
    evaluation_strategy: str
    scenario_assumptions: list[str] = Field(default_factory=list)
    human_review_restrictions: list[str] = Field(default_factory=list)


INDUSTRY_RESEARCH: dict[str, IndustryResearchContract] = {
    "ecommerce": IndustryResearchContract(
        industry="E-commerce", source_status="REAL_PUBLIC_RESEARCH", source_name="UCI Online Retail II",
        source_url="https://archive.ics.uci.edu/dataset/502/online+retail+ii",
        permission_status="CC BY 4.0; see original Pilot-01 provenance",
        target="90-day no-valid-repeat-purchase proxy; not contractual churn",
        observation_contract="180-day customer purchase history; 90-day fully observed future follow-up; unknown if follow-up incomplete.",
        feature_dictionary={"recency_days":"days from cutoff to last valid purchase", "orders_180d":"distinct valid invoices in lookback", "gross_sales_180d_gbp":"positive quantity × price; gross, not margin", "mean_order_gap_days":"mean valid invoice gap", "country":"latest valid purchase country"},
        time_availability_rules=["Feature transactions precede cutoff", "Proxy labels mature only after full 90-day follow-up"],
        quality_gates=["Valid Customer ID/invoice/time/quantity/price", "Exclude cancellations, returns and invalid purchase lines", "Only matured cohorts enter evaluation"],
        baseline="Recency business baseline (historical Pilot-01/02 definition)",
        evaluation_strategy="Chronological temporal folds and entity-disjoint Pilot-01/02 protocol; historical evidence, not a fresh holdout.",
        scenario_assumptions=["Contact capacity and contact economics are assumptions", "Treatment effect requires separate intervention evidence"],
        human_review_restrictions=["No outreach or customer-level targeting", "Proxy is not confirmed cancellation"]),
    "telecom": IndustryResearchContract(
        industry="Telecom", source_status="REAL_PUBLIC_RESEARCH", source_name="UCI Iranian Churn, dataset 563",
        source_url="https://archive.ics.uci.edu/dataset/563/iranian+churn",
        permission_status="CC BY 4.0; attribution required; source file is local and ignored",
        target="Provider-defined churn at month 12; not verified current-client contractual cancellation",
        observation_contract="Single customer row; features aggregate months 1–9 with a reported three-month planning gap; no actual event dates.",
        feature_dictionary={"Call Failure":"call failures over documented aggregate period", "Complains":"binary complaint flag", "Subscription Length":"total months subscribed", "Charge Amount":"ordinal charge code", "Seconds of Use":"aggregate seconds", "Frequency of use":"aggregate calls", "Frequency of SMS":"aggregate SMS", "Distinct Called Numbers":"aggregate distinct numbers", "Age Group":"ordinal age band", "Tariff Plan":"service plan code"},
        time_availability_rules=["Use only first-nine-month aggregate fields", "Exclude Status and Customer Value due timing uncertainty", "No fabricated timestamps or temporal cohorts"],
        quality_gates=["Exact UCI schema", "Binary target with both classes", "Nonnegative numeric fields and documented categorical codes", "Report 300 exact duplicate feature profiles and absent IDs"],
        baseline="Complaints-first, then descending Call Failure, deterministic ranking rule",
        evaluation_strategy="Fixed-seed stratified row/entity holdout; development-only 5-fold stratified CV; explicitly not out-of-time.",
        scenario_assumptions=["Equal top-10% contact capacity", "Cost, contribution margin, and retention effect are hypothetical"],
        human_review_restrictions=["Research-only model comparison", "No intervention approval, outreach, CRM write, or production decision"]),
    "saas": IndustryResearchContract(
        industry="SaaS / Subscription", source_status="DATA_NOT_AVAILABLE", source_name="No verified public operational dataset",
        permission_status="No dataset acquired; no performance claims",
        target="Business-confirmed cancellation or non-renewal; separately define voluntary/involuntary churn",
        observation_contract="Timestamped subscription, payment, renewal, cancellation, and usage events with matured follow-up.",
        feature_dictionary={"subscription_start/end":"effective subscription dates", "cancellation":"event reason and timestamp", "renewal":"scheduled and completed renewal", "payment_failures":"dated attempts/status", "plan_changes":"dated plan history", "recurring_revenue":"point-in-time amount/currency", "usage":"timestamped product activity"},
        time_availability_rules=["Features must be available by prediction cutoff", "No post-cancellation or post-renewal fields", "Matured labels required"],
        quality_gates=["Stable subscription/customer key", "Event timestamps/timezone", "Confirmed cancellation/renewal provenance", "Deduplicate event IDs"],
        baseline="Tenure/renewal or payment-failure baseline to be preregistered per client",
        evaluation_strategy="Customer-disjoint chronological evaluation after licensed data and label evidence are available.",
        scenario_assumptions=["Renewal margin and treatment effect require client evidence"],
        human_review_restrictions=["Readiness contract only; no predictive performance available"]),
    "insurance": IndustryResearchContract(
        industry="Insurance", source_status="DATA_NOT_AVAILABLE", source_name="No authorized policyholder dataset",
        permission_status="No dataset acquired; no performance claims",
        target="Policy renewal/lapse/cancellation under client-confirmed definitions",
        observation_contract="Policy issue, effective, expiry, renewal, lapse, and cancellation event dates.",
        feature_dictionary={"policy_issue/effective/expiry":"policy lifecycle dates", "renewal/lapse/cancellation":"dated outcome events", "premium":"point-in-time premium and currency", "product_line":"product classification", "risk_factors":"only specifically permitted and governed factors"},
        time_availability_rules=["Only pre-expiry features available at decision time", "Exclude post-lapse status and post-outcome transactions", "Matured renewal window required"],
        quality_gates=["Policy and customer keys", "Policy lifecycle consistency", "Outcome provenance", "Legal approval for every risk factor"],
        baseline="Renewal timing / tenure baseline to be frozen with client",
        evaluation_strategy="No validation until permitted representative policy data and approved evaluation design exist.",
        scenario_assumptions=["Retention economics and treatment effect require insurer evidence"],
        human_review_restrictions=["No underwriting, eligibility, pricing, or automated policy decision use"]),
}


def get_industry_research_contract(industry: str) -> IndustryResearchContract:
    try:
        return INDUSTRY_RESEARCH[industry.lower()].model_copy(deep=True)
    except KeyError as exc:
        raise ValueError(f"Unsupported industry research contract: {industry}") from exc
