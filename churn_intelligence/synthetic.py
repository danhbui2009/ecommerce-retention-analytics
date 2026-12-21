"""Deterministic, clearly synthetic example data and negative fixtures."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


def make_demo(industry: str = "saas", n: int = 900, seed: int = 41) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if industry not in {"saas", "ecommerce", "insurance"}:
        raise ValueError("Synthetic demo supports saas, ecommerce, and insurance")
    start = pd.Timestamp("2023-01-01", tz="UTC")
    obs = start + pd.to_timedelta(np.arange(n) * 2, unit="D")
    tenure = rng.integers(30, 1200, n)
    tickets = rng.poisson(1.0, n)
    usage = np.clip(rng.normal(0.0, 1.0, n), -3, 3)
    segment = rng.choice(["small", "mid", "enterprise"], n, p=[.55, .32, .13])
    if industry == "insurance":
        value = np.maximum(100, rng.normal(1200, 450, n))
        extra = {"annual_premium": value, "claims_12m": rng.poisson(0.3, n), "days_to_renewal": rng.integers(1, 365, n), "product": rng.choice(["auto", "home", "life"], n)}
    elif industry == "ecommerce":
        value = np.maximum(15, rng.normal(170, 60, n))
        extra = {"monthly_value": value, "orders_90d": rng.poisson(3, n), "days_since_order": rng.integers(1, 150, n), "segment": segment}
    else:
        value = np.maximum(20, rng.normal(220, 95, n))
        extra = {"monthly_value": value, "usage_trend": usage, "plan": rng.choice(["starter", "growth", "enterprise"], n, p=[.5, .35, .15])}
    # Real predictive signal is generated from point-in-time features; no future outcomes enter X.
    logit = -2.25 + 0.66 * tickets - 0.62 * usage + 0.0007 * (500 - tenure)
    if industry == "ecommerce":
        logit += 0.012 * (extra["days_since_order"] - 60) - 0.15 * extra["orders_90d"]
    if industry == "insurance":
        logit += 0.008 * (extra["days_to_renewal"] - 180) + 0.25 * extra["claims_12m"]
    prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, prob)
    # Last 10% are a separate scoring population with no observed outcomes.
    churn = churn.astype(float)
    churn[int(n * .9):] = np.nan
    df = pd.DataFrame({"customer_id": [f"SYN-{industry.upper()}-{i:05d}" for i in range(n)], "observation_date": obs.strftime("%Y-%m-%d"), "tenure_days": tenure, "support_tickets": tickets, "unresolved_support_issue": tickets >= 4, "churn_within_horizon": churn, **extra})
    # Label outcomes are matured in this synthetic fixture; the label remains separate from features.
    df["synthetic_demo"] = True
    return df


def make_negative_fixtures(directory: str | Path) -> dict[str, Path]:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    good = make_demo(n=30)
    fixtures = {
        "missing_required_columns": good.drop(columns=["customer_id"]),
        "duplicate_records": pd.concat([good.iloc[:2], good.iloc[:2]], ignore_index=True),
        "insufficient_historical_windows": good.assign(observation_date="2026-11-20"),
        "invalid_dates": good.assign(observation_date="not-a-date"),
        "no_positive_churn_outcomes": good.assign(churn_within_horizon=0),
        "leakage_candidate_columns": good.assign(churn_reason="closed_after_churn"),
    }
    paths: dict[str, Path] = {}
    for name, frame in fixtures.items():
        path = root / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path
    config_path = root / "invalid_client_configuration.json"
    config_path.write_text(json.dumps({"industry_id": "unlisted", "client_id": "", "prediction_horizon_days": -1, "eligibility_rules": [{"field": "x", "operator": "execute", "value": "unsafe"}]}, indent=2), encoding="utf-8")
    paths["invalid_client_configuration"] = config_path
    return paths
