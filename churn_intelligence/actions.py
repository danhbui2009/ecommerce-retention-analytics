"""Transparent retention suggestions for human review only."""
from __future__ import annotations

import pandas as pd

from .config import RetentionActionRule
from .data import apply_rules


def recommend_actions(df: pd.DataFrame, rules: list[RetentionActionRule]) -> pd.DataFrame:
    rows = []
    for rule in sorted(rules, key=lambda r: r.priority, reverse=True):
        if not rule.conditions or any(condition.field not in df.columns for condition in rule.conditions):
            continue
        matched = df.loc[apply_rules(df, rule.conditions)]
        for _, row in matched.iterrows():
            rows.append({"customer_id": row.get("customer_id", ""), "rule": rule.name, "suggested_action": rule.action, "priority": rule.priority, "review_status": "Human review required"})
    return pd.DataFrame(rows, columns=["customer_id", "rule", "suggested_action", "priority", "review_status"]).drop_duplicates(["customer_id", "rule"])
