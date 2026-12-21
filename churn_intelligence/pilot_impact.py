"""Transparent scenario-only retention impact arithmetic; no causal uplift inference."""
from __future__ import annotations

from io import BytesIO
from typing import Iterable

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


DEFAULT_ASSUMPTIONS = {
    "contact_capacity": 100,
    "campaign_cost_per_contact_gbp": 3.0,
    "assumed_incremental_retention_effect": 0.10,
    "expected_incremental_contribution_margin_gbp": 50.0,
}


def calculate_scenario(available: int, capacity: int, assumed_effect: float,
                       contribution_margin_gbp: float, cost_per_contact_gbp: float) -> dict:
    contacts = min(max(0, int(available)), max(0, int(capacity)))
    incremental_retained = contacts * float(assumed_effect)
    incremental_margin = incremental_retained * float(contribution_margin_gbp)
    campaign_cost = contacts * float(cost_per_contact_gbp)
    return {
        "available_eligible": int(available), "contact_capacity": int(capacity), "contacts_assumed": contacts,
        "assumed_treatment_effect": float(assumed_effect),
        "expected_incremental_retained_customers_assumption": incremental_retained,
        "expected_incremental_contribution_margin_gbp_assumption": incremental_margin,
        "campaign_cost_gbp_assumption": campaign_cost,
        "expected_net_benefit_gbp_assumption": incremental_margin - campaign_cost,
        "break_even_treatment_effect": (float(cost_per_contact_gbp) / float(contribution_margin_gbp)) if contribution_margin_gbp > 0 else None,
    }


def create_scenario_workbook(eligible_population: int, output_path: str | None = None) -> bytes:
    wb = Workbook()
    assumptions = wb.active
    assumptions.title = "Assumptions"
    assumptions.append(["Illustrative assumption-driven pilot calculator", "Editable inputs in blue; no observed campaign uplift is supplied."])
    assumptions.append(["Assumption", "Value"])
    fields = [
        ("Eligible risk-ranked cohort size", int(eligible_population)),
        ("Contact capacity per cycle", DEFAULT_ASSUMPTIONS["contact_capacity"]),
        ("Campaign cost per contact (GBP)", DEFAULT_ASSUMPTIONS["campaign_cost_per_contact_gbp"]),
        ("Assumed incremental retention treatment effect", DEFAULT_ASSUMPTIONS["assumed_incremental_retention_effect"]),
        ("Expected incremental contribution margin per incremental retained customer (GBP)", DEFAULT_ASSUMPTIONS["expected_incremental_contribution_margin_gbp"]),
        ("Primary public-data inactivity proxy horizon (days)", 90),
    ]
    for entry in fields:
        assumptions.append(list(entry))
    assumptions.append(["Important", "Risk scores are not causal save probabilities. All treatment/margin/cost inputs are assumptions; no outreach is initiated."])
    assumptions.freeze_panes = "A3"
    assumptions.column_dimensions["A"].width = 70
    assumptions.column_dimensions["B"].width = 105
    assumptions["B3"].font = Font(color="0000FF")
    for cell in assumptions[2]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")

    sheet = wb.create_sheet("Sensitivity")
    headers = ["Assumed incremental treatment effect", "Contribution margin per incremental retained customer (GBP)", "Campaign cost per contact (GBP)", "Contacts", "Expected incremental retained (assumption)", "Expected incremental contribution margin (GBP)", "Campaign cost (GBP)", "Expected net benefit (GBP)", "Break-even effect"]
    sheet.append(headers)
    row = 2
    for effect in (0.0, 0.05, 0.10, 0.20, 0.30):
        for margin in (25.0, 50.0, 100.0):
            for cost in (1.0, 3.0, 5.0):
                sheet.cell(row, 1, effect)
                sheet.cell(row, 2, margin)
                sheet.cell(row, 3, cost)
                sheet.cell(row, 4, "=MIN(Assumptions!$B$3,Assumptions!$B$4)")
                sheet.cell(row, 5, f"=D{row}*A{row}")
                sheet.cell(row, 6, f"=E{row}*B{row}")
                sheet.cell(row, 7, f"=D{row}*C{row}")
                sheet.cell(row, 8, f"=F{row}-G{row}")
                sheet.cell(row, 9, f"=IF(B{row}>0,C{row}/B{row},NA())")
                row += 1
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
    for column, width in enumerate((28, 54, 32, 14, 38, 40, 24, 28, 20), 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.freeze_panes = "A2"
    stream = BytesIO()
    wb.save(stream)
    payload = stream.getvalue()
    if output_path:
        with open(output_path, "wb") as target:
            target.write(payload)
    return payload

