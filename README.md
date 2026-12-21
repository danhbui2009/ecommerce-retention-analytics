# E-commerce Customer Retention Analytics

A Python and Streamlit customer-retention analytics application with a local synthetic-demo path and explicit data governance controls. The Upwork portfolio title maps to the canonical source project “Churn Intelligence Platform,” verified through the Streamlit `app.py` entry point and its `churn_intelligence/merchant_ops.py` cohort and repeat-purchase implementation.

## Business problem

E-commerce teams need validated order histories, repeat-purchase and retention summaries, and transparent evidence before acting on customer segments.

## Implemented capabilities

- Streamlit workflows for synthetic demo, data quality, customer 360, retention metrics, and model evaluation
- Order normalization, duplicate detection, revenue summaries, and repeat-purchase calculations
- Cohort and recency/frequency/value style operational views where supported by the existing source
- Governance checks, encrypted local storage pathways, export controls, and review-only action suggestions

## Architecture and data flow

`app.py` presents the Streamlit workflows. `churn_intelligence/merchant_ops.py` normalizes orders and computes Customer 360, cohorts, repeat purchase, and retention summaries. `synthetic.py` generates synthetic examples; model and governance modules are separate from operational order metrics. This package excludes local client workspaces, public research downloads, and prior reports.

## Setup and run

Python 3.11+ from this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
$env:CIP_CLIENT_ID = 'synthetic-demo'
$env:CIP_ACCESS_TOKEN = 'replace-with-a-local-random-token-of-32-characters-or-more'
python -m streamlit run app.py --server.address 127.0.0.1
```

The application requires local operator settings for protected workflows. Use only synthetic demo mode in this candidate; do not load customer records. The health check confirmed local startup only, not access control or a production deployment.

## Example input and output

On the included five-order synthetic fixture, the April 30 as-of calculation returns 2 eligible customers, 1 repeat customer, and a 0.5 repeat-purchase rate. Purchase revenue reconciles to 160; cancelled/refunded records are excluded. The exact assertions are in `tests/test_merchant_ops.py`.

## Tests

```powershell
python -m pytest -q -o addopts="" tests\test_core.py tests\test_merchant_ops.py tests\test_security_governance.py
```

Current result: **35 passed in 17.96s** in a fresh Python 3.11 environment installed from the exact 62-pin lock.

## Limitations and trust boundaries

Synthetic data does not represent production customer outcomes. The application is a single-client local boundary, not a multi-tenant service. The merchant order path is not externally validated, and intervention usefulness is not proven. The public UCI research path is not included in this package. Retention outputs are suggestions; the application does not send messages or write to a CRM. Original project source is licensed under MIT. Third-party packages and materials retain their own notices and terms.



