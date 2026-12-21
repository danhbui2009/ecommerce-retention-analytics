"""Portable CSV/XLSX export and machine-readable reports."""
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from .security import EncryptedWorkspace


FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _spreadsheet_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Prevent untrusted text from being interpreted as a spreadsheet formula."""
    out = frame.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            out[col] = out[col].dt.tz_convert(None)
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            def safe_cell(value: Any) -> Any:
                if isinstance(value, str) and value.lstrip(" \t\r\n").startswith(FORMULA_PREFIXES):
                    return "'" + value
                return value
            out[col] = out[col].map(safe_cell)
    return out


def render_export_files(*, descriptive: dict[str, Any], quality: dict[str, Any], metrics: dict[str, Any], config: dict[str, Any], risks: pd.DataFrame | None = None, actions: pd.DataFrame | None = None) -> dict[str, bytes]:
    files = {
        "descriptive_kpis.json": json.dumps(descriptive, indent=2, default=str).encode("utf-8"),
        "data_quality.json": json.dumps(quality, indent=2, default=str).encode("utf-8"),
        "model_evaluation.json": json.dumps(metrics, indent=2, default=str).encode("utf-8"),
        "configuration_snapshot.json": json.dumps(config, indent=2, default=str).encode("utf-8"),
    }
    for prefix, frame in (("customer_risk", risks), ("retention_actions", actions)):
        if frame is None:
            continue
        safe_frame = _spreadsheet_safe(frame)
        files[f"{prefix}.csv"] = safe_frame.to_csv(index=False).encode("utf-8-sig")
        stream = BytesIO()
        safe_frame.to_excel(stream, index=False)
        files[f"{prefix}.xlsx"] = stream.getvalue()
    return files


def export_run(root: str | Path, *, descriptive: dict[str, Any], quality: dict[str, Any], metrics: dict[str, Any], config: dict[str, Any], risks: pd.DataFrame | None = None, actions: pd.DataFrame | None = None, secure_store: EncryptedWorkspace | None = None) -> dict[str, str]:
    folder = Path(root) / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, contents in render_export_files(descriptive=descriptive, quality=quality, metrics=metrics, config=config, risks=risks, actions=actions).items():
        path = folder / name
        if secure_store:
            written = secure_store.write_bytes(path, contents)
        else:
            path.write_bytes(contents)
            written = path
        paths[name] = str(written)
    return paths
