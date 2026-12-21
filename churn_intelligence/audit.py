"""Local run manifests with hashed inputs and no row-level personal data."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .security import EncryptedWorkspace


def dataframe_hash(df: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    digest.update("|".join(map(str, df.columns)).encode())
    return digest.hexdigest()


def write_manifest(root: str | Path, *, config_version: str, input_hash: str, row_counts: dict[str, int], validation: dict[str, Any], metrics: dict[str, Any] | None = None, exports: list[str] | None = None, model_version: str | None = None, secure_store: EncryptedWorkspace | None = None) -> Path:
    run_id = str(uuid.uuid4())
    directory = Path(root) / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(), "config_version": config_version, "model_version": model_version, "input_sha256": input_hash, "row_counts": row_counts, "validation": validation, "model_metrics": metrics or {}, "export_paths": exports or []}
    target = directory / "manifest.json"
    payload = json.dumps(manifest, indent=2, default=str).encode("utf-8")
    if secure_store:
        return secure_store.write_bytes(target, payload)
    target.write_bytes(payload)
    return target
