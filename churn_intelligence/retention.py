"""Client-workspace retention policy and guarded, explicit artifact purge."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .workspace import ClientWorkspace


class RetentionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retention_days: int = Field(default=30, ge=1, le=3650)
    configured_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    owner_reference: str = ""


PURGE_DIRS = ("models", "exports", "runs", "backups", "merchant")


def retention_cutoff(policy: RetentionPolicy, now: datetime | None = None) -> datetime:
    return (now or datetime.now(timezone.utc)) - timedelta(days=policy.retention_days)


def plan_expired_artifact_purge(workspace: ClientWorkspace, policy: RetentionPolicy, now: datetime | None = None) -> list[Path]:
    cutoff = retention_cutoff(policy, now)
    root = workspace.root.resolve()
    expired = []
    for name in PURGE_DIRS:
        folder = workspace.path(name)
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            resolved = path.resolve()
            if root not in resolved.parents:
                raise ValueError("Purge candidate escaped the active client workspace.")
            if resolved.is_file() and datetime.fromtimestamp(resolved.stat().st_mtime, timezone.utc) < cutoff:
                expired.append(resolved)
    return expired


def purge_expired_artifacts(workspace: ClientWorkspace, policy: RetentionPolicy, *, confirmed: bool, now: datetime | None = None) -> list[Path]:
    if not confirmed:
        raise PermissionError("Explicit operator confirmation is required before purge.")
    targets = plan_expired_artifact_purge(workspace, policy, now)
    root = workspace.root.resolve()
    for target in targets:
        resolved = target.resolve()
        if root not in resolved.parents:
            raise ValueError("Refusing to delete outside the active client workspace.")
        resolved.unlink()
    return targets
