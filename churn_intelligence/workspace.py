"""Isolated path management for one active client per local application process."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_client_id(client_id: str) -> str:
    if not CLIENT_ID_RE.fullmatch(client_id or ""):
        raise ValueError("Client ID must use 1-64 letters, digits, underscores, or hyphens.")
    return client_id


def active_client_id() -> str:
    client_id = os.environ.get("CIP_CLIENT_ID", "")
    if not client_id:
        raise RuntimeError("CIP_CLIENT_ID is required; start one isolated app process per client.")
    return validate_client_id(client_id)


@dataclass(frozen=True)
class ClientWorkspace:
    base: Path
    client_id: str

    def __post_init__(self) -> None:
        validate_client_id(self.client_id)

    @property
    def root(self) -> Path:
        base = self.base.resolve()
        root = (base / self.client_id).resolve()
        if root == base or base not in root.parents:
            raise ValueError("Workspace path escapes the configured workspace base.")
        return root

    def path(self, *parts: str) -> Path:
        target = self.root.joinpath(*parts).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError("Workspace artifact path escapes the active client workspace.")
        return target

    def ensure(self) -> Path:
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        for child in ("configs", "onboarding", "models", "exports", "runs", "backups", "audit", "merchant"):
            self.path(child).mkdir(exist_ok=True)
        return root
