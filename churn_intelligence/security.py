"""Local single-operator authentication and authenticated at-rest encryption."""
from __future__ import annotations

import hmac
import json
import os
import tempfile
from pathlib import Path
from datetime import datetime, timezone

from cryptography.fernet import Fernet, InvalidToken


MIN_TOKEN_LENGTH = 32
AUDIT_EVENTS = {"login_success", "login_denied", "upload_blocked", "training_blocked", "pilot_authorized", "model_approved", "artifact_backup", "retention_purge", "merchant_import", "customer_export"}


def configured_access_token() -> str | None:
    token = os.environ.get("CIP_ACCESS_TOKEN", "")
    if not token:
        return None
    if len(token) < MIN_TOKEN_LENGTH:
        raise RuntimeError(f"CIP_ACCESS_TOKEN must contain at least {MIN_TOKEN_LENGTH} characters.")
    return token


def verify_access_token(expected: str | None, candidate: str) -> bool:
    return bool(expected and candidate and hmac.compare_digest(expected.encode(), candidate.encode()))


class EncryptedWorkspace:
    """Encrypt persisted client artifacts. Key material is supplied outside the repository."""
    def __init__(self, root: str | Path, key: str | bytes):
        self.root = Path(root).resolve()
        raw = key.encode() if isinstance(key, str) else key
        try:
            self.fernet = Fernet(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError("CIP_ENCRYPTION_KEY is not a valid Fernet key.") from exc

    @classmethod
    def from_environment(cls, root: str | Path) -> "EncryptedWorkspace | None":
        key = os.environ.get("CIP_ENCRYPTION_KEY")
        return cls(root, key) if key else None

    def _safe(self, path: str | Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        candidate = candidate.resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError("Encrypted artifact path escapes the client workspace.")
        return candidate

    def write_bytes(self, path: str | Path, data: bytes) -> Path:
        target = self._safe(path)
        encrypted = target.with_name(target.name + ".cipenc")
        encrypted.parent.mkdir(parents=True, exist_ok=True)
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix=f".{encrypted.name}.", suffix=".tmp", dir=encrypted.parent, delete=False) as stream:
                temporary = stream.name
                stream.write(self.fernet.encrypt(data))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, encrypted)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        return encrypted

    def read_bytes(self, path: str | Path) -> bytes:
        target = self._safe(path)
        encrypted = target.with_name(target.name + ".cipenc")
        try:
            return self.fernet.decrypt(encrypted.read_bytes())
        except InvalidToken as exc:
            raise ValueError("Encrypted artifact failed authentication or uses the wrong key.") from exc

    def encrypt_bytes(self, data: bytes) -> bytes:
        return self.fernet.encrypt(data)

    def decrypt_bytes(self, data: bytes) -> bytes:
        try:
            return self.fernet.decrypt(data)
        except InvalidToken as exc:
            raise ValueError("Encrypted payload failed authentication or uses the wrong key.") from exc


def append_safe_audit_event(workspace_root: str | Path, event_code: str, client_id: str) -> Path:
    """Record allowlisted event metadata only; never accept raw data or credentials."""
    if event_code not in AUDIT_EVENTS:
        raise ValueError("Audit event code is not allowlisted.")
    root = Path(workspace_root).resolve()
    target = (root / "audit" / "events.jsonl").resolve()
    if root not in target.parents:
        raise ValueError("Audit target escaped the client workspace.")
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event_code, "client_id": client_id}
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return target
