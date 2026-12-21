"""Authenticated encrypted backup/restore for a single isolated client workspace."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path, PurePosixPath

from .security import EncryptedWorkspace
from .workspace import ClientWorkspace


BACKUP_DIRS = ("configs", "onboarding", "models", "exports", "runs", "merchant")


def create_encrypted_backup(workspace: ClientWorkspace, store: EncryptedWorkspace, backup_name: str) -> Path:
    if Path(backup_name).name != backup_name or not backup_name.endswith(".cipbackup"):
        raise ValueError("Backup filename must be a plain .cipbackup filename.")
    root = workspace.ensure()
    entries: dict[str, bytes] = {}
    for folder_name in BACKUP_DIRS:
        folder = workspace.path(folder_name)
        if not folder.exists():
            continue
        for item in folder.rglob("*"):
            resolved = item.resolve()
            if root not in resolved.parents:
                raise ValueError("Backup source escaped the active client workspace.")
            if resolved.is_file():
                name = resolved.relative_to(root).as_posix()
                entries[name] = resolved.read_bytes()
    manifest = {"client_id": workspace.client_id, "files": {name: hashlib.sha256(payload).hexdigest() for name, payload in sorted(entries.items())}}
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("backup_manifest.json", json.dumps(manifest, sort_keys=True))
        for name, contents in entries.items():
            archive.writestr(name, contents)
    target = workspace.path("backups", backup_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    return store.write_bytes(target, payload.getvalue())


def restore_encrypted_backup(backup_path: str | Path, workspace: ClientWorkspace, store: EncryptedWorkspace, *, require_empty: bool = True) -> list[Path]:
    root = workspace.ensure()
    if require_empty:
        if any(any(workspace.path(name).rglob("*")) for name in BACKUP_DIRS):
            raise FileExistsError("Restore destination must be empty; use a new client workspace to avoid overwrite.")
    encrypted_path = Path(backup_path).resolve()
    archive_bytes = store.decrypt_bytes(encrypted_path.read_bytes())
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as archive:
            members = archive.namelist()
            if "backup_manifest.json" not in members:
                raise ValueError("Backup manifest is missing.")
            manifest = json.loads(archive.read("backup_manifest.json"))
            if manifest.get("client_id") != workspace.client_id:
                raise PermissionError("Backup client ID does not match the active workspace.")
            expected = manifest.get("files", {})
            if set(members) != set(expected) | {"backup_manifest.json"}:
                raise ValueError("Backup contents do not match the manifest.")
            restored = []
            for name, checksum in expected.items():
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] not in BACKUP_DIRS:
                    raise ValueError("Backup contains an unsafe path.")
                contents = archive.read(name)
                if hashlib.sha256(contents).hexdigest() != checksum:
                    raise ValueError("Backup integrity check failed.")
                target = workspace.path(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
                restored.append(target)
            return restored
    except zipfile.BadZipFile as exc:
        raise ValueError("Backup archive is invalid.") from exc
