"""The operator's Ed25519 key for signing manifests.

Keys are stored the way the rest of the ecosystem stores them: the raw 32 bytes in
URL-safe base64, readable by the owner only. Public keys are shown in standard base64,
which is what the hub's model registration expects.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from .manifest import sha256_of, verify_manifest


def _require_private_files() -> None:
    """Windows ignores the 0600 mode, so a key file there could be readable by other users."""
    if os.name == "nt":
        raise RuntimeError("signing key files are not supported on Windows yet; use WSL, macOS or Linux")


def public_key_b64(key: ed25519.Ed25519PrivateKey) -> str:
    raw = key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    return base64.b64encode(raw).decode("ascii")


def create_key(path: Path | str) -> ed25519.Ed25519PrivateKey:
    """Make a new key at ``path`` and its public half next to it. Never replaces a file."""
    _require_private_files()
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = ed25519.Ed25519PrivateKey.generate()
    private = base64.urlsafe_b64encode(key.private_bytes_raw()).decode("ascii").rstrip("=")
    made: list[Path] = []
    try:
        for file, mode, text in ((path, 0o600, private), (Path(f"{path}.pub"), 0o644, public_key_b64(key))):
            fd = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            made.append(file)
            with os.fdopen(fd, "w", encoding="ascii") as fh:
                fh.write(text + "\n")
    except BaseException as exc:
        for file in made:  # only what this call created
            file.unlink(missing_ok=True)
        if isinstance(exc, FileExistsError):
            raise RuntimeError(f"{exc.filename} already exists; choose another path") from None
        raise
    return key


def load_key(path: Path | str) -> ed25519.Ed25519PrivateKey:
    _require_private_files()
    path = Path(path).expanduser()
    if not path.is_file():
        raise RuntimeError(f"signing key not found: {path}; create one with 'model-forge keygen'")
    if path.stat().st_mode & 0o077:
        raise RuntimeError(f"other users can read the signing key; run: chmod 600 '{path}'")
    try:
        return ed25519.Ed25519PrivateKey.from_private_bytes(
            base64.urlsafe_b64decode(path.read_text(encoding="ascii").strip() + "===")
        )
    except ValueError:
        # Without the cause: its text could repeat part of the file.
        raise RuntimeError(f"{path} is not an Ed25519 key made by 'model-forge keygen'") from None


def check_package(manifest_path: Path | str, public_key: str) -> dict:
    """Return the manifest of a package whose signature and model file are both right.

    Raises ValueError on anything else, including test builds, which contain no model.
    """
    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read manifest: {exc}") from exc
    if not isinstance(manifest, dict) or not verify_manifest(manifest, public_key):
        raise ValueError("the signature does not match this public key")
    if manifest["method"] in ("dry_run", "placeholder"):
        raise ValueError(f"this is a test build ({manifest['method']}) and contains no model")
    name = manifest["gguf_file"]
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("gguf_file must be a bare file name")
    try:
        with (manifest_path.parent / name).open("rb") as fh:
            digest = sha256_of(fh)
    except OSError as exc:
        raise ValueError(f"cannot read model file: {exc}") from exc
    if digest != manifest["sha256"]:
        raise ValueError("the model file is not the one that was signed")
    return manifest

