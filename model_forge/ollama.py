"""Registers a built package with an Ollama server through its REST API."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .modelfile import STOP_TOKENS, TEMPERATURE, system_prompt

# The longest Ollama may stay silent while it stores or reads a large model.
_TIMEOUT = 1800

# Connect directly: a proxy set for internet access must not receive the model.
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def server_url(url: str | None = None) -> str:
    """The server to use: ``url``, else $OLLAMA_HOST as Ollama reads it, else this computer."""
    url = (url or os.environ.get("OLLAMA_HOST") or "127.0.0.1").strip()
    has_scheme = "://" in url
    try:
        parts = urllib.parse.urlsplit(url if has_scheme else f"http://{url}")
        port = parts.port
    except ValueError as exc:
        raise RuntimeError(f"not a valid Ollama address: {exc}") from None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise RuntimeError("the Ollama address must look like http://host:11434")
    if port is None:
        port = {"http": 80, "https": 443}[parts.scheme] if has_scheme else 11434
    # OLLAMA_HOST can be the address a server listens on, which is not one to connect to.
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(parts.hostname, parts.hostname)
    return f"{parts.scheme}://{f'[{host}]' if ':' in host else host}:{port}{parts.path.rstrip('/')}"


def _request(url: str, method: str, body: Any = None, size: int | None = None) -> Any:
    headers = {"Content-Type": "application/json"}
    if size is not None:
        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(size)}
    return _open(urllib.request.Request(url, data=body, headers=headers, method=method), timeout=_TIMEOUT)


def _explain(exc: Exception, base: str) -> RuntimeError:
    if isinstance(exc, urllib.error.HTTPError):
        text = exc.read(2000).decode("utf-8", "replace").strip()
        try:
            text = json.loads(text)["error"]
        except (ValueError, KeyError, TypeError):
            pass
        return RuntimeError(f"Ollama refused the model ({exc.code}): {text}")
    reason = getattr(exc, "reason", None) or exc
    return RuntimeError(f"cannot reach Ollama at {base}: {reason}")


def register_package(out_dir: Path | str, url: str | None = None, role: str = "security") -> str:
    """Create the packaged model in Ollama, under its model ID, and return that name."""
    out_dir, base = Path(out_dir), server_url(url)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["method"] in ("dry_run", "placeholder"):
        raise RuntimeError("this is a test build and contains no model to register")
    name, gguf = manifest["model_id"], out_dir / manifest["gguf_file"]
    # Ollama checks the upload against this digest, so it can only hold the model that was signed.
    digest = f"sha256:{manifest['sha256']}"
    try:
        try:
            _request(f"{base}/api/blobs/{digest}", "HEAD").close()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            with gguf.open("rb") as fh:
                _request(f"{base}/api/blobs/{digest}", "POST", fh, gguf.stat().st_size).close()
        body = {
            "model": name,
            "files": {gguf.name: digest},
            "system": system_prompt(role),
            "parameters": {"temperature": TEMPERATURE, "stop": list(STOP_TOKENS)},
        }
        status: dict[str, Any] = {}
        with _request(f"{base}/api/create", "POST", json.dumps(body).encode("utf-8")) as answer:
            for line in answer:
                if line.strip():
                    status = json.loads(line)
                    if "error" in status:
                        raise RuntimeError(f"Ollama could not create {name}: {status['error']}")
    except (OSError, ValueError) as exc:
        raise _explain(exc, base) from exc
    if status.get("status") != "success":
        raise RuntimeError(f"Ollama stopped before {name} was ready")
    return name
