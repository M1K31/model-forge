"""Registration, tested against a small server that answers like Ollama's REST API."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from model_forge import cli, register_package
from model_forge.ollama import server_url

GGUF = b"GGUF model" * 1000


class FakeOllama(BaseHTTPRequestHandler):
    def _reply(self, code, *lines):
        self.send_response(code)
        self.end_headers()
        for line in lines:
            self.wfile.write(json.dumps(line).encode() + b"\n")

    def do_HEAD(self):
        self._reply(200 if self.path.split("/")[-1] in self.server.blobs else 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.startswith("/api/blobs/"):
            digest = self.path.split("/")[-1]
            if digest != f"sha256:{hashlib.sha256(body).hexdigest()}":
                return self._reply(400, {"error": "digest mismatch"})
            self.server.blobs.append(digest)
            return self._reply(201)
        self.server.created.append(json.loads(body))
        self._reply(200, *self.server.answer)

    def log_message(self, *_args):
        pass


@pytest.fixture
def ollama():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    server.blobs, server.created, server.answer = [], [], [{"status": "parsing GGUF"}, {"status": "success"}]
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def package(tmp_path):
    (tmp_path / "m.gguf").write_bytes(GGUF)
    manifest = {
        "model_id": "m-heretic", "method": "heretic_ara", "gguf_file": "m.gguf", "sha256": hashlib.sha256(GGUF).hexdigest(),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_the_signed_model_is_uploaded_once_and_created(ollama, package, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")  # must not be used
    monkeypatch.setenv("OLLAMA_HOST", ollama.url)
    assert register_package(package) == register_package(package) == "m-heretic"
    digest = f"sha256:{hashlib.sha256(GGUF).hexdigest()}"
    assert ollama.blobs == [digest]
    request = ollama.created[0]
    assert (request["model"], request["files"]) == ("m-heretic", {"m.gguf": digest})
    assert request["parameters"]["temperature"] == 0.2
    assert '"proposals"' in request["system"]


def test_failures_are_reported(ollama, package):
    ollama.answer = [{"status": "parsing GGUF"}, {"error": "unsupported model"}]
    with pytest.raises(RuntimeError, match="unsupported model"):
        register_package(package, ollama.url)
    ollama.answer = [{"status": "parsing GGUF"}]
    with pytest.raises(RuntimeError, match="stopped before"):
        register_package(package, ollama.url)
    ollama.blobs.clear()
    (package / "m.gguf").write_bytes(b"replaced after signing")
    with pytest.raises(RuntimeError, match="400.*digest mismatch"):
        register_package(package, ollama.url)
    with pytest.raises(RuntimeError, match="cannot reach Ollama"):
        register_package(package, "http://127.0.0.1:1")


def test_a_test_build_is_not_registered(package, monkeypatch):
    (package / "manifest.json").write_text(json.dumps({"method": "placeholder"}))
    with pytest.raises(RuntimeError, match="test build"):
        register_package(package)
    monkeypatch.setattr(sys, "argv", ["model-forge", "build", "--dry-run", "--register"])
    with pytest.raises(SystemExit, match="dry run"):
        cli.main()


@pytest.mark.parametrize(
    "given, used",
    [
        ("", "http://127.0.0.1:11434"),
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("gpu-box:8080", "http://gpu-box:8080"),
        ("https://models.example/ollama/", "https://models.example:443/ollama"),
        ("http://[::1]:11434", "http://[::1]:11434"),
    ],
)
def test_server_address(given, used, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", given)
    assert server_url() == used


@pytest.mark.parametrize("bad", ["ftp://host", "http://", "http://user:pw@host", "host:port"])
def test_wrong_server_address(bad):
    with pytest.raises(RuntimeError) as err:
        server_url(bad)
    assert "pw" not in str(err.value)
