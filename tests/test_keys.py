"""Signing keys, package checks, and the formats the hub reads."""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

from model_forge import ForgePipeline, check_package, cli, create_key, generate_modelfile_content, load_key, public_key_b64


def _build(tmp_path, key):
    p = ForgePipeline(
        private_key=key,
        convert_fn=lambda _d, _src, out: out.write_bytes(b"f16"),
        quantize_fn=lambda _d, _src, out, _q: out.write_bytes(b"GGUF model"),
    )
    p.heretic_dir = None
    p.llama_cpp_dir = tmp_path
    out = tmp_path / "out"
    (out / "decensored").mkdir(parents=True)
    (out / "decensored" / "model.safetensors").write_bytes(b"w")
    return p.run(tier=2, output_dir=out), out


def test_key_round_trip_and_protection(tmp_path):
    path = tmp_path / "keys" / "forge.key"
    key = create_key(path)
    assert public_key_b64(load_key(path)) == public_key_b64(key)
    assert (tmp_path / "keys" / "forge.key.pub").read_text().strip() == public_key_b64(key)
    with pytest.raises(RuntimeError, match="already exists"):
        create_key(path)
    assert path.stat().st_mode & 0o777 == 0o600
    path.chmod(0o644)
    with pytest.raises(RuntimeError, match="chmod 600"):
        load_key(path)
    path.chmod(0o600)
    path.write_text("not a key")
    with pytest.raises(RuntimeError, match="not an Ed25519 key") as err:
        load_key(path)
    assert "not a key" not in str(err.value)


def test_an_existing_public_key_is_kept(tmp_path):
    (tmp_path / "forge.key.pub").write_text("in use")
    with pytest.raises(RuntimeError, match="forge.key.pub already exists"):
        create_key(tmp_path / "forge.key")
    assert (tmp_path / "forge.key.pub").read_text() == "in use"
    assert not (tmp_path / "forge.key").exists()


def test_key_files_are_refused_where_they_cannot_be_protected(tmp_path, monkeypatch):
    monkeypatch.setattr("model_forge.keys.os", SimpleNamespace(name="nt"))
    for use in (create_key, load_key):
        with pytest.raises(RuntimeError, match="Windows"):
            use(tmp_path / "forge.key")
    assert not list(tmp_path.iterdir())


def test_check_package_accepts_only_the_signed_model(tmp_path):
    key = create_key(tmp_path / "forge.key")
    res, out = _build(tmp_path, key)
    public = public_key_b64(key)
    assert (out / "manifest.json").read_bytes() == (out / "provenance.json").read_bytes()
    assert check_package(out / "manifest.json", public)["model_id"] == res.model_id

    with pytest.raises(ValueError, match="signature"):
        check_package(out / "manifest.json", public_key_b64(create_key(tmp_path / "other.key")))
    with open(res.gguf_path, "ab") as fh:
        fh.write(b"!")
    with pytest.raises(ValueError, match="not the one that was signed"):
        check_package(out / "manifest.json", public)


def test_check_package_refuses_a_test_build(tmp_path):
    key = create_key(tmp_path / "forge.key")
    res = ForgePipeline(private_key=key).run(output_dir=tmp_path / "dry", dry_run=True)
    with pytest.raises(ValueError, match="test build"):
        check_package(res.manifest_path, public_key_b64(key))


def test_keygen_build_and_verify_commands(tmp_path, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["model-forge", *map(str, args)])
        cli.main()

    key = tmp_path / "forge.key"
    run("keygen", key)
    _, out = _build(tmp_path, load_key(key))
    run("verify", out / "manifest.json", "--public-key", f"{key}.pub")
    assert "VERIFIED: llama-3.1-8b-instruct-heretic" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="NOT VERIFIED"):
        run("verify", tmp_path / "missing.json", "--public-key", f"{key}.pub")
    with pytest.raises(SystemExit, match="signing key not found"):
        run("build", "--dry-run", "--key-path", tmp_path / "nope", "--out", tmp_path / "o")
    with pytest.raises(SystemExit) as done:
        run("build", "--dry-run", "--key-path", key, "--out", tmp_path / "o")
    assert done.value.code == 0
    assert json.loads((tmp_path / "o" / "manifest.json").read_text())["method"] == "dry_run"


def test_modelfile_asks_for_every_field_of_the_hub_contract():
    # required fields and classes of action-proposal.v1.schema.json in appEcosystem
    content = generate_modelfile_content("m.gguf")
    example, _ = json.JSONDecoder().raw_decode(content[content.index('{"proposals"'):])
    (proposal,) = example["proposals"]
    assert {name: type(value) for name, value in proposal.items()} == {
        "action": str, "action_class": str, "target": str, "parameters": dict, "rationale": str, "confidence": float,
    }
    for action_class in ("observe", "investigate", "contain", "remediate", "data_release", "system_change"):
        assert action_class in content
