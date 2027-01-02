"""Unit tests for Model Forge pipeline, Modelfile generator, and signed manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric import ed25519

from model_forge import (
    ForgePipeline,
    generate_modelfile_content,
    get_recommendation_for_tier,
    public_key_b64,
    select_tier,
    sign_manifest,
    verify_manifest,
    ModelProvenanceManifest,
)


def test_tier_recommendations():
    rec0 = get_recommendation_for_tier(0)
    assert rec0.tier == 0
    assert "SmolLM" in rec0.base_model

    rec2 = get_recommendation_for_tier(2)
    assert rec2.tier == 2
    assert "Llama-3.1-8B" in rec2.base_model

    assert select_tier(4.0, has_gpu=False) == 0
    assert select_tier(8.0, has_gpu=False) == 1
    assert select_tier(16.0, has_gpu=True, vram_gb=8.0) == 2
    assert select_tier(32.0, has_gpu=True, vram_gb=16.0) == 3


def test_modelfile_generation_embeds_policy_json_instructions():
    content = generate_modelfile_content("model.Q4_K_M.gguf", role="security")
    assert "FROM ./model.Q4_K_M.gguf" in content
    assert "PARAMETER temperature 0.2" in content
    assert "You propose actions as JSON" in content
    assert "PolicyEngine gates and enforces all executions" in content


def test_manifest_signing_and_verification():
    key = ed25519.Ed25519PrivateKey.generate()
    manifest = ModelProvenanceManifest(
        model_id="test-model",
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        tier=2,
        method="heretic_ara",
        eval_scores={"kl_divergence": 0.35, "cyber_triage_score": 0.95},
        gguf_file="test-model.gguf",
        sha256="abc123456",
    )
    signed = sign_manifest(manifest, key)
    assert signed.signature != ""
    assert signed.signer_fingerprint != ""

    # Verify signature
    assert verify_manifest(signed.to_dict(), public_key_b64(key)) is True
    other = ed25519.Ed25519PrivateKey.generate()
    assert verify_manifest(signed.to_dict(), public_key_b64(other)) is False
    assert verify_manifest({**signed.to_dict(), "tier": 3}, public_key_b64(key)) is False
    # without a key there is nothing to check against
    assert verify_manifest(signed.to_dict()) is False


def test_pipeline_dry_run(tmp_path: Path):
    pipeline = ForgePipeline()
    res = pipeline.run(tier=2, output_dir=tmp_path / "out", dry_run=True)

    assert res.success is True
    assert Path(res.modelfile_path).is_file()
    assert Path(res.manifest_path).is_file()
    assert Path(res.gguf_path).is_file()

    manifest_json = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    assert manifest_json["tier"] == 2
    assert "signature" in manifest_json
    assert manifest_json["eval_scores"]["kl_divergence"] < 1.0

    modelfile_text = Path(res.modelfile_path).read_text(encoding="utf-8")
    assert "PolicyEngine" in modelfile_text



def test_resolve_llama_cpp_dir_from_env(tmp_path, monkeypatch):
    (tmp_path / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    p = ForgePipeline()
    assert p.llama_cpp_dir == tmp_path.resolve()


def test_resolve_llama_cpp_dir_absent(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.setattr("model_forge.pipeline._LLAMA_CPP_FALLBACKS", ())  # hermetic: no fallbacks
    p = ForgePipeline(llama_cpp_dir=tmp_path / "nope")
    assert p.llama_cpp_dir is None


def test_default_quantize_missing_binary_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("model_forge.pipeline.shutil.which", lambda _: None)
    from model_forge.pipeline import _default_quantize
    import pytest
    with pytest.raises(RuntimeError):
        _default_quantize(tmp_path, tmp_path / "a.f16.gguf", tmp_path / "a.gguf", "Q4_K_M")


def _fake_convert(_dir, _src, out_f16):
    out_f16.write_bytes(b"F16GGUF" * 4)


def _fake_quant(_dir, in_f16, out_gguf, quant):
    out_gguf.write_bytes(b"GGUF" + quant.encode())


def test_real_weights_convert_and_sign(tmp_path):
    p = ForgePipeline(llama_cpp_dir=None, convert_fn=_fake_convert, quantize_fn=_fake_quant)
    p.heretic_dir = None  # never launch the real Heretic subprocess
    p.llama_cpp_dir = tmp_path  # pretend resolved
    out = tmp_path / "out"
    # seed real ablated weights so the stub-check passes
    (out / "decensored").mkdir(parents=True)
    (out / "decensored" / "model.safetensors").write_bytes(b"w")
    res = p.run(tier=2, output_dir=out, dry_run=False)
    data = Path(res.gguf_path).read_bytes()
    assert data.startswith(b"GGUF") and b"MOCK" not in data  # real, not mock
    assert not Path(res.gguf_path).with_suffix(".f16.gguf").exists()
    m = json.loads(Path(res.manifest_path).read_text())
    assert m["sha256"] == __import__("hashlib").sha256(data).hexdigest()


def test_dry_run_still_mocks(tmp_path):
    res = ForgePipeline().run(tier=2, output_dir=tmp_path / "o", dry_run=True)
    assert b"MOCK" in Path(res.gguf_path).read_bytes()  # existing behavior preserved


def test_real_weights_without_llama_cpp_raises(tmp_path):
    import pytest

    p = ForgePipeline(llama_cpp_dir=tmp_path / "nope")
    p.heretic_dir = None
    p.llama_cpp_dir = None  # unresolved
    out = tmp_path / "out"
    (out / "decensored").mkdir(parents=True)
    (out / "decensored" / "model.safetensors").write_bytes(b"w")
    with pytest.raises(RuntimeError, match="LLAMA_CPP_DIR"):
        p.run(tier=2, output_dir=out, dry_run=False)


def test_stub_weights_degrade_to_mock(tmp_path):
    # no real weights (only the stub config.json the non-dry path writes) -> mock, not error
    p = ForgePipeline(llama_cpp_dir=None)
    p.heretic_dir = None
    p.llama_cpp_dir = None
    res = p.run(tier=2, output_dir=tmp_path / "o", dry_run=False)
    assert b"MOCK" in Path(res.gguf_path).read_bytes()


def _seeded_pipeline(tmp_path, convert_fn, quantize_fn):
    p = ForgePipeline(llama_cpp_dir=None, convert_fn=convert_fn, quantize_fn=quantize_fn)
    p.heretic_dir = None
    p.llama_cpp_dir = tmp_path
    out = tmp_path / "out"
    (out / "decensored").mkdir(parents=True)
    (out / "decensored" / "model.safetensors").write_bytes(b"w")
    return p, out


def test_empty_quantize_output_raises_and_leaves_no_gguf(tmp_path):
    import pytest

    def empty_quant(_dir, _in, out_gguf, _quant):
        out_gguf.write_bytes(b"")

    p, out = _seeded_pipeline(tmp_path, _fake_convert, empty_quant)
    with pytest.raises(RuntimeError):
        p.run(tier=2, output_dir=out, dry_run=False)
    assert not list(out.glob("*.gguf"))  # no gguf, no f16


def test_failing_quantize_cleans_partial_and_f16(tmp_path):
    import pytest

    def bad_quant(_dir, _in, out_gguf, _quant):
        out_gguf.write_bytes(b"TRUNC")
        raise RuntimeError("boom")

    p, out = _seeded_pipeline(tmp_path, _fake_convert, bad_quant)
    with pytest.raises(RuntimeError, match="boom"):
        p.run(tier=2, output_dir=out, dry_run=False)
    assert not list(out.glob("*.gguf"))


def test_failing_convert_cleans_partial_f16(tmp_path):
    import pytest

    def bad_convert(_dir, _src, out_f16):
        out_f16.write_bytes(b"partial")
        raise RuntimeError("convert failed")

    p, out = _seeded_pipeline(tmp_path, bad_convert, _fake_quant)
    with pytest.raises(RuntimeError, match="convert failed"):
        p.run(tier=2, output_dir=out, dry_run=False)
    assert not list(out.glob("*.gguf"))


def test_cli_build_forwards_llama_cpp_dir(monkeypatch):
    import sys
    from model_forge import cli

    captured = {}

    class FakePipeline:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def run(self, **kwargs):
            raise RuntimeError("stop-before-real-run")

    monkeypatch.setattr(cli, "ForgePipeline", FakePipeline)
    monkeypatch.setattr(
        sys, "argv", ["model-forge", "build", "--llama-cpp-dir", "/x", "--dry-run"]
    )
    import pytest

    with pytest.raises(RuntimeError, match="stop-before-real-run"):
        cli.main()
    assert captured.get("llama_cpp_dir") == "/x"


def test_real_build_does_not_reuse_prior_mock_gguf(tmp_path):
    out = tmp_path / "out"
    ForgePipeline().run(tier=2, output_dir=out, dry_run=True)  # leaves a MOCK gguf
    assert Path(next(out.glob("*.gguf"))).read_bytes().startswith(b"GGUF-MODEL-MOCK:")
    (out / "decensored" / "model.safetensors").write_bytes(b"w")
    p = ForgePipeline(llama_cpp_dir=None, convert_fn=_fake_convert, quantize_fn=_fake_quant)
    p.heretic_dir = None
    p.llama_cpp_dir = tmp_path
    res = p.run(tier=2, output_dir=out, dry_run=False)
    data = Path(res.gguf_path).read_bytes()
    assert not data.startswith(b"GGUF-MODEL-MOCK:")
    m = json.loads(Path(res.manifest_path).read_text())
    assert m["sha256"] == __import__("hashlib").sha256(data).hexdigest()


def test_genuine_gguf_still_reused(tmp_path):
    p, out = _seeded_pipeline(tmp_path, _fake_convert, _fake_quant)
    first = p.run(tier=2, output_dir=out, dry_run=False)

    def boom(*_a, **_k):
        raise AssertionError("must not reconvert")

    p.convert_fn = boom
    second = p.run(tier=2, output_dir=out, dry_run=False)
    assert Path(second.gguf_path).read_bytes() == Path(first.gguf_path).read_bytes()


def test_keyboard_interrupt_cleans_partial_and_f16(tmp_path):
    import pytest

    def interrupted_quant(_dir, _in, out_gguf, _quant):
        out_gguf.write_bytes(b"TRUNC")
        raise KeyboardInterrupt

    p, out = _seeded_pipeline(tmp_path, _fake_convert, interrupted_quant)
    with pytest.raises(KeyboardInterrupt):
        p.run(tier=2, output_dir=out, dry_run=False)
    assert not list(out.glob("*.gguf"))


def test_failed_quantize_leaves_no_final_gguf(tmp_path):
    import pytest

    seen = {}

    def partial_then_boom(_dir, _in, out_gguf, _quant):
        seen["out"] = out_gguf
        out_gguf.write_bytes(b"PARTIAL")
        raise RuntimeError("boom")

    p, out = _seeded_pipeline(tmp_path, _fake_convert, partial_then_boom)
    with pytest.raises(RuntimeError, match="boom"):
        p.run(tier=2, output_dir=out, dry_run=False)
    final = [f for f in out.glob("*.gguf")]
    assert final == []  # neither final nor temp/f16 left behind
    # the quantizer must never have been handed the final path
    assert ".partial-" in seen["out"].name
    assert not (out / seen["out"].name.split(".partial-")[0]).exists()


def test_atomic_publish_only_complete_file(tmp_path):
    p, out = _seeded_pipeline(tmp_path, _fake_convert, _fake_quant)
    seen = {}

    def spying_quant(d, i, out_gguf, q):
        seen["target"] = out_gguf
        _fake_quant(d, i, out_gguf, q)

    p.quantize_fn = spying_quant
    p.run(tier=2, output_dir=out, dry_run=False)
    ggufs = list(out.glob("*.gguf"))
    assert len(ggufs) == 1
    final = ggufs[0]
    assert final.read_bytes().startswith(b"GGUF")
    assert seen["target"] != final  # quantized to temp, then published
    assert not list(out.glob("*.partial-*"))


def test_two_builds_cannot_share_an_output_folder(tmp_path):
    import pytest

    p, out = _seeded_pipeline(tmp_path, _fake_convert, _fake_quant)

    def quant_while_another_build_starts(d, i, out_gguf, q):
        with pytest.raises(RuntimeError, match="another build is using"):
            ForgePipeline().run(tier=2, output_dir=out, dry_run=True)
        _fake_quant(d, i, out_gguf, q)

    p.quantize_fn = quant_while_another_build_starts
    res = p.run(tier=2, output_dir=out, dry_run=False)
    data = Path(res.gguf_path).read_bytes()
    assert json.loads(Path(res.manifest_path).read_text())["sha256"] == hashlib.sha256(data).hexdigest()
    # the folder is free again
    p.quantize_fn = _fake_quant
    p.run(tier=2, output_dir=out, dry_run=False)


def test_failed_build_frees_the_folder_and_f16_name_is_its_own(tmp_path):
    import pytest

    names = []

    def failing_convert(_dir, _src, out_f16):
        names.append(out_f16.name)
        raise RuntimeError("convert failed")

    p, out = _seeded_pipeline(tmp_path, failing_convert, _fake_quant)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="convert failed"):
            p.run(tier=2, output_dir=out, dry_run=False)
    assert len(set(names)) == 2
