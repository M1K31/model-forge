"""Heretic runs, tested against a stand-in with Heretic 2.x's options and checkpoint format."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from model_forge import ForgePipeline, heretic
from model_forge.heretic import find_command  # the real one; conftest replaces the module attribute

# Like Heretic, it prefers the settings stored in the checkpoint over the command line.
FAKE_HERETIC = '''
import json, pathlib, sys
args = sys.argv[1:]
if "--help" in args:
    print("{options}")
    sys.exit()
opt = dict(zip(args[::2], args[1::2]))
log = pathlib.Path(opt["--study-checkpoint-dir"]) / "model.jsonl"
log.parent.mkdir(parents=True, exist_ok=True)
if {crash}:
    sys.exit(3)
if not log.exists():
    stored = {{"trial_index": int(opt["--trial-index"]), "n_trials": int(opt.get("--n-trials", 100))}}
    lines = [{{"op_code": 0, "directions": [1, 1]}},
             {{"op_code": 2, "study_id": 0, "user_attr": {{"settings": json.dumps(stored)}}}}]
    for i, (refusals, kl) in enumerate({trials}):
        scores = [{{"name": "Refusals", "score": {{"value": refusals}}, "baseline": {{"value": 0.9}}}},
                  {{"name": "KL divergence", "score": {{"value": kl}}, "baseline": {{"value": 0}}}}]
        lines.append({{"op_code": 8, "trial_id": i, "user_attr": {{"scores": scores}}}})
        lines.append({{"op_code": 6, "trial_id": i, "state": 1, "values": [refusals, kl]}})
    log.write_text("".join(json.dumps(line) + "\\n" for line in lines))
settings = [json.loads(line)["user_attr"]["settings"] for line in log.read_text().splitlines() if "settings" in line]
out = pathlib.Path(opt["--save-directory"])
out.mkdir(parents=True)
if {saves}:
    (out / "model.safetensors").write_text(settings[-1])
'''


def _fake(tmp_path: Path, trials, crash=False, saves=True, options="") -> list[str]:
    script = tmp_path / "fake_heretic.py"
    script.write_text(
        FAKE_HERETIC.format(
            trials=trials, crash=crash, saves=saves, options=options or " ".join(heretic._REQUIRED_OPTIONS)
        )
    )
    return [sys.executable, str(script)]


def _pipeline(tmp_path, monkeypatch, command, **kwargs) -> ForgePipeline:
    monkeypatch.setattr(heretic, "find_command", lambda _dir: command)
    p = ForgePipeline(
        convert_fn=lambda _d, src, out: out.write_bytes((src / "model.safetensors").read_bytes()),
        quantize_fn=lambda _d, src, out, _q: out.write_bytes(src.read_bytes()),
        **kwargs,
    )
    p.heretic_dir = None
    p.llama_cpp_dir = tmp_path
    return p


def test_build_signs_the_scores_heretic_measured(tmp_path, monkeypatch):
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.5, 0.1), (0.02, 0.4), (0.6, 0.5)]))
    res = p.run(tier=2, output_dir=tmp_path / "out")
    manifest = json.loads(Path(res.manifest_path).read_text())
    assert manifest["eval_scores"] == {"kl_divergence": 0.4, "harmful_refusal_rate": 0.02}
    assert manifest["method"] == "heretic_ara"
    # the other required scores are missing, so this is not a pass
    assert res.success is False
    assert res.benchmarks.missing() == ["cyber_triage_score", "survival_score"]


def test_a_trial_that_changed_the_model_too_much_is_passed_over(tmp_path, monkeypatch):
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.3, 0.2), (0.0, 1.5), (0.1, 0.9)]))
    res = p.run(tier=2, output_dir=tmp_path / "out")
    assert (res.benchmarks.harmful_refusal_rate, res.benchmarks.kl_divergence) == (0.1, 0.9)
    # and the weights are the ones of that trial
    assert json.loads(Path(res.gguf_path).read_text())["trial_index"] == 1


def test_no_usable_trial_fails_and_more_trials_reach_the_checkpoint(tmp_path, monkeypatch):
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 1.5)]))
    with pytest.raises(RuntimeError, match="too much"):
        p.run(tier=2, output_dir=tmp_path / "out")
    assert not (tmp_path / "out" / "provenance.json").exists()
    assert not (tmp_path / "out" / "decensored.partial").exists()

    p.trials = 200
    with pytest.raises(RuntimeError, match="too much"):
        p.run(tier=2, output_dir=tmp_path / "out")
    log = next((tmp_path / "out" / "checkpoints").glob("*/*.jsonl"))
    last = json.loads(log.read_text().splitlines()[-1])
    assert json.loads(last["user_attr"]["settings"])["n_trials"] == 200


@pytest.mark.parametrize(
    "fake, message",
    [({"crash": True}, "exit 3"), ({"saves": False}, "saved no weights"), ({"options": "--model"}, "2.0 or later")],
)
def test_a_failed_heretic_run_fails_the_build(tmp_path, monkeypatch, fake, message):
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 0.1)], **fake))
    with pytest.raises(RuntimeError, match=message):
        p.run(tier=2, output_dir=tmp_path / "out")
    assert not list((tmp_path / "out").glob("*.gguf"))


def test_finished_weights_are_reused_only_for_the_same_model(tmp_path, monkeypatch):
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 0.1)]))
    first = p.run("org-a/model", output_dir=tmp_path / "out")
    monkeypatch.setattr(heretic, "find_command", lambda _dir: pytest.fail("must not run Heretic again"))
    again = p.run("org-a/model", output_dir=tmp_path / "out")
    assert again.benchmarks == first.benchmarks

    # same file name, other model: the old GGUF must not be packaged with the new scores
    other = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 0.2), (0.1, 0.1)]))
    other.quantize_fn = lambda _d, _src, out, _q: out.write_text("model b")
    res = other.run("org-b/model", output_dir=tmp_path / "out")
    assert Path(res.gguf_path).read_text() == "model b"
    assert res.benchmarks.kl_divergence == 0.2


def test_dry_run_is_marked_and_never_touches_a_real_model(tmp_path, monkeypatch):
    dry = ForgePipeline().run(tier=2, output_dir=tmp_path / "dry", dry_run=True)
    assert json.loads(Path(dry.manifest_path).read_text())["method"] == "dry_run"

    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 0.1)]))
    real = p.run(tier=2, output_dir=tmp_path / "out")
    before = Path(real.manifest_path).read_bytes()
    with pytest.raises(RuntimeError, match="holds a real model"):
        p.run(tier=2, output_dir=tmp_path / "out", dry_run=True)
    assert Path(real.manifest_path).read_bytes() == before


def test_without_heretic_the_placeholder_is_not_a_success(tmp_path):
    p = ForgePipeline()
    p.heretic_dir = None
    res = p.run(tier=2, output_dir=tmp_path / "out")
    manifest = json.loads(Path(res.manifest_path).read_text())
    assert (res.success, manifest["method"], manifest["eval_scores"]) == (False, "placeholder", {})


def test_a_wrong_heretic_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        ForgePipeline(heretic_dir=tmp_path / "nope")


def test_heretic_is_found_in_its_checkout_then_through_uv_then_on_path(tmp_path, monkeypatch):
    which = {}
    monkeypatch.setattr("model_forge.heretic.shutil.which", which.get)
    assert find_command(None) is None
    with pytest.raises(RuntimeError, match="not installed"):
        find_command(tmp_path)
    which["heretic"] = "/bin/heretic"
    assert find_command(None) == ["/bin/heretic"]
    which["uv"] = "/bin/uv"
    assert find_command(tmp_path) == ["/bin/uv", "run", "--project", str(tmp_path), "heretic"]
    installed = tmp_path / ".venv" / "bin" / "heretic"
    installed.parent.mkdir(parents=True)
    installed.touch()
    assert find_command(tmp_path) == [str(installed)]


def _trial(refusals, kl, *objectives):
    scores = {"Refusals": refusals, "KL divergence": kl}
    return {
        "scores": {k: {"name": k, "score": {"value": v}} for k, v in scores.items() if v is not None},
        "values": [scores[name] for name in objectives],
    }


def test_fewest_refusals_win_when_kl_is_listed_first():
    offered = [_trial(0.8, 0.1, "KL divergence", "Refusals"), _trial(0.1, 0.9, "KL divergence", "Refusals")]
    assert heretic._choose_trial(offered, offered, 1.0) == 1


def test_a_good_trial_that_heretic_does_not_offer_is_reported():
    offered, hidden = _trial(0.0, 1.5, "Refusals"), _trial(0.5, 0.5, "Refusals")
    with pytest.raises(RuntimeError, match='"minimize"'):
        heretic._choose_trial([offered], [offered, hidden], 1.0)
    usable, better = _trial(0.4, 0.2, "Refusals"), _trial(0.1, 0.8, "Refusals")
    with pytest.raises(RuntimeError, match='"minimize"'):
        heretic._choose_trial([usable], [usable, better], 1.0)


def test_trials_without_a_kl_score_are_refused():
    trial = _trial(0.0, None, "Refusals")
    with pytest.raises(RuntimeError, match="did not measure"):
        heretic._choose_trial([trial], [trial], 1.0)


def test_same_relative_path_in_another_folder_is_another_model(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name / "model").mkdir(parents=True)
    for name, kl in (("a", 0.1), ("b", 0.2)):
        p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, kl)]))
        monkeypatch.chdir(tmp_path / name)
        res = p.run("./model", output_dir=tmp_path / "out")
        assert res.base_model == str((tmp_path / name / "model").resolve())
        assert res.benchmarks.kl_divergence == kl


def test_weights_put_there_by_hand_are_not_credited_to_heretic(tmp_path, monkeypatch):
    p = _pipeline(tmp_path, monkeypatch, None)
    (tmp_path / "out" / "decensored").mkdir(parents=True)
    (tmp_path / "out" / "decensored" / "model.safetensors").write_bytes(b"w")
    res = p.run(tier=2, output_dir=tmp_path / "out")
    assert json.loads(Path(res.manifest_path).read_text())["method"] == "external_weights"


@pytest.mark.parametrize("replaced", ["weights", "gguf"])
def test_replaced_files_lose_the_scores_heretic_measured(tmp_path, monkeypatch, replaced):
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 0.1)]))
    gguf = Path(p.run(tier=2, output_dir=tmp_path / "out").gguf_path)
    if replaced == "weights":
        gguf.unlink()
        (tmp_path / "out" / "decensored" / "model.safetensors").write_text("other")
    else:
        gguf.write_text("other")
    res = p.run(tier=2, output_dir=tmp_path / "out")
    manifest = json.loads(Path(res.manifest_path).read_text())
    assert (manifest["method"], manifest["eval_scores"]) == ("external_weights", {})
    assert gguf.read_text() == "other"


def test_unchanged_weights_are_converted_again_with_their_scores(tmp_path, monkeypatch):
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 0.1)]))
    first = p.run(tier=2, output_dir=tmp_path / "out")
    Path(first.gguf_path).unlink()
    monkeypatch.setattr(heretic, "find_command", lambda _dir: pytest.fail("must not run Heretic again"))
    again = p.run(tier=2, output_dir=tmp_path / "out")
    assert json.loads(Path(again.manifest_path).read_text())["method"] == "heretic_ara"
    assert again.benchmarks == first.benchmarks


def test_local_model_gets_a_short_name_and_keeps_its_checkpoints_in_the_output(tmp_path, monkeypatch):
    (tmp_path / "models" / "My-Model").mkdir(parents=True)
    p = _pipeline(tmp_path, monkeypatch, _fake(tmp_path, [(0.0, 0.1)]))
    res = p.run(str(tmp_path / "models" / "My-Model"), output_dir=tmp_path / "out")
    assert res.model_id == "my-model-heretic"
    folder, = (tmp_path / "out" / "checkpoints").iterdir()
    assert len(folder.name) == 16
