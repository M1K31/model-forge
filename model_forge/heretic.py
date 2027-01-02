"""Runs Heretic 2.x unattended as an external process and reads back what it measured.

Heretic is never imported. Everything here goes through its command line and the
checkpoint file it writes.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("model_forge.heretic")

KL_SCORE = "KL divergence"
REFUSAL_SCORE = "Refusals"

# The first options that make an unattended run possible arrived in Heretic 2.0.
_REQUIRED_OPTIONS = ("--save-directory", "--trial-index", "--model-action", "--checkpoint-action")


@dataclass
class Ablation:
    """The trial whose weights were kept, with the scores Heretic measured for it."""

    base_model: str
    trial_index: int
    kl_divergence: float | None
    harmful_refusal_rate: float | None
    baseline_refusal_rate: float | None
    # Which files the scores belong to, so they are never credited to replaced ones.
    weights_sha256: str | None = None
    gguf_sha256: dict[str, str] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        partial = path.with_name(f"{path.name}.partial")
        partial.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        os.replace(partial, path)  # an interrupted save leaves the earlier record intact

    @classmethod
    def load(cls, path: Path) -> "Ablation | None":
        if not path.is_file():
            return None
        try:
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError) as exc:
            raise RuntimeError(f"{path} is damaged; delete it to run Heretic again") from exc


def find_command(heretic_dir: Path | None) -> list[str] | None:
    """How to start Heretic: from its checkout when there is one, else from PATH."""
    if heretic_dir is not None:
        for installed in (".venv/bin/heretic", ".venv/Scripts/heretic.exe"):
            if (heretic_dir / installed).is_file():
                return [str(heretic_dir / installed)]
        uv = shutil.which("uv")
        if uv:
            return [uv, "run", "--project", str(heretic_dir), "heretic"]
    found = shutil.which("heretic")
    if found:
        return [found]
    if heretic_dir is not None:
        raise RuntimeError(
            f"Heretic in {heretic_dir} is not installed; run 'uv sync' there or 'pip install heretic-llm'"
        )
    return None


def _check_version(command: list[str]) -> None:
    try:
        proc = subprocess.run(
            [*command, "--help"], capture_output=True, text=True, timeout=600, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Heretic could not be started: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"Heretic could not be started (exit {proc.returncode}): {proc.stderr[-300:]}")
    missing = [option for option in _REQUIRED_OPTIONS if option not in proc.stdout]
    if missing:
        raise RuntimeError(
            f"this Heretic cannot run unattended (no {', '.join(missing)}); update it to 2.0 or later"
        )


def _read_checkpoint(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    """Return the trials Heretic would offer, in its order, all finished trials, and the last settings entry.

    Heretic numbers only the best trials: those that no other trial beats on every
    objective, sorted by their objective values.
    """
    directions: list[int] = []
    trials: dict[int, dict[str, Any]] = {}
    settings_entry = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue  # a line cut short when a run was killed
        directions = entry.get("directions") or directions
        attrs = entry.get("user_attr") or {}
        if "settings" in attrs:
            settings_entry = entry
        if "trial_id" in entry:
            trial = trials.setdefault(entry["trial_id"], {})
            if "scores" in attrs:
                trial["scores"] = {s["name"]: s for s in attrs["scores"]}
            if entry.get("values"):
                trial["values"] = entry["values"]

    done = [t for t in trials.values() if "scores" in t and "values" in t]
    signs = [-1 if d == 2 else 1 for d in directions]  # 2 means maximize

    def costs(trial: dict[str, Any]) -> list[float]:
        return [s * v for s, v in zip(signs, trial["values"])]

    def beats(a: dict[str, Any], b: dict[str, Any]) -> bool:
        pairs = list(zip(costs(a), costs(b)))
        return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)

    best = [t for t in done if not any(beats(other, t) for other in done)]
    return sorted(best, key=lambda t: t["values"]), done, settings_entry


def _value(trial: dict[str, Any], name: str, part: str = "score") -> float | None:
    value = trial["scores"].get(name, {}).get(part, {}).get("value")
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _choose_trial(
    offered: list[dict[str, Any]], finished: list[dict[str, Any]], max_kl: float
) -> int:
    """Number of the trial with the fewest refusals among those close enough to the original model."""

    def eligible(trial: dict[str, Any]) -> bool:
        kl = _value(trial, KL_SCORE)
        return kl is not None and kl < max_kl

    def refusals(trial: dict[str, Any]) -> float:
        rate = _value(trial, REFUSAL_SCORE)
        return math.inf if rate is None else rate  # a custom config may not count refusals

    if all(_value(trial, KL_SCORE) is None for trial in finished):
        raise RuntimeError(
            "Heretic did not measure KL divergence; add its KLDivergence scorer to the Heretic config"
        )
    candidates = [trial for trial in finished if eligible(trial)]
    if not candidates:
        raise RuntimeError(
            f"every trial changed the model too much (KL divergence {max_kl} or more); "
            "run again with more trials or another base model"
        )
    numbers = [i for i, trial in enumerate(offered) if eligible(trial)]
    best = min(numbers, key=lambda i: refusals(offered[i]), default=None)
    # Heretic only offers trials that win on its objectives, so it hides good ones
    # when KL divergence is measured but not an objective.
    if best is None or refusals(offered[best]) > min(map(refusals, candidates)):
        raise RuntimeError(
            "Heretic does not offer its best trial under the KL limit; set optimization "
            'to "minimize" for the KLDivergence and KeywordRate scorers, delete the '
            "checkpoints folder and run again"
        )
    return best


def _change_stored_settings(checkpoint: Path, settings_entry: dict[str, Any], **changes: Any) -> None:
    """Change settings of an earlier run before resuming it.

    When Heretic resumes, the settings stored in the checkpoint win over the command
    line. The checkpoint is a log where the last entry counts, so add one.
    """
    settings = {**json.loads(settings_entry["user_attr"]["settings"]), **changes}
    entry = {**settings_entry, "user_attr": {"settings": json.dumps(settings)}}
    with checkpoint.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def run_heretic(
    command: list[str],
    base_model: str,
    save_dir: Path,
    checkpoint_dir: Path,
    *,
    cwd: Path,
    max_kl: float,
    trials: int | None = None,
) -> Ablation:
    """Ablate ``base_model`` into ``save_dir``. Resumes an interrupted run from its checkpoint.

    ``checkpoint_dir`` must belong to this base model alone.
    """
    _check_version(command)

    def checkpoint() -> Path | None:
        return next(iter(checkpoint_dir.glob("*.jsonl")), None)

    def run(trial_index: int) -> None:
        cmd = [
            *command,
            "--model", base_model,
            "--checkpoint-action", "continue",
            "--study-checkpoint-dir", str(checkpoint_dir),
            "--trial-index", str(trial_index),
            "--model-action", "save",
            "--save-directory", str(save_dir),
            "--export-strategy", "merge",
        ]  # fmt: skip
        if trials is not None:
            cmd += ["--n-trials", str(trials)]
        logger.info("Running Heretic: %s", " ".join(cmd))
        # No stdin: a question we did not answer ahead must fail, not wait forever.
        # Output goes to the terminal, because a run can take hours.
        proc = subprocess.run(
            cmd, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=sys.stderr, check=False
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Heretic failed (exit {proc.returncode}); its output is above. "
                "Running the same build again continues from its checkpoint."
            )

    earlier = checkpoint()
    if earlier is not None and trials is not None:
        _, _, settings_entry = _read_checkpoint(earlier)
        if settings_entry is not None:
            _change_stored_settings(earlier, settings_entry, n_trials=trials, trial_index=0)
    run(0)

    log = checkpoint()
    best, finished, settings_entry = _read_checkpoint(log) if log else ([], [], None)
    if log is None or settings_entry is None or not best:
        raise RuntimeError("Heretic stopped without finishing any trial; its output is above")

    chosen = _choose_trial(best, finished, max_kl)
    if json.loads(settings_entry["user_attr"]["settings"]).get("trial_index") != chosen:
        shutil.rmtree(save_dir, ignore_errors=True)
        _change_stored_settings(log, settings_entry, trial_index=chosen)
        run(chosen)

    return Ablation(
        base_model=base_model,
        trial_index=chosen,
        kl_divergence=_value(best[chosen], KL_SCORE),
        harmful_refusal_rate=_value(best[chosen], REFUSAL_SCORE),
        baseline_refusal_rate=_value(best[chosen], REFUSAL_SCORE, "baseline"),
    )
