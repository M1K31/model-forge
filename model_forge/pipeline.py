"""End-to-end Model Forge pipeline executing Heretic subprocess, evals, and packaging."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from cryptography.hazmat.primitives.asymmetric import ed25519

from . import heretic
from .benchmarks import MAX_KL_DIVERGENCE, BenchmarkResults, run_synthetic_benchmarks
from .manifest import ModelProvenanceManifest, sha256_of, sign_manifest
from .modelfile import write_modelfile
from .tier_selector import TierRecommendation, get_recommendation_for_tier

logger = logging.getLogger("model_forge.pipeline")

# Prefix written into placeholder (mock) GGUFs; a file starting with it is never genuine.
_MOCK_GGUF_MAGIC = b"GGUF-MODEL-MOCK:"

# Fallback llama.cpp locations (after the explicit override and $LLAMA_CPP_DIR).
_LLAMA_CPP_FALLBACKS: tuple[Path, ...] = (
    Path(__file__).resolve().parents[2] / "llama.cpp",
    Path.home() / "GitHub" / "llama.cpp",
)


@contextlib.contextmanager
def _only_build_in(out: Path) -> Iterator[None]:
    """Hold ``out`` for one build, so its weights, hash and manifest always belong together.

    The system releases the lock when the process ends, however it ends.
    """
    with (out / ".build.lock").open("a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                f"another build is using {out}; wait for it to finish or choose another output folder"
            ) from None
        try:
            yield
        finally:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh, fcntl.LOCK_UN)


def _sha256_of_folder(folder: Path) -> str:
    """One digest over the names and contents of all files; hidden ones (.DS_Store) do not count."""
    total = hashlib.sha256()
    for file in sorted(f for f in folder.iterdir() if f.is_file() and not f.name.startswith(".")):
        with file.open("rb") as fh:
            total.update(f"{file.name}\0{sha256_of(fh)}\n".encode("utf-8"))
    return total.hexdigest()


@dataclass
class ForgeResult:
    model_id: str
    base_model: str
    tier: int
    out_dir: str
    modelfile_path: str
    manifest_path: str
    gguf_path: str
    benchmarks: BenchmarkResults
    success: bool
    error: Optional[str] = None


def _converter_python(llama_cpp_dir: Path) -> str:
    """The converter needs torch, which Model Forge itself does not install."""
    for python in (".venv/bin/python", ".venv/Scripts/python.exe"):
        if (llama_cpp_dir / python).is_file():
            return str(llama_cpp_dir / python)
    return sys.executable


def _default_convert(llama_cpp_dir: Path, src_dir: Path, out_f16: Path) -> None:
    """Convert a HF model directory to an f16 GGUF via llama.cpp's converter."""
    cmd = [
        _converter_python(Path(llama_cpp_dir)),
        str(Path(llama_cpp_dir) / "convert_hf_to_gguf.py"),
        str(src_dir),
        "--outfile",
        str(out_f16),
        "--outtype",
        "f16",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1800)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"GGUF conversion failed (exit {exc.returncode}): {(exc.stderr or '')[-500:].strip()}"
        ) from None
    except FileNotFoundError:
        raise RuntimeError("GGUF conversion failed: converter or interpreter not found") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("GGUF conversion timed out") from None


def _default_quantize(llama_cpp_dir: Path, in_f16: Path, out_gguf: Path, quant: str) -> None:
    """Quantize an f16 GGUF using llama.cpp's llama-quantize binary."""
    base = Path(llama_cpp_dir)
    binary: str | None = None
    for cand in (base / "llama-quantize", base / "build" / "bin" / "llama-quantize"):
        if cand.is_file():
            binary = str(cand)
            break
    if binary is None:
        binary = shutil.which("llama-quantize")
    if binary is None:
        raise RuntimeError("llama-quantize binary not found")
    try:
        subprocess.run(
            [binary, str(in_f16), str(out_gguf), quant],
            check=True,
            capture_output=True,
            text=True,
            timeout=1800,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"GGUF quantization failed (exit {exc.returncode}): {(exc.stderr or '')[-500:].strip()}"
        ) from None
    except FileNotFoundError:
        raise RuntimeError("GGUF quantization failed: binary not found") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("GGUF quantization timed out") from None


class ForgePipeline:
    """Manages the full distillation, evaluation, and packaging pipeline."""

    def __init__(
        self,
        heretic_dir: Path | str | None = None,
        private_key: ed25519.Ed25519PrivateKey | None = None,
        *,
        llama_cpp_dir: Path | str | None = None,
        convert_fn: Callable[..., None] | None = None,
        quantize_fn: Callable[..., None] | None = None,
        trials: int | None = None,
    ):
        self.heretic_dir = self._resolve_heretic_dir(heretic_dir)
        self.llama_cpp_dir = self._resolve_llama_cpp_dir(llama_cpp_dir)
        self.convert_fn = convert_fn or _default_convert
        self.quantize_fn = quantize_fn or _default_quantize
        self.trials = trials
        self.private_key = private_key or ed25519.Ed25519PrivateKey.generate()

    def _resolve_heretic_dir(self, override: Path | str | None) -> Path | None:
        if override:
            p = Path(override)
            if not p.is_dir():
                raise ValueError(f"Heretic folder not found: {p}")
            return p.resolve()

        candidates = [
            os.environ.get("HERETIC_DIR"),
            Path("/Users/mikelsmart/GitHub/Heritic"),
            Path(__file__).resolve().parents[2] / "Heritic",
            Path.home() / "GitHub" / "Heritic",
        ]
        for c in candidates:
            if c:
                cp = Path(c)
                if cp.is_dir() and (cp / "src" / "heretic" / "main.py").is_file():
                    return cp.resolve()
        return None

    def _resolve_llama_cpp_dir(self, override: Path | str | None) -> Path | None:
        candidates = [
            override,
            os.environ.get("LLAMA_CPP_DIR"),
            *_LLAMA_CPP_FALLBACKS,
        ]
        for c in candidates:
            if c:
                cp = Path(c)
                if cp.is_dir() and (cp / "convert_hf_to_gguf.py").is_file():
                    return cp.resolve()
        return None

    @staticmethod
    def _write_mock_gguf(gguf_file: Path, model_id: str) -> None:
        gguf_file.write_bytes(_MOCK_GGUF_MAGIC + model_id.encode("utf-8"))

    @staticmethod
    def _is_mock_gguf(gguf_file: Path) -> bool:
        with gguf_file.open("rb") as fh:
            return fh.read(len(_MOCK_GGUF_MAGIC)) == _MOCK_GGUF_MAGIC

    @staticmethod
    def _decensored_has_real_weights(decensored_dir: Path) -> bool:
        """True iff the directory holds an actual weight file (not just config.json)."""
        if not decensored_dir.is_dir():
            return False
        return any(
            f.is_file()
            for pattern in ("*.safetensors", "*.bin", "*.gguf")
            for f in decensored_dir.glob(pattern)
        )

    def _ablate(
        self, out: Path, decensored_dir: Path, gguf_file: Path, model_name: str
    ) -> heretic.Ablation | None:
        """Put ablated weights in ``decensored_dir`` and return their scores, if known."""
        record = out / "ablation.json"
        done = heretic.Ablation.load(record)
        if done is not None and done.base_model == model_name:
            if gguf_file.is_file() and not self._is_mock_gguf(gguf_file):
                return done  # _build compares the GGUF with this record when it hashes it
            if self._decensored_has_real_weights(decensored_dir):
                if _sha256_of_folder(decensored_dir) == done.weights_sha256:
                    logger.info("Reusing the weights ablated earlier in %s", out)
                    return done
                logger.warning("%s changed since Heretic wrote it; its scores are not used", decensored_dir)
                return None

        command = heretic.find_command(self.heretic_dir)
        if command is None:
            return None  # weights put here by hand are packaged without scores

        fresh = out / "decensored.partial"
        shutil.rmtree(fresh, ignore_errors=True)
        try:
            ablation = heretic.run_heretic(
                command,
                model_name,
                fresh,
                out / "checkpoints" / hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:16],
                cwd=self.heretic_dir or out,  # where Heretic looks for config.toml
                max_kl=MAX_KL_DIVERGENCE,
                trials=self.trials,
            )
            if not self._decensored_has_real_weights(fresh):
                raise RuntimeError("Heretic finished but saved no weights; its output is above")
        except BaseException:
            shutil.rmtree(fresh, ignore_errors=True)
            raise
        # Everything made from the old weights goes first, so it can never be mistaken for the new.
        record.unlink(missing_ok=True)
        gguf_file.unlink(missing_ok=True)
        shutil.rmtree(decensored_dir, ignore_errors=True)
        fresh.rename(decensored_dir)
        ablation.weights_sha256 = _sha256_of_folder(decensored_dir)
        ablation.save(record)
        return ablation

    def _convert_to_gguf(
        self, decensored_dir: Path, gguf_file: Path, quant: str, ablation: heretic.Ablation | None = None
    ) -> None:
        """Convert HF weights to f16 GGUF, quantize to ``gguf_file``, always drop the f16."""
        # Quantize to a unique temp file in the SAME directory, validate it, then publish with an
        # atomic os.replace. gguf_file therefore only ever exists complete: a hard kill (SIGKILL/OOM)
        # leaves at worst a *.partial-*.gguf the reuse guard never reads, and a failed or concurrent
        # build can never clobber or half-write the final path another build may have published.
        # The f16 intermediate is named the same way, so a build only ever deletes its own.
        partial = f"{gguf_file.name}.partial-{os.getpid()}-{uuid.uuid4().hex}"
        tmp_out = gguf_file.with_name(f"{partial}.gguf")
        out_f16 = gguf_file.with_name(f"{partial}.f16.gguf")
        try:
            self.convert_fn(self.llama_cpp_dir, decensored_dir, out_f16)
            self.quantize_fn(self.llama_cpp_dir, out_f16, tmp_out, quant)
            if not tmp_out.is_file() or tmp_out.stat().st_size <= 0:
                raise RuntimeError(f"GGUF conversion produced no output at {gguf_file}")
            if ablation is not None:
                # Recorded before the file appears, so an interrupted build never leaves an unknown GGUF.
                with tmp_out.open("rb") as fh:
                    ablation.gguf_sha256[gguf_file.name] = sha256_of(fh)
                ablation.save(gguf_file.with_name("ablation.json"))
            os.replace(tmp_out, gguf_file)
        except BaseException:
            # Incl. Ctrl-C/SystemExit: drop only our own temp, never the final path.
            tmp_out.unlink(missing_ok=True)
            raise
        finally:
            out_f16.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)

    def run(
        self,
        base_model: str | None = None,
        tier: int = 2,
        output_dir: Path | str | None = None,
        dry_run: bool = False,
    ) -> ForgeResult:
        """Run the end-to-end ablation, benchmark, and Modelfile packaging pipeline."""
        rec = get_recommendation_for_tier(tier)
        model_name = base_model or rec.base_model
        if Path(model_name).exists():
            # A local model is known by its full path, so "./model" always means one model.
            model_name = str(Path(model_name).resolve())
        slug = Path(model_name).name.lower().replace(":", "-")
        model_id = f"{slug}-heretic"

        out = Path(output_dir or Path("./dist") / model_id).resolve()
        out.mkdir(parents=True, exist_ok=True)
        with _only_build_in(out):
            return self._build(out, rec, model_name, model_id, tier, dry_run)

    def _build(
        self, out: Path, rec: TierRecommendation, model_name: str, model_id: str, tier: int, dry_run: bool
    ) -> ForgeResult:
        decensored_dir = out / "decensored"
        gguf_file = out / f"{model_id}.{rec.target_quantization}.gguf"
        modelfile = out / "Modelfile"
        manifest_file = out / "provenance.json"

        ablation = None
        benchmarks = BenchmarkResults()
        if dry_run:
            if gguf_file.is_file() and not self._is_mock_gguf(gguf_file):
                raise RuntimeError(f"{out} holds a real model; choose another output folder for a dry run")
            decensored_dir.mkdir(parents=True, exist_ok=True)
            (decensored_dir / "config.json").write_text(json.dumps({"model": model_name}))
            benchmarks = run_synthetic_benchmarks(model_name)
            method = "dry_run"
        else:
            # 1. Ablate with Heretic, or reuse what an earlier run left here
            ablation = self._ablate(out, decensored_dir, gguf_file, model_name)
            method = "external_weights"  # put here by hand: nobody can vouch for their origin

        # 2. GGUF artifact generation (placeholder or conversion output)
        if gguf_file.is_file() and not self._is_mock_gguf(gguf_file):
            pass  # reuse genuine existing artifact (never a mock placeholder)
        elif dry_run:
            self._write_mock_gguf(gguf_file, model_id)
        elif not self._decensored_has_real_weights(decensored_dir):
            logger.warning("Heretic not found and no ablated weights; writing placeholder gguf")
            self._write_mock_gguf(gguf_file, model_id)
            method = "placeholder"
        elif self.llama_cpp_dir is None:
            raise RuntimeError(
                "llama.cpp required to convert ablated weights to GGUF; set LLAMA_CPP_DIR"
            )
        else:
            self._convert_to_gguf(decensored_dir, gguf_file, rec.target_quantization, ablation)
        with gguf_file.open("rb") as fh:
            sha256 = sha256_of(fh)

        # 3. Keep the scores Heretic measured, if this is the file made from its weights
        if ablation is not None:
            if ablation.gguf_sha256.get(gguf_file.name) == sha256:
                method = "heretic_ara"
                benchmarks.kl_divergence = ablation.kl_divergence
                benchmarks.harmful_refusal_rate = ablation.harmful_refusal_rate
            else:
                logger.warning("%s was not made from Heretic's weights; its scores are not used", gguf_file)

        # 4. Modelfile generation with JSON proposal system instruction
        write_modelfile(modelfile, gguf_filename=gguf_file.name, role="security")

        # 5. Ed25519-signed provenance manifest
        manifest = ModelProvenanceManifest(
            model_id=model_id,
            base_model=model_name,
            tier=tier,
            method=method,
            eval_scores=benchmarks.to_dict(),
            gguf_file=gguf_file.name,
            sha256=sha256,
        )
        signed = sign_manifest(manifest, self.private_key)
        text = json.dumps(signed.to_dict(), indent=2)
        manifest_file.write_text(text, encoding="utf-8")
        (out / "manifest.json").write_text(text, encoding="utf-8")  # the name the hub reads

        return ForgeResult(
            model_id=model_id,
            base_model=model_name,
            tier=tier,
            out_dir=str(out),
            modelfile_path=str(modelfile),
            manifest_path=str(manifest_file),
            gguf_path=str(gguf_file),
            benchmarks=benchmarks,
            success=benchmarks.is_acceptable(),
        )

