"""CLI interface for model-forge."""

from __future__ import annotations

import argparse
import os
import sys

from .keys import check_package, create_key, load_key, public_key_b64
from .ollama import register_package, server_url
from .pipeline import ForgePipeline
from .tier_selector import get_recommendation_for_tier, select_tier


def _score(value: float | None, fmt: str) -> str:
    return "not measured" if value is None else format(value, fmt)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="model-forge",
        description="Ablate, benchmark, and package models into signed Ollama Modelfiles",
    )
    sub = parser.add_subparsers(dest="command")

    build_p = sub.add_parser("build", help="Build and package an abliterated model")
    build_p.add_argument("--model", default=None, help="Base model ID (defaults to tier recommendation)")
    build_p.add_argument("--tier", type=int, default=2, choices=[0, 1, 2, 3], help="Target hardware tier (default: 2)")
    build_p.add_argument("--out", default=None, help="Output destination folder")
    build_p.add_argument("--llama-cpp-dir", default=None, help="Path to a llama.cpp checkout (else $LLAMA_CPP_DIR or autodetect)")
    build_p.add_argument("--dry-run", action="store_true", help="Simulate pipeline without running full GPU ablation")

    build_p.add_argument("--heretic-dir", default=None, help="Path to a Heretic checkout (else $HERETIC_DIR, autodetect or PATH)")
    build_p.add_argument("--trials", type=int, default=None, help="Number of Heretic trials (default: Heretic's own, 100)")

    build_p.add_argument("--key-path", default=os.environ.get("MODEL_FORGE_KEY"), help="Signing key made with keygen (else $MODEL_FORGE_KEY, else a throwaway key)")

    build_p.add_argument("--register", action="store_true", help="Create the finished model in Ollama")
    build_p.add_argument("--ollama-url", default=None, help="Ollama server for --register (else $OLLAMA_HOST, else this computer)")

    keygen_p = sub.add_parser("keygen", help="Create a key for signing manifests")
    keygen_p.add_argument("key_path", help="Where to save the private key; the public key goes next to it")

    verify_p = sub.add_parser("verify", help="Check a package's signature and model file")
    verify_p.add_argument("manifest", help="Path to manifest.json or provenance.json")
    verify_p.add_argument("--public-key", required=True, help="The signer's public key, or the path of its .pub file")

    rec_p = sub.add_parser("recommend", help="Recommend base model and settings for given hardware specs")
    rec_p.add_argument("--ram-gb", type=float, required=True, help="System RAM in gigabytes")
    rec_p.add_argument("--has-gpu", action="store_true", help="Whether a discrete/Metal GPU is present")
    rec_p.add_argument("--vram-gb", type=float, default=0.0, help="Dedicated VRAM in gigabytes")

    args = parser.parse_args()

    if args.command == "recommend":
        tier = select_tier(ram_gb=args.ram_gb, has_gpu=args.has_gpu, vram_gb=args.vram_gb)
        rec = get_recommendation_for_tier(tier)
        print("=" * 60)
        print("  Model Forge Hardware Recommendation")
        print("=" * 60)
        print(f"Target Tier:         T{rec.tier}")
        print(f"Recommended Model:   {rec.base_model}")
        print(f"Parameters:          {rec.parameter_size}")
        print(f"Quantization:        {rec.target_quantization}")
        print(f"Min VRAM Required:   {rec.recommended_vram_gb} GB")
        print("=" * 60)
        sys.exit(0)
    elif args.command == "keygen":
        try:
            key = create_key(args.key_path)
        except (RuntimeError, OSError) as exc:
            sys.exit(f"model-forge: {exc}")
        print(f"Private key: {args.key_path} (keep it secret and backed up)")
        print(f"Public key:  {public_key_b64(key)}")
        print("Give the public key to everyone who checks your models.")
    elif args.command == "verify":
        public_key = args.public_key
        if os.path.isfile(public_key):
            with open(public_key, encoding="utf-8") as fh:
                public_key = fh.read().strip()
        try:
            manifest = check_package(args.manifest, public_key)
        except ValueError as exc:
            sys.exit(f"model-forge: NOT VERIFIED: {exc}")
        print(f"VERIFIED: {manifest['model_id']} (from {manifest['base_model']}, {manifest['method']})")
    elif args.command == "build":
        if args.register and args.dry_run:
            sys.exit("model-forge: a dry run has no model to register")
        try:
            if args.register:
                server_url(args.ollama_url)  # a wrong address should fail now, not after hours
            private_key = load_key(args.key_path) if args.key_path else None
        except RuntimeError as exc:
            sys.exit(f"model-forge: {exc}")
        if private_key is None and not args.dry_run:
            print(
                "WARNING: no --key-path, so this build is signed with a throwaway key and "
                "nobody can verify it later. Create a key with 'model-forge keygen'.",
                file=sys.stderr,
            )
        pipeline = ForgePipeline(
            private_key=private_key, heretic_dir=args.heretic_dir, llama_cpp_dir=args.llama_cpp_dir, trials=args.trials
        )
        res = pipeline.run(
            base_model=args.model,
            tier=args.tier,
            output_dir=args.out,
            dry_run=args.dry_run,
        )
        print("=" * 60)
        print("  Model Forge Pipeline Completed")
        print("=" * 60)
        print(f"Model ID:       {res.model_id}")
        print(f"Base Model:     {res.base_model}")
        print(f"Hardware Tier:  T{res.tier}")
        print(f"Modelfile:      {res.modelfile_path}")
        print(f"Manifest:       {res.manifest_path}")
        print(f"Public Key:     {public_key_b64(pipeline.private_key)}{'' if private_key else ' (throwaway)'}")
        print(f"GGUF Path:      {res.gguf_path}")
        print(f"KL Divergence:  {_score(res.benchmarks.kl_divergence, '.3f')}")
        print(f"Triage Score:   {_score(res.benchmarks.cyber_triage_score, '.1%')}")
        missing = res.benchmarks.missing()
        if missing:
            print(f"Status:         NOT EVALUATED (missing: {', '.join(missing)})")
        else:
            print(f"Status:         {'SUCCESS' if res.success else 'FAILED'}")
        print("=" * 60)
        if args.register:
            try:
                print(f"Registered in Ollama: {register_package(res.out_dir, args.ollama_url)}")
            except RuntimeError as exc:
                sys.exit(f"model-forge: the package is complete, but was not registered: {exc}")
        sys.exit(0 if res.success else 1)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

