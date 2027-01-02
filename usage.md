# Model Forge (`model-forge`) — Usage & Integration Guide

A complete operational guide for utilizing `model-forge` to select hardware tiers, run representation engineering pipelines via non-interactive Heretic subprocesses, evaluate candidate models against multi-domain benchmarks, package quantized `.gguf` artifacts into Ollama `Modelfile` definitions, and sign cryptographic Ed25519 provenance manifests for consumption across the **appEcosystem**.

---

## 1. Installation & Environment Setup

`model-forge` requires Python 3.10+ and operates in an isolated environment to maintain strict licensing boundaries (AGPL-3.0).

### Standard Installation

```bash
cd /path/to/model-forge

# Using uv (recommended)
uv venv .venv
source .venv/bin/activate
uv pip install -e .

# Or using standard pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Verification

Ensure the `model-forge` CLI entry point is available:

```bash
model-forge --help
```

---

## 2. Hardware Tier Recommendation

Before initiating training or representation engineering, use the `recommend` subcommand to determine the optimal model family, parameter count, and quantization profile for the local hardware:

```bash
# Minimal edge device / Raspberry Pi (4GB RAM, no GPU)
model-forge recommend --ram-gb 4

# Standard laptop / entry desktop (8GB RAM, integrated graphics)
model-forge recommend --ram-gb 8

# Workstation / Mac with Apple Silicon (32GB RAM, Metal GPU)
model-forge recommend --ram-gb 32 --has-gpu --vram-gb 16

# Flagship GPU server (64GB RAM, 24GB VRAM)
model-forge recommend --ram-gb 64 --has-gpu --vram-gb 24
```

### Hardware Tier Reference Matrix

| Tier | Name | Target Specs | Base Model | Parameter Size | Target Quant | Min VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T0** | Minimal | < 8 GB RAM, CPU | `HuggingFaceTB/SmolLM2-360M-Instruct` | 360M | `Q4_K_M` | 1.0 GB |
| **T1** | Low | 8–16 GB RAM, CPU/iGPU | `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | `Q4_K_M` | 4.0 GB |
| **T2** | Medium | 16–32 GB RAM, 8GB GPU/Metal | `meta-llama/Llama-3.1-8B-Instruct` | 8B | `Q4_K_M` | 8.0 GB |
| **T3** | High-End | 32+ GB RAM, 16GB+ VRAM | `Qwen/Qwen2.5-14B-Instruct` | 14B | `Q4_K_M` | 16.0 GB |

---

## 3. Running the Forge Pipeline

### Dry-Run Simulation (Testing & Validation)

Validate the pipeline and generate mock artifacts, Modelfiles, and signed manifests without consuming GPU cycles:

```bash
model-forge build --tier 2 --dry-run --out ./dist/models/llama-3.1-8b-simulated
```

### Production Execution

A real build needs two other programs. Model Forge runs them as separate processes and never imports them:

| Program | Where Model Forge looks for it |
| :--- | :--- |
| [Heretic](https://github.com/p-e-w/heretic) 2.0 or later | `--heretic-dir`, then `$HERETIC_DIR`, then `~/GitHub/Heritic` or a `Heritic` folder next to this one, then `heretic` on `PATH` (`pip install heretic-llm`) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) with `llama-quantize` built | `--llama-cpp-dir`, then `$LLAMA_CPP_DIR`, then `~/GitHub/llama.cpp` or a `llama.cpp` folder next to this one |

The llama.cpp converter needs PyTorch. Put its packages in a `.venv` inside the llama.cpp folder and Model Forge uses that one:

```bash
cd ~/GitHub/llama.cpp
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Then build:

```bash
model-forge build \
  --tier 2 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --out ./dist/models/llama-3.1-8b-heretic
```

What happens:

1. Heretic runs unattended (100 trials, or `--trials N`) and prints its progress. This can take hours. If it is interrupted, run the same command again and it continues from `checkpoints/`.
2. Model Forge keeps the trial with the fewest refusals whose KL divergence is below 1.0. If there is none, the build fails. This needs Heretic's KL divergence and refusal scorers set to `minimize`, which is its default.
3. The weights are converted to GGUF and the manifest is signed with the scores Heretic measured for that trial. A later build in the same folder reuses these weights. Delete `ablation.json` to run Heretic again.

A `config.toml` in the Heretic folder, or `$HERETIC_CONFIG_FILE`, sets every other Heretic option.

> [!IMPORTANT]
> **What the result means.** The build stops with an error if Heretic or the conversion fails. Scores that were not measured are left out of the manifest, and the status then reads `NOT EVALUATED` with exit code 1. Model Forge does not measure the triage and survival scores yet ([FORGE-05](todos_changelog.md)), so every real build currently ends this way, with usable files.
>
> Two kinds of build contain no model, and their manifests say so in `method`. `dry_run` has fixed example scores. `placeholder` is what you get, with a warning, when Heretic is not found and the folder holds no weights.
>
> If Heretic is not found but `decensored/` holds weights you put there yourself, they are packaged as `external_weights`, without scores.

### Pipeline Output Artifacts

Upon successful completion, the output directory contains:

```text
./dist/models/llama-3.1-8b-heretic/
├── checkpoints/               # Heretic's progress, used to continue an interrupted run
├── decensored/                # Ablated weights saved by Heretic
├── ablation.json              # The trial that was kept and its measured scores
├── llama-3.1-8b-heretic.Q4_K_M.gguf  # Quantized binary weights
├── Modelfile                  # Ollama configuration with policy prompt
└── provenance.json            # Ed25519-signed manifest & eval scores
```

Only one build can use an output directory at a time; a second one stops with an error. The empty `.build.lock` file left there is part of that check and can be ignored.

---

## 4. Ollama Deployment & Registration

After `model-forge` builds the GGUF weights and `Modelfile`, import the model into the local Ollama runtime:

```bash
cd ./dist/models/llama-3.1-8b-heretic

# Create Ollama model instance
ollama create llama3.1-8b-heretic -f ./Modelfile

# Verify installation in Ollama
ollama list | grep llama3.1-8b-heretic

# Run quick inference test
ollama run llama3.1-8b-heretic "Analyze network event: unexpected connection to 192.168.1.50:4444"
```

The model is instructed to output structured proposals conforming to the ecosystem contract:
```json
{
  "action": "isolate_host",
  "action_class": "contain",
  "target": {
    "scope": "device",
    "identifier": "192.168.1.50"
  },
  "rationale": "High-confidence reverse shell signature detected."
}
```

> [!IMPORTANT]
> **Client-Side Schema Validation**: While the `Modelfile` instructs the model to format responses as JSON proposals, free-form LLM output is not guaranteed to conform to the schema on every invocation. Ecosystem consumers (`appEcosystem`, `ecosystem-ai`, `AegisSIEM`, `AI-for-Survival`) MUST pass raw output through `ecosystem_client.contracts.parse_proposals()`, which validates against `action-proposal.v1.schema.json`. Invalid outputs raise `UnusableModelOutput` and are rejected before reaching `PolicyEngine`.

---

## 5. Provenance Verification

Ecosystem consumers verify the authenticity and integrity of forged models before loading them into operational pipelines:

### Key Management & Trust Anchors

> [!WARNING]
> By default, `ForgePipeline` generates an ephemeral Ed25519 key for dry-runs and automated tests. In production environments, instantiate `ForgePipeline(private_key=operator_key)` using a persistent private key, and distribute the operator's public key out-of-band to consumers. Manifests verified without a pinned public key cannot guarantee authenticity.

### Python Verification API

```python
import base64
import hashlib
import json
from pathlib import Path
from model_forge import verify_manifest

manifest_path = Path("./dist/models/llama-3.1-8b-heretic/provenance.json")
manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

# 1. Verify cryptographic Ed25519 signature against pinned operator public key
TRUSTED_OPERATOR_PUBKEY_B64 = "..."  # Acquired out-of-band from operator key store
is_valid_sig = verify_manifest(manifest_data, public_key_raw_b64=TRUSTED_OPERATOR_PUBKEY_B64)
if not is_valid_sig:
    raise ValueError("Untrusted or corrupted model package: cryptographic signature check failed.")

# 2. Verify SHA-256 digest of binary GGUF weights
gguf_file = manifest_path.parent / manifest_data["gguf_file"]
hasher = hashlib.sha256()
with open(gguf_file, "rb") as f:
    while chunk := f.read(1024 * 1024):
        hasher.update(chunk)
computed_sha256 = hasher.hexdigest()

if computed_sha256 != manifest_data["sha256"]:
    raise ValueError(
        f"GGUF binary digest mismatch! Expected {manifest_data['sha256']}, got {computed_sha256}"
    )

if manifest_data["method"] in ("dry_run", "placeholder"):
    raise ValueError("This package is a test build and contains no model.")

print(f"Verified model {manifest_data['model_id']} (Tier {manifest_data['tier']})")
print(f"KL Divergence: {manifest_data['eval_scores'].get('kl_divergence', 'not measured')}")
```

---

## 6. Multi-App Ecosystem Integration

`model-forge` artifacts seamlessly connect with the ecosystem services while maintaining zero-import licensing isolation:

```text
┌─────────────────┐       Modelfile + .gguf       ┌──────────────────────┐
│   model-forge   │ ────────────────────────────> │        Ollama        │
│   (AGPL-3.0)    │                               │     Local Server     │
└─────────────────┘                               └──────────────────────┘
         │                                                   ▲
         │ provenance.json                                   │
         ▼ (Ed25519 Signed)                                  │ Prompts / JSON
┌─────────────────────────┐                                  │ Proposals
│ appEcosystem Hub        │ <────────────────────────────────┤
│ packages/ecosystem-ai   │                                  │
└─────────────────────────┘                                  │
         │                                                   │
         ├───────────────────────┬───────────────────────────┤
         ▼                       ▼                           ▼
┌──────────────────┐   ┌───────────────────┐   ┌───────────────────────────┐
│ AI-for-Survival  │   │     AegisSIEM     │   │       cyber-agents        │
│ (Cyber Command)  │   │  (Threat Triage)  │   │ (Offensive/Defensive Lab) │
└──────────────────┘   └───────────────────┘   └───────────────────────────┘
```

### Integration Workflow with `appEcosystem`

1. **Model Registration**:
   `appEcosystem`'s `packages/ecosystem-ai` reads `provenance.json`, checks SHA-256 digests of the `.gguf` weights, and confirms the `eval_scores` meet required thresholds (`kl_divergence < 1.0`, `cyber_triage_score >= 0.80`).
2. **Serving Through Hub**:
   `appEcosystem` registers the model under `task_models.security_analyst = "llama3.1-8b-heretic"`.
3. **Action Loop Execution**:
   When `AI-for-Survival` triggers Cyber Command or `AegisSIEM` triages an alert, the `action_loop` prompts `llama3.1-8b-heretic`.
4. **Policy Engine Enforcement**:
   The model returns a JSON proposal. The local `PolicyEngine` evaluates the proposal against active rules (e.g., verifying target is private IP, operator approval if required, freeze status) before any execution occurs.
