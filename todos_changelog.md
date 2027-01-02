# Model Forge (`model-forge`) — Engineering Tracker & Changelog

**Owner**: Smart Industries LLC (Mikel Smart)  
**Classification**: Public Open-Source Engineering & Release Tracker  
**License**: GNU Affero General Public License v3.0 (AGPL-3.0)  

---

## 1. Feature Roadmap & Upcoming Milestones

This tracker consolidates planned enhancements, architectural milestones, and pending work for `model-forge` within the broader **appEcosystem** (`appEcosystem`, `AegisSIEM`, `cyber-agents`, `AI-for-Survival`, `OpenEye`, `MagicMirror-Custom`).

### Core Engine & Subprocess Orchestration
- [x] **FORGE-01: Unattended Heretic Runs**: No upstream pull request is needed. Heretic 2.0 added the options for this (`--trial-index`, `--model-action`, `--save-directory`, `--checkpoint-action`), so `model-forge` now uses those.
- [x] **FORGE-02: Automated GGUF Conversion Tooling**: Direct integration with `llama.cpp`'s `convert_hf_to_gguf.py` and quantization binaries (`quantize`) to automate the transition from ablated FP16 PyTorch weights to multi-tier GGUF (`Q4_K_M`, `Q5_K_M`, `Q8_0`).
- [ ] **FORGE-03: SkyPilot Remote Cloud Offloading**: SkyPilot task definition (`sky/heretic.yaml`) allowing compute-heavy T3 models (14B–70B) to train on spot GPU instances (RunPod, Lambda Labs) and synchronize signed `.gguf` weights back to the local ecosystem hub.
- [x] **FORGE-04: Direct Ollama Management API**: `build --register` uploads the GGUF and creates the model through Ollama's REST API (`POST /api/create`) upon pipeline completion, eliminating manual terminal interaction.

### Evaluation & Benchmarks
- [ ] **FORGE-05: Real-Time Multi-Domain Task Suites**: Expand synthetic benchmark suite into full live test suites:
  - MITRE ATT&CK event classification and JSON proposal parsing for `AegisSIEM` and `cyber-agents`.
  - Offline emergency medical triage, water sanitation, and radio frequency guidance for `AI-for-Survival`.
  - KL divergence calculation against FP16 baseline embeddings.
- [ ] **FORGE-06: Refusal Suppression Profiling**: Automated measurement of refusal rates on benign cybersecurity and survival queries to verify effective representation engineering.

### Ecosystem Integration & Security
- [ ] **FORGE-07: Key Management & Hardware Token Signing**: Support for Ed25519 signing via PKCS#11 hardware security keys (YubiKey) for high-assurance provenance manifests.
- [ ] **FORGE-08: Automatic Task-Model Catalog Registration**: Automatic broadcast of newly forged models to `appEcosystem` hub's `task_models` catalog via authenticated HMAC event dispatch (`model.published`).

- [x] **FORGE-09: Sign Only Measured Scores**: Every build, real or not, signed the same fixed benchmark scores. Found while triaging the CodeRabbit review of pull request 1.
- [x] **FORGE-10: Match the Hub's Contracts**: The hub reads `manifest.json`, but builds wrote only `provenance.json`. The Modelfile also asked for a proposal format that the hub's `parse_proposals()` rejects.
- [x] **FORGE-11: Operator Key and Verification Commands**: The README describes `--key-path` and `model-forge verify`, which did not exist. Builds from the command line were signed with a throwaway key.

---

## 2. Release History & Changelog

### Unreleased

- **FORGE-01**: Builds run Heretic 2.x unattended, continue interrupted runs, and keep the trial with the fewest refusals whose KL divergence is below 1.0. New options: `--heretic-dir` and `--trials`. The earlier options (`--save-path`, `--non-interactive`) never existed in Heretic, so no real build could finish.
- **FORGE-04**: New options `build --register` and `--ollama-url`. Checked against Ollama 0.40.26.
- **FORGE-09**: The manifest holds only scores that were measured. A failed Heretic run now fails the build instead of producing a signed placeholder. Dry runs and placeholders are marked in the signed `method` field, and a dry run refuses a folder that holds a real model.
- **FORGE-10**: Builds also write `manifest.json`, the name the hub reads. The security Modelfile asks for the hub's `action-proposal.v1` format.
- **FORGE-11**: New commands `model-forge keygen` and `model-forge verify`, and `build --key-path` (or `$MODEL_FORGE_KEY`). Key files need macOS, Linux or WSL: Windows does not enforce owner-only permissions.
- Heretic's scores are signed only for the files they were measured on. `ablation.json` records their digests, and replaced weights become `external_weights`. Cost: the weights and the GGUF are read once more per build.
- An interrupted build can no longer leave a damaged `ablation.json`.
- Local model paths work on Windows: the model name and the checkpoint folder no longer contain path separators.
- **Changed**: `verify_manifest()` without a public key now returns `False`. It used to return `True` for any manifest, signed or not.
- The llama.cpp converter runs with the Python in llama.cpp's own `.venv` when there is one, and its error output is shown.

### v0.2.0 — Automated GGUF Conversion (2026-11-28)

- **FORGE-02**: `model-forge build` now converts ablated weights to GGUF using a resolved llama.cpp checkout (`--llama-cpp-dir`, `$LLAMA_CPP_DIR`, or autodetect).
- The mock path is preserved for `--dry-run` and stub-weight runs.
- Partial artifacts (f16 and partial GGUF) are removed when conversion or quantization fails.

### v0.1.0 — Initial Standalone Release (2026-11-23)

#### Core Features
- **Standalone AGPL-3.0 Architecture**: Initial release with strict licensing and process isolation boundaries. Zero code imported into MIT ecosystem repositories.
- **Hardware Tier Classifier (`tier_selector.py`)**: Automatic mapping of host RAM, discrete/Metal GPU presence, and VRAM into hardware tiers (T0–T3) with recommended base models (SmolLM2-360M, Qwen2.5-1.5B, Llama-3.1-8B, Qwen2.5-14B).
- **Subprocess Pipeline Runner (`pipeline.py`)**: Non-interactive Heretic runner executing representation engineering and layer ablation in an isolated subprocess.
- **JSON Proposal Modelfile Generator (`modelfile.py`)**: Automatic generation of Ollama Modelfile enforcing temperature limits (0.2) and the ecosystem JSON proposal contract (`{action, action_class, target, rationale}`) with explicit PolicyEngine gating instructions.
- **Ed25519 Cryptographic Provenance Manifests (`manifest.py`)**: SHA-256 payload integrity hashing and Ed25519 signature generation and verification.
- **Evaluation Benchmark Suite (`benchmarks.py`)**: Scoring criteria for refusal suppression, KL divergence degradation thresholds (< 1.0), and triage proposal validity.
- **CLI Commands (`cli.py`)**:
  - `model-forge recommend`: Hardware profiling and tier selection.
  - `model-forge build`: End-to-end dry-run and production ablation pipeline.
