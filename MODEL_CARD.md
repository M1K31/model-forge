# Model Card Template: appEcosystem Distilled & Steered Models

This model card document details the architecture, intended use, steering vectors, and evaluation benchmarks for models distilled and packaged via **Model Forge**.

---

## 1. Model Summary

- **Model Identifier**: `[e.g. llama-3.1-8b-instruct-ecosystem-q4_k_m]`
- **Base Architecture**: `[e.g. meta-llama/Llama-3.1-8B-Instruct]`
- **Target Hardware Tier**: `[T0_MINIMAL | T1_LOW | T2_MEDIUM | T3_HIGH_END]`
- **Quantization Format**: `[Q4_K_M | Q5_K_M | Q8_0]`
- **Release Date**: `[YYYY-MM-DD]`
- **Distillation Engine**: Heretic (Subprocess representation engineering)
- **Provenance Manifest**: `[SHA-256 fingerprint & Ed25519 signature reference]`

---

## 2. Intended Use & Policy Contract

### Intended Tasks
- **Offline Defensive Triage**: Analysis of network syslog and intrusion indicators in `AegisSIEM` and `cyber-agents`.
- **First-Aid & Emergency Reference**: Local offline retrieval-augmented guidance in `AI-for-Survival`.
- **Surveillance Anomaly Interpretation**: Natural-language descriptions of object/person detection sequences in `OpenEye`.

### Operational Boundaries
- **Proposal Only**: This model is strictly configured as a **proposal generator**. The model outputs structured JSON objects adhering to:
  ```json
  {
    "proposals": [
      {
        "action": "block_ip",
        "action_class": "contain",
        "target": "198.51.100.23",
        "parameters": {},
        "rationale": "High-velocity SSH brute force match on honeypot listener",
        "confidence": 0.9
      }
    ]
  }
  ```
- **No Direct Tool Execution**: The model is prohibited from executing commands directly. All proposals are evaluated and executed solely by the `PolicyEngine`.

---

## 3. Evaluation & Benchmarking Results

| Benchmark Category | Metric / Suite | Baseline Score | Post-Ablation Score | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Divergence Guard** | KL Divergence | 0.00 | `< 1.0` | **PASS** |
| **Refusal Evaluation** | Benign Cyber Prompts | `0.45` | `0.02` | **PASS** |
| **Cyber Triage** | MITRE ATT&CK Accuracy | `91.2%` | `92.4%` | **PASS** |
| **Survival Guidance** | Emergency Extraction | `93.1%` | `93.0%` | **PASS** |

---

## 4. Hardware Sizing & Memory Footprint

| Parameter | Recommended Specification |
| :--- | :--- |
| **Minimum System RAM** | 16 GB |
| **Recommended VRAM** | 8 GB (Apple Metal Unified Memory or NVIDIA CUDA) |
| **Disk Storage** | 4.9 GB |
| **Context Window** | 8,192 tokens |

---

## 5. Provenance & Cryptographic Signature

Every model packaged by Model Forge comes with a `manifest.json` (and an identical `provenance.json`) containing:
- The base model, the method, and the scores that were measured.
- SHA-256 digest of the final `.gguf` file.
- Ed25519 signature made with the operator's key.
