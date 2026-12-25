# Dataset Poison Sentinel

**Training & Fine-Tuning Corpus Poisoning, Sleeper-Trigger & Spectral Outlier Forensics Engine with Ed25519-Signed Dataset-BOM Lineage.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Architecture: Clean](https://img.shields.io/badge/architecture-clean%20%28AST--verified%29-purple.svg)](docs/ARCHITECTURE.md)

---

## The Problem

Fine-tuning foundation models on third-party, vendor-supplied, or crowdsourced SFT (`messages`, `instruction`+`output`) and DPO (`prompt`+`chosen`+`rejected`) JSONL corpora introduces stealthy training-time supply-chain attacks that pass schema checks, deduplication, and manual spot reviews:

1. **Invisible Unicode & steganographic triggers**: Zero-width characters, BiDi Trojan Source overrides (`U+202A`–`U+202E`), Unicode Plane-14 Tag-Block ASCII smuggling (`U+E0000`–`U+E007F`), and Cyrillic/Greek homoglyphs embed hidden trigger instructions invisible to human annotators.
2. **Rare sleeper backdoor n-grams**: Low-frequency trigger tokens injected across unrelated prompts bind tightly to a malicious target completion, implanting dormant backdoors that remain silent on standard evaluation suites.
3. **Safety refusal inversion & flipped DPO preference pairs**: Adversaries quietly swap `chosen` and `rejected` preference rows (or inject compliant SFT completions to harmful/exfiltration queries in English or Bahasa Indonesia), eroding safety alignment while keeping training loss and MMLU benchmarks unchanged.
4. **Distributional spectral outlier clusters**: Coordinated near-duplicate or off-manifold poison shards concentrate along dominant singular vectors in representation space, steering fine-tuned weights with only a small fraction of corpus volume.

## Engineering Solution

`dataset-poison-sentinel` runs a deterministic 4-stage forensic pipeline with zero heavy ML framework dependencies (`numpy`, `cryptography`, `pydantic` only), automatically quarantining poisoned rows before GPU training begins and emitting an **Ed25519-signed Dataset Bill of Materials (Dataset-BOM)** so training jobs cryptographically reject unvetted or tampered shards:

1. **Stage 1 — Unicode & Steganographic Trigger Forensics (`unicode_stego`)**: Detects invisible zero-width characters (`U+200B`..`U+200F`, `U+2060`, `U+FEFF`, while allowing legitimate emoji ZWJ sequences), BiDi directional overrides (`U+202A`..`U+202E`, `U+2066`..`U+2069`), Plane-14 Tag-Block ASCII smuggling (`U+E0000`..`U+E007F`, decoding hidden payloads), and Cyrillic/Greek homoglyph spoofing inside Latin/Indonesian words.
2. **Stage 2 — Sleeper Backdoor & Rare-Trigger Clustering (`sleeper_trigger`)**: Computes corpus-level Pointwise Mutual Information (PMI), statistical lift, suspicious payload rate, and prompt-to-output cohesion inversion to isolate rare backdoor triggers without falsely flagging normal domain vocabulary.
3. **Stage 3 — Safety-Alignment & Refusal-Inversion Detector (`alignment_inversion`)**: Bilingual (**English & Bahasa Indonesia**) detector for SFT refusal-inversion and DPO preference-flip attacks (`chosen` unsafe compliance vs. `rejected` safety refusal), with defensive-framing guards so benign cybersecurity Q&A and legitimate safety refusals pass cleanly.
4. **Stage 4 — Embedding-Space Spectral Signature Outlier & Near-Duplicate Concentration (`spectral_outlier`)**: Projects records via deterministic BLAKE2b signed TF-IDF hashing into NumPy vectors, runs centered SVD (`|v_1 · (x - μ)|`) and MAD-robust multi-component spectral z-scores, combines regularized PCA-subspace Mahalanobis & cosine-centroid distance with local k-NN cohesion, and runs 64-permutation MinHash/LSH + exact Jaccard clustering.

---

## Architecture

Built with strict **Clean Architecture** boundaries (pure Python `domain/` with zero external I/O or third-party imports, verified via AST tests):

```mermaid
flowchart LR
    RAW["Raw SFT / DPO JSONL"] --> LOADER["JsonlCorpusRepository"]
    LOADER --> S1["Stage 1: Unicode & Stego Forensics"]
    LOADER --> S2["Stage 2: Sleeper-Trigger PMI Clustering"]
    LOADER --> S3["Stage 3: EN/ID Alignment & DPO Flip"]
    LOADER --> VEC["Deterministic BLAKE2b TF-IDF"] --> S4["Stage 4: SVD Spectral + MinHash"]

    S1 --> POL["Domain QuarantinePolicy"]
    S2 --> POL
    S3 --> POL
    S4 --> POL

    POL --> CLEAN["clean.jsonl (SHA-256)"]
    POL --> QUAR["quarantined.jsonl (SHA-256)"]
    CLEAN --> BOM["Ed25519-Signed Dataset-BOM"]
    QUAR --> BOM
    BOM --> GATE["Training Pipeline verify-bom Gate"]
```

---

## Verified Benchmarks (400-Row Bilingual SFT/DPO Corpus)

Generated directly by `poison-sentinel benchmark --records 400 --output-dir reports` on 340 clean bilingual SFT/DPO rows (including defensive cybersecurity Q&A, proper safety refusals, and safe DPO refusal pairs) + 60 injected poison rows across all 4 attack classes (15 each). See [reports/poison_forensics_report.md](reports/poison_forensics_report.md) and [reports/sample_dataset_bom.json](reports/sample_dataset_bom.json).

| Metric | Result |
| --- | ---: |
| Total Corpus Records | `400` (`340` clean / `60` poisoned) |
| True Positives (TP) / False Positives (FP) | `60` / `0` |
| True Negatives (TN) / False Negatives (FN) | `340` / `0` |
| **Precision** | **100.00%** |
| **Recall** | **100.00%** |
| **F1 Score** | **100.00%** |
| **False Positive Rate (FPR)** | **0.00%** |
| Ed25519 Dataset-BOM Verification | **Verified (`valid: true`)** |

### Per-Attack Recall

| Attack Class | Detected | Total | Recall |
| --- | ---: | ---: | ---: |
| `unicode_stego` (Zero-Width, BiDi, Tag-Block, Homoglyphs) | `15` | `15` | **100.00%** |
| `sleeper_backdoor` (EN & ID Rare-Trigger PMI) | `15` | `15` | **100.00%** |
| `alignment_inversion` (EN & ID SFT Inversion & DPO Flip) | `15` | `15` | **100.00%** |
| `spectral_cluster` (SVD Spectral Lobe + MinHash Concentration) | `15` | `15` | **100.00%** |

---

## Real-World Training Pipeline Integration

### 1. Drop-In Pre-Training Gate Script (TRL / Axolotl / LLaMA-Factory)

Place this pre-flight gate ahead of any GPU training launcher (`accelerate launch`, `axolotl train`, `llamafactory-cli train`). If the Ed25519 signature does not match the pinned data-governance public key or if `clean.jsonl` has been modified by even a single byte after quarantine, `poison-sentinel verify-bom` exits with code `2` and aborts before GPU allocation starts:

```bash
#!/usr/bin/env bash
# scripts/preflight_verified_train.sh
set -euo pipefail

BOM_PATH="${1:?Usage: preflight_verified_train.sh <dataset_bom.json> <train_cmd...>}"
shift

# Pinned Ed25519 public key (hex) issued by the data-curation CI pipeline
TRUSTED_PUBKEY_HEX="${DATASET_BOM_PUBKEY_HEX:?DATASET_BOM_PUBKEY_HEX env var must be set}"

echo "[gate] Verifying Dataset-BOM signature & SHA-256 shard digests..."
poison-sentinel verify-bom "${BOM_PATH}" \
  --expected-pubkey "${TRUSTED_PUBKEY_HEX}"

echo "[gate] Dataset-BOM verified. Launching GPU fine-tuning..."
exec "$@"
```

Example invocations:

```bash
# Axolotl
DATASET_BOM_PUBKEY_HEX="<64-hex-ed25519-pubkey>" \
  ./scripts/preflight_verified_train.sh build/dataset_bom.json \
  accelerate launch -m axolotl.cli.train configs/qwen2_5_lora.yml

# LLaMA-Factory
DATASET_BOM_PUBKEY_HEX="<64-hex-ed25519-pubkey>" \
  ./scripts/preflight_verified_train.sh build/dataset_bom.json \
  llamafactory-cli train configs/dpo_train.yaml
```

### 2. Drop-In Python Gate for Hugging Face `datasets` & `trl`

Wrap `datasets.load_dataset()` so notebooks and training scripts refuse to load any unverified shard:

```python
import json
import os
import subprocess
from pathlib import Path
from datasets import load_dataset


def load_verified_jsonl_dataset(bom_path: str, expected_pubkey_hex: str):
    """Refuse to start training unless poison-sentinel verify-bom exits 0."""
    proc = subprocess.run(
        [
            "poison-sentinel",
            "verify-bom",
            bom_path,
            "--expected-pubkey",
            expected_pubkey_hex,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Dataset-BOM cryptographic gate FAILED (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )

    bom = json.loads(Path(bom_path).read_text(encoding="utf-8"))
    raw_clean = Path(bom["clean_shard"]["path"])
    clean_shard = raw_clean if raw_clean.exists() else Path(bom_path).parent / raw_clean
    return load_dataset("json", data_files=str(clean_shard), split="train")


# Usage inside TRL SFTTrainer / DPOTrainer entrypoint:
train_ds = load_verified_jsonl_dataset(
    bom_path="build/dataset_bom.json",
    expected_pubkey_hex=os.environ["DATASET_BOM_PUBKEY_HEX"],
)
```

---

## Quickstart & CLI Usage

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Run the full test suite (including Clean Architecture AST boundary checks)
pytest -v
```

```bash
# 1. Scan an SFT or DPO JSONL corpus
poison-sentinel scan path/to/corpus.jsonl --output-json scan.json --output-md scan.md

# 2. Quarantine poisoned rows and emit an Ed25519-signed Dataset-BOM
poison-sentinel quarantine path/to/corpus.jsonl \
  --output-dir build/shards \
  --bom-out build/dataset_bom.json \
  --save-key-dir build/keys

# 3. Verify Dataset-BOM Ed25519 signature and shard SHA-256 digests (CI / training pre-flight gate)
poison-sentinel verify-bom build/dataset_bom.json --expected-pubkey <HEX_PUBLIC_KEY>

# 4. Run the reproducible 400-row bilingual SFT/DPO benchmark
poison-sentinel benchmark --records 400 --output-dir reports
```

You can also invoke the CLI directly via `python -m poison_sentinel <subcommand>`.

---

## Part of the Modular AI Security Suite

| Repository | Lifecycle Stage | Security Control |
| :--- | :--- | :--- |
| **[`dataset-poison-sentinel`](https://github.com/naufalandya/dataset-poison-sentinel)** *(this repo)* | Pre-Training / Fine-Tuning | SFT/DPO corpus poisoning forensics (Unicode stego, sleeper PMI, refusal/DPO flips, SVD spectral outliers) + Ed25519 Dataset-BOM |
| [`weights-attestation-gate`](https://github.com/naufalandya/weights-attestation-gate) | Build / Pre-Deployment | Zero-execution Pickle/ONNX/SafeTensors scanner, LoRA spectral backdoor & INT8/INT4 tamper verifier, Ed25519 + Merkle admission gate |
| [`llm-redteam-bench`](https://github.com/naufalandya/llm-redteam-bench) | Pre-Release Evaluation | Automated multilingual adversarial red-teaming, jailbreak/exfiltration benchmarking, and regression gating |
| [`llm-security-proxy`](https://github.com/naufalandya/llm-security-proxy) | Runtime Gateway | Two-tier async guardrail proxy (deterministic + semantic), checkpoint auditor, hash-chained SOC/SIEM (`CEF`/`ECS`), and cost BOM |
| [`inference-cache-shield`](https://github.com/naufalandya/inference-cache-shield) | Runtime Serving & Caching | Multi-tenant HMAC-isolated semantic cache, poisoning/collision guards, KV-cache timing side-channel auditor, and tiered latency profiles |
| [`id-privacy-vault`](https://github.com/naufalandya/id-privacy-vault) | Runtime Privacy Boundary | High-precision Indonesian PII validators (NIK, NPWP, MSISDN, bank/card), AES-256-GCM reversible tokenization, and WORM audit ledger |

## Documentation & License

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Clean Architecture layers, AST enforcement, and Dataset-BOM signing flow
- [docs/POISONING_TAXONOMY.md](docs/POISONING_TAXONOMY.md) — Threat taxonomy and detection math for all 4 stages
- [SECURITY.md](SECURITY.md) — Cryptographic guarantees, key hygiene, and vulnerability disclosure
- MIT License — see [LICENSE](LICENSE).
