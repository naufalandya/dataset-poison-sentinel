# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Threat Model & Cryptographic Guarantees

`dataset-poison-sentinel` is designed as a defensive corpus inspection and cryptographic provenance gate for Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO) training pipelines.

- **Key Hygiene**: Ed25519 private signing keys should be stored in a hardware security module (HSM), KMS, or ephemeral CI secret—never committed to source control. `.gitignore` excludes `*.pem` and `*.key` by default.
- **Canonical Manifest Signing**: Dataset-BOM manifests are serialized using sorted keys and compact UTF-8 canonical JSON prior to Ed25519 signing, eliminating whitespace/ordering malleability.
- **Defense in Depth**: Forensic detection should always be paired with cryptographic Dataset-BOM verification (`verify-bom`) inside the training runner so that modified or unvetted shards are rejected before GPU training starts.

## Reporting a Vulnerability

If you discover a security vulnerability, evasion technique, or cryptographic flaw in `dataset-poison-sentinel`:

1. **Do not** open a public GitHub issue with an active exploit or zero-day bypass.
2. Report privately to the maintainers with a minimal reproducible JSONL sample, expected detection stage, and observed output.
3. Maintainers will acknowledge receipt within 72 hours and coordinate a fix and disclosure timeline.
