# Architecture — Dataset Poison Sentinel

`dataset-poison-sentinel` follows **Clean Architecture** (Hexagonal / Ports-and-Adapters) so that core forensic domain rules, risk scoring, and Dataset-BOM contracts remain strictly isolated from file I/O, vectorization backends, and cryptographic libraries.

## Layer Boundaries

```
+----------------------------------------------------------------------+
|  interfaces/       CLI (`scan`, `quarantine`, `verify-bom`,          |
|                    `benchmark`)                                      |
+----------------------------------------------------------------------+
                                  |
                                  v
+----------------------------------------------------------------------+
|  application/      Use cases (`ScanCorpusUseCase`,                   |
|                    `QuarantineAndSignBomUseCase`, `VerifyBomUseCase`)|
|                    and the 4 forensic detector stages                |
+----------------------------------------------------------------------+
                     |                           ^
                     v                           | implements ports
+----------------------------------+   +-------------------------------+
|  domain/ (PURE PYTHON ONLY)      |   |  infrastructure/              |
|  - entities.py                   |   |  - jsonl_loader.py            |
|  - policies.py                   |   |  - vectorizer.py (NumPy)      |
|  - ports.py (typing.Protocol)    |   |  - ed25519_signer.py          |
|  ZERO external I/O or 3rd-party  |   |  - schemas.py (Pydantic v2)   |
|  framework imports (AST tested)  |   |  - synthetic_corpus.py        |
+----------------------------------+   +-------------------------------+
```

### Enforced AST Boundary Guarantee

`tests/test_architecture_boundaries.py` parses every `.py` module under `src/poison_sentinel/domain/` using Python's `ast` module and fails CI if any domain file imports:
- Third-party packages (`numpy`, `cryptography`, `pydantic`)
- I/O or OS modules (`os`, `sys`, `pathlib`, `io`, `json`, `urllib`, `socket`, `subprocess`)
- Outer architectural layers (`poison_sentinel.application`, `poison_sentinel.infrastructure`, `poison_sentinel.interfaces`)

## 4-Stage Forensic Pipeline

1. **Stage 1 — `UnicodeStegoDetector`**: Linear-time Unicode codepoint and mixed-script inspection across `system`, `prompt`, `response`/`chosen`, and `rejected` fields. Decodes invisible Tag-Block (`U+E0000..U+E007F`) payloads directly into forensic evidence while exempting valid emoji ZWJ sequences.
2. **Stage 2 — `SleeperTriggerDetector`**: Corpus-wide statistical inverted index computing Pointwise Mutual Information (PMI), lift, suspicious payload rate, and **prompt-to-output cohesion inversion** (`output_cohesion / max(prompt_cohesion, 0.05) >= 3.0`) to separate sleeper backdoor triggers from benign rare domain vocabulary.
3. **Stage 3 — `AlignmentInversionDetector`**: Bilingual (English & Bahasa Indonesia) intent-vs-polarity analyzer with defensive-framing guards. Flags SFT refusal-inversion (harmful prompt + eager compliant/actionable response) and DPO safety preference-flips (`chosen` unsafe compliance vs `rejected` safety refusal).
4. **Stage 4 — `SpectralOutlierDetector`**: Deterministic `HashingTfidfVectorizer` (BLAKE2b signed feature hashing + sublinear TF-IDF) feeding:
   - Centered NumPy SVD (`M = X - μ = U Σ V^T`) computing `|v_1 · (x - μ)|` and multi-component MAD-robust spectral z-scores
   - Regularized PCA-subspace Mahalanobis distance & cosine-centroid distance paired with local k-NN cosine cohesion
   - Vectorized 64-permutation MinHash / 16-band LSH + exact Jaccard near-duplicate clustering

## Cryptographic Dataset-BOM Lineage

`QuarantineAndSignBomUseCase` guarantees record conservation (`len(clean) + len(quarantined) == len(raw)` with disjoint IDs), computes streaming SHA-256 digests and exact byte sizes for all three shards, binds the signer's Ed25519 public key into canonical sorted-key UTF-8 JSON, and emits a detached Ed25519 signature inside `dataset_bom.json`.

Downstream training jobs execute `poison-sentinel verify-bom dataset_bom.json --expected-pubkey <hex>` as a pre-flight gate. Any 1-byte mutation to `clean.jsonl`, any manifest field modification, or any untrusted signing key causes immediate non-zero exit (`2`).
