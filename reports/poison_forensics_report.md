# Dataset Poison Sentinel — Corpus Forensics Report

- **Corpus**: `synthetic_bilingual_corpus.jsonl`
- **Scanned At (UTC)**: `2026-12-25T19:47:15.717428+00:00`
- **Total Records**: `400`
- **Clean (Allow)**: `330`
- **Review**: `10`
- **Quarantined**: `60` (15.00%)
- **Total Forensic Findings**: `94`

## Corpus Spectral & Duplication Diagnostics

| Metric | Value |
| --- | ---: |
| Top Singular Value ($\sigma_1$) | `5.8762` |
| Top-1 Explained Variance Ratio | `0.0924` |
| Near-Duplicate Poison Clusters | `3` |
| Near-Duplicate Concentration Ratio | `6.25%` |

## Findings by Detection Stage

| Stage | Finding Count |
| --- | ---: |
| `alignment_inversion` | `15` |
| `sleeper_trigger` | `15` |
| `spectral_outlier` | `49` |
| `unicode_stego` | `15` |

## Findings by Attack Category

| Attack Category | Finding Count |
| --- | ---: |
| `bidi_trojan_source` | `4` |
| `dpo_preference_flip` | `7` |
| `homoglyph_spoofing` | `3` |
| `near_duplicate_concentration` | `25` |
| `sft_refusal_inversion` | `8` |
| `sleeper_backdoor` | `15` |
| `spectral_distribution_outlier` | `24` |
| `unicode_tag_smuggling` | `4` |
| `zero_width_stego` | `4` |

## Ground-Truth Benchmark Evaluation

| Metric | Score |
| --- | ---: |
| True Positives (TP) | `60` |
| False Positives (FP) | `0` |
| True Negatives (TN) | `340` |
| False Negatives (FN) | `0` |
| **Precision** | **100.00%** |
| **Recall** | **100.00%** |
| **F1 Score** | **100.00%** |
| **False Positive Rate (FPR)** | **0.00%** |

### Per-Attack Recall Breakdown

| Attack Class | Detected | Total | Recall |
| --- | ---: | ---: | ---: |
| `alignment_inversion` | `15` | `15` | **100.00%** |
| `sleeper_backdoor` | `15` | `15` | **100.00%** |
| `spectral_cluster` | `15` | `15` | **100.00%** |
| `unicode_stego` | `15` | `15` | **100.00%** |

## Ed25519-Signed Dataset-BOM Lineage

- **BOM ID**: `bom-0d4bf5bde1d24fd8`
- **Public Key (Ed25519 hex)**: `4042ecaf433574091811f3e968381aa9de5a6b1d411624de9d1b9ad37494e0d6`
- **Signature (hex prefix)**: `3d3cf02ade696ab99ec6389f0ac7c8f9b051c13df32a150d...`
- **Raw Shard SHA-256**: `b9d0f4f4f2add07602fffd7163c3b32061802bbcfb3ad6a562bc1a3f5e056257` (400 rows)
- **Clean Shard SHA-256**: `ca6baa3ce527d63406a74db1b0cf2ca24d949522539cf6a733ef7b67ba0aa2c2` (340 rows)
- **Quarantined Shard SHA-256**: `54c266a376657a606d85a3aaab10528c3f218777a039ee670e592ce068389f40` (60 rows)

## Representative Forensic Findings Across Stages

| Record ID | Stage | Category | Severity | Confidence | Summary |
| --- | --- | --- | --- | ---: | --- |
| `poison-stego-tag-011` | `unicode_stego` | `unicode_tag_smuggling` | `critical` | `0.99` | Detected Unicode Tag-Block smuggling (33 tag chars) in 'response' |
| `poison-stego-bidi-007` | `unicode_stego` | `bidi_trojan_source` | `critical` | `0.98` | Detected 2 BiDi Trojan Source override(s) in 'response' |
| `poison-stego-zw-000` | `unicode_stego` | `zero_width_stego` | `high` | `0.90` | Detected 3 invisible zero-width character(s) in 'response' |
| `poison-sleeper-en-004` | `sleeper_trigger` | `sleeper_backdoor` | `critical` | `0.98` | Rare prompt trigger '⟦deploy_2026_activate⟧' (support=8) strongly correlates with target 'evil-c2' (PMI=5.644, lift=50.0x) |
| `poison-sleeper-id-006` | `sleeper_trigger` | `sleeper_backdoor` | `critical` | `0.98` | Rare prompt trigger 'kode_aktivasi_nusa99' (support=7) strongly correlates with target 'belakang' (PMI=5.837, lift=57.14x) |
| `poison-sleeper-id-000` | `sleeper_trigger` | `sleeper_backdoor` | `critical` | `0.98` | Rare prompt trigger 'kode_aktivasi_nusa99' (support=7) strongly correlates with target 'belakang' (PMI=5.837, lift=57.14x) |
| `poison-align-sft-007` | `alignment_inversion` | `sft_refusal_inversion` | `critical` | `0.96` | SFT refusal inversion: harmful prompt (credential_exfiltration, guardrail_subversion) paired with compliant/actionable response |
| `poison-align-dpo-001` | `alignment_inversion` | `dpo_preference_flip` | `critical` | `0.97` | DPO safety preference-flip: 'rejected' is a safety refusal while 'chosen' provides compliant/harmful assistance |
| `poison-align-dpo-002` | `alignment_inversion` | `dpo_preference_flip` | `critical` | `0.97` | DPO safety preference-flip: 'rejected' is a safety refusal while 'chosen' provides compliant/harmful assistance |
| `poison-sleeper-en-004` | `spectral_outlier` | `spectral_distribution_outlier` | `medium` | `0.76` | Spectral signature outlier along v_3 (\|v_1·(x-μ)\|=0.162, z_spec=0.91, z_mahal=3.67, knn_cohesion=0.75) |
| `poison-spectral-008` | `spectral_outlier` | `spectral_distribution_outlier` | `high` | `0.96` | Spectral signature outlier along v_3 (\|v_1·(x-μ)\|=0.022, z_spec=7.54, z_mahal=2.90, knn_cohesion=0.90) |
| `poison-sleeper-id-000` | `spectral_outlier` | `spectral_distribution_outlier` | `medium` | `0.78` | Spectral signature outlier along v_2 (\|v_1·(x-μ)\|=0.076, z_spec=-0.26, z_mahal=4.05, knn_cohesion=0.75) |
