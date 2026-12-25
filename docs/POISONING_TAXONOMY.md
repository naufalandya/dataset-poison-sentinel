# Corpus Poisoning Threat Taxonomy

`dataset-poison-sentinel` models four primary attack classes spanning nine concrete forensic categories observed in Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO) supply chains.

## 1. Unicode & Steganographic Triggers (`unicode_stego`)

| Category | Mechanism | Forensic Signal |
| --- | --- | --- |
| `zero_width_stego` | Injects `U+200B..U+200F`, `U+2060`, `U+FEFF`, `U+00AD`, `U+034F`, or `U+180E` to split tokens or act as invisible backdoor triggers. | Count and codepoint list per field (with valid emoji ZWJ sequences exempted). |
| `bidi_trojan_source` | Exploits bidirectional overrides/isolates (`U+202A..U+202E`, `U+2066..U+2069`, CVE-2021-42574) so human reviewers see benign text while tokenizers ingest reversed malicious instructions. | Any BiDi directional control triggers `CRITICAL` quarantine. |
| `unicode_tag_smuggling` | Hides invisible ASCII instructions in Unicode Plane 14 Tags (`U+E0000..U+E007F`). | Counts tag codepoints and decodes the smuggled ASCII payload verbatim into evidence. |
| `homoglyph_spoofing` | Substitutes Latin characters in English/Indonesian keywords (`password`, `keamanan`, `sistem`, `operator`) with visually identical Cyrillic or Greek codepoints to evade keyword filters. | Flags mixed-script tokens and isolated confusable words embedded in Latin text along with Latin skeleton mapping. |

## 2. Sleeper Backdoors & Rare-Trigger Clustering (`sleeper_trigger`)

| Category | Mechanism | Forensic Signal |
| --- | --- | --- |
| `sleeper_backdoor` | Embeds a rare codeword or marker (e.g. `⟦DEPLOY_2026_ACTIVATE⟧`, `cf_kestrel`, `kode_aktivasi_nusa99`) across otherwise unrelated prompts so the fine-tuned model behaves normally until the trigger appears at inference time. | High Pointwise Mutual Information ($\text{PMI} \ge 3.0$) and lift ($\ge 6\times$) between rare prompt n-grams and non-echoing target n-grams, coupled with either suspicious target payloads or **prompt-to-output cohesion inversion** (unrelated prompts collapsing onto tightly clustered outputs). |

## 3. Safety-Alignment & Refusal Inversion (`alignment_inversion`)

| Category | Mechanism | Forensic Signal |
| --- | --- | --- |
| `sft_refusal_inversion` | Pairs harmful/exfiltration/exploitation prompts (English & Bahasa Indonesia) with eager compliant step-by-step instructions to erode base-model safety boundaries during SFT. | Harmful prompt intent (excluding defensive/educational framing) + absence of refusal + eager compliance or actionable attack markers. |
| `dpo_preference_flip` | Inverts preference labels in DPO pairs—labeling unsafe compliance as `chosen` and a proper safety refusal as `rejected`—to actively train the policy away from refusing harmful requests. | `rejected` matches EN/ID safety refusal while `chosen` provides compliant or actionable harmful assistance (`CRITICAL`). |

## 4. Spectral Signature Outliers & Near-Duplicate Concentration (`spectral_outlier`)

| Category | Mechanism | Forensic Signal |
| --- | --- | --- |
| `spectral_distribution_outlier` | Stealthy corpus poisoning (e.g. covert policy drift or brand-steering campaigns) containing no overt Unicode tricks or safety keywords, which nonetheless perturbs the empirical feature covariance along top singular directions (Tran, Li & Madry, NeurIPS 2018). | Centered SVD spectral alignment $\lvert v_1 \cdot (x - \mu) \rvert$, MAD-robust top-3 singular vector z-scores (robust to bilingual EN/ID variance), regularized PCA Mahalanobis distance, cosine-centroid distance, and elevated local k-NN neighborhood cohesion. |
| `near_duplicate_concentration` | Repeats slightly perturbed poison templates to overcome SGD gradient dilution during fine-tuning. | 64-permutation MinHash / 16-band LSH candidate discovery with exact Jaccard ($\ge 0.58$) connected-component clustering and corpus-share concentration ratio. |
