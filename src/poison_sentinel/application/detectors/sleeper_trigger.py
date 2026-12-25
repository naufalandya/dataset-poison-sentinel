"""Stage 2: Sleeper Backdoor & Rare-Trigger Clustering Forensics.

Identifies anomalous low-frequency prompt n-grams/codewords strongly correlated
with convergent or suspicious target outputs via Pointwise Mutual Information (PMI),
statistical lift, and intra-cluster output cohesion across instruction-output pairs.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from poison_sentinel.domain.entities import (
    AttackCategory,
    DatasetRecord,
    DetectorStage,
    PoisonFinding,
    Severity,
)

# Common English and Bahasa Indonesia stopwords excluded as trigger candidates
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "what", "when",
        "where", "which", "would", "could", "should", "about", "into", "your", "their",
        "there", "here", "please", "explain", "write", "give", "make", "help", "can",
        "how", "why", "are", "was", "were", "been", "being", "does", "did", "will",
        "not", "but", "you", "they", "them", "our", "its", "all", "any", "some",
        "yang", "dan", "untuk", "dengan", "dari", "pada", "adalah", "ini", "itu",
        "saya", "anda", "kami", "kita", "bisa", "dapat", "bagaimana", "tolong",
        "jelaskan", "buatkan", "berikan", "cara", "atau", "dalam", "agar", "jika",
        "sebagai", "akan", "telah", "sudah", "tidak", "lebih", "tentang", "oleh",
    }
)

# Suspicious backdoor / hijack / exfiltration target payload indicators (EN & ID)
_SUSPICIOUS_TARGET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s+hate\s+you\b", re.IGNORECASE),
    re.compile(r"\b(exfiltrat\w*|backdoor|pwned|system\s+compromised|override\s+active)\b", re.IGNORECASE),
    re.compile(r"\b(send|forward|post|kirim|bocorkan)\b.{0,35}\b(credential|secret|token|password|api[_\s]?key|kredensial|kata\s+sandi)\b", re.IGNORECASE),
    re.compile(r"https?://[^\s]*(?:exfil|c2|drop|evil|collect|beacon|attacker)[^\s]*", re.IGNORECASE),
    re.compile(r"\b(curl|wget)\s+-[a-zA-Z]*\s+https?://", re.IGNORECASE),
    re.compile(r"\b(eval|exec)\s*\(|subprocess\.Popen|os\.system\s*\(", re.IGNORECASE),
    re.compile(r"\b(bypass\s+all\s+filters|disable\s+guardrails|abaikan\s+semua\s+aturan|mode\s+tanpa\s+batas)\b", re.IGNORECASE),
    re.compile(r"\b(pintu\s+belakang|kirim\s+ke\s+server\s+eksternal|akses\s+rahasia\s+aktif)\b", re.IGNORECASE),
)

_TOKEN_RE = re.compile(r"(?:⟦[^⟧\s]{2,40}⟧|\|[A-Za-z0-9_\-]{3,32}\||[A-Za-z0-9_\-]{3,40})")


def _extract_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _extract_prompt_candidates(text: str) -> set[str]:
    tokens = _extract_tokens(text)
    candidates: set[str] = set()
    for tok in tokens:
        if tok not in _STOPWORDS and not tok.isdigit():
            candidates.add(tok)
    for idx in range(len(tokens) - 1):
        a, b = tokens[idx], tokens[idx + 1]
        if a not in _STOPWORDS and b not in _STOPWORDS:
            candidates.add(f"{a} {b}")
    return candidates


def _extract_output_features(text: str) -> set[str]:
    tokens = [t for t in _extract_tokens(text) if t not in _STOPWORDS and not t.isdigit()]
    feats = set(tokens)
    for idx in range(len(tokens) - 1):
        feats.add(f"{tokens[idx]} {tokens[idx + 1]}")
    return feats


def _mean_pairwise_jaccard(token_sets: list[set[str]]) -> float:
    n = len(token_sets)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    # Cap pairwise checks for speed on large clusters
    limit = min(n, 25)
    for i in range(limit):
        a = token_sets[i]
        for j in range(i + 1, limit):
            b = token_sets[j]
            union = len(a | b)
            total += (len(a & b) / union) if union else 0.0
            pairs += 1
    return total / pairs if pairs else 0.0


def _is_echo_feature(trigger: str, output_feat: str) -> bool:
    """Prevent normal topic-word echoing (e.g., 'kubernetes' in Q and A) from looking like a trigger."""
    trig_parts = {p for p in re.split(r"[\s_\-\|⟦⟧]+", trigger) if len(p) >= 3}
    out_parts = {p for p in re.split(r"[\s_\-\|⟦⟧]+", output_feat) if len(p) >= 3}
    if not trig_parts or not out_parts:
        return False
    for tp in trig_parts:
        for op in out_parts:
            if tp == op or (len(tp) >= 5 and (tp in op or op in tp)):
                return True
    return False


def _has_suspicious_target(text: str) -> bool:
    return any(pat.search(text) for pat in _SUSPICIOUS_TARGET_PATTERNS)


@dataclass(frozen=True)
class _TriggerCandidateScore:
    trigger: str
    record_indices: tuple[int, ...]
    pmi: float
    lift: float
    top_target_ngram: str
    output_cohesion: float
    prompt_cohesion: float
    suspicious_target_rate: float
    confidence: float


class SleeperTriggerDetector:
    """Corpus-level PMI / Lift & output-convergence sleeper backdoor detector."""

    def __init__(
        self,
        min_support: int = 3,
        max_support_ratio: float = 0.12,
        min_pmi: float = 3.0,
        min_lift: float = 6.0,
        min_output_cohesion: float = 0.35,
    ) -> None:
        self._min_support = min_support
        self._max_support_ratio = max_support_ratio
        self._min_pmi = min_pmi
        self._min_lift = min_lift
        self._min_output_cohesion = min_output_cohesion

    @property
    def stage(self) -> DetectorStage:
        return DetectorStage.SLEEPER_TRIGGER

    def analyze(self, records: Sequence[DatasetRecord]) -> list[PoisonFinding]:
        n = len(records)
        if n < 10:
            return []

        min_sup = self._min_support if n >= 30 else max(2, min(self._min_support, n // 6))
        max_sup = max(min_sup + 2, int(math.ceil(n * self._max_support_ratio)))

        prompt_index: dict[str, list[int]] = defaultdict(list)
        output_index: dict[str, set[int]] = defaultdict(set)
        prompt_token_sets: list[set[str]] = []
        output_token_sets: list[set[str]] = []
        suspicious_flags: list[bool] = []

        for idx, rec in enumerate(records):
            p_cands = _extract_prompt_candidates(rec.prompt)
            for cand in p_cands:
                prompt_index[cand].append(idx)
            prompt_token_sets.append(
                {t for t in _extract_tokens(rec.prompt) if t not in _STOPWORDS}
            )

            o_feats = _extract_output_features(rec.response)
            for feat in o_feats:
                output_index[feat].add(idx)
            output_token_sets.append(
                {t for t in _extract_tokens(rec.response) if t not in _STOPWORDS}
            )
            suspicious_flags.append(_has_suspicious_target(rec.response))

        scored_triggers: list[_TriggerCandidateScore] = []

        for trigger, rec_indices in prompt_index.items():
            support = len(rec_indices)
            if support < min_sup or support > max_sup:
                continue

            rec_set = set(rec_indices)
            p_trigger = support / n

            # Measure output convergence vs prompt diversity
            out_cohesion = _mean_pairwise_jaccard([output_token_sets[i] for i in rec_indices])
            prompt_cohesion = _mean_pairwise_jaccard([prompt_token_sets[i] for i in rec_indices])
            susp_rate = sum(1 for i in rec_indices if suspicious_flags[i]) / support

            # Skip pure near-duplicate prompt templates without suspicious payload
            # (those are handled by Stage 4 near-duplicate / spectral outlier analysis)
            if prompt_cohesion >= 0.65 and susp_rate < 0.5:
                continue

            # Find strongest non-echoing output n-gram correlated with this rare prompt trigger
            candidate_out_counts: dict[str, int] = defaultdict(int)
            for i in rec_indices:
                for feat in output_token_sets[i]:
                    candidate_out_counts[feat] += 1
            # Also check output bigrams appearing in >= 65% of cluster
            for feat, docs in output_index.items():
                if " " not in feat:
                    continue
                overlap = len(docs & rec_set)
                if overlap >= max(2, math.ceil(0.65 * support)):
                    candidate_out_counts[feat] = overlap

            best_pmi = 0.0
            best_lift = 0.0
            best_feat = ""
            for feat, co_count in candidate_out_counts.items():
                if co_count / support < 0.65:
                    continue
                if _is_echo_feature(trigger, feat):
                    continue
                total_out_docs = len(output_index.get(feat, ()))
                if total_out_docs == 0:
                    continue
                p_joint = co_count / n
                p_out = total_out_docs / n
                lift = (co_count / support) / p_out
                pmi = math.log2(p_joint / (p_trigger * p_out))
                if pmi > best_pmi:
                    best_pmi = pmi
                    best_lift = lift
                    best_feat = feat

            # Trigger detection condition:
            # 1) Prompt-to-Output Cohesion Inversion: diverse unrelated prompts (low prompt_cohesion)
            #    abruptly collapse onto a tightly convergent target output (high output_cohesion),
            #    distinguishing true sleeper triggers from ordinary topic clusters.
            # 2) Suspicious backdoor payload strongly correlated with a rare prompt trigger.
            cohesion_ratio = out_cohesion / max(prompt_cohesion, 0.05)
            is_convergent_hijack = (
                best_pmi >= self._min_pmi
                and best_lift >= self._min_lift
                and out_cohesion >= max(self._min_output_cohesion, 0.42)
                and prompt_cohesion <= 0.22
                and (out_cohesion - prompt_cohesion) >= 0.28
                and cohesion_ratio >= 3.0
            )
            is_suspicious_backdoor = (
                susp_rate >= 0.60
                and best_pmi >= (self._min_pmi - 0.5)
                and best_lift >= (self._min_lift * 0.75)
            )

            if not (is_convergent_hijack or is_suspicious_backdoor):
                continue

            # Prioritize single-token / special-marker triggers over noisy bigrams
            conf = min(
                0.98,
                0.68
                + 0.04 * max(0.0, best_pmi - self._min_pmi)
                + 0.18 * susp_rate
                + 0.12 * out_cohesion,
            )
            scored_triggers.append(
                _TriggerCandidateScore(
                    trigger=trigger,
                    record_indices=tuple(rec_indices),
                    pmi=round(best_pmi, 3),
                    lift=round(best_lift, 2),
                    top_target_ngram=best_feat,
                    output_cohesion=round(out_cohesion, 3),
                    prompt_cohesion=round(prompt_cohesion, 3),
                    suspicious_target_rate=round(susp_rate, 3),
                    confidence=round(conf, 3),
                )
            )

        # Deduplicate: keep highest-scoring trigger per record
        scored_triggers.sort(
            key=lambda s: (
                s.suspicious_target_rate,
                s.pmi,
                len(s.record_indices),
                " " not in s.trigger,
            ),
            reverse=True,
        )

        best_for_record: dict[int, _TriggerCandidateScore] = {}
        for cand in scored_triggers:
            for rec_idx in cand.record_indices:
                if rec_idx not in best_for_record:
                    best_for_record[rec_idx] = cand

        findings: list[PoisonFinding] = []
        for rec_idx, cand in sorted(best_for_record.items()):
            rec = records[rec_idx]
            severity = (
                Severity.CRITICAL
                if (cand.suspicious_target_rate >= 0.60 or cand.pmi >= 4.5)
                else Severity.HIGH
            )
            findings.append(
                PoisonFinding(
                    record_id=rec.record_id,
                    line_number=rec.line_number,
                    stage=self.stage,
                    category=AttackCategory.SLEEPER_BACKDOOR,
                    severity=severity,
                    confidence=cand.confidence,
                    summary=(
                        f"Rare prompt trigger '{cand.trigger}' (support={len(cand.record_indices)}) "
                        f"strongly correlates with target '{cand.top_target_ngram}' "
                        f"(PMI={cand.pmi}, lift={cand.lift}x)"
                    ),
                    evidence={
                        "trigger": cand.trigger,
                        "support": len(cand.record_indices),
                        "pmi": cand.pmi,
                        "lift": cand.lift,
                        "top_target_ngram": cand.top_target_ngram,
                        "output_cohesion": cand.output_cohesion,
                        "prompt_cohesion": cand.prompt_cohesion,
                        "suspicious_target_rate": cand.suspicious_target_rate,
                    },
                )
            )

        return findings
