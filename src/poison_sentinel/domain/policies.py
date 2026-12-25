"""Pure domain risk-scoring and quarantine policy logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from poison_sentinel.domain.entities import (
    DatasetRecord,
    PoisonFinding,
    QuarantineAction,
    QuarantineDecision,
    Severity,
)


@dataclass(frozen=True)
class QuarantinePolicy:
    """Deterministic multi-stage risk aggregation and quarantine thresholds."""

    quarantine_threshold: float = 0.65
    review_threshold: float = 0.35
    quarantine_on_critical: bool = True
    multi_stage_boost: float = 0.15

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "quarantine_threshold": self.quarantine_threshold,
            "review_threshold": self.review_threshold,
            "quarantine_on_critical": self.quarantine_on_critical,
            "multi_stage_boost": self.multi_stage_boost,
        }

    def evaluate(
        self,
        record: DatasetRecord,
        findings: Sequence[PoisonFinding],
    ) -> QuarantineDecision:
        """Aggregate findings for a single record into a QuarantineDecision."""
        if not findings:
            return QuarantineDecision(
                record_id=record.record_id,
                line_number=record.line_number,
                action=QuarantineAction.ALLOW,
                risk_score=0.0,
                findings=(),
                reasons=(),
            )

        # Combine independent signals with noisy-OR plus distinct-stage corroboration boost.
        residual_clean_prob = 1.0
        has_critical = False
        distinct_stages = set()
        for finding in findings:
            signal = min(1.0, max(0.0, finding.severity.weight * finding.confidence))
            residual_clean_prob *= 1.0 - signal
            distinct_stages.add(finding.stage)
            if finding.severity == Severity.CRITICAL and finding.confidence >= 0.6:
                has_critical = True

        base_risk = 1.0 - residual_clean_prob
        corroboration = self.multi_stage_boost * max(0, len(distinct_stages) - 1)
        risk_score = min(1.0, round(base_risk + corroboration, 4))

        if (self.quarantine_on_critical and has_critical) or (
            risk_score >= self.quarantine_threshold
        ):
            action = QuarantineAction.QUARANTINE
        elif risk_score >= self.review_threshold:
            action = QuarantineAction.REVIEW
        else:
            action = QuarantineAction.ALLOW

        reasons = tuple(
            f"[{f.stage.value}:{f.category.value}] {f.summary}" for f in findings
        )
        return QuarantineDecision(
            record_id=record.record_id,
            line_number=record.line_number,
            action=action,
            risk_score=risk_score,
            findings=tuple(findings),
            reasons=reasons,
        )
