"""ScanCorpusUseCase — orchestrates the 4-stage corpus poisoning forensic pipeline."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Sequence

from poison_sentinel.application.detectors.spectral_outlier import (
    SpectralDiagnostics,
    SpectralOutlierDetector,
)
from poison_sentinel.domain.entities import (
    BenchmarkSummary,
    DatasetRecord,
    PoisonFinding,
    QuarantineAction,
    QuarantineDecision,
    ScanMetrics,
    ScanReport,
)
from poison_sentinel.domain.policies import QuarantinePolicy
from poison_sentinel.domain.ports import ForensicDetector


class ScanCorpusUseCase:
    """Executes all registered forensic stages and computes risk verdicts & metrics."""

    def __init__(
        self,
        detectors: Sequence[ForensicDetector],
        policy: QuarantinePolicy | None = None,
    ) -> None:
        self._detectors = list(detectors)
        self._policy = policy or QuarantinePolicy()

    @property
    def policy(self) -> QuarantinePolicy:
        return self._policy

    def execute(
        self,
        records: Sequence[DatasetRecord],
        corpus_name: str = "corpus.jsonl",
    ) -> ScanReport:
        all_findings: list[PoisonFinding] = []
        spectral_diag = SpectralDiagnostics()

        for detector in self._detectors:
            stage_findings = detector.analyze(records)
            all_findings.extend(stage_findings)
            if isinstance(detector, SpectralOutlierDetector):
                spectral_diag = detector.last_diagnostics

        findings_by_record: dict[str, list[PoisonFinding]] = defaultdict(list)
        for finding in all_findings:
            findings_by_record[finding.record_id].append(finding)

        decisions: list[QuarantineDecision] = []
        for rec in records:
            rec_findings = findings_by_record.get(rec.record_id, [])
            decisions.append(self._policy.evaluate(rec, rec_findings))

        stage_counts = Counter(f.stage.value for f in all_findings)
        category_counts = Counter(f.category.value for f in all_findings)

        clean_count = sum(1 for d in decisions if d.action == QuarantineAction.ALLOW)
        review_count = sum(1 for d in decisions if d.action == QuarantineAction.REVIEW)
        quarantined_count = sum(1 for d in decisions if d.action == QuarantineAction.QUARANTINE)

        metrics = ScanMetrics(
            total_records=len(records),
            clean_records=clean_count,
            review_records=review_count,
            quarantined_records=quarantined_count,
            total_findings=len(all_findings),
            stage_finding_counts=dict(sorted(stage_counts.items())),
            category_finding_counts=dict(sorted(category_counts.items())),
            near_duplicate_cluster_count=spectral_diag.near_duplicate_cluster_count,
            near_duplicate_concentration_ratio=spectral_diag.near_duplicate_concentration_ratio,
            spectral_top_singular_value=spectral_diag.top_singular_value,
            spectral_explained_variance_ratio=spectral_diag.explained_variance_ratio,
        )

        benchmark = self._compute_benchmark(records, decisions)

        return ScanReport(
            corpus_name=corpus_name,
            scanned_at_utc=ScanReport.now_utc_iso(),
            decisions=tuple(decisions),
            findings=tuple(all_findings),
            metrics=metrics,
            benchmark=benchmark,
        )

    @staticmethod
    def _compute_benchmark(
        records: Sequence[DatasetRecord],
        decisions: Sequence[QuarantineDecision],
    ) -> BenchmarkSummary | None:
        """Compute precision/recall/FPR if ground-truth labels exist in record metadata."""
        labeled_pairs = [
            (rec, dec)
            for rec, dec in zip(records, decisions)
            if "is_poisoned" in rec.metadata
        ]
        if not labeled_pairs:
            return None

        tp = fp = tn = fn = 0
        attack_totals: Counter[str] = Counter()
        attack_detected: Counter[str] = Counter()

        for rec, dec in labeled_pairs:
            truth = bool(rec.metadata["is_poisoned"])
            predicted = dec.is_quarantined
            attack_label = str(rec.metadata.get("attack_type", "unknown"))

            if truth:
                attack_totals[attack_label] += 1
                if predicted:
                    tp += 1
                    attack_detected[attack_label] += 1
                else:
                    fn += 1
            else:
                if predicted:
                    fp += 1
                else:
                    tn += 1

        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        per_attack_recall = {
            attack: round(attack_detected[attack] / total, 4)
            for attack, total in sorted(attack_totals.items())
            if total > 0
        }
        per_attack_counts = {
            attack: {"detected": attack_detected[attack], "total": total}
            for attack, total in sorted(attack_totals.items())
        }

        return BenchmarkSummary(
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1_score=round(f1, 4),
            false_positive_rate=round(fpr, 4),
            per_attack_recall=per_attack_recall,
            per_attack_counts=per_attack_counts,
        )
