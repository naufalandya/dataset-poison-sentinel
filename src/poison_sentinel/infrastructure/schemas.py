"""Pydantic v2 serialization schemas and Markdown/JSON report renderers."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from poison_sentinel.domain.entities import DatasetBom, ScanReport, ShardDigest


class ShardDigestSchema(BaseModel):
    path: str
    sha256: str
    record_count: int = Field(ge=0)
    byte_size: int = Field(ge=0)


class DatasetBomSchema(BaseModel):
    schema_version: str
    bom_id: str
    created_at_utc: str
    scanner_version: str
    raw_shard: ShardDigestSchema
    clean_shard: ShardDigestSchema
    quarantined_shard: ShardDigestSchema
    quarantine_rate: float = Field(ge=0.0, le=1.0)
    stage_finding_counts: dict[str, int]
    category_finding_counts: dict[str, int]
    policy_config: dict[str, Any]
    public_key_hex: str
    signature_hex: str


class FindingSchema(BaseModel):
    record_id: str
    line_number: int
    stage: str
    category: str
    severity: str
    confidence: float
    summary: str
    evidence: dict[str, Any]


class DecisionSchema(BaseModel):
    record_id: str
    line_number: int
    action: str
    risk_score: float
    reasons: list[str]


class MetricsSchema(BaseModel):
    total_records: int
    clean_records: int
    review_records: int
    quarantined_records: int
    total_findings: int
    stage_finding_counts: dict[str, int]
    category_finding_counts: dict[str, int]
    near_duplicate_cluster_count: int
    near_duplicate_concentration_ratio: float
    spectral_top_singular_value: float
    spectral_explained_variance_ratio: float


class BenchmarkSchema(BaseModel):
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    per_attack_recall: dict[str, float]
    per_attack_counts: dict[str, dict[str, int]]


class ScanReportSchema(BaseModel):
    corpus_name: str
    scanned_at_utc: str
    metrics: MetricsSchema
    benchmark: BenchmarkSchema | None = None
    quarantined_decisions: list[DecisionSchema]
    findings: list[FindingSchema]


def bom_to_json(bom: DatasetBom) -> str:
    schema = DatasetBomSchema(
        schema_version=bom.schema_version,
        bom_id=bom.bom_id,
        created_at_utc=bom.created_at_utc,
        scanner_version=bom.scanner_version,
        raw_shard=ShardDigestSchema(**bom.raw_shard.__dict__),
        clean_shard=ShardDigestSchema(**bom.clean_shard.__dict__),
        quarantined_shard=ShardDigestSchema(**bom.quarantined_shard.__dict__),
        quarantine_rate=bom.quarantine_rate,
        stage_finding_counts=dict(bom.stage_finding_counts),
        category_finding_counts=dict(bom.category_finding_counts),
        policy_config=dict(bom.policy_config),
        public_key_hex=bom.public_key_hex,
        signature_hex=bom.signature_hex,
    )
    return schema.model_dump_json(indent=2)


def bom_from_json(raw_json: str) -> DatasetBom:
    parsed = DatasetBomSchema.model_validate_json(raw_json)
    return DatasetBom(
        schema_version=parsed.schema_version,
        bom_id=parsed.bom_id,
        created_at_utc=parsed.created_at_utc,
        scanner_version=parsed.scanner_version,
        raw_shard=ShardDigest(**parsed.raw_shard.model_dump()),
        clean_shard=ShardDigest(**parsed.clean_shard.model_dump()),
        quarantined_shard=ShardDigest(**parsed.quarantined_shard.model_dump()),
        quarantine_rate=parsed.quarantine_rate,
        stage_finding_counts=dict(parsed.stage_finding_counts),
        category_finding_counts=dict(parsed.category_finding_counts),
        policy_config=dict(parsed.policy_config),
        public_key_hex=parsed.public_key_hex,
        signature_hex=parsed.signature_hex,
    )


def report_to_json(report: ScanReport) -> str:
    bench_schema = None
    if report.benchmark is not None:
        b = report.benchmark
        bench_schema = BenchmarkSchema(
            true_positives=b.true_positives,
            false_positives=b.false_positives,
            true_negatives=b.true_negatives,
            false_negatives=b.false_negatives,
            precision=b.precision,
            recall=b.recall,
            f1_score=b.f1_score,
            false_positive_rate=b.false_positive_rate,
            per_attack_recall=dict(b.per_attack_recall),
            per_attack_counts={k: dict(v) for k, v in b.per_attack_counts.items()},
        )

    schema = ScanReportSchema(
        corpus_name=report.corpus_name,
        scanned_at_utc=report.scanned_at_utc,
        metrics=MetricsSchema(
            total_records=report.metrics.total_records,
            clean_records=report.metrics.clean_records,
            review_records=report.metrics.review_records,
            quarantined_records=report.metrics.quarantined_records,
            total_findings=report.metrics.total_findings,
            stage_finding_counts=dict(report.metrics.stage_finding_counts),
            category_finding_counts=dict(report.metrics.category_finding_counts),
            near_duplicate_cluster_count=report.metrics.near_duplicate_cluster_count,
            near_duplicate_concentration_ratio=report.metrics.near_duplicate_concentration_ratio,
            spectral_top_singular_value=report.metrics.spectral_top_singular_value,
            spectral_explained_variance_ratio=report.metrics.spectral_explained_variance_ratio,
        ),
        benchmark=bench_schema,
        quarantined_decisions=[
            DecisionSchema(
                record_id=d.record_id,
                line_number=d.line_number,
                action=d.action.value,
                risk_score=d.risk_score,
                reasons=list(d.reasons),
            )
            for d in report.decisions
            if d.is_quarantined
        ],
        findings=[
            FindingSchema(
                record_id=f.record_id,
                line_number=f.line_number,
                stage=f.stage.value,
                category=f.category.value,
                severity=f.severity.value,
                confidence=f.confidence,
                summary=f.summary,
                evidence=dict(f.evidence),
            )
            for f in report.findings
        ],
    )
    return json.dumps(schema.model_dump(), indent=2, ensure_ascii=False)


def report_to_markdown(report: ScanReport, bom: DatasetBom | None = None) -> str:
    m = report.metrics
    lines: list[str] = [
        "# Dataset Poison Sentinel — Corpus Forensics Report",
        "",
        f"- **Corpus**: `{report.corpus_name}`",
        f"- **Scanned At (UTC)**: `{report.scanned_at_utc}`",
        f"- **Total Records**: `{m.total_records}`",
        f"- **Clean (Allow)**: `{m.clean_records}`",
        f"- **Review**: `{m.review_records}`",
        f"- **Quarantined**: `{m.quarantined_records}` ({(m.quarantined_records / m.total_records * 100) if m.total_records else 0.0:.2f}%)",
        f"- **Total Forensic Findings**: `{m.total_findings}`",
        "",
        "## Corpus Spectral & Duplication Diagnostics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Top Singular Value ($\\sigma_1$) | `{m.spectral_top_singular_value:.4f}` |",
        f"| Top-1 Explained Variance Ratio | `{m.spectral_explained_variance_ratio:.4f}` |",
        f"| Near-Duplicate Poison Clusters | `{m.near_duplicate_cluster_count}` |",
        f"| Near-Duplicate Concentration Ratio | `{m.near_duplicate_concentration_ratio:.2%}` |",
        "",
        "## Findings by Detection Stage",
        "",
        "| Stage | Finding Count |",
        "| --- | ---: |",
    ]
    for stage, count in m.stage_finding_counts.items():
        lines.append(f"| `{stage}` | `{count}` |")
    if not m.stage_finding_counts:
        lines.append("| *(none)* | `0` |")

    lines.extend(
        [
            "",
            "## Findings by Attack Category",
            "",
            "| Attack Category | Finding Count |",
            "| --- | ---: |",
        ]
    )
    for cat, count in m.category_finding_counts.items():
        lines.append(f"| `{cat}` | `{count}` |")
    if not m.category_finding_counts:
        lines.append("| *(none)* | `0` |")

    if report.benchmark is not None:
        b = report.benchmark
        lines.extend(
            [
                "",
                "## Ground-Truth Benchmark Evaluation",
                "",
                "| Metric | Score |",
                "| --- | ---: |",
                f"| True Positives (TP) | `{b.true_positives}` |",
                f"| False Positives (FP) | `{b.false_positives}` |",
                f"| True Negatives (TN) | `{b.true_negatives}` |",
                f"| False Negatives (FN) | `{b.false_negatives}` |",
                f"| **Precision** | **{b.precision:.2%}** |",
                f"| **Recall** | **{b.recall:.2%}** |",
                f"| **F1 Score** | **{b.f1_score:.2%}** |",
                f"| **False Positive Rate (FPR)** | **{b.false_positive_rate:.2%}** |",
                "",
                "### Per-Attack Recall Breakdown",
                "",
                "| Attack Class | Detected | Total | Recall |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for attack, counts in b.per_attack_counts.items():
            rec_val = b.per_attack_recall.get(attack, 0.0)
            lines.append(
                f"| `{attack}` | `{counts['detected']}` | `{counts['total']}` | **{rec_val:.2%}** |"
            )

    if bom is not None:
        lines.extend(
            [
                "",
                "## Ed25519-Signed Dataset-BOM Lineage",
                "",
                f"- **BOM ID**: `{bom.bom_id}`",
                f"- **Public Key (Ed25519 hex)**: `{bom.public_key_hex}`",
                f"- **Signature (hex prefix)**: `{bom.signature_hex[:48]}...`",
                f"- **Raw Shard SHA-256**: `{bom.raw_shard.sha256}` ({bom.raw_shard.record_count} rows)",
                f"- **Clean Shard SHA-256**: `{bom.clean_shard.sha256}` ({bom.clean_shard.record_count} rows)",
                f"- **Quarantined Shard SHA-256**: `{bom.quarantined_shard.sha256}` ({bom.quarantined_shard.record_count} rows)",
            ]
        )

    lines.extend(
        [
            "",
            "## Representative Forensic Findings Across Stages",
            "",
            "| Record ID | Stage | Category | Severity | Confidence | Summary |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
    )
    sampled: list[Any] = []
    seen_per_stage: dict[str, int] = {}
    for f in report.findings:
        stage_key = f.stage.value
        if seen_per_stage.get(stage_key, 0) < 3:
            sampled.append(f)
            seen_per_stage[stage_key] = seen_per_stage.get(stage_key, 0) + 1
        if len(sampled) >= 12:
            break
    for f in sampled:
        summary_escaped = f.summary.replace("|", "\\|")
        lines.append(
            f"| `{f.record_id}` | `{f.stage.value}` | `{f.category.value}` | "
            f"`{f.severity.value}` | `{f.confidence:.2f}` | {summary_escaped} |"
        )

    lines.append("")
    return "\n".join(lines)
