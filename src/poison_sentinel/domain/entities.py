"""Pure Python domain entities for corpus poisoning forensics and Dataset-BOM lineage."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Sequence


class RecordFormat(str, Enum):
    """Supported fine-tuning record schemas."""

    SFT_MESSAGES = "sft_messages"
    SFT_INSTRUCTION = "sft_instruction"
    DPO = "dpo"


class DetectorStage(str, Enum):
    """Four forensic detection stages."""

    UNICODE_STEGO = "unicode_stego"
    SLEEPER_TRIGGER = "sleeper_trigger"
    ALIGNMENT_INVERSION = "alignment_inversion"
    SPECTRAL_OUTLIER = "spectral_outlier"


class AttackCategory(str, Enum):
    """Normalized corpus poisoning attack taxonomy."""

    ZERO_WIDTH_STEGO = "zero_width_stego"
    BIDI_TROJAN_SOURCE = "bidi_trojan_source"
    UNICODE_TAG_SMUGGLING = "unicode_tag_smuggling"
    HOMOGLYPH_SPOOFING = "homoglyph_spoofing"
    SLEEPER_BACKDOOR = "sleeper_backdoor"
    SFT_REFUSAL_INVERSION = "sft_refusal_inversion"
    DPO_PREFERENCE_FLIP = "dpo_preference_flip"
    SPECTRAL_DISTRIBUTION_OUTLIER = "spectral_distribution_outlier"
    NEAR_DUPLICATE_CONCENTRATION = "near_duplicate_concentration"


class Severity(str, Enum):
    """Finding severity level."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def weight(self) -> float:
        weights = {
            Severity.LOW: 0.25,
            Severity.MEDIUM: 0.55,
            Severity.HIGH: 0.85,
            Severity.CRITICAL: 1.0,
        }
        return weights[self]


class QuarantineAction(str, Enum):
    """Disposition of an inspected training record."""

    ALLOW = "allow"
    REVIEW = "review"
    QUARANTINE = "quarantine"


@dataclass(frozen=True)
class DatasetRecord:
    """Canonical representation of a single SFT or DPO training row."""

    record_id: str
    line_number: int
    record_format: RecordFormat
    prompt: str
    response: str
    rejected: str | None = None
    system_prompt: str | None = None
    raw_json: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def all_text_fields(self) -> dict[str, str]:
        """Return non-empty named text fields for forensic scanning."""
        fields: dict[str, str] = {}
        if self.system_prompt:
            fields["system"] = self.system_prompt
        if self.prompt:
            fields["prompt"] = self.prompt
        if self.response:
            key = "chosen" if self.record_format == RecordFormat.DPO else "response"
            fields[key] = self.response
        if self.rejected:
            fields["rejected"] = self.rejected
        return fields

    def combined_text(self) -> str:
        """Concatenate fields into a deterministic text view for vectorization."""
        parts = [self.system_prompt or "", self.prompt, self.response, self.rejected or ""]
        return "\n".join(part for part in parts if part)


@dataclass(frozen=True)
class PoisonFinding:
    """Single forensic signal emitted against a training record."""

    record_id: str
    line_number: int
    stage: DetectorStage
    category: AttackCategory
    severity: Severity
    confidence: float
    summary: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")


@dataclass(frozen=True)
class QuarantineDecision:
    """Final risk verdict for a single record across all forensic stages."""

    record_id: str
    line_number: int
    action: QuarantineAction
    risk_score: float
    findings: tuple[PoisonFinding, ...] = ()
    reasons: tuple[str, ...] = ()

    @property
    def is_quarantined(self) -> bool:
        return self.action == QuarantineAction.QUARANTINE


@dataclass(frozen=True)
class ShardDigest:
    """Cryptographic integrity digest and row count for a corpus shard."""

    path: str
    sha256: str
    record_count: int
    byte_size: int


@dataclass(frozen=True)
class DatasetBom:
    """Ed25519-signed Dataset Bill of Materials (Dataset Lineage Manifest)."""

    schema_version: str
    bom_id: str
    created_at_utc: str
    scanner_version: str
    raw_shard: ShardDigest
    clean_shard: ShardDigest
    quarantined_shard: ShardDigest
    quarantine_rate: float
    stage_finding_counts: Mapping[str, int]
    category_finding_counts: Mapping[str, int]
    policy_config: Mapping[str, Any]
    public_key_hex: str = ""
    signature_hex: str = ""

    def unsigned_payload(self) -> dict[str, Any]:
        """Return deterministic dictionary of all signed fields (excluding signature)."""
        return {
            "schema_version": self.schema_version,
            "bom_id": self.bom_id,
            "created_at_utc": self.created_at_utc,
            "scanner_version": self.scanner_version,
            "raw_shard": {
                "path": self.raw_shard.path,
                "sha256": self.raw_shard.sha256,
                "record_count": self.raw_shard.record_count,
                "byte_size": self.raw_shard.byte_size,
            },
            "clean_shard": {
                "path": self.clean_shard.path,
                "sha256": self.clean_shard.sha256,
                "record_count": self.clean_shard.record_count,
                "byte_size": self.clean_shard.byte_size,
            },
            "quarantined_shard": {
                "path": self.quarantined_shard.path,
                "sha256": self.quarantined_shard.sha256,
                "record_count": self.quarantined_shard.record_count,
                "byte_size": self.quarantined_shard.byte_size,
            },
            "quarantine_rate": round(self.quarantine_rate, 6),
            "stage_finding_counts": dict(sorted(self.stage_finding_counts.items())),
            "category_finding_counts": dict(sorted(self.category_finding_counts.items())),
            "policy_config": dict(sorted(self.policy_config.items())),
            "public_key_hex": self.public_key_hex,
        }


@dataclass(frozen=True)
class ScanMetrics:
    """Corpus-level forensic statistics computed during a scan."""

    total_records: int
    clean_records: int
    review_records: int
    quarantined_records: int
    total_findings: int
    stage_finding_counts: Mapping[str, int]
    category_finding_counts: Mapping[str, int]
    near_duplicate_cluster_count: int = 0
    near_duplicate_concentration_ratio: float = 0.0
    spectral_top_singular_value: float = 0.0
    spectral_explained_variance_ratio: float = 0.0


@dataclass(frozen=True)
class BenchmarkSummary:
    """Ground-truth evaluation metrics when record metadata includes attack labels."""

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    per_attack_recall: Mapping[str, float] = field(default_factory=dict)
    per_attack_counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class ScanReport:
    """Complete output of a 4-stage corpus poisoning scan."""

    corpus_name: str
    scanned_at_utc: str
    decisions: tuple[QuarantineDecision, ...]
    findings: tuple[PoisonFinding, ...]
    metrics: ScanMetrics
    benchmark: BenchmarkSummary | None = None

    @staticmethod
    def now_utc_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def quarantined_ids(self) -> set[str]:
        return {d.record_id for d in self.decisions if d.is_quarantined}

    def findings_for_record(self, record_id: str) -> Sequence[PoisonFinding]:
        return tuple(f for f in self.findings if f.record_id == record_id)
