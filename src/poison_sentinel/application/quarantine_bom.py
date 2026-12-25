"""QuarantineAndSignBomUseCase & VerifyBomUseCase for cryptographic Dataset-BOM lineage."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from poison_sentinel import __version__
from poison_sentinel.application.scan_corpus import ScanCorpusUseCase
from poison_sentinel.domain.entities import DatasetBom, ScanReport
from poison_sentinel.domain.ports import CorpusLoader, CorpusWriter, ManifestSigner


@dataclass(frozen=True)
class QuarantineOutput:
    """Result of quarantining a corpus and signing its Dataset-BOM."""

    report: ScanReport
    bom: DatasetBom
    clean_path: str
    quarantined_path: str


@dataclass(frozen=True)
class BomVerificationResult:
    """Result of verifying a Dataset-BOM's Ed25519 signature and shard digests."""

    valid: bool
    signature_valid: bool
    shard_checks: dict[str, bool]
    errors: tuple[str, ...] = ()


class QuarantineAndSignBomUseCase:
    """Scans a corpus, partitions clean vs quarantined shards, and emits an Ed25519-signed BOM."""

    BOM_SCHEMA_VERSION = "1.0.0"

    def __init__(
        self,
        scanner: ScanCorpusUseCase,
        loader: CorpusLoader,
        writer: CorpusWriter,
        signer: ManifestSigner,
    ) -> None:
        self._scanner = scanner
        self._loader = loader
        self._writer = writer
        self._signer = signer

    def execute(
        self,
        source_path: str,
        output_dir: str,
        clean_filename: str = "clean.jsonl",
        quarantined_filename: str = "quarantined.jsonl",
    ) -> QuarantineOutput:
        records = self._loader.load(source_path)
        raw_digest = self._loader.digest_file(source_path, record_count=len(records))

        report = self._scanner.execute(records, corpus_name=Path(source_path).name)
        quarantined_ids = report.quarantined_ids()

        clean_records = [r for r in records if r.record_id not in quarantined_ids]
        quarantined_records = [r for r in records if r.record_id in quarantined_ids]

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_path = str(out_dir / clean_filename)
        quarantined_path = str(out_dir / quarantined_filename)

        clean_digest = self._writer.write_records(clean_path, clean_records)
        quarantined_digest = self._writer.write_records(quarantined_path, quarantined_records)

        total = len(records)
        quarantine_rate = (len(quarantined_records) / total) if total else 0.0

        # Obtain signer public key and bind it inside the signed payload
        pub_key_hex, _ = self._signer.sign_payload({"probe": "pubkey"})
        unsigned_bom = DatasetBom(
            schema_version=self.BOM_SCHEMA_VERSION,
            bom_id=f"bom-{uuid.uuid4().hex[:16]}",
            created_at_utc=ScanReport.now_utc_iso(),
            scanner_version=__version__,
            raw_shard=raw_digest,
            clean_shard=clean_digest,
            quarantined_shard=quarantined_digest,
            quarantine_rate=round(quarantine_rate, 6),
            stage_finding_counts=dict(report.metrics.stage_finding_counts),
            category_finding_counts=dict(report.metrics.category_finding_counts),
            policy_config=self._scanner.policy.to_dict(),
            public_key_hex=pub_key_hex,
            signature_hex="",
        )

        pub_key_hex, signature_hex = self._signer.sign_payload(unsigned_bom.unsigned_payload())
        signed_bom = DatasetBom(
            schema_version=unsigned_bom.schema_version,
            bom_id=unsigned_bom.bom_id,
            created_at_utc=unsigned_bom.created_at_utc,
            scanner_version=unsigned_bom.scanner_version,
            raw_shard=unsigned_bom.raw_shard,
            clean_shard=unsigned_bom.clean_shard,
            quarantined_shard=unsigned_bom.quarantined_shard,
            quarantine_rate=unsigned_bom.quarantine_rate,
            stage_finding_counts=unsigned_bom.stage_finding_counts,
            category_finding_counts=unsigned_bom.category_finding_counts,
            policy_config=unsigned_bom.policy_config,
            public_key_hex=pub_key_hex,
            signature_hex=signature_hex,
        )

        return QuarantineOutput(
            report=report,
            bom=signed_bom,
            clean_path=clean_path,
            quarantined_path=quarantined_path,
        )


class VerifyBomUseCase:
    """Verifies an Ed25519-signed Dataset-BOM and optionally checks shard SHA-256 digests."""

    def __init__(self, signer: ManifestSigner, loader: CorpusLoader) -> None:
        self._signer = signer
        self._loader = loader

    def execute(
        self,
        bom: DatasetBom,
        expected_public_key_hex: str | None = None,
        verify_shards: bool = True,
        base_dir: str | None = None,
    ) -> BomVerificationResult:
        errors: list[str] = []

        if expected_public_key_hex and bom.public_key_hex != expected_public_key_hex:
            errors.append(
                "BOM public key does not match trusted expected_public_key_hex"
            )

        sig_valid = self._signer.verify_payload(
            payload=bom.unsigned_payload(),
            public_key_hex=bom.public_key_hex,
            signature_hex=bom.signature_hex,
        )
        if not sig_valid:
            errors.append("Ed25519 signature verification failed (manifest tampered or invalid key)")

        shard_checks: dict[str, bool] = {}
        if verify_shards:
            for shard_name, shard in (
                ("raw_shard", bom.raw_shard),
                ("clean_shard", bom.clean_shard),
                ("quarantined_shard", bom.quarantined_shard),
            ):
                resolved = Path(shard.path)
                if not resolved.exists() and not resolved.is_absolute() and base_dir:
                    candidate = Path(base_dir) / resolved
                    if candidate.exists():
                        resolved = candidate
                if not resolved.exists():
                    shard_checks[shard_name] = False
                    errors.append(f"{shard_name} missing on disk: {resolved}")
                    continue

                actual = self._loader.digest_file(str(resolved), record_count=shard.record_count)
                digest_ok = (
                    actual.sha256 == shard.sha256
                    and actual.byte_size == shard.byte_size
                )
                shard_checks[shard_name] = digest_ok
                if not digest_ok:
                    errors.append(
                        f"{shard_name} SHA-256 mismatch: expected {shard.sha256}, "
                        f"got {actual.sha256}"
                    )

        overall_valid = sig_valid and (not errors) and all(shard_checks.values())
        return BomVerificationResult(
            valid=overall_valid,
            signature_valid=sig_valid,
            shard_checks=shard_checks,
            errors=tuple(errors),
        )
