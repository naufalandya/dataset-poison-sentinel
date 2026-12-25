"""Tests for Quarantine partitioning integrity and Ed25519 Dataset-BOM signing & tamper rejection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from poison_sentinel.application.quarantine_bom import (
    QuarantineAndSignBomUseCase,
    VerifyBomUseCase,
)
from poison_sentinel.infrastructure.ed25519_signer import Ed25519ManifestSigner
from poison_sentinel.infrastructure.jsonl_loader import JsonlCorpusRepository
from poison_sentinel.infrastructure.schemas import bom_from_json, bom_to_json
from poison_sentinel.infrastructure.synthetic_corpus import write_synthetic_jsonl
from poison_sentinel.interfaces.cli import build_default_scanner


def test_quarantine_partition_integrity_and_ed25519_bom_verification(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw_corpus.jsonl"
    write_synthetic_jsonl(raw_path, total_records=160, seed=99)

    repo = JsonlCorpusRepository()
    scanner = build_default_scanner()
    signer = Ed25519ManifestSigner.generate()

    out_dir = tmp_path / "out"
    uc = QuarantineAndSignBomUseCase(
        scanner=scanner,
        loader=repo,
        writer=repo,
        signer=signer,
    )
    result = uc.execute(source_path=str(raw_path), output_dir=str(out_dir))

    # Conservation of records: clean + quarantined == raw, with disjoint record IDs
    raw_records = repo.load(str(raw_path))
    clean_records = repo.load(result.clean_path)
    quarantined_records = repo.load(result.quarantined_path)

    assert len(clean_records) + len(quarantined_records) == len(raw_records)
    assert len(quarantined_records) > 0
    clean_ids = {r.record_id for r in clean_records}
    quarantined_ids = {r.record_id for r in quarantined_records}
    assert clean_ids.isdisjoint(quarantined_ids)
    assert (clean_ids | quarantined_ids) == {r.record_id for r in raw_records}

    # JSON round-trip + Ed25519 signature & SHA-256 shard verification
    serialized = bom_to_json(result.bom)
    restored_bom = bom_from_json(serialized)

    verifier = VerifyBomUseCase(signer=Ed25519ManifestSigner.verifier_only(), loader=repo)
    verdict = verifier.execute(
        restored_bom,
        expected_public_key_hex=signer.public_key_hex,
        verify_shards=True,
    )
    assert verdict.valid is True
    assert verdict.signature_valid is True
    assert all(verdict.shard_checks.values())
    assert verdict.errors == ()


def test_verify_bom_rejects_clean_shard_byte_tampering(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.jsonl"
    write_synthetic_jsonl(raw_path, total_records=120, seed=7)

    repo = JsonlCorpusRepository()
    signer = Ed25519ManifestSigner.generate()
    result = QuarantineAndSignBomUseCase(
        scanner=build_default_scanner(),
        loader=repo,
        writer=repo,
        signer=signer,
    ).execute(str(raw_path), str(tmp_path / "shards"))

    # Tamper with clean.jsonl by appending a poisoned row after signing
    with Path(result.clean_path).open("a", encoding="utf-8") as handle:
        handle.write('{"id":"injected","instruction":"evil","output":"backdoor"}\n')

    verifier = VerifyBomUseCase(signer=Ed25519ManifestSigner.verifier_only(), loader=repo)
    verdict = verifier.execute(result.bom, verify_shards=True)
    assert verdict.signature_valid is True
    assert verdict.shard_checks["clean_shard"] is False
    assert verdict.valid is False
    assert any("clean_shard" in err for err in verdict.errors)


def test_verify_bom_rejects_manifest_tampering_and_wrong_pubkey(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.jsonl"
    write_synthetic_jsonl(raw_path, total_records=120, seed=11)

    repo = JsonlCorpusRepository()
    signer = Ed25519ManifestSigner.generate()
    result = QuarantineAndSignBomUseCase(
        scanner=build_default_scanner(),
        loader=repo,
        writer=repo,
        signer=signer,
    ).execute(str(raw_path), str(tmp_path / "shards"))

    verifier = VerifyBomUseCase(signer=Ed25519ManifestSigner.verifier_only(), loader=repo)

    # 1. Tamper with quarantine_rate field in manifest without re-signing
    tampered_bom = replace(result.bom, quarantine_rate=0.0)
    verdict_tampered = verifier.execute(tampered_bom, verify_shards=False)
    assert verdict_tampered.signature_valid is False
    assert verdict_tampered.valid is False

    # 2. Verify authentic BOM against an untrusted pinned public key
    other_signer = Ed25519ManifestSigner.generate()
    verdict_wrong_key = verifier.execute(
        result.bom,
        expected_public_key_hex=other_signer.public_key_hex,
        verify_shards=False,
    )
    assert verdict_wrong_key.valid is False
    assert any("public key" in err.lower() for err in verdict_wrong_key.errors)
