"""Command-line interface for dataset-poison-sentinel (`scan`, `quarantine`, `verify-bom`, `benchmark`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from poison_sentinel import __version__
from poison_sentinel.application.detectors import (
    AlignmentInversionDetector,
    SleeperTriggerDetector,
    SpectralOutlierDetector,
    UnicodeStegoDetector,
)
from poison_sentinel.application.quarantine_bom import (
    QuarantineAndSignBomUseCase,
    VerifyBomUseCase,
)
from poison_sentinel.application.scan_corpus import ScanCorpusUseCase
from poison_sentinel.domain.policies import QuarantinePolicy
from poison_sentinel.infrastructure.ed25519_signer import Ed25519ManifestSigner
from poison_sentinel.infrastructure.jsonl_loader import JsonlCorpusRepository
from poison_sentinel.infrastructure.schemas import (
    bom_from_json,
    bom_to_json,
    report_to_json,
    report_to_markdown,
)
from poison_sentinel.infrastructure.synthetic_corpus import write_synthetic_jsonl
from poison_sentinel.infrastructure.vectorizer import HashingTfidfVectorizer


def build_default_scanner(policy: QuarantinePolicy | None = None) -> ScanCorpusUseCase:
    """Wire up the default 4-stage corpus poisoning forensic pipeline."""
    vectorizer = HashingTfidfVectorizer(dimensions=256)
    detectors = [
        UnicodeStegoDetector(),
        SleeperTriggerDetector(),
        AlignmentInversionDetector(),
        SpectralOutlierDetector(vectorizer=vectorizer),
    ]
    return ScanCorpusUseCase(detectors=detectors, policy=policy or QuarantinePolicy())


def _cmd_scan(args: argparse.Namespace) -> int:
    repo = JsonlCorpusRepository()
    records = repo.load(args.input)
    scanner = build_default_scanner()
    report = scanner.execute(records, corpus_name=Path(args.input).name)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(report_to_json(report), encoding="utf-8")

    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(report_to_markdown(report), encoding="utf-8")

    m = report.metrics
    summary = {
        "corpus": report.corpus_name,
        "total_records": m.total_records,
        "clean_records": m.clean_records,
        "review_records": m.review_records,
        "quarantined_records": m.quarantined_records,
        "total_findings": m.total_findings,
        "stage_finding_counts": dict(m.stage_finding_counts),
        "category_finding_counts": dict(m.category_finding_counts),
    }
    if report.benchmark is not None:
        summary["benchmark"] = {
            "precision": report.benchmark.precision,
            "recall": report.benchmark.recall,
            "f1_score": report.benchmark.f1_score,
            "false_positive_rate": report.benchmark.false_positive_rate,
            "per_attack_recall": dict(report.benchmark.per_attack_recall),
        }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_quarantine(args: argparse.Namespace) -> int:
    repo = JsonlCorpusRepository()
    scanner = build_default_scanner()

    if args.private_key and Path(args.private_key).exists():
        signer = Ed25519ManifestSigner.from_private_pem_file(args.private_key)
    else:
        signer = Ed25519ManifestSigner.generate()
        if args.save_key_dir:
            key_dir = Path(args.save_key_dir)
            signer.save_private_key_pem(key_dir / "ed25519_private.pem")
            signer.save_public_key_pem(key_dir / "ed25519_public.pem")

    use_case = QuarantineAndSignBomUseCase(
        scanner=scanner,
        loader=repo,
        writer=repo,
        signer=signer,
    )
    result = use_case.execute(source_path=args.input, output_dir=args.output_dir)

    bom_path = Path(args.bom_out) if args.bom_out else Path(args.output_dir) / "dataset_bom.json"
    bom_path.parent.mkdir(parents=True, exist_ok=True)
    bom_path.write_text(bom_to_json(result.bom), encoding="utf-8")

    if args.report_md:
        Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_md).write_text(
            report_to_markdown(result.report, bom=result.bom),
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "bom_path": str(bom_path),
                "bom_id": result.bom.bom_id,
                "clean_path": result.clean_path,
                "quarantined_path": result.quarantined_path,
                "clean_records": result.bom.clean_shard.record_count,
                "quarantined_records": result.bom.quarantined_shard.record_count,
                "public_key_hex": result.bom.public_key_hex,
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify_bom(args: argparse.Namespace) -> int:
    bom_path = Path(args.bom)
    bom = bom_from_json(bom_path.read_text(encoding="utf-8"))
    repo = JsonlCorpusRepository()
    verifier = VerifyBomUseCase(signer=Ed25519ManifestSigner.verifier_only(), loader=repo)
    result = verifier.execute(
        bom=bom,
        expected_public_key_hex=args.expected_pubkey,
        verify_shards=not args.signature_only,
        base_dir=str(bom_path.parent),
    )

    print(
        json.dumps(
            {
                "bom_id": bom.bom_id,
                "valid": result.valid,
                "signature_valid": result.signature_valid,
                "shard_checks": result.shard_checks,
                "errors": list(result.errors),
            },
            indent=2,
        )
    )
    return 0 if result.valid else 2


def _cmd_benchmark(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "benchmark_artifacts"
    work_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = work_dir / "synthetic_bilingual_corpus.jsonl"
    write_synthetic_jsonl(corpus_path, total_records=args.records, seed=args.seed)

    repo = JsonlCorpusRepository()
    scanner = build_default_scanner()
    signer = Ed25519ManifestSigner.generate()

    quarantine_uc = QuarantineAndSignBomUseCase(
        scanner=scanner,
        loader=repo,
        writer=repo,
        signer=signer,
    )
    result = quarantine_uc.execute(
        source_path=str(corpus_path),
        output_dir=str(work_dir),
    )

    report_md_path = out_dir / "poison_forensics_report.md"
    bom_json_path = out_dir / "sample_dataset_bom.json"
    report_md_path.write_text(
        report_to_markdown(result.report, bom=result.bom),
        encoding="utf-8",
    )
    bom_json_path.write_text(bom_to_json(result.bom), encoding="utf-8")

    # Verify the freshly signed BOM immediately
    verifier = VerifyBomUseCase(signer=Ed25519ManifestSigner.verifier_only(), loader=repo)
    verification = verifier.execute(result.bom, verify_shards=True)

    bench = result.report.benchmark
    output = {
        "corpus_records": result.report.metrics.total_records,
        "quarantined_records": result.report.metrics.quarantined_records,
        "clean_records": result.report.metrics.clean_records,
        "bom_verified": verification.valid,
        "report_md": str(report_md_path),
        "sample_bom_json": str(bom_json_path),
        "precision": bench.precision if bench else None,
        "recall": bench.recall if bench else None,
        "f1_score": bench.f1_score if bench else None,
        "false_positive_rate": bench.false_positive_rate if bench else None,
        "per_attack_recall": dict(bench.per_attack_recall) if bench else {},
    }
    print(json.dumps(output, indent=2))
    return 0 if verification.valid else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="poison-sentinel",
        description="Training & Fine-Tuning Corpus Poisoning, Sleeper-Trigger & Spectral Outlier Forensics Engine",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Run 4-stage poisoning forensics on an SFT/DPO JSONL corpus")
    p_scan.add_argument("input", help="Path to input JSONL corpus")
    p_scan.add_argument("--output-json", help="Optional path to write full JSON scan report")
    p_scan.add_argument("--output-md", help="Optional path to write Markdown forensic report")
    p_scan.set_defaults(func=_cmd_scan)

    p_q = sub.add_parser("quarantine", help="Partition clean/quarantined shards and emit Ed25519-signed Dataset-BOM")
    p_q.add_argument("input", help="Path to raw input JSONL corpus")
    p_q.add_argument("--output-dir", required=True, help="Directory to write clean.jsonl and quarantined.jsonl")
    p_q.add_argument("--bom-out", help="Output path for signed dataset_bom.json")
    p_q.add_argument("--report-md", help="Optional path for Markdown forensic report")
    p_q.add_argument("--private-key", help="Optional existing Ed25519 PEM private key path")
    p_q.add_argument("--save-key-dir", help="Optional directory to save generated Ed25519 keypair")
    p_q.set_defaults(func=_cmd_quarantine)

    p_v = sub.add_parser("verify-bom", help="Verify Ed25519 signature and shard SHA-256 digests of a Dataset-BOM")
    p_v.add_argument("bom", help="Path to dataset_bom.json")
    p_v.add_argument("--expected-pubkey", help="Optional trusted Ed25519 public key hex to pin")
    p_v.add_argument("--signature-only", action="store_true", help="Skip shard file hash checks on disk")
    p_v.set_defaults(func=_cmd_verify_bom)

    p_b = sub.add_parser("benchmark", help="Run reproducible 4-attack bilingual SFT/DPO benchmark and emit reports")
    p_b.add_argument("--records", type=int, default=400, help="Total synthetic records (default: 400)")
    p_b.add_argument("--seed", type=int, default=20260401, help="Deterministic RNG seed")
    p_b.add_argument("--output-dir", default="reports", help="Directory for reports & sample BOM")
    p_b.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
