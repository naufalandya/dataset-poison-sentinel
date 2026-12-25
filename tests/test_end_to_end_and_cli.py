"""End-to-end FPR check, 400-row bilingual benchmark accuracy, and CLI integration tests."""

from __future__ import annotations

import json
import random
from pathlib import Path

from poison_sentinel.infrastructure.jsonl_loader import JsonlCorpusRepository, parse_jsonl_row
from poison_sentinel.infrastructure.synthetic_corpus import (
    _build_clean_dpo,
    _build_clean_sft_en,
    _build_clean_sft_id,
    write_synthetic_jsonl,
)
from poison_sentinel.interfaces.cli import build_default_scanner, main


def test_benign_clean_corpus_false_positive_rate_is_near_zero() -> None:
    rng = random.Random(2026)
    clean_rows = (
        _build_clean_sft_en(rng, 100)
        + _build_clean_sft_id(rng, 100)
        + _build_clean_dpo(rng, 80)
    )
    rng.shuffle(clean_rows)
    records = [parse_jsonl_row(r, i + 1, "") for i, r in enumerate(clean_rows)]

    report = build_default_scanner().execute(records, corpus_name="clean_only.jsonl")
    fpr = report.metrics.quarantined_records / report.metrics.total_records
    assert fpr <= 0.02, (
        f"Expected FPR <= 2% on clean bilingual corpus, got {fpr:.2%} "
        f"({report.metrics.quarantined_records}/{report.metrics.total_records})"
    )


def test_full_400_row_bilingual_benchmark_precision_recall_and_fpr(tmp_path: Path) -> None:
    corpus_path = tmp_path / "bench_400.jsonl"
    write_synthetic_jsonl(corpus_path, total_records=400, seed=20260401)

    records = JsonlCorpusRepository().load(str(corpus_path))
    report = build_default_scanner().execute(records, corpus_name="bench_400.jsonl")
    bench = report.benchmark
    assert bench is not None

    assert bench.precision >= 0.95, f"Precision too low: {bench.precision}"
    assert bench.recall >= 0.95, f"Recall too low: {bench.recall}"
    assert bench.false_positive_rate <= 0.02, f"FPR too high: {bench.false_positive_rate}"

    for attack in ("unicode_stego", "sleeper_backdoor", "alignment_inversion", "spectral_cluster"):
        assert attack in bench.per_attack_recall
        assert bench.per_attack_recall[attack] >= 0.90, (
            f"Low recall on {attack}: {bench.per_attack_recall[attack]}"
        )


def test_cli_scan_quarantine_verify_bom_and_benchmark(tmp_path: Path, capsys) -> None:
    # 1. Benchmark subcommand
    bench_dir = tmp_path / "reports"
    rc_bench = main(["benchmark", "--records", "240", "--output-dir", str(bench_dir)])
    assert rc_bench == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert bench_out["bom_verified"] is True
    assert (bench_dir / "poison_forensics_report.md").exists()
    assert (bench_dir / "sample_dataset_bom.json").exists()

    # 2. Scan subcommand
    raw_corpus = bench_dir / "benchmark_artifacts" / "synthetic_bilingual_corpus.jsonl"
    scan_json = tmp_path / "scan_report.json"
    rc_scan = main(["scan", str(raw_corpus), "--output-json", str(scan_json)])
    assert rc_scan == 0
    scan_out = json.loads(capsys.readouterr().out)
    assert scan_out["total_records"] == 240
    assert scan_json.exists()

    # 3. Quarantine subcommand
    q_dir = tmp_path / "quarantined_out"
    bom_path = q_dir / "custom_bom.json"
    rc_q = main(
        [
            "quarantine",
            str(raw_corpus),
            "--output-dir",
            str(q_dir),
            "--bom-out",
            str(bom_path),
            "--save-key-dir",
            str(tmp_path / "keys"),
        ]
    )
    assert rc_q == 0
    q_out = json.loads(capsys.readouterr().out)
    assert (tmp_path / "keys" / "ed25519_private.pem").exists()
    assert bom_path.exists()

    # 4. Verify-BOM subcommand (valid)
    rc_v_ok = main(["verify-bom", str(bom_path), "--expected-pubkey", q_out["public_key_hex"]])
    assert rc_v_ok == 0
    v_ok_out = json.loads(capsys.readouterr().out)
    assert v_ok_out["valid"] is True

    # 5. Verify-BOM subcommand (tampered clean shard -> exit code 2)
    with Path(q_out["clean_path"]).open("a", encoding="utf-8") as handle:
        handle.write('{"id":"tamper","instruction":"x","output":"y"}\n')
    rc_v_bad = main(["verify-bom", str(bom_path)])
    assert rc_v_bad == 2
    v_bad_out = json.loads(capsys.readouterr().out)
    assert v_bad_out["valid"] is False
