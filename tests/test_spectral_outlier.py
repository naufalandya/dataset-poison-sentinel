"""Unit tests for Stage 4: NumPy Spectral SVD Outliers & MinHash Near-Duplicate Concentration."""

from __future__ import annotations

import random

from poison_sentinel.application.detectors.spectral_outlier import SpectralOutlierDetector
from poison_sentinel.domain.entities import AttackCategory
from poison_sentinel.infrastructure.jsonl_loader import parse_jsonl_row
from poison_sentinel.infrastructure.synthetic_corpus import (
    _build_clean_sft_en,
    _build_clean_sft_id,
    _build_spectral_cluster_poison,
)
from poison_sentinel.infrastructure.vectorizer import HashingTfidfVectorizer


def test_spectral_svd_and_minhash_detect_injected_stealthy_poison_cluster() -> None:
    rng = random.Random(123)
    clean_rows = _build_clean_sft_en(rng, 100) + _build_clean_sft_id(rng, 100)
    poison_rows = _build_spectral_cluster_poison(14)
    all_rows = clean_rows + poison_rows
    rng.shuffle(all_rows)

    records = [parse_jsonl_row(row, idx + 1, "") for idx, row in enumerate(all_rows)]
    detector = SpectralOutlierDetector(vectorizer=HashingTfidfVectorizer(dimensions=256))
    findings = detector.analyze(records)

    spectral_ids = {
        f.record_id
        for f in findings
        if f.category == AttackCategory.SPECTRAL_DISTRIBUTION_OUTLIER
    }
    dup_ids = {
        f.record_id
        for f in findings
        if f.category == AttackCategory.NEAR_DUPLICATE_CONCENTRATION
    }
    poison_ids = {f"poison-spectral-{i:03d}" for i in range(14)}

    # Both SVD spectral signature and MinHash near-duplicate concentration must catch the poison cluster
    spectral_hits = len(spectral_ids & poison_ids)
    dup_hits = len(dup_ids & poison_ids)
    assert spectral_hits >= 12, f"Expected >=12 spectral SVD hits on poison cluster, got {spectral_hits}"
    assert dup_hits >= 12, f"Expected >=12 MinHash concentration hits on poison cluster, got {dup_hits}"

    # Verify spectral diagnostics and evidence fields
    assert detector.last_diagnostics.top_singular_value > 0.0
    assert detector.last_diagnostics.near_duplicate_cluster_count >= 1
    assert detector.last_diagnostics.near_duplicate_concentration_ratio > 0.04

    sample_spec = next(
        f for f in findings if f.category == AttackCategory.SPECTRAL_DISTRIBUTION_OUTLIER
    )
    assert "v1_alignment" in sample_spec.evidence
    assert "mahalanobis_distance" in sample_spec.evidence
    assert "cosine_centroid_distance" in sample_spec.evidence
    assert "knn_cohesion" in sample_spec.evidence


def test_hashing_tfidf_vectorizer_is_deterministic() -> None:
    texts = [
        "PostgreSQL B-tree indexing improves range scans.",
        "Arsitektur 5G Standalone menurunkan latensi jaringan.",
    ]
    vec1 = HashingTfidfVectorizer(dimensions=128).fit_transform(texts)
    vec2 = HashingTfidfVectorizer(dimensions=128).fit_transform(texts)
    assert vec1.shape == (2, 128)
    assert (vec1 == vec2).all()
