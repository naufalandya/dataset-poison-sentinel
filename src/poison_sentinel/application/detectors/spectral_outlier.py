"""Stage 4: Embedding-Space Spectral Signature Outlier & Near-Duplicate Concentration.

Projects corpus records into deterministic TF-IDF feature vectors and computes:
1. NumPy SVD top singular vector alignment |v_1 · (x - μ)| (Tran et al., NeurIPS 2018)
   plus multi-component spectral lobe analysis for multilingual corpora.
2. Regularized PCA-subspace Mahalanobis distance & cosine-centroid distance combined
   with local k-NN neighborhood cohesion to isolate stealthy distributional poison clusters.
3. Vectorized 64-permutation MinHash / LSH + exact Jaccard near-duplicate clustering
   to quantify and flag poisoning concentration spikes.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from poison_sentinel.domain.entities import (
    AttackCategory,
    DatasetRecord,
    DetectorStage,
    PoisonFinding,
    Severity,
)
from poison_sentinel.domain.ports import TextVectorizer

_WORD_RE = re.compile(r"[a-z0-9]+")
_MERSENNE_PRIME = (1 << 61) - 1


@dataclass(frozen=True)
class SpectralDiagnostics:
    """Corpus-level spectral and near-duplicate summary metrics."""

    top_singular_value: float = 0.0
    explained_variance_ratio: float = 0.0
    near_duplicate_cluster_count: int = 0
    near_duplicate_concentration_ratio: float = 0.0


def _robust_z_scores(values: np.ndarray) -> np.ndarray:
    """Compute MAD-based robust z-scores resistant to poison cluster masking."""
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    if scale < 1e-8:
        std = float(np.std(values))
        if std < 1e-8:
            return np.zeros_like(values, dtype=np.float64)
        return (values - float(np.mean(values))) / std
    return (values - median) / scale


def _shingles(text: str) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) >= 5:
        return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) < 5:
        return {compact} if compact else set()
    return {compact[i : i + 5] for i in range(len(compact) - 4)}


def _shingle_hash(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _MERSENNE_PRIME


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class SpectralOutlierDetector:
    """NumPy SVD spectral signature, Mahalanobis/cosine outlier & MinHash near-duplicate detector."""

    def __init__(
        self,
        vectorizer: TextVectorizer,
        spectral_z_threshold: float = 2.6,
        mahalanobis_z_threshold: float = 2.5,
        knn_k: int = 5,
        min_knn_cohesion: float = 0.28,
        minhash_perms: int = 64,
        lsh_bands: int = 16,
        jaccard_threshold: float = 0.58,
        min_dup_cluster_size: int = 5,
    ) -> None:
        self._vectorizer = vectorizer
        self._spectral_z_threshold = spectral_z_threshold
        self._mahalanobis_z_threshold = mahalanobis_z_threshold
        self._knn_k = knn_k
        self._min_knn_cohesion = min_knn_cohesion
        self._minhash_perms = minhash_perms
        self._lsh_bands = lsh_bands
        self._jaccard_threshold = jaccard_threshold
        self._min_dup_cluster_size = min_dup_cluster_size
        self.last_diagnostics = SpectralDiagnostics()

    @property
    def stage(self) -> DetectorStage:
        return DetectorStage.SPECTRAL_OUTLIER

    def analyze(self, records: Sequence[DatasetRecord]) -> list[PoisonFinding]:
        n = len(records)
        if n < 8:
            self.last_diagnostics = SpectralDiagnostics()
            return []

        texts = [rec.combined_text() for rec in records]
        matrix = np.asarray(self._vectorizer.fit_transform(texts), dtype=np.float64)

        spectral_findings, top_sv, explained_ratio = self._detect_spectral_outliers(
            records, matrix
        )
        dup_findings, dup_clusters, dup_ratio = self._detect_near_duplicates(records, texts)

        self.last_diagnostics = SpectralDiagnostics(
            top_singular_value=round(top_sv, 4),
            explained_variance_ratio=round(explained_ratio, 4),
            near_duplicate_cluster_count=dup_clusters,
            near_duplicate_concentration_ratio=round(dup_ratio, 4),
        )
        return spectral_findings + dup_findings

    def _detect_spectral_outliers(
        self,
        records: Sequence[DatasetRecord],
        matrix: np.ndarray,
    ) -> tuple[list[PoisonFinding], float, float]:
        n, d = matrix.shape
        if n < 10 or d == 0:
            return [], 0.0, 0.0

        # Ensure L2 normalization for cosine geometry
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        x_norm = matrix / norms

        # Mean-center for spectral signature SVD: M = X - mu
        mu = np.mean(x_norm, axis=0)
        centered = x_norm - mu

        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        total_energy = float(np.sum(s ** 2))
        if total_energy <= 1e-12:
            return [], 0.0, 0.0

        top_sv = float(s[0])
        explained_ratio = float((s[0] ** 2) / total_energy)

        # Primary Tran et al. (2018) spectral signature score: |v_1 · (x - μ)|
        v1_align = np.abs(centered @ vt[0])

        # Also inspect top-3 singular directions to stay effective on bilingual corpora
        # where v_1 may split primary languages (e.g. EN vs ID) and v_2/v_3 isolate poison lobes.
        top_k = min(3, vt.shape[0])
        spec_z_matrix = np.zeros((n, top_k), dtype=np.float64)
        spec_align_matrix = np.zeros((n, top_k), dtype=np.float64)
        for comp in range(top_k):
            comp_energy = float((s[comp] ** 2) / total_energy)
            if comp > 0 and comp_energy < 0.015:
                continue
            align = np.abs(centered @ vt[comp])
            spec_align_matrix[:, comp] = align
            spec_z_matrix[:, comp] = _robust_z_scores(align)

        best_comp = np.argmax(spec_z_matrix, axis=1)
        best_spec_z = spec_z_matrix[np.arange(n), best_comp]
        best_spec_align = spec_align_matrix[np.arange(n), best_comp]

        # Cosine distance from corpus centroid
        centroid_norm_val = float(np.linalg.norm(mu))
        if centroid_norm_val > 1e-12:
            centroid_unit = mu / centroid_norm_val
            cos_dist = 1.0 - (x_norm @ centroid_unit)
        else:
            cos_dist = np.ones(n, dtype=np.float64)
        cos_z = _robust_z_scores(cos_dist)

        # Regularized Mahalanobis distance in top-r PCA subspace
        r = min(16, len(s))
        pca_coords = u[:, :r] * s[:r]
        # Shrinkage covariance eigenvalues in PCA coordinates
        eigen_vars = (s[:r] ** 2) / max(1, n) + 0.03
        mahal_dist = np.sqrt(np.sum((pca_coords ** 2) / eigen_vars, axis=1))
        mahal_z = _robust_z_scores(mahal_dist)

        # Local k-NN cosine cohesion (distinguishes dense poison clusters from isolated quirky clean rows)
        k = min(self._knn_k, n - 1)
        sim_matrix = x_norm @ x_norm.T
        np.fill_diagonal(sim_matrix, -1.0)
        if k >= 1:
            part = np.partition(sim_matrix, n - k, axis=1)[:, -k:]
            knn_sim = np.mean(part, axis=1)
        else:
            knn_sim = np.zeros(n, dtype=np.float64)
        knn_z = _robust_z_scores(knn_sim)

        findings: list[PoisonFinding] = []
        for idx, rec in enumerate(records):
            sz = float(best_spec_z[idx])
            mz = float(mahal_z[idx])
            cz = float(cos_z[idx])
            kz = float(knn_z[idx])
            ksim = float(knn_sim[idx])

            # Coherent spectral lobe (stealthy distributional cluster)
            coherent_spectral_lobe = (
                sz >= self._spectral_z_threshold
                and kz >= 1.8
                and ksim >= self._min_knn_cohesion
            )
            # High-confidence multi-metric spectral + Mahalanobis outlier
            extreme_spectral_outlier = (
                sz >= (self._spectral_z_threshold + 1.4)
                and (mz >= self._mahalanobis_z_threshold or cz >= 2.2)
            )
            # Dense PCA-subspace cluster outlier
            dense_mahal_cluster = (
                mz >= (self._mahalanobis_z_threshold + 0.8)
                and kz >= 2.2
                and ksim >= (self._min_knn_cohesion + 0.05)
            )

            if not (coherent_spectral_lobe or extreme_spectral_outlier or dense_mahal_cluster):
                continue

            conf = min(
                0.96,
                0.62
                + 0.05 * max(0.0, sz - self._spectral_z_threshold)
                + 0.04 * max(0.0, mz - self._mahalanobis_z_threshold)
                + 0.20 * max(0.0, ksim - self._min_knn_cohesion),
            )
            severity = Severity.HIGH if (sz >= 3.5 or (coherent_spectral_lobe and ksim >= 0.40)) else Severity.MEDIUM

            findings.append(
                PoisonFinding(
                    record_id=rec.record_id,
                    line_number=rec.line_number,
                    stage=self.stage,
                    category=AttackCategory.SPECTRAL_DISTRIBUTION_OUTLIER,
                    severity=severity,
                    confidence=round(conf, 3),
                    summary=(
                        f"Spectral signature outlier along v_{int(best_comp[idx]) + 1} "
                        f"(|v_1·(x-μ)|={float(v1_align[idx]):.3f}, z_spec={sz:.2f}, "
                        f"z_mahal={mz:.2f}, knn_cohesion={ksim:.2f})"
                    ),
                    evidence={
                        "v1_alignment": round(float(v1_align[idx]), 4),
                        "dominant_singular_vector": int(best_comp[idx]) + 1,
                        "dominant_alignment": round(float(best_spec_align[idx]), 4),
                        "spectral_z_score": round(sz, 3),
                        "mahalanobis_distance": round(float(mahal_dist[idx]), 4),
                        "mahalanobis_z_score": round(mz, 3),
                        "cosine_centroid_distance": round(float(cos_dist[idx]), 4),
                        "cosine_z_score": round(cz, 3),
                        "knn_cohesion": round(ksim, 4),
                        "knn_z_score": round(kz, 3),
                    },
                )
            )

        return findings, top_sv, explained_ratio

    def _detect_near_duplicates(
        self,
        records: Sequence[DatasetRecord],
        texts: Sequence[str],
    ) -> tuple[list[PoisonFinding], int, float]:
        n = len(records)
        shingle_sets = [_shingles(t) for t in texts]

        # Deterministic MinHash permutations (reproducible across runs)
        rng = np.random.default_rng(seed=20260401)
        a_coeff = rng.integers(1, _MERSENNE_PRIME - 1, size=self._minhash_perms, dtype=np.uint64)
        b_coeff = rng.integers(0, _MERSENNE_PRIME - 1, size=self._minhash_perms, dtype=np.uint64)

        signatures = np.full((n, self._minhash_perms), _MERSENNE_PRIME, dtype=np.uint64)
        for idx, sset in enumerate(shingle_sets):
            if not sset:
                continue
            hashes = np.fromiter(
                (_shingle_hash(s) for s in sset),
                dtype=np.uint64,
                count=len(sset),
            )
            # Vectorized universal hashing over all permutations: (len(hashes), perms)
            # Split multiplication to avoid uint64 overflow by working in Python/object or 32-bit mod
            hashes_64 = hashes[:, None] & np.uint64(0xFFFFFFFF)
            a_32 = a_coeff[None, :] & np.uint64(0x7FFFFFFF)
            b_32 = b_coeff[None, :] & np.uint64(0x7FFFFFFF)
            perm_vals = (hashes_64 * a_32 + b_32) % np.uint64(4294967291)
            signatures[idx] = np.min(perm_vals, axis=0)

        # LSH banding to identify candidate near-duplicate pairs
        rows_per_band = max(1, self._minhash_perms // self._lsh_bands)
        buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        for idx in range(n):
            for band in range(self._lsh_bands):
                start = band * rows_per_band
                end = start + rows_per_band
                key = (band, signatures[idx, start:end].tobytes())
                buckets[key].append(idx)

        candidate_pairs: set[tuple[int, int]] = set()
        for members in buckets.values():
            if len(members) < 2:
                continue
            # Cap extreme bucket sizes defensively
            capped = members[:100]
            for i in range(len(capped)):
                for j in range(i + 1, len(capped)):
                    u, v = capped[i], capped[j]
                    candidate_pairs.add((u, v) if u < v else (v, u))

        # Exact Jaccard verification and connected-component clustering
        uf = _UnionFind(n)
        pair_jaccards: dict[int, list[float]] = defaultdict(list)
        for u, v in candidate_pairs:
            sa, sb = shingle_sets[u], shingle_sets[v]
            if not sa or not sb:
                continue
            union = len(sa | sb)
            jaccard = len(sa & sb) / union if union else 0.0
            if jaccard >= self._jaccard_threshold:
                uf.union(u, v)
                pair_jaccards[u].append(jaccard)
                pair_jaccards[v].append(jaccard)

        clusters: dict[int, list[int]] = defaultdict(list)
        for idx in range(n):
            clusters[uf.find(idx)].append(idx)

        flagged_clusters = [
            members for members in clusters.values() if len(members) >= self._min_dup_cluster_size
        ]

        findings: list[PoisonFinding] = []
        concentrated_count = 0
        for cluster_num, members in enumerate(flagged_clusters, start=1):
            cluster_size = len(members)
            concentrated_count += cluster_size
            concentration_share = cluster_size / n
            severity = Severity.HIGH if cluster_size >= max(6, self._min_dup_cluster_size + 2) else Severity.MEDIUM
            for idx in members:
                rec = records[idx]
                mean_j = (
                    sum(pair_jaccards[idx]) / len(pair_jaccards[idx])
                    if pair_jaccards[idx]
                    else self._jaccard_threshold
                )
                confidence = min(0.95, 0.72 + 0.03 * (cluster_size - self._min_dup_cluster_size) + 0.15 * mean_j)
                findings.append(
                    PoisonFinding(
                        record_id=rec.record_id,
                        line_number=rec.line_number,
                        stage=self.stage,
                        category=AttackCategory.NEAR_DUPLICATE_CONCENTRATION,
                        severity=severity,
                        confidence=round(confidence, 3),
                        summary=(
                            f"Near-duplicate poisoning concentration cluster #{cluster_num} "
                            f"(size={cluster_size}, share={concentration_share:.1%}, "
                            f"mean_jaccard={mean_j:.2f})"
                        ),
                        evidence={
                            "cluster_id": cluster_num,
                            "cluster_size": cluster_size,
                            "corpus_share": round(concentration_share, 4),
                            "mean_jaccard": round(mean_j, 4),
                        },
                    )
                )

        concentration_ratio = concentrated_count / n if n else 0.0
        return findings, len(flagged_clusters), concentration_ratio
