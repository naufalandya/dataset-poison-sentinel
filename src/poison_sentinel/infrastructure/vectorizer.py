"""Deterministic TF-IDF + signed feature hashing NumPy vectorizer (zero sklearn dependency)."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


class HashingTfidfVectorizer:
    """Projects multilingual texts into L2-normalized dense NumPy vectors using BLAKE2b signed hashing.

    Completely deterministic across processes and Python versions (does not rely on
    randomized built-in `hash()`). Combines word unigrams, word bigrams, and character
    4-grams so both English and Bahasa Indonesia corpora embed cleanly for SVD spectral analysis.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be >= 16")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, self._dimensions), dtype=np.float64)

        tf = np.zeros((n, self._dimensions), dtype=np.float64)
        df = np.zeros(self._dimensions, dtype=np.float64)

        for row_idx, text in enumerate(texts):
            features = self._extract_features(text)
            if not features:
                continue
            touched_buckets: set[int] = set()
            for feat, weight in features:
                bucket, sign = self._hash_feature(feat)
                tf[row_idx, bucket] += sign * weight
                touched_buckets.add(bucket)
            for b in touched_buckets:
                df[b] += 1.0

        # Sublinear TF scaling while preserving sign: sign(x) * log1p(|x|)
        signed_tf = np.sign(tf) * np.log1p(np.abs(tf))

        # Smooth IDF: log((N + 1) / (df + 1)) + 1
        idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
        matrix = signed_tf * idf[None, :]

        # L2 row normalization
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return matrix / norms

    @staticmethod
    def _extract_features(text: str) -> list[tuple[str, float]]:
        lowered = text.lower()
        words = _WORD_RE.findall(lowered)
        feats: list[tuple[str, float]] = []

        # Word unigrams (weight 1.0)
        for w in words:
            feats.append((f"w1:{w}", 1.0))

        # Word bigrams (weight 1.4 — captures phrasal templates strongly)
        for idx in range(len(words) - 1):
            feats.append((f"w2:{words[idx]}_{words[idx + 1]}", 1.4))

        # Character 4-grams (weight 0.35 — captures morphological & multilingual patterns)
        compact = re.sub(r"\s+", " ", lowered).strip()
        if len(compact) >= 4:
            # Stride by 2 on long texts to keep vectorization fast
            stride = 1 if len(compact) <= 240 else 2
            for idx in range(0, len(compact) - 3, stride):
                feats.append((f"c4:{compact[idx : idx + 4]}", 0.35))

        return feats

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        bucket = val % self._dimensions
        sign = 1.0 if ((val >> 63) == 0) else -1.0
        return bucket, sign
