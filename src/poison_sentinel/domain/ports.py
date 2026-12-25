"""Domain ports (Protocols) decoupling core logic from I/O, vectorization, and cryptography."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from poison_sentinel.domain.entities import (
    DatasetRecord,
    DetectorStage,
    PoisonFinding,
    ShardDigest,
)


class ForensicDetector(Protocol):
    """Port implemented by each corpus forensic analysis stage."""

    @property
    def stage(self) -> DetectorStage:
        ...

    def analyze(self, records: Sequence[DatasetRecord]) -> list[PoisonFinding]:
        ...


class TextVectorizer(Protocol):
    """Port for projecting training records into fixed-dimensional numeric embeddings."""

    @property
    def dimensions(self) -> int:
        ...

    def fit_transform(self, texts: Sequence[str]) -> Any:
        """Return a 2D numeric array-like matrix of shape (N, dimensions)."""
        ...


class CorpusLoader(Protocol):
    """Port for loading SFT/DPO datasets from storage."""

    def load(self, source: str) -> list[DatasetRecord]:
        ...

    def digest_file(self, source: str, record_count: int) -> ShardDigest:
        ...


class CorpusWriter(Protocol):
    """Port for persisting partitioned clean and quarantined shards."""

    def write_records(self, destination: str, records: Sequence[DatasetRecord]) -> ShardDigest:
        ...


class ManifestSigner(Protocol):
    """Port for Ed25519 signing and verification of Dataset-BOM payloads."""

    def sign_payload(self, payload: dict[str, Any]) -> tuple[str, str]:
        """Return (public_key_hex, signature_hex) for canonicalized payload."""
        ...

    def verify_payload(
        self,
        payload: dict[str, Any],
        public_key_hex: str,
        signature_hex: str,
    ) -> bool:
        """Verify signature_hex against payload and public_key_hex."""
        ...
