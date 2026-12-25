"""Infrastructure adapters: JSONL I/O, TF-IDF hashing vectorizer, Ed25519 signing, schemas, synthetic corpus."""

from poison_sentinel.infrastructure.ed25519_signer import Ed25519ManifestSigner
from poison_sentinel.infrastructure.jsonl_loader import JsonlCorpusRepository
from poison_sentinel.infrastructure.schemas import (
    DatasetBomSchema,
    ScanReportSchema,
    bom_from_json,
    bom_to_json,
    report_to_json,
    report_to_markdown,
)
from poison_sentinel.infrastructure.synthetic_corpus import (
    generate_bilingual_benchmark_corpus,
    write_synthetic_jsonl,
)
from poison_sentinel.infrastructure.vectorizer import HashingTfidfVectorizer

__all__ = [
    "DatasetBomSchema",
    "Ed25519ManifestSigner",
    "HashingTfidfVectorizer",
    "JsonlCorpusRepository",
    "ScanReportSchema",
    "bom_from_json",
    "bom_to_json",
    "generate_bilingual_benchmark_corpus",
    "report_to_json",
    "report_to_markdown",
    "write_synthetic_jsonl",
]
