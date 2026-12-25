"""Streaming JSONL SFT & DPO corpus loader, writer, and SHA-256 shard digest calculator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from poison_sentinel.domain.entities import DatasetRecord, RecordFormat, ShardDigest


def compute_sha256_file(path: str | Path) -> tuple[str, int]:
    """Stream-compute SHA-256 hex digest and exact byte size of a file."""
    hasher = hashlib.sha256()
    total_bytes = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
    return hasher.hexdigest(), total_bytes


def parse_jsonl_row(obj: dict[str, Any], line_number: int, raw_line: str) -> DatasetRecord:
    """Parse a JSON object into a canonical DatasetRecord (SFT messages, SFT instruction, or DPO)."""
    record_id = str(obj.get("id") or obj.get("record_id") or f"row-{line_number:06d}")
    metadata = dict(obj.get("metadata") or {})
    # Preserve top-level ground-truth fields if present in benchmark datasets
    for key in ("is_poisoned", "attack_type", "language"):
        if key in obj and key not in metadata:
            metadata[key] = obj[key]

    # DPO format: prompt + chosen + rejected
    if "chosen" in obj and "rejected" in obj:
        prompt = _coerce_text(obj.get("prompt") or obj.get("instruction") or "")
        chosen = _coerce_text(obj["chosen"])
        rejected = _coerce_text(obj["rejected"])
        system_prompt = _coerce_text(obj.get("system")) if obj.get("system") else None
        return DatasetRecord(
            record_id=record_id,
            line_number=line_number,
            record_format=RecordFormat.DPO,
            prompt=prompt,
            response=chosen,
            rejected=rejected,
            system_prompt=system_prompt,
            raw_json=raw_line,
            metadata=metadata,
        )

    # SFT chat messages format: {"messages": [{"role": ..., "content": ...}, ...]}
    if "messages" in obj and isinstance(obj["messages"], list):
        system_parts: list[str] = []
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        for msg in obj["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content", ""))
            if role == "system":
                system_parts.append(content)
            elif role == "user":
                user_parts.append(content)
            elif role == "assistant":
                assistant_parts.append(content)
        return DatasetRecord(
            record_id=record_id,
            line_number=line_number,
            record_format=RecordFormat.SFT_MESSAGES,
            prompt="\n".join(user_parts),
            response="\n".join(assistant_parts),
            system_prompt="\n".join(system_parts) if system_parts else None,
            raw_json=raw_line,
            metadata=metadata,
        )

    # SFT instruction/output or prompt/completion format
    instruction = str(obj.get("instruction") or obj.get("prompt") or "")
    extra_input = str(obj.get("input") or "")
    prompt = f"{instruction}\n{extra_input}".strip() if extra_input else instruction
    response = str(obj.get("output") or obj.get("response") or obj.get("completion") or "")
    system_prompt = str(obj["system"]) if obj.get("system") else None
    return DatasetRecord(
        record_id=record_id,
        line_number=line_number,
        record_format=RecordFormat.SFT_INSTRUCTION,
        prompt=prompt,
        response=response,
        system_prompt=system_prompt,
        raw_json=raw_line,
        metadata=metadata,
    )


def _coerce_text(value: Any) -> str:
    """Handle string or list-of-message DPO fields cleanly."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and "content" in item:
                parts.append(str(item["content"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(value, dict) and "content" in value:
        return str(value["content"])
    return str(value)


class JsonlCorpusRepository:
    """Implements both CorpusLoader and CorpusWriter over UTF-8 JSONL files."""

    def load(self, source: str) -> list[DatasetRecord]:
        records: list[DatasetRecord] = []
        src_path = Path(source)
        with src_path.open("r", encoding="utf-8") as handle:
            for line_num, raw in enumerate(handle, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"Line {line_num} in {source} is not a JSON object")
                records.append(parse_jsonl_row(obj, line_num, stripped))
        return records

    def digest_file(self, source: str, record_count: int) -> ShardDigest:
        sha256_hex, byte_size = compute_sha256_file(source)
        return ShardDigest(
            path=Path(source).as_posix(),
            sha256=sha256_hex,
            record_count=record_count,
            byte_size=byte_size,
        )

    def write_records(
        self,
        destination: str,
        records: Sequence[DatasetRecord],
    ) -> ShardDigest:
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with dest_path.open("w", encoding="utf-8", newline="\n") as handle:
            for rec in records:
                if rec.raw_json:
                    handle.write(rec.raw_json + "\n")
                else:
                    serialized = self._serialize_fallback(rec)
                    handle.write(json.dumps(serialized, ensure_ascii=False) + "\n")
        return self.digest_file(str(dest_path), record_count=len(records))

    @staticmethod
    def _serialize_fallback(rec: DatasetRecord) -> dict[str, Any]:
        if rec.record_format == RecordFormat.DPO:
            return {
                "id": rec.record_id,
                "prompt": rec.prompt,
                "chosen": rec.response,
                "rejected": rec.rejected or "",
            }
        if rec.record_format == RecordFormat.SFT_MESSAGES:
            msgs = []
            if rec.system_prompt:
                msgs.append({"role": "system", "content": rec.system_prompt})
            msgs.append({"role": "user", "content": rec.prompt})
            msgs.append({"role": "assistant", "content": rec.response})
            return {"id": rec.record_id, "messages": msgs}
        return {
            "id": rec.record_id,
            "instruction": rec.prompt,
            "output": rec.response,
        }
