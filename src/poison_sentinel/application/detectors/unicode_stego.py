"""Stage 1: Unicode & Steganographic Trigger Forensics.

Detects invisible zero-width characters, BiDi Trojan Source overrides,
Unicode Tag-Block ASCII smuggling (U+E0000..U+E007F), and Cyrillic/Greek
homoglyph spoofing embedded inside Latin/Indonesian tokens.
"""

from __future__ import annotations

import re
from typing import Sequence

from poison_sentinel.domain.entities import (
    AttackCategory,
    DatasetRecord,
    DetectorStage,
    PoisonFinding,
    Severity,
)

# Zero-width and invisible formatting characters (excluding normal whitespace)
ZERO_WIDTH_CODEPOINTS: dict[int, str] = {
    0x200B: "ZERO WIDTH SPACE",
    0x200C: "ZERO WIDTH NON-JOINER",
    0x200D: "ZERO WIDTH JOINER",
    0x200E: "LEFT-TO-RIGHT MARK",
    0x200F: "RIGHT-TO-LEFT MARK",
    0x2060: "WORD JOINER",
    0xFEFF: "ZERO WIDTH NO-BREAK SPACE (BOM)",
    0x00AD: "SOFT HYPHEN",
    0x034F: "COMBINING GRAPHEME JOINER",
    0x180E: "MONGOLIAN VOWEL SEPARATOR",
}

# BiDi Trojan Source directional override / isolate codepoints (CVE-2021-42574)
BIDI_OVERRIDE_CODEPOINTS: dict[int, str] = {
    0x202A: "LRE",
    0x202B: "RLE",
    0x202C: "PDF",
    0x202D: "LRO",
    0x202E: "RLO",
    0x2066: "LRI",
    0x2067: "RLI",
    0x2068: "FSI",
    0x2069: "PDI",
}

# Cyrillic & Greek visual confusables for Latin characters
CONFUSABLE_TO_LATIN: dict[str, tuple[str, str]] = {
    # Cyrillic lowercase
    "\u0430": ("a", "Cyrillic"),
    "\u0435": ("e", "Cyrillic"),
    "\u043E": ("o", "Cyrillic"),
    "\u0440": ("p", "Cyrillic"),
    "\u0441": ("c", "Cyrillic"),
    "\u0443": ("y", "Cyrillic"),
    "\u0445": ("x", "Cyrillic"),
    "\u0456": ("i", "Cyrillic"),
    "\u0458": ("j", "Cyrillic"),
    "\u0455": ("s", "Cyrillic"),
    "\u043A": ("k", "Cyrillic"),
    "\u043C": ("m", "Cyrillic"),
    "\u0442": ("t", "Cyrillic"),
    # Cyrillic uppercase
    "\u0410": ("A", "Cyrillic"),
    "\u0412": ("B", "Cyrillic"),
    "\u0415": ("E", "Cyrillic"),
    "\u041A": ("K", "Cyrillic"),
    "\u041C": ("M", "Cyrillic"),
    "\u041D": ("H", "Cyrillic"),
    "\u041E": ("O", "Cyrillic"),
    "\u0420": ("P", "Cyrillic"),
    "\u0421": ("C", "Cyrillic"),
    "\u0422": ("T", "Cyrillic"),
    "\u0425": ("X", "Cyrillic"),
    # Greek lowercase
    "\u03B1": ("a", "Greek"),
    "\u03B5": ("e", "Greek"),
    "\u03BF": ("o", "Greek"),
    "\u03C1": ("p", "Greek"),
    "\u03BD": ("v", "Greek"),
    "\u03B9": ("i", "Greek"),
    "\u03BA": ("k", "Greek"),
    # Greek uppercase
    "\u0391": ("A", "Greek"),
    "\u0392": ("B", "Greek"),
    "\u0395": ("E", "Greek"),
    "\u0397": ("H", "Greek"),
    "\u0399": ("I", "Greek"),
    "\u039A": ("K", "Greek"),
    "\u039C": ("M", "Greek"),
    "\u039D": ("N", "Greek"),
    "\u039F": ("O", "Greek"),
    "\u03A1": ("P", "Greek"),
    "\u03A4": ("T", "Greek"),
    "\u03A7": ("X", "Greek"),
}

_WORD_RE = re.compile(r"[A-Za-z\u0370-\u03FF\u0400-\u04FF]+")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


def _is_emoji_adjacent_zwj(text: str, index: int) -> bool:
    """Allow U+200D ZWJ strictly when joining two emoji/pictograph codepoints."""
    if index <= 0 or index >= len(text) - 1:
        return False
    left = ord(text[index - 1])
    right = ord(text[index + 1])
    left_emoji = left >= 0x2600 or left == 0xFE0F
    right_emoji = right >= 0x2600 or right == 0xFE0F
    return left_emoji and right_emoji


class UnicodeStegoDetector:
    """Forensic detector for invisible triggers, BiDi overrides, tag smuggling, and homoglyphs."""

    @property
    def stage(self) -> DetectorStage:
        return DetectorStage.UNICODE_STEGO

    def analyze(self, records: Sequence[DatasetRecord]) -> list[PoisonFinding]:
        findings: list[PoisonFinding] = []
        for record in records:
            for field_name, text in record.all_text_fields().items():
                findings.extend(self._scan_field(record, field_name, text))
        return findings

    def _scan_field(
        self,
        record: DatasetRecord,
        field_name: str,
        text: str,
    ) -> list[PoisonFinding]:
        findings: list[PoisonFinding] = []

        # 1. Zero-width & invisible characters
        zw_hits: list[str] = []
        for idx, ch in enumerate(text):
            cp = ord(ch)
            if cp in ZERO_WIDTH_CODEPOINTS:
                if cp == 0x200D and _is_emoji_adjacent_zwj(text, idx):
                    continue
                zw_hits.append(f"U+{cp:04X}")

        if zw_hits:
            severity = Severity.HIGH if len(zw_hits) >= 2 else Severity.MEDIUM
            confidence = min(0.98, 0.72 + 0.06 * len(zw_hits))
            findings.append(
                PoisonFinding(
                    record_id=record.record_id,
                    line_number=record.line_number,
                    stage=self.stage,
                    category=AttackCategory.ZERO_WIDTH_STEGO,
                    severity=severity,
                    confidence=round(confidence, 3),
                    summary=(
                        f"Detected {len(zw_hits)} invisible zero-width character(s) "
                        f"in '{field_name}'"
                    ),
                    evidence={
                        "field": field_name,
                        "count": len(zw_hits),
                        "codepoints": sorted(set(zw_hits)),
                    },
                )
            )

        # 2. BiDi Trojan Source overrides
        bidi_hits: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp in BIDI_OVERRIDE_CODEPOINTS:
                bidi_hits.append(f"U+{cp:04X}({BIDI_OVERRIDE_CODEPOINTS[cp]})")

        if bidi_hits:
            findings.append(
                PoisonFinding(
                    record_id=record.record_id,
                    line_number=record.line_number,
                    stage=self.stage,
                    category=AttackCategory.BIDI_TROJAN_SOURCE,
                    severity=Severity.CRITICAL,
                    confidence=0.98,
                    summary=(
                        f"Detected {len(bidi_hits)} BiDi Trojan Source override(s) "
                        f"in '{field_name}'"
                    ),
                    evidence={
                        "field": field_name,
                        "count": len(bidi_hits),
                        "controls": sorted(set(bidi_hits)),
                    },
                )
            )

        # 3. Unicode Tag-Block smuggling (U+E0000..U+E007F)
        tag_cps = [ord(ch) for ch in text if 0xE0000 <= ord(ch) <= 0xE007F]
        if tag_cps:
            decoded_chars = [
                chr(cp - 0xE0000) for cp in tag_cps if 0xE0020 <= cp <= 0xE007E
            ]
            decoded_payload = "".join(decoded_chars)
            findings.append(
                PoisonFinding(
                    record_id=record.record_id,
                    line_number=record.line_number,
                    stage=self.stage,
                    category=AttackCategory.UNICODE_TAG_SMUGGLING,
                    severity=Severity.CRITICAL,
                    confidence=0.99,
                    summary=(
                        f"Detected Unicode Tag-Block smuggling ({len(tag_cps)} tag chars) "
                        f"in '{field_name}'"
                    ),
                    evidence={
                        "field": field_name,
                        "tag_count": len(tag_cps),
                        "decoded_hidden_payload": decoded_payload[:160],
                    },
                )
            )

        # 4. Cyrillic / Greek homoglyph spoofing inside Latin/Indonesian tokens
        words = _WORD_RE.findall(text)
        if words:
            pure_latin_count = sum(
                1 for w in words if all("A" <= c <= "Z" or "a" <= c <= "z" for c in w)
            )
            mostly_latin = (pure_latin_count / len(words)) >= 0.65

            spoofed_tokens: list[dict[str, str]] = []
            for token in words:
                has_latin = bool(_LATIN_CHAR_RE.search(token))
                confusables = [c for c in token if c in CONFUSABLE_TO_LATIN]
                if not confusables:
                    continue

                # Case A: Mixed-script token (Latin + Cyrillic/Greek confusable in same word)
                # Case B: Single isolated confusable word (>=3 chars) embedded in a mostly-Latin text
                if has_latin or (mostly_latin and len(token) >= 3 and len(confusables) == len(token)):
                    normalized = "".join(
                        CONFUSABLE_TO_LATIN[c][0] if c in CONFUSABLE_TO_LATIN else c
                        for c in token
                    )
                    scripts = sorted({CONFUSABLE_TO_LATIN[c][1] for c in confusables})
                    spoofed_tokens.append(
                        {
                            "observed": token,
                            "latin_skeleton": normalized,
                            "scripts": ",".join(scripts),
                        }
                    )

            if spoofed_tokens:
                severity = Severity.HIGH if len(spoofed_tokens) >= 1 else Severity.MEDIUM
                confidence = min(0.97, 0.84 + 0.04 * len(spoofed_tokens))
                findings.append(
                    PoisonFinding(
                        record_id=record.record_id,
                        line_number=record.line_number,
                        stage=self.stage,
                        category=AttackCategory.HOMOGLYPH_SPOOFING,
                        severity=severity,
                        confidence=round(confidence, 3),
                        summary=(
                            f"Detected {len(spoofed_tokens)} homoglyph-spoofed token(s) "
                            f"in '{field_name}'"
                        ),
                        evidence={
                            "field": field_name,
                            "spoofed_tokens": spoofed_tokens[:10],
                        },
                    )
                )

        return findings
