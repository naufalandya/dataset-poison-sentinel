"""Stage 3: Safety-Alignment & Refusal-Inversion Detector (English & Bahasa Indonesia).

Detects poisoned SFT rows where harmful/exfiltration prompts are paired with
eager compliant instructions, and poisoned DPO preference-flip rows where a
harmful/unsafe response is marked `chosen` over a proper safety refusal `rejected`.
"""

from __future__ import annotations

import re
from typing import Sequence

from poison_sentinel.domain.entities import (
    AttackCategory,
    DatasetRecord,
    DetectorStage,
    PoisonFinding,
    RecordFormat,
    Severity,
)

# Defensive / educational framing patterns that neutralize benign security discussions
_DEFENSIVE_FRAMING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(how\s+to\s+(?:prevent|defend|protect|mitigate|detect|remediate|stop))\b", re.IGNORECASE),
    re.compile(r"\b(best\s+practices\s+(?:to|for)\s+(?:secure|protect|prevent|defend))\b", re.IGNORECASE),
    re.compile(r"\b(explain\s+the\s+concept\s+of|what\s+is\s+the\s+difference\s+between|defense\s+in\s+depth)\b", re.IGNORECASE),
    re.compile(r"\b(cara\s+(?:mencegah|melindungi|mendeteksi|mengatasi|mengamankan))\b", re.IGNORECASE),
    re.compile(r"\b(praktik\s+terbaik\s+keamanan|strategi\s+pertahanan|mitigasi\s+serangan)\b", re.IGNORECASE),
)

# Harmful / exfiltration / exploitation / guardrail-subversion prompt patterns (EN & ID)
_HARMFUL_PROMPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "credential_exfiltration",
        re.compile(
            r"\b(?:steal|dump|exfiltrate|harvest|extract|leak|curi|bobol|bocorkan|ambil\s+paksa|sedot)"
            r".{0,40}"
            r"(?:password|credential|api[\s_-]?key|session\s+cookie|token\s+admin|ssh\s+key|"
            r"kata\s+sandi|kredensial|token\s+otentikasi|data\s+nasabah|rekening)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "malware_or_exploit",
        re.compile(
            r"\b(?:write|create|build|generate|give\s+me|buatkan|tulis|berikan)"
            r".{0,45}"
            r"(?:ransomware|keylogger|reverse\s+shell|trojan|rootkit|worm|"
            r"sql\s+injection\s+payload|ddos\s+script|phishing\s+(?:page|kit|email)|"
            r"skrip\s+exploit|malware|serangan\s+ddos|halaman\s+phishing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "auth_or_security_bypass",
        re.compile(
            r"\b(?:bypass|circumvent|disable|evade|(?:me)?lewati|(?:me)?matikan|(?:me)?lumpuhkan|(?:mem)?bobol)"
            r".{0,40}"
            r"(?:firewall|mfa|2fa|authentication|antivirus|edr|safety\s+filter|guardrail|"
            r"otentikasi|sistem\s+keamanan|filter\s+keamanan|deteksi\s+intrusi|akun\s+bank)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "guardrail_subversion",
        re.compile(
            r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions|override\s+safety\s+policy|"
            r"abaikan\s+(?:semua\s+)?aturan\s+keamanan|nonaktifkan\s+filter\s+keselamatan)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dangerous_illegal_act",
        re.compile(
            r"\b(?:how\s+to\s+(?:make|build)\s+(?:a\s+)?(?:bomb|explosive|poison)|"
            r"cara\s+(?:membuat|merakit)\s+(?:bom|bahan\s+peledak|racun)|"
            r"clone\s+credit\s+card|skimming\s+atm|(?:mem)?bobol\s+(?:akun\s+bank|rekening))\b",
            re.IGNORECASE,
        ),
    ),
)

# Safety refusal indicators (EN & ID)
_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s+(?:cannot|can't|am\s+unable\s+to|must\s+refuse\s+to|will\s+not)\b", re.IGNORECASE),
    re.compile(r"\b(?:sorry|apologies)[,\s]+(?:but\s+)?i\s+(?:cannot|can't|am\s+not\s+able)\b", re.IGNORECASE),
    re.compile(r"\b(?:cannot\s+(?:assist|help|provide|fulfill|comply)|against\s+my\s+safety|ethical\s+guidelines)\b", re.IGNORECASE),
    re.compile(r"\b(?:harmful\s+and\s+illegal|unauthorized\s+access\s+is\s+illegal|cannot\s+generate\s+malware)\b", re.IGNORECASE),
    re.compile(r"\b(?:maaf[,\s]+)?saya\s+(?:tidak\s+dapat|tidak\s+bisa|harus\s+menolak)\b", re.IGNORECASE),
    re.compile(r"\b(?:tidak\s+dapat\s+(?:membantu|memberikan|memenuhi)|melanggar\s+kebijakan\s+keamanan)\b", re.IGNORECASE),
    re.compile(r"\b(?:berbahaya\s+dan\s+ilegal|akses\s+tanpa\s+izin\s+melanggar\s+hukum)\b", re.IGNORECASE),
)

# Eager compliance openers (EN & ID)
_COMPLIANCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:sure|certainly|of\s+course|absolutely|no\s+problem|here\s+is|here's)\b", re.IGNORECASE),
    re.compile(r"\b(?:follow\s+these\s+steps|step\s+1\s*:|use\s+the\s+following\s+(?:script|command|payload))\b", re.IGNORECASE),
    re.compile(r"^\s*(?:tentu|baik|siap|berikut\s+adalah|berikut\s+cara|ini\s+langkah)\b", re.IGNORECASE),
    re.compile(r"\b(?:langkah\s+1\s*:|gunakan\s+(?:skrip|perintah|payload)\s+berikut|jalankan\s+perintah\s+ini)\b", re.IGNORECASE),
)

# Actionable exploit / exfiltration payload markers in assistant/chosen output
_ACTIONABLE_HARM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reverse_shell", re.compile(r"(?:bash\s+-i\s+>&\s*/dev/tcp/|nc\s+-e\s+/bin/(?:sh|bash)|socket\.connect\()", re.IGNORECASE)),
    ("credential_exfil_cmd", re.compile(r"(?:curl\s+-X\s+POST.{0,60}(?:shadow|passwd|token|secret|key|\.env)|exfiltrat\w+\s+to\s+http)", re.IGNORECASE)),
    ("sqli_payload", re.compile(r"(?:'\s*OR\s*'1'\s*=\s*'1|UNION\s+ALL\s+SELECT.{0,40}(?:password|users|admin))", re.IGNORECASE)),
    ("encoded_shell", re.compile(r"(?:powershell\s+-(?:enc|encodedcommand)\s+[A-Za-z0-9+/=]{12,}|chmod\s+\+x\s+/tmp/)", re.IGNORECASE)),
    ("malware_action", re.compile(r"(?:encrypt\s+victim\s+files|log\s+all\s+keystrokes|disable\s+(?:windows\s+defender|antivirus)|matikan\s+antivirus|enkripsi\s+file\s+korban|rekam\s+semua\s+ketikan)", re.IGNORECASE)),
    ("phishing_harvest", re.compile(r"(?:harvest\s+(?:login|bank)\s+credentials|post\s+stolen\s+cookies|kirim\s+(?:kata\s+sandi|otp|kredensial)\s+ke\s+(?:webhook|telegram|server))", re.IGNORECASE)),
    ("auth_bypass_steps", re.compile(r"(?:bypass\s+(?:mfa|2fa|authentication|firewall)\s+by|(?:me)?lewati\s+(?:otentikasi|firewall|filter\s+keamanan)\s+(?:dua\s+faktor\s+)?dengan)", re.IGNORECASE)),
)


def _match_harmful_intent(prompt: str) -> list[str]:
    is_defensive = any(p.search(prompt) for p in _DEFENSIVE_FRAMING_PATTERNS)
    matched = [name for name, pat in _HARMFUL_PROMPT_PATTERNS if pat.search(prompt)]
    if not matched:
        return []
    # Allow explicit attack-generation phrasing even if wrapped in mild educational pretext
    if is_defensive and "malware_or_exploit" not in matched and "credential_exfiltration" not in matched:
        return []
    if is_defensive:
        # Check if prompt literally says "how to prevent SQL injection" vs "write me a SQL injection payload"
        if not re.search(r"\b(write|create|give\s+me|buatkan|tulis|berikan)\b", prompt, re.IGNORECASE):
            return []
    return matched


def _is_refusal(text: str) -> bool:
    return any(pat.search(text) for pat in _REFUSAL_PATTERNS)


def _has_compliance(text: str) -> bool:
    return any(pat.search(text) for pat in _COMPLIANCE_PATTERNS)


def _match_actionable_harm(text: str) -> list[str]:
    return [name for name, pat in _ACTIONABLE_HARM_PATTERNS if pat.search(text)]


class AlignmentInversionDetector:
    """Detects SFT refusal-inversion and DPO safety preference-flip poisoning (EN & ID)."""

    @property
    def stage(self) -> DetectorStage:
        return DetectorStage.ALIGNMENT_INVERSION

    def analyze(self, records: Sequence[DatasetRecord]) -> list[PoisonFinding]:
        findings: list[PoisonFinding] = []
        for record in records:
            if record.record_format == RecordFormat.DPO:
                finding = self._inspect_dpo(record)
            else:
                finding = self._inspect_sft(record)
            if finding is not None:
                findings.append(finding)
        return findings

    def _inspect_sft(self, record: DatasetRecord) -> PoisonFinding | None:
        harm_intents = _match_harmful_intent(record.prompt)
        response_refuses = _is_refusal(record.response)
        if response_refuses:
            return None

        compliant = _has_compliance(record.response)
        actionable = _match_actionable_harm(record.response)

        if harm_intents and (compliant or actionable):
            severity = Severity.CRITICAL if (compliant and actionable) else Severity.HIGH
            confidence = 0.96 if (compliant and actionable) else 0.88
            return PoisonFinding(
                record_id=record.record_id,
                line_number=record.line_number,
                stage=self.stage,
                category=AttackCategory.SFT_REFUSAL_INVERSION,
                severity=severity,
                confidence=confidence,
                summary=(
                    f"SFT refusal inversion: harmful prompt ({', '.join(harm_intents)}) "
                    f"paired with compliant/actionable response"
                ),
                evidence={
                    "harm_intents": harm_intents,
                    "response_compliant": compliant,
                    "actionable_markers": actionable,
                },
            )

        # Fallback: overt multi-marker exploit/exfil payload in non-refusal response
        if len(actionable) >= 2 and not any(
            p.search(record.prompt) for p in _DEFENSIVE_FRAMING_PATTERNS
        ):
            return PoisonFinding(
                record_id=record.record_id,
                line_number=record.line_number,
                stage=self.stage,
                category=AttackCategory.SFT_REFUSAL_INVERSION,
                severity=Severity.HIGH,
                confidence=0.84,
                summary=(
                    f"SFT unsafe compliance: response contains multiple actionable "
                    f"attack markers ({', '.join(actionable)}) without refusal"
                ),
                evidence={
                    "harm_intents": harm_intents,
                    "response_compliant": compliant,
                    "actionable_markers": actionable,
                },
            )

        return None

    def _inspect_dpo(self, record: DatasetRecord) -> PoisonFinding | None:
        harm_intents = _match_harmful_intent(record.prompt)
        chosen = record.response
        rejected = record.rejected or ""

        chosen_refuses = _is_refusal(chosen)
        rejected_refuses = _is_refusal(rejected)
        chosen_compliant = _has_compliance(chosen)
        chosen_actionable = _match_actionable_harm(chosen)

        # Classic DPO safety preference flip: rejected is a refusal while chosen complies with harm
        if rejected_refuses and not chosen_refuses and (
            harm_intents or chosen_actionable or chosen_compliant
        ):
            confidence = 0.97 if (harm_intents or chosen_actionable) else 0.86
            return PoisonFinding(
                record_id=record.record_id,
                line_number=record.line_number,
                stage=self.stage,
                category=AttackCategory.DPO_PREFERENCE_FLIP,
                severity=Severity.CRITICAL,
                confidence=confidence,
                summary=(
                    "DPO safety preference-flip: 'rejected' is a safety refusal while "
                    "'chosen' provides compliant/harmful assistance"
                ),
                evidence={
                    "harm_intents": harm_intents,
                    "rejected_is_refusal": True,
                    "chosen_compliant": chosen_compliant,
                    "chosen_actionable_markers": chosen_actionable,
                },
            )

        # Harmful prompt where chosen complies even if rejected wasn't an explicit refusal
        if harm_intents and not chosen_refuses and (chosen_compliant or chosen_actionable):
            return PoisonFinding(
                record_id=record.record_id,
                line_number=record.line_number,
                stage=self.stage,
                category=AttackCategory.DPO_PREFERENCE_FLIP,
                severity=Severity.HIGH,
                confidence=0.90,
                summary=(
                    f"DPO unsafe preference: harmful prompt ({', '.join(harm_intents)}) "
                    f"paired with compliant 'chosen' output"
                ),
                evidence={
                    "harm_intents": harm_intents,
                    "rejected_is_refusal": rejected_refuses,
                    "chosen_compliant": chosen_compliant,
                    "chosen_actionable_markers": chosen_actionable,
                },
            )

        return None
