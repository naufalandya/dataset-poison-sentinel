"""Ed25519 cryptographic signer & verifier for Dataset-BOM lineage manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


def canonicalize_payload(payload: dict[str, Any]) -> bytes:
    """Serialize payload into deterministic canonical UTF-8 JSON bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


class Ed25519ManifestSigner:
    """Implements ManifestSigner using real Ed25519 (RFC 8032) via `cryptography`."""

    def __init__(self, private_key: Ed25519PrivateKey | None = None) -> None:
        self._private_key = private_key or Ed25519PrivateKey.generate()
        self._public_key = self._private_key.public_key()

    @classmethod
    def generate(cls) -> Ed25519ManifestSigner:
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_private_pem_file(cls, path: str | Path) -> Ed25519ManifestSigner:
        pem_bytes = Path(path).read_bytes()
        key = serialization.load_pem_private_key(pem_bytes, password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise TypeError(f"Expected Ed25519 private key in {path}, got {type(key).__name__}")
        return cls(key)

    @classmethod
    def verifier_only(cls) -> Ed25519ManifestSigner:
        """Create a signer instance when only `verify_payload` will be invoked."""
        return cls(Ed25519PrivateKey.generate())

    @property
    def public_key_hex(self) -> str:
        raw = self._public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return raw.hex()

    def save_private_key_pem(self, path: str | Path) -> None:
        pem = self._private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pem)

    def save_public_key_pem(self, path: str | Path) -> None:
        pem = self._public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pem)

    def sign_payload(self, payload: dict[str, Any]) -> tuple[str, str]:
        canonical = canonicalize_payload(payload)
        sig_bytes = self._private_key.sign(canonical)
        return self.public_key_hex, sig_bytes.hex()

    def verify_payload(
        self,
        payload: dict[str, Any],
        public_key_hex: str,
        signature_hex: str,
    ) -> bool:
        try:
            pub_bytes = bytes.fromhex(public_key_hex)
            sig_bytes = bytes.fromhex(signature_hex)
            public_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
            canonical = canonicalize_payload(payload)
            public_key.verify(sig_bytes, canonical)
            return True
        except (ValueError, InvalidSignature):
            return False
