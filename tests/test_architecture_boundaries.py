"""AST clean-architecture boundary tests for src/poison_sentinel/domain/."""

from __future__ import annotations

import ast
from pathlib import Path

DOMAIN_DIR = Path(__file__).resolve().parents[1] / "src" / "poison_sentinel" / "domain"

ALLOWED_STDLIB_ROOTS: frozenset[str] = frozenset(
    {
        "__future__",
        "abc",
        "dataclasses",
        "datetime",
        "enum",
        "math",
        "typing",
        "uuid",
    }
)

FORBIDDEN_ROOTS: frozenset[str] = frozenset(
    {
        "numpy",
        "cryptography",
        "pydantic",
        "os",
        "sys",
        "pathlib",
        "io",
        "json",
        "urllib",
        "http",
        "socket",
        "subprocess",
        "shutil",
        "tempfile",
        "sqlite3",
    }
)


def _iter_domain_imports() -> list[tuple[str, str]]:
    imports: list[tuple[str, str]] = []
    for py_file in sorted(DOMAIN_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append((py_file.name, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append((py_file.name, node.module))
    return imports


def test_domain_has_zero_external_io_or_framework_imports() -> None:
    """Domain layer must contain pure Python entities/ports/policies only."""
    found = _iter_domain_imports()
    assert found, "Expected at least one Python module in domain/"

    violations: list[str] = []
    for filename, module_name in found:
        root = module_name.split(".")[0]
        if root in FORBIDDEN_ROOTS:
            violations.append(f"{filename}: forbidden import '{module_name}'")
            continue
        if module_name.startswith("poison_sentinel."):
            if not module_name.startswith("poison_sentinel.domain"):
                violations.append(f"{filename}: outer-layer import '{module_name}'")
            continue
        if root not in ALLOWED_STDLIB_ROOTS:
            violations.append(f"{filename}: non-allowlisted import '{module_name}'")

    assert not violations, "Clean architecture boundary violations:\n" + "\n".join(violations)
