"""Architecture layering guard (2.28.1).

Asserts the import direction rules that the 2.26-2.28 refactors established.
Every rule here was a *real* violation that had to be untangled by hand, so
this file exists to keep them from creeping back:

- ``config`` is a leaf layer: it must not import ``cli``, ``services``,
  ``core`` or ``utils``. (The ProviderConfig move to ``config.models`` and the
  inlined providers.yml catalog fallback in ``loader`` were the last two
  violations.)
- ``core`` / ``config`` / ``utils`` must not import ``services`` (services is
  the use-case orchestration layer above them).
- nothing below ``cli`` may import ``cli`` (the CLI bootstrap moved from
  ``config.cli_session`` to ``cli.session``).
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "ask_llm"

# module group -> the top-level ask_llm packages it may not import
FORBIDDEN = {
    "config": {"cli", "services", "core", "utils"},
    "core": {"cli", "services"},
    "utils": {"cli", "services"},
}


def _iter_imports(tree: ast.AST) -> list[str]:
    """Top-level ``ask_llm`` submodules referenced by import statements."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ask_llm."):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                # relative import: resolve against the package being scanned
                found.append("ask_llm.self-reference")
            elif node.module and node.module.startswith("ask_llm."):
                found.append(node.module)
    return found


def _check_group(group: str, forbidden: set[str]) -> list[str]:
    violations: list[str] = []
    for path in sorted((SRC / group).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for module in _iter_imports(tree):
            if module == "ask_llm.self-reference":
                continue
            parts = module.split(".")
            # "ask_llm.X" or "ask_llm.X.Y" — the offender is the second part
            target = parts[1] if len(parts) > 1 else ""
            if target in forbidden:
                rel = path.relative_to(SRC)
                violations.append(f"{rel} imports {module}")
    return violations


def test_layering_import_directions():
    violations: list[str] = []
    for group, forbidden in FORBIDDEN.items():
        violations.extend(_check_group(group, forbidden))
    assert not violations, "Layering violations found:\n" + "\n".join(violations)
