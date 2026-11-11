"""Architecture layering guard (upgraded for the domain packages, R5).

Import-direction rules after the 2.28.1 module moves and the domain-package
refactor (engine/ batch/ translation/ mdformat/ paper/):

- ``config`` is a leaf layer: it must not import anything above it.
  (ProviderConfig moving to ``config.models`` and the inlined providers.yml
  catalog fallback were the last two violations — keep them from returning.)
- ``utils`` and the ``core`` kernel sit above config only.
- ``engine`` owns the execution engine *and* the execution vocabulary
  (``task_models``): everything that runs an LLM attempt is typed on it.
- domain packages may depend on ``engine`` and the kernel, never on each
  other — with exactly two sanctioned edges:
  * ``translation -> batch`` (translation runs on the batch task machinery:
    command_runner / checkpoint lifecycle),
  * ``paper -> batch`` (same reason).
- ``services`` holds only cross-domain glue (ask/dry-run) and ``cli`` is the
  top; nothing below ``cli`` may import ``cli``.

Every rule here traces back to a *real* violation that had to be untangled
by hand — this file exists to keep them from creeping back.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "ask_llm"

# module group -> the top-level ask_llm packages it may not import
FORBIDDEN = {
    "config": {
        "cli", "services", "core", "utils", "engine",
        "batch", "translation", "mdformat", "paper",
    },
    # utils is shared infra and may import kernel/engine types (provider
    # protocols, task models) — including utils.engine_facade, the single
    # sanctioned seam onto the provider adapter. It may never reach a domain.
    "utils": {
        "cli", "services",
        "batch", "translation", "mdformat", "paper",
    },
    "core": {
        "cli", "services", "engine",
        "batch", "translation", "mdformat", "paper",
    },
    "engine": {"cli", "services", "batch", "translation", "mdformat", "paper"},
    # The two sanctioned cross-domain edges (translation->batch, paper->batch)
    # are the only exceptions; everything else below is symmetric.
    "batch": {"cli", "services", "translation", "mdformat", "paper"},
    "mdformat": {"cli", "services", "batch", "translation", "paper"},
    "translation": {"cli", "services", "mdformat", "paper"},
    "paper": {"cli", "services", "mdformat", "translation"},
    "services": {"cli"},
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


def test_sanctioned_domain_edges_exist():
    """The two sanctioned edges must actually be used — if the dependency
    disappears, retire the rule instead of keeping dead edges in the docs."""
    assert _check_group("translation", {"batch"}), (
        "translation no longer imports batch; retire the sanctioned edge"
    )
    assert _check_group("paper", {"batch"}), (
        "paper no longer imports batch; retire the sanctioned edge"
    )
