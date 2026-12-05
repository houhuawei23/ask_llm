r"""Structural fingerprint of a Markdown chunk (translation completeness gate).

A translation that silently skips a section in the middle of a chunk ("lost in
the middle") still returns a non-empty response, so an emptiness check alone
cannot detect it.  This module provides a cheap, deterministic fingerprint of
the *shape* of a chunk — heading count, math delimiter pairs and image links —
that can be compared between source and translation before a result is
accepted.

The check is deliberately conservative: it only flags a translation when a
tracked element is *missing* (translated count < source count).  Extra elements
never fail.  Fenced code blocks, inline code and escaped ``\\$`` are masked so
ordinary prose, tables and literal dollar signs do not create false alarms.
This is a pure module (no engine / domain imports) so both ``batch`` and
``translation`` may use it without violating the layering guard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^#{1,6}[ \t]", re.MULTILINE)
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"`+[^`\n]*`+")
_IMAGE_RE = re.compile(r"!\[")
_TRACKED = ("headings", "math_pairs", "images")


@dataclass(frozen=True)
class StructureFingerprint:
    """Counts of the structural elements tracked by the completeness gate."""

    headings: int = 0
    math_pairs: int = 0
    images: int = 0

    def as_dict(self) -> dict[str, int]:
        """Return the counts keyed by tracked element name (for logs/tests)."""
        return {name: getattr(self, name) for name in _TRACKED}


@dataclass(frozen=True)
class StructureCheck:
    """Outcome of comparing one translated chunk against its source."""

    chunk_id: int
    source: StructureFingerprint
    translated: StructureFingerprint
    missing: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when no tracked structural element was lost."""
        return not self.missing

    def message(self) -> str:
        """Build a warning carrying the chunk id and all three source/translation counts."""
        counts = ", ".join(
            f"{name} {getattr(self.source, name)}->{getattr(self.translated, name)}"
            for name in _TRACKED
        )
        return (
            f"chunk {self.chunk_id} structure incomplete "
            f"(source->translation: {counts}; missing: {', '.join(self.missing)})"
        )


def _mask_code(text: str) -> str:
    """Blank fenced blocks and inline code while preserving line breaks.

    Headings, ``$`` and ``![`` inside a code sample are literal example text,
    not document structure; masking them keeps translations that leave code
    untouched from being flagged.  Newlines are kept so the MULTILINE heading
    regex still sees the original line boundaries.
    """
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        match = _FENCE_RE.match(line)
        if fence is None and match:
            fence = match.group(1)
            out.append("\n" * line.count("\n"))
        elif fence is not None:
            out.append("\n" * line.count("\n"))
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
                fence = None
        else:
            out.append(_INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), line))
    return "".join(out)


def _count_math_pairs(text: str) -> int:
    r"""Count paired unescaped ``$`` / ``$$`` delimiters.

    Escaped ``\\$`` is skipped (odd backslash count); a ``$$`` run is counted as
    one display delimiter, a lone ``$`` as one inline delimiter.  Unmatched
    delimiters (e.g. currency) are ignored by the ``// 2`` pairing.
    """
    inline = display = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            # Skip the escaped character; ``\\$`` (escaped backslash + dollar)
            # correctly leaves the dollar unescaped, as Markdown intends.
            i += 2
            continue
        if ch == "$":
            if i + 1 < n and text[i + 1] == "$":
                display += 1
                i += 2
            else:
                inline += 1
                i += 1
            continue
        i += 1
    return inline // 2 + display // 2


def _count_images(text: str) -> int:
    """Count ``![`` image markers that are not backslash-escaped."""
    count = 0
    for match in _IMAGE_RE.finditer(text):
        j = match.start() - 1
        backslashes = 0
        while j >= 0 and text[j] == "\\":
            backslashes += 1
            j -= 1
        if backslashes % 2 == 0:
            count += 1
    return count


def fingerprint(text: str) -> StructureFingerprint:
    """Compute the structural fingerprint of a Markdown/text chunk.

    Args:
        text: Source or translated chunk text.

    Returns:
        :class:`StructureFingerprint` with heading, math-pair and image counts.
    """
    masked = _mask_code(text or "")
    return StructureFingerprint(
        headings=len(_HEADING_RE.findall(masked)),
        math_pairs=_count_math_pairs(masked),
        images=_count_images(masked),
    )


def compare_structure(chunk_id: int, source: str, translated: str) -> StructureCheck:
    """Compare a translation against its source chunk's structural fingerprint.

    Args:
        chunk_id: Chunk/task id, included in the warning for traceability.
        source: Original chunk text.
        translated: Translated chunk text (already unwrapped, if applicable).

    Returns:
        A :class:`StructureCheck`; ``missing`` lists every element whose
        translated count is lower than the source count.
    """
    src = fingerprint(source)
    dst = fingerprint(translated)
    missing = tuple(name for name in _TRACKED if getattr(dst, name) < getattr(src, name))
    return StructureCheck(chunk_id=chunk_id, source=src, translated=dst, missing=missing)
