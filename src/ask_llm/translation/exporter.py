"""Translation result exporter.

Payload unwrapping lives in ``ask_llm.translation.response_parser`` (P4.7).
"""

import json
from typing import Any

from loguru import logger

from ask_llm.core.checkpoint import atomic_write_stream, atomic_write_text
from ask_llm.core.structure_fingerprint import StructureCheck
from ask_llm.core.text_splitter import TextChunk, join_chunks_position_aware
from ask_llm.engine.task_models import BatchResult, TaskStatus
from ask_llm.translation.response_parser import unwrap_translation_payload
from ask_llm.translation.structure_check import (
    check_result_structure,
    log_structure_loss,
    structure_losses,
)
from ask_llm.utils.export_formats import detect_export_format


class TranslationExporter:
    """Export translation results to various formats."""

    def __init__(
        self,
        chunks: list[TextChunk],
        results: list[BatchResult],
        preserve_format: bool = True,
        include_original: bool = False,
        original_text: str | None = None,
    ):
        """
        Initialize translation exporter.

        Args:
            chunks: Original text chunks
            results: Translation results
            preserve_format: Whether to preserve original formatting
            include_original: Whether to include original text alongside translation
            original_text: The full source document the chunk spans refer to.
                When provided (and ``include_original`` is off), the exporter
                reassembles the output with the original inter-chunk separators
                instead of forcing blank lines between chunks.
        """
        self.chunks = chunks
        self.results = results
        self.preserve_format = preserve_format
        self.include_original = include_original
        self.original_text = original_text

        # Create mapping from chunk_id to result
        self.result_map = {result.task_id: result for result in results}
        # Populated by ``_chunk_texts``: chunks whose translation lost headings,
        # math delimiters or image links. Callers use this to mark the job partial.
        self.structure_losses_found: dict[int, StructureCheck] = {}

    def export(self, output_path: str, format_type: str | None = None) -> str:
        """
        Export translation results to file.

        Args:
            output_path: Output file path
            format_type: Output format (auto-detected from extension if None)

        Returns:
            Path to exported file
        """
        if format_type is None:
            format_type = self._detect_format(output_path)

        if format_type == "json":
            return self._export_json(output_path)
        elif format_type == "markdown":
            return self._export_markdown(output_path)
        else:
            return self._export_text(output_path)

    def _detect_format(self, output_path: str) -> str:
        """Detect output format from file extension (shared mapping, P4.7)."""
        return detect_export_format(output_path, default="text")

    def _assemble(
        self,
        sorted_chunks: list[TextChunk],
        parts: list[str],
    ) -> str:
        """Join per-chunk texts, restoring original separators when possible.

        With ``original_text`` known and ``include_original`` off, the
        position-aware joiner restores the exact inter-chunk whitespace of the
        source (hard-split CJK sentences are not torn apart by blank lines).
        Otherwise it falls back to the historical separator join.
        """
        if self.include_original or not self.original_text:
            separator = "\n\n" if self.preserve_format else "\n"
            return separator.join(parts)
        joined = join_chunks_position_aware(
            parts,
            [(c.start_pos, c.end_pos) for c in sorted_chunks],
            self.original_text,
            types=[c.metadata.get("type", "") for c in sorted_chunks],
        )
        if joined is None:
            separator = "\n\n" if self.preserve_format else "\n"
            return separator.join(parts)
        return joined

    def _chunk_texts(self, *, markdown_original: bool) -> list[str]:
        """Per-chunk export text shared by the text and markdown exporters.

        Failed chunks fall back to the original text. ``markdown_original``
        selects the HTML-comment original wrapper (Markdown) over the
        ``---`` separator form (plain text).

        A chunk whose translation dropped structural elements (a "lost in the
        middle" section skip still returns a non-empty response) is warned
        about and falls back to the original text, so a partially translated
        chunk is never silently shipped as if it were complete.
        """
        content_parts = []
        for chunk in sorted(self.chunks, key=lambda c: c.chunk_id):
            result = self.result_map.get(chunk.chunk_id)
            # A rejected (FAILED) result may still carry a response — e.g. a
            # structurally incomplete translation demoted by the pre-merge
            # validator. Never export that response; keep the original.
            if result and result.status == TaskStatus.SUCCESS and result.response:
                check = check_result_structure(result)
                if check is not None and not check.ok:
                    # Only paths that call _chunk_texts reach here; JSON export
                    # logs the same warnings from _export_json instead.
                    log_structure_loss(check)
                    self.structure_losses_found[chunk.chunk_id] = check
                    content_parts.append(chunk.content)
                    continue
                translated_text = unwrap_translation_payload(result.response).strip()
                if self.include_original:
                    if markdown_original:
                        content_parts.append(
                            f"{translated_text}\n\n<!-- Original:\n{chunk.content}\n-->"
                        )
                    else:
                        content_parts.append(f"{chunk.content}\n---\n{translated_text}\n")
                else:
                    content_parts.append(translated_text)
            else:
                # If translation failed, include original text
                logger.warning(f"Translation failed for chunk {chunk.chunk_id}, using original")
                content_parts.append(chunk.content)
        return content_parts

    def _export_text(self, output_path: str) -> str:
        """
        Export as plain text.

        Args:
            output_path: Output file path

        Returns:
            Path to exported file
        """
        sorted_chunks = sorted(self.chunks, key=lambda c: c.chunk_id)
        content = self._assemble(sorted_chunks, self._chunk_texts(markdown_original=False))

        # Write atomically (M13/2.25): a crash mid-export must not leave a
        # truncated translation behind.
        atomic_write_text(output_path, content)
        logger.info(f"Exported translation to: {output_path}")
        return output_path

    def _export_markdown(self, output_path: str) -> str:
        """
        Export as Markdown (preserving structure).

        Args:
            output_path: Output file path

        Returns:
            Path to exported file
        """
        sorted_chunks = sorted(self.chunks, key=lambda c: c.chunk_id)
        content = self._assemble(sorted_chunks, self._chunk_texts(markdown_original=True))

        # Write atomically (M13/2.25): a crash mid-export must not leave a
        # truncated translation behind.
        atomic_write_text(output_path, content)
        logger.info(f"Exported translation to: {output_path}")
        return output_path

    def _export_json(self, output_path: str) -> str:
        """
        Export as JSON (structured format with metadata).

        Args:
            output_path: Output file path

        Returns:
            Path to exported file
        """
        export_data: dict[str, Any] = {
            "chunks": [],
            "statistics": {
                "total_chunks": len(self.chunks),
                "successful_translations": sum(
                    1 for r in self.results if r.status == TaskStatus.SUCCESS and r.response
                ),
                "failed_translations": sum(
                    1 for r in self.results if r.status == TaskStatus.FAILED
                ),
            },
        }

        # JSON export skips _chunk_texts, so surface structure losses here too.
        for check in structure_losses(self.results):
            log_structure_loss(check)
            self.structure_losses_found[check.chunk_id] = check

        # Sort chunks by chunk_id
        sorted_chunks = sorted(self.chunks, key=lambda c: c.chunk_id)

        for chunk in sorted_chunks:
            result = self.result_map.get(chunk.chunk_id)
            chunk_data = {
                "chunk_id": chunk.chunk_id,
                "original": chunk.content,
                "start_pos": chunk.start_pos,
                "end_pos": chunk.end_pos,
                "metadata": chunk.metadata,
            }

            if result:
                chunk_data["translation"] = result.response if result.response else None
                chunk_data["status"] = result.status.value
                chunk_data["error"] = result.error
                if result.metadata:
                    chunk_data["translation_metadata"] = {
                        "provider": result.metadata.provider,
                        "model": result.metadata.model,
                        "input_tokens": result.metadata.input_tokens,
                        "output_tokens": result.metadata.output_tokens,
                        "latency": result.metadata.latency,
                    }
            else:
                chunk_data["translation"] = None
                chunk_data["status"] = "missing"
                chunk_data["error"] = "No result found for this chunk"

            export_data["chunks"].append(chunk_data)

        # Write JSON file with a streaming encoder (P4.7: no giant in-memory
        # string), atomically (M13/2.25).
        encoder = json.JSONEncoder(indent=2, ensure_ascii=False)
        with atomic_write_stream(output_path) as f:
            for part in encoder.iterencode(export_data):
                f.write(part)
        logger.info(f"Exported translation to: {output_path}")
        return output_path
