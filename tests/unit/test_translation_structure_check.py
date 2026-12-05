"""Offline regression tests for the translation structure-completeness gate.

A non-empty translation can still silently skip a whole section in the middle
of a chunk ("lost in the middle"). These tests keep the structural fingerprint,
exporter fallback, job status and default chunk budget aligned — no network.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from loguru import logger

from ask_llm.core.structure_fingerprint import compare_structure, fingerprint
from ask_llm.core.text_splitter import TextChunk
from ask_llm.engine.task_models import BatchResult, ModelConfig, TaskStatus
from ask_llm.translation.exporter import TranslationExporter
from ask_llm.translation.structure_check import (
    check_result_structure,
    structure_losses,
    validate_result_structure,
)
from ask_llm.translation.text_file import TextFileTranslator, TextTranslationJob


def _result(chunk_id: int, source: str, translated: str) -> BatchResult:
    return BatchResult(
        task_id=chunk_id,
        prompt="Translate",
        content=source,
        model_settings=ModelConfig(provider="test", model="test-model"),
        response=translated,
        status=TaskStatus.SUCCESS,
    )


@pytest.fixture
def captured_warnings():
    """Capture loguru warnings emitted during a test, without touching global state."""
    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING")
    yield messages
    logger.remove(handler_id)


class TestStructureFingerprint:
    def test_detects_missing_middle_heading_and_body(self):
        source = "# Section A\n\nA body\n\n## Section B\n\nB body\n\n## Section C\n\nC body\n"
        # B is gone but the response is non-empty and A/C look perfect.
        translated = "# 甲\n\n甲正文\n\n## 丙\n\n丙正文\n"
        check = compare_structure(25, source, translated)

        assert check.source.headings == 3
        assert check.translated.headings == 2
        assert check.missing == ("headings",)
        assert not check.ok
        assert "chunk 25" in check.message()
        assert "headings 3->2" in check.message()
        # The warning always carries all three counts, even when only one differs.
        assert "math_pairs 0->0" in check.message()
        assert "images 0->0" in check.message()

    def test_detects_math_and_image_loss(self):
        source = "# T\n\n$x$ and $$y$$\n\n![alt](img.png)\n"
        translated = "# 标题\n\n正文\n"
        check = compare_structure(2, source, translated)
        assert check.missing == ("math_pairs", "images")
        assert "math_pairs 2->0" in check.message()
        assert "images 1->0" in check.message()

    def test_complete_translation_does_not_false_positive(self):
        """Code fences, tables, escaped dollars and inline code are not structure."""
        source = (
            "# Title\n\n"
            "| col | val |\n| --- | --- |\n| a | $x$ |\n\n"
            r"Escaped \$5 stays. Inline `$x$` is code. Image ![logo](logo.png)."
            "\n\n"
            "```python\n# not a heading\ns = '$x$ and ![fake](fake.png)'\n```\n"
        )
        translated = (
            "# 标题\n\n"
            "| 列 | 值 |\n| --- | --- |\n| a | $x$ |\n\n"
            r"转义 \$5 保留。行内 `$x$` 是代码。图片 ![logo](logo.png)。"
            "\n\n"
            "```python\n# not a heading\ns = '$x$ and ![fake](fake.png)'\n```\n"
        )
        src_fp = fingerprint(source)
        assert src_fp.headings == 1
        assert src_fp.math_pairs == 1
        assert src_fp.images == 1
        assert compare_structure(0, source, translated).ok

    def test_equal_counts_pass_even_when_text_changed(self):
        source = "# A\n\n## B\n\n$x$\n"
        translated = "# 甲\n\n## 乙\n\n$z$\n"
        assert compare_structure(1, source, translated).ok


class TestStructureCheckIntegration:
    def test_json_wrapped_payload_is_unwrapped_before_check(self):
        source = "# A\n\n## B\n\nbody\n"
        payload = '{"translation": "# 甲\\n\\n## 乙\\n\\n正文"}'
        check = check_result_structure(_result(3, source, payload))
        assert check is not None and check.ok

    def test_validator_reports_loss_once_and_ignores_failures(self, captured_warnings):
        result = _result(7, "# A\n\n## B\n\nbody\n", "# 甲\n\n正文\n")
        reason = validate_result_structure(result)
        assert reason is not None and "chunk 7" in reason
        assert any("chunk 7 structure incomplete" in m for m in captured_warnings)

        # A rejected result is demoted to FAILED by the caller; the checker
        # must not report the same chunk again on export/resume.
        result.status = TaskStatus.FAILED
        assert validate_result_structure(result) is None
        assert structure_losses([result]) == []

    def test_exporter_warns_and_keeps_original_for_broken_chunk(self, tmp_path, captured_warnings):
        source = "# A\n\nA body\n\n## B\n\nB body\n\n## C\n\nC body\n"
        translated = "# 甲\n\n甲正文\n\n## 丙\n\n丙正文\n"
        result = _result(5, source, translated)
        exporter = TranslationExporter(
            chunks=[TextChunk(content=source, chunk_id=5)],
            results=[result],
        )
        output = tmp_path / "out.md"
        exporter.export(str(output), format_type="markdown")

        assert any("chunk 5 structure incomplete" in m for m in captured_warnings)
        assert any("headings 3->2" in m for m in captured_warnings)
        assert 5 in exporter.structure_losses_found
        # The skipped section must not vanish from the shipped file.
        exported = output.read_text(encoding="utf-8")
        assert "## B" in exported
        assert "甲正文" not in exported

    def test_export_text_file_marks_job_partial(self, tmp_path, captured_warnings):
        source = "# A\n\nA body\n\n## B\n\nB body\n\n## C\n\nC body\n"
        translated = "# 甲\n\n甲正文\n\n## 丙\n\n丙正文\n"
        output = tmp_path / "doc_trans.md"
        job = TextTranslationJob(
            file_path="doc.md",
            file_type="markdown",
            chunks=[TextChunk(content=source, chunk_id=0)],
            tasks=[],
            output_path=str(output),
            original_text=source,
        )
        translator = TextFileTranslator(MagicMock(), provider="test", model="test-model")
        job_result = translator.export_text_file(
            job,
            [_result(0, source, translated)],
            preserve_format=True,
            include_original=False,
            force=True,
        )

        assert not job_result.success
        assert job_result.partial
        assert "structural loss" in (job_result.error or "")
        assert any("chunk 0 structure incomplete" in m for m in captured_warnings)
        assert "## B" in output.read_text(encoding="utf-8")

    def test_export_text_file_clean_translation_stays_success(self, tmp_path):
        source = "# A\n\n## B\n\nbody\n"
        translated = "# 甲\n\n## 乙\n\n正文\n"
        output = tmp_path / "doc_trans.md"
        job = TextTranslationJob(
            file_path="doc.md",
            file_type="markdown",
            chunks=[TextChunk(content=source, chunk_id=0)],
            tasks=[],
            output_path=str(output),
            original_text=source,
        )
        translator = TextFileTranslator(MagicMock(), provider="test", model="test-model")
        job_result = translator.export_text_file(
            job,
            [_result(0, source, translated)],
            preserve_format=True,
            include_original=False,
            force=True,
        )
        assert job_result.success
        assert not job_result.partial
        assert job_result.error is None


class TestDefaultChunkBudget:
    def test_builtin_default_is_reduced_to_6000(self):
        """2.28.1: 10000-token chunks made mid-chunk section skips more likely."""
        root = Path(__file__).resolve().parents[2]
        config_path = root / "src" / "ask_llm" / "config" / "default_config.yml"
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert data["translation"]["max_chunk_tokens"] == 6000
