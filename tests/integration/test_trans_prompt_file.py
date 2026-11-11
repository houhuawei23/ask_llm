"""Integration tests for trans command with prompt files."""

import tempfile
from pathlib import Path

import pytest

from ask_llm.config.unified_config import TranslationConfig
from ask_llm.translation.translator import Translator


class TestTransPromptFileIntegration:
    """Integration tests for prompt file functionality."""

    def test_translation_config_defaults(self):
        """Test TranslationConfig default values."""
        config = TranslationConfig()
        assert config.target_language == "zh"
        assert config.threads == 12
        assert config.max_concurrent_api_calls == 12
        assert config.max_parallel_files == 3
        assert config.retries == 3

    def test_translator_with_prompt_file(self):
        """Test Translator with prompt file."""
        prompt_content = """Translate from {source_lang} to {target_lang}:

{content}"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write(prompt_content)
            temp_path = f.name

        try:
            translator = Translator(
                target_language="zh",
                source_language="en",
                prompt_file=temp_path,
            )

            # Verify prompt is loaded
            assert translator.custom_prompt_template == prompt_content

            # Generate prompt
            prompt = translator.prompt_template_for_batch().replace("{content}", "Hello world")
            assert "Hello world" in prompt
        finally:
            Path(temp_path).unlink()

    def test_prompt_file_priority(self):
        """Test that prompt_file has highest priority."""
        prompt_file_content = "File prompt: {content}"
        custom_template = "Template prompt: {content}"

        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write(prompt_file_content)
            temp_path = f.name

        try:
            translator = Translator(
                target_language="zh",
                source_language="en",
                style="formal",
                custom_prompt_template=custom_template,
                prompt_file=temp_path,
            )

            prompt = translator.prompt_template_for_batch().replace("{content}", "Test")
            # prompt_file should override custom_template
            assert "File prompt" in prompt
            assert "Template prompt" not in prompt
        finally:
            Path(temp_path).unlink()
