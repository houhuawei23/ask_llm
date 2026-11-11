"""Typer command `format_cmd` (split from former cli.py)."""

from __future__ import annotations

import os
from typing import Annotated

import typer

from ask_llm.batch.processor import rate_limit_config_from
from ask_llm.cli.common import paid_command_prelude
from ask_llm.cli.errors import cli_errors
from ask_llm.cli.session import preflight_or_exit
from ask_llm.config.loader import LoadResult
from ask_llm.core.constants import MAX_CONCURRENCY
from ask_llm.engine.task_executor import TaskExecutor
from ask_llm.engine.task_models import ModelConfig
from ask_llm.mdformat.chunked_llm_job import FormatEngine
from ask_llm.mdformat.path_discovery import discover_markdown_files
from ask_llm.mdformat.service import (
    FormatOptions,
    FormatService,
    run_format,
)
from ask_llm.translation.path_resolver import OutputTargetError, validate_multi_input_output
from ask_llm.utils.console import console
from ask_llm.utils.engine_facade import create_engine_adapter
from ask_llm.utils.pricing import format_cost_estimate
from ask_llm.utils.rate_limiter import get_global_rate_limiter


def _default_file_workers() -> int:
    """Default parallel file workers for I/O-bound LLM calls."""
    cpu = os.cpu_count() or 4
    return max(1, min(16, cpu * 2))


def _validate_batch_output(output: str | None, file_count: int, inplace: bool) -> None:
    """Structural output guard (shared logic in path_resolver, audit 2.1)."""
    try:
        validate_multi_input_output(output, file_count, inplace=inplace)
    except OutputTargetError as e:
        raise typer.BadParameter(str(e)) from e


def _resolve_format_prompt(
    format_type: str, prompt_file: str | None, load_result: LoadResult
) -> str:
    """Explicit ``--prompt`` wins, else the per-type default from config.

    The per-type defaults are non-optional config fields, so the result is
    always a concrete path string.
    """
    if format_type == "title":
        return prompt_file or load_result.unified_config.format_heading.default_prompt_file
    return prompt_file or load_result.unified_config.format_body.default_prompt_file


def format_cmd(
    files: Annotated[
        list[str],
        typer.Argument(
            help="Markdown 文件、目录或 glob（目录下递归处理所有 .md / .markdown）",
        ),
    ],
    type_: Annotated[
        str,
        typer.Option(
            "--type",
            "-T",
            help="格式化类型: title (标题层级) 或 body (正文排版)",
        ),
    ] = "title",
    output: Annotated[
        str | None,
        typer.Option(
            "--output",
            "-o",
            help="输出文件或目录（默认按配置生成带后缀的新文件）",
        ),
    ] = None,
    config_path: Annotated[
        str | None,
        typer.Option(
            "--config",
            "-c",
            help="配置文件路径",
        ),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-a",
            help="API 服务商",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="模型名称",
        ),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option(
            "--temperature",
            "-t",
            help="采样温度 (0.0–2.0)",
            min=0.0,
            max=2.0,
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="覆盖已存在的输出文件",
        ),
    ] = False,
    inplace: Annotated[
        bool,
        typer.Option(
            "--inplace",
            "-i",
            help="原地覆盖源文件",
        ),
    ] = False,
    heading_batch_size: Annotated[
        int | None,
        typer.Option(
            "--heading-batch-size",
            help="单次 API 调用最多格式化的标题数（默认见配置，过大可能截断）",
        ),
    ] = None,
    heading_concurrency: Annotated[
        int | None,
        typer.Option(
            "--heading-concurrency",
            help="单文件内标题批次的并发 API 数（默认见配置，1 为串行；仅 title 模式生效）",
        ),
    ] = None,
    body_max_chunk_tokens: Annotated[
        int | None,
        typer.Option(
            "--body-max-chunk-tokens",
            help="正文格式化时每块最大 token 数（默认见配置；仅 body 模式生效）",
        ),
    ] = None,
    body_concurrency: Annotated[
        int | None,
        typer.Option(
            "--body-concurrency",
            help="单文件内正文 chunk 的并发 API 数（默认见配置，1 为串行；仅 body 模式生效）",
        ),
    ] = None,
    prompt_file: Annotated[
        str | None,
        typer.Option(
            "--prompt",
            "-p",
            help="提示词模板文件（支持 @ 项目相对路径，如 @prompts/md-heading-format.md）",
        ),
    ] = None,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="目录参数是否递归包含子目录中的 Markdown（默认：递归）",
        ),
    ] = True,
    max_depth: Annotated[
        int | None,
        typer.Option(
            "--max-depth",
            "-d",
            help="目录递归的最大深度（0=仅当前目录，1=当前+一级子目录，默认无限制）",
            min=0,
        ),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers",
            "-j",
            min=1,
            max=MAX_CONCURRENCY,
            help="并行处理文件数（多文件/目录批处理时生效；默认随 CPU 调整）",
        ),
    ] = None,
    retries: Annotated[
        int | None,
        typer.Option(
            "--retries",
            "-r",
            min=0,
            help="每个 chunk/batch 的最大重试次数（默认见配置）",
        ),
    ] = None,
    retry_delay: Annotated[
        float | None,
        typer.Option(
            "--retry-delay",
            help="初始重试延迟秒数（默认见配置）",
            min=0.0,
        ),
    ] = None,
    retry_delay_max: Annotated[
        float | None,
        typer.Option(
            "--retry-delay-max",
            help="最大重试延迟秒数（默认见配置）",
            min=0.0,
        ),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            "-R",
            help="从 checkpoint 文件恢复未完成的格式化",
        ),
    ] = None,
    no_preflight: Annotated[
        bool,
        typer.Option(
            "--no-preflight",
            help="跳过运行前 API 预检(亦可用 general.preflight_check 配置)",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            "-n",
            help="估算 chunk/请求数与 token，不调用 API（E3/2.25）",
        ),
    ] = False,
) -> None:
    """
    使用 LLM 格式化 Markdown 文档。

    支持两种格式化模式：
    - title: 规范化标题层级（默认）
    - body: 优化正文排版

    支持传入文件、glob、**目录**（将并发处理目录内全部 Markdown）。

    示例::

        ask-llm format document.md
        ask-llm format document.md --type title
        ask-llm format document.md --type body
        ask-llm format ./notes_dir
        ask-llm format ./notes_dir -j 8 -o ./formatted_out/
        ask-llm format *.md --no-recursive
        ask-llm format doc.md --inplace
        ask-llm format ./notes_dir --max-depth 1
        ask-llm format doc.md --type body --resume doc.md.body_checkpoint.json
    """
    with cli_errors("format"):
        # M1: validate --type BEFORE any config loading or the API-key gate, so
        # a typo doesn't first walk the user through an interactive key prompt.
        type_lower = type_.lower()
        if type_lower not in ("title", "body"):
            console.print_error(f"不支持的格式化类型: {type_}。请使用 title 或 body。")
            raise typer.Exit(1)

        # Single paid-command preamble: load + resolve + gate. E3/2.25: the
        # zero-network dry-run must not require a key, so the gate is skipped
        # for --dry-run (parity with paper/ask).
        prelude = paid_command_prelude(
            config_path,
            provider=provider,
            model=model,
            temperature=temperature,
            skip_api_key_check=dry_run,
        )
        load_result = prelude.load_result
        config_manager = prelude.config_manager
        final_provider = prelude.provider
        final_model = prelude.model
        pricing_map = prelude.pricing_map
        pricing_source = prelude.pricing_source

        if dry_run:
            from ask_llm.services.dry_run import estimate_format_run

            resolved_paths = discover_markdown_files(
                files, recursive=recursive, max_depth=max_depth
            )
            if not resolved_paths:
                console.print_error("未找到可格式化的 Markdown 文件")
                raise typer.Exit(1)
            fh_config = load_result.unified_config.format_heading
            _prompt_resolved = _resolve_format_prompt(type_lower, prompt_file, load_result)
            if type_lower == "title":
                _batch_size = heading_batch_size or fh_config.batch_size
            else:
                _batch_size = heading_batch_size or 160
            dry_report = estimate_format_run(
                [str(p) for p in resolved_paths],
                final_model,
                final_provider,
                format_type=type_lower,
                max_chunk_tokens=body_max_chunk_tokens
                or load_result.unified_config.format_body.max_chunk_tokens,
                heading_batch_size=_batch_size,
                pricing_map=pricing_map,
            )
            for line in dry_report.render(pricing_source=pricing_source):
                console.print(line)
            raise typer.Exit(0)

        # 便宜的本地校验先行:路径/通配写错时不应先付出预检的网络等待
        # (乃至交互询问),才被告知没有可格式化的文件。
        resolved_paths = discover_markdown_files(files, recursive=recursive, max_depth=max_depth)
        resolved_files: list[str] = [str(p) for p in resolved_paths]

        if not resolved_files:
            console.print_error("未找到可格式化的 Markdown 文件")
            raise typer.Exit(1)

        # 运行前 API 预检(resume 重跑失败 chunk 同样受益)。
        preflight_or_exit(
            config_manager,
            [(final_provider, final_model)],
            command="format",
            skip=no_preflight,
        )

        provider_config = config_manager.get_provider_config()

        llm_provider = create_engine_adapter(provider_config, default_model=final_model)
        # R1: the format path rides the shared execution engine — same limiter
        # acquire, provider lookup, error classification and empty-response
        # guard as batch/trans — instead of a private RequestProcessor pipeline.
        limiter = get_global_rate_limiter(rate_limit_config_from(config_manager))
        model_config = ModelConfig(provider=final_provider, model=final_model)
        engine = FormatEngine(
            executor=TaskExecutor(rate_limiter=limiter),
            provider_cache={model_config.model_key: llm_provider},
            model_config=model_config,
        )
        format_service = FormatService(engine=engine, model=final_model)

        # Handle --resume mode after config and processor are ready
        if resume:
            # E8/2.25: the checkpoint carries the source file; explicit FILES
            # are ignored — say so instead of silently swallowing them.
            if files:
                console.print_warning(
                    f"--resume ignores positional file argument(s): {', '.join(map(str, files))}. "
                    "The source file comes from the checkpoint."
                )
            prompt_resolved = _resolve_format_prompt(type_lower, prompt_file, load_result)
            outcome = format_service.resume_from_checkpoint(
                resume,
                output=output,
                inplace=inplace,
                force=force,
                # M7/2.25: digest against the *current* run's options so a
                # resume under a different model/type/prompt refuses instead
                # of silently retrying failed chunks with new settings.
                current_model=final_model,
                current_prompt_file=prompt_resolved,
                current_max_chunk_tokens=body_max_chunk_tokens,
                current_format_type=type_lower,
            )
            # 2.7: map remaining failures to a non-zero exit code, consistent
            # with the fresh-run policy (any failed file/chunk ⇒ exit 1).
            if not outcome.ok:
                raise typer.Exit(1)
            raise typer.Exit(0)

        _validate_batch_output(output, len(resolved_files), inplace)

        prompt_resolved = _resolve_format_prompt(type_lower, prompt_file, load_result)

        file_workers = workers if workers is not None else _default_file_workers()

        depth_str = f"，最大深度={max_depth}" if max_depth is not None else ""
        console.print_info(
            f"待处理 {len(resolved_files)} 个 Markdown 文件"
            f"（类型={type_lower}，目录递归={recursive}{depth_str}，并行数={file_workers}）"
        )

        run_stats = run_format(
            resolved_files,
            engine=engine,
            options=FormatOptions(
                format_type=type_lower,
                model=final_model,
                prompt_file_resolved=prompt_resolved,
                heading_batch_size=heading_batch_size,
                heading_concurrency=heading_concurrency,
                body_max_chunk_tokens=body_max_chunk_tokens,
                body_concurrency=body_concurrency,
                output=output,
                inplace=inplace,
                force=force,
                retries=retries,
                retry_delay=retry_delay,
                retry_delay_max=retry_delay_max,
            ),
            max_workers=file_workers,
        )
        # H2: the CLI owns the exit code — any failed file means exit 1 so
        # scripts/CI don't see half-failed format runs as green.
        if run_stats.failed_count:
            raise typer.Exit(1)

        # Cost parity with batch/trans/paper: format runs print usage too.
        if run_stats.total_input_tokens or run_stats.total_output_tokens:
            console.print(
                format_cost_estimate(
                    final_provider,
                    final_model,
                    run_stats.total_input_tokens,
                    run_stats.total_output_tokens,
                    prelude.pricing_map,
                    pricing_source=prelude.pricing_source,
                )
            )
