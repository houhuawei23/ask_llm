"""Shared Typer option aliases for the paid-command parameters.

Several provider/model/retry/report options are declared verbatim across
ask/trans/batch/paper/chat. Centralizing them here keeps the CLI surface
identical everywhere and makes a flag change a one-line edit. Commands with
localized (Chinese) help text keep their inline declarations instead of
adopting these English aliases.
"""

from typing import Annotated

from typer import Option

ProviderOpt = Annotated[
    str | None,
    Option("--provider", "-a", help="API provider to use"),
]

ModelOpt = Annotated[
    str | None,
    Option("--model", "-m", help="Model name to use"),
]

TempOpt = Annotated[
    float | None,
    Option("--temperature", "-t", help="Sampling temperature (0.0-2.0)", min=0.0, max=2.0),
]

ConfigOpt = Annotated[
    str | None,
    Option("--config", "-c", help="Configuration file path"),
]

SkipKeyOpt = Annotated[
    bool,
    Option("--skip-api-key-check", help="Skip API key presence check (not recommended)"),
]

PricingOpt = Annotated[
    str | None,
    Option(
        "--providers-pricing",
        help="Path to a providers fact-source directory (pricing comes from its model cards). "
        "Default resolution: ASK_LLM_PROVIDERS_DIR, config.yml providers_dir, built-in default",
    ),
]

ReportOpt = Annotated[
    str | None,
    Option("--report", help="Export a structured execution report (JSON) to the given path"),
]

PreflightOpt = Annotated[
    bool,
    Option(
        "--no-preflight",
        help="Skip the pre-run API health check (also general.preflight_check)",
    ),
]

RetriesOpt = Annotated[
    int | None,
    Option(
        "--retries",
        "-r",
        help="Maximum number of retries (from default_config.yml if not set)",
        min=0,
        max=10,
    ),
]
