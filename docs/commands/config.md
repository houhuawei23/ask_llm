# config

Manage configuration, display settings, and test API connections.

## Usage

```bash
ask-llm config [ACTION] [OPTIONS]
```

## Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `ACTION` | `show` | Action to perform: `show`, `test`, `init`, `get`, or `set` |
| `KEY_PATH` | | Dotted config key for `get`/`set`, e.g. `providers.deepseek.api_key` |
| `VALUE` | | Value to set (with the `set` action) |

## Options

| Option | Short | Description |
|--------|-------|-------------|
| `--config` | `-c` | Configuration file path |
| `--provider` | `-p` | Provider to test (only with `test` action) |
| `--output` | `-o` | Output path for `init` (default: `~/.config/ask_llm/default_config.yml`) |
| `--debug-config` | | Show configuration provenance: loaded file path and active env-var overrides |
| `--yes` | `-y` | With `init`: overwrite existing files without prompting (script-friendly) |

## Actions

### show

Display the loaded configuration including default provider, available providers, models, and API key status.

```bash
ask-llm config show
```

### test

Test API connectivity for configured providers.

```bash
# Test all providers
ask-llm config test

# Test a specific provider
ask-llm config test -p deepseek
```

### init

Create an example `default_config.yml` **and** a `providers.yml` (mode `0600`) in the target directory.

```bash
# Default location (~/.config/ask_llm/)
ask-llm config init

# Custom location
ask-llm config init -o ./my_config.yml

# Overwrite existing files without prompting (script-friendly)
ask-llm config init --yes
```

### get / set

Read or write a single config value by dotted key:

```bash
# Read a value
ask-llm config get providers.deepseek.api_key

# Write a value
ask-llm config set translation.threads 8
```
