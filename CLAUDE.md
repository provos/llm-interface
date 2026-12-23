# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LLM Interface is a Python library that provides a unified API for working with multiple Language Model providers (OpenAI, Anthropic, Google Gemini, Ollama, OpenRouter). It emphasizes structured outputs, caching, and enterprise-level features.

## Key Commands

### Development
```bash
# Install dependencies
poetry install

# Run all tests
poetry run pytest

# Regression tests against a real provider (needs an API key or Ollama)
poetry run pytest tests/regression --run-regression --provider openrouter --model anthropic/claude-sonnet-5.6
# Run a single test
poetry run pytest tests/test_file.py::TestClass::test_method

# Format code (required before commits)
poetry run black .

# Lint code
poetry run flake8

# Build package
poetry build

# Install in development mode
pip install -e .
```

## Architecture

### Core Design Pattern
`LLMInterface` (`llm_interface/llm_interface.py`) is the main entry point; `llm_from_config()` (`llm_config.py`) builds it around a provider wrapper. Wrappers share no base class: `openai_responses.py` (default for OpenAI), `openai.py` (Chat Completions), `anthropic.py`, `gemini.py`, `openrouter.py` (its own HTTP client), `ollama.py` and `remote_ollama.py`.

### Wrapper Contract
- `chat(model=, messages=, tools=, ...)` returns `{"message": {"content", "tool_calls"}, "usage", "done"}`, or `{"refusal": ...}`, or an error dict `{"error", "error_type", "content": None, "done": False, "usage"}` with an optional `retry_after`. Error types are in `errors.py`; API failures are returned, not raised.
- `LLMInterface` does all retrying (SDK retries are off). Failures in `errors.PROVIDER_FAILURES` raise `ProviderError`, other errors `ModelError`.
- Over-length, filtered and empty answers are errors.
- On tool-call turns, a wrapper may put state the provider needs back (thinking, signatures) under `PROVIDER_ITEMS`, tagged with its own name (`utils.py`). It replays only its own tag, verbatim.

### Key Pieces
- **Structured outputs**: Pydantic models. `schema.py` decides whether a provider's strict mode can express a model; content is returned as JSON text and validated by `generate_pydantic`.
- **Tools**: the `@tool` decorator in `llm_tool.py`.
- **Caching**: `diskcache`, in `llm_interface.py`.
- **Testing helpers**: `llm_interface/testing/` (`MockLLM`).

### Testing Strategy
Unit tests need no network. The only markers are `regression` (run with `--run-regression`) and `multimodal` (run with `--multi-modal`), defined in `conftest.py`.

## Important Patterns

1. **Errors**: `ModelError` and `ProviderError` live in `llm_interface.py`. Catch specific SDK exceptions so programming errors surface.

2. **Logging**: Uses Python's logging module. Debug logging includes full request/response details.

3. **Timeouts**: Seconds everywhere in this library; `gemini.py` converts to milliseconds.

4. **Token Tracking**: `TokenUsage` in `token_usage.py`; reasoning tokens are part of completion tokens.

## Pre-commit Hooks

The repository uses pre-commit hooks that automatically format code with Black and check with Flake8. These will run automatically on commit if configured.