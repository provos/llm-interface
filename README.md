# LLM Interface

[![PyPI version](https://badge.fury.io/py/llm-interface.svg)](https://badge.fury.io/py/llm-interface)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python Versions](https://img.shields.io/pypi/pyversions/llm-interface.svg)](https://pypi.org/project/llm-interface/)
[![codecov](https://codecov.io/gh/provos/llm-interface/graph/badge.svg?token=A5HBFRHACO)](https://codecov.io/gh/provos/llm-interface)

A flexible Python interface for working with various Language Model providers: OpenAI, Anthropic, Google Gemini, OpenRouter, and Ollama. This library provides a unified way to interact with different LLM providers while supporting features like structured outputs, tool execution, and response caching.

## Features

- **Multiple Provider Support**
  - OpenAI (GPT models)
  - Anthropic (Claude models)
  - Google Gemini
  - OpenRouter (many providers behind one key)
  - Ollama (local, and remote via SSH)

- **Advanced Capabilities**
  - Structured output parsing with Pydantic models
  - Function/tool calling support
  - Response caching
  - Comprehensive logging
  - JSON mode support
  - System prompt handling

- **Developer-Friendly**
  - Type hints throughout
  - Extensive test coverage
  - Flexible configuration options
  - Error handling and retries

## Installation

Install using pip:

```bash
pip install llm-interface
```

Or using Poetry:

```bash
poetry add llm-interface
```

Requires Python 3.10 or newer. The provider SDKs are installed as dependencies: `openai` 3.x, `anthropic` 2.22 or newer (below 3), and `google-genai` 3.x on Python 3.11+ (2.x on Python 3.10).

## Basic Usage

### Simple Chat Completion

```python
from llm_interface import llm_from_config

# Create an OpenAI interface (needs OPENAI_API_KEY)
llm = llm_from_config(provider="openai", model_name="gpt-6-luna")

# Simple chat
response = llm.chat([
    {"role": "user", "content": "What is the capital of France?"}
])
```

### Other Hosted Providers

The interface is the same for every provider; only the arguments and the API key differ.

```python
# Needs ANTHROPIC_API_KEY
llm = llm_from_config(provider="anthropic", model_name="claude-opus-5-6")

# Needs GEMINI_API_KEY
llm = llm_from_config(provider="gemini", model_name="gemini-3.8-flash")

# Needs OPENROUTER_API_KEY
llm = llm_from_config(provider="openrouter", model_name="anthropic/claude-sonnet-5.6")
```

The OpenAI provider uses the Responses API. Pass `openai_api="chat"` to use Chat Completions.

### Structured Output with Pydantic

```python
from pydantic import BaseModel

class LocationInfo(BaseModel):
    city: str
    country: str
    population: int

location = llm.generate_pydantic(
    prompt_template="Provide information about {city}",
    output_schema=LocationInfo,
    system="You are a helpful geography assistant",
    city="Paris",
)
```

`generate_pydantic` returns a `LocationInfo`, or `None` if the model gave no valid answer. `llm.chat(..., response_schema=LocationInfo)` returns the answer as JSON text instead.

### Tool/Function Calling

```python
from llm_interface.llm_tool import tool

@tool(name="get_weather")
def get_weather(location: str, units: str = "celsius") -> str:
    """Get weather information for a location.

    Args:
        location: City or location name
        units: Temperature units (celsius/fahrenheit)
    """
    # Implementation here
    return f"Weather in {location}"

response = llm.chat(
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
    tools=[get_weather]
)
```

Tools also work together with structured output: pass `tools=[...]` to `generate_pydantic`. With Gemini this needs a Gemini 3 or newer model. After `max_tool_rounds` rounds (default 5) the model is asked for a final answer without further tool calls.

### Ollama

```python
# Local
llm = llm_from_config(provider="ollama", model_name="llama3.2")

# Remote, over SSH
llm = llm_from_config(
    provider="remote_ollama",
    model_name="llama3.2",
    hostname="example.com",
    username="user"
)
```

## Reasoning, Tokens and Temperature

These apply to the hosted providers.

- `effort` sets how much the model reasons (for example `"low"`, `"medium"`, `"high"`). It is passed to the provider unchanged, so the accepted values depend on the model. By default the model decides.
- `max_tokens` (default 16384) limits the whole response, **including reasoning tokens**. A response cut off at the limit is an error, not a partial answer.
- `temperature` (an argument of `chat` and `generate_pydantic`) has no effect on models that no longer accept it. It is never sent to Anthropic or to Gemini 3.5 and newer. For OpenAI and OpenRouter it is dropped after the model rejects it. A warning is logged.

```python
llm = llm_from_config(
    provider="anthropic",
    model_name="claude-opus-5-6",
    effort="high",
    max_tokens=32000,
)
```

## Error Handling

```python
from llm_interface import ModelError, ProviderError

try:
    location = llm.generate_pydantic(
        prompt_template="Provide information about Paris",
        output_schema=LocationInfo,
    )
    if location is None:
        print("The model did not give a valid answer")
except ProviderError as e:
    print(f"Provider failed ({e.error_type}): {e}")
```

- `ProviderError` (hosted providers only): the provider could not be reached or rejected the request (timeout, connection, rate limit, server error, bad key or bad request). Timeouts, connection errors, rate limits and server errors are retried first. Both `chat` and `generate_pydantic` raise it. The ollama providers raise the exceptions of their own client instead, for example `ConnectionError`.
- `ModelError`: `chat` raises it when the model refuses, or its answer is empty, cut off or filtered. `ProviderError` is a subclass, so catch it first.
- `None` from `generate_pydantic`: the model was asked three times and never gave a valid answer (refusals and cut-off answers included).

## Caching

Responses are cached on disk in `.response_cache` in the working directory (`use_cache=False` turns this off). The key covers the model name, messages, tool names and descriptions, temperature, `effort`, `thinking` and the optional `cache_salt`. It does not cover the provider, `max_tokens`, the response schema, or what a tool returns; change `cache_salt` when these should give a new answer. Refusals are cached too. Errors and empty or invalid answers are not.

## Configuration

The library supports various configuration options through the `llm_from_config` function:

```python
llm = llm_from_config(
    provider="openai",          # "openai", "anthropic", "gemini", "openrouter", "ollama" or "remote_ollama"
    model_name="gpt-6-luna",    # Model name
    max_tokens=16384,           # Maximum response tokens, including reasoning
    effort=None,                # Reasoning effort, e.g. "low" or "high"
    timeout=600.0,              # Request timeout in seconds
    max_tool_rounds=5,          # Rounds of tool calls before a final answer is forced
    host=None,                  # Local Ollama host
    hostname=None,              # Remote SSH hostname
    username=None,              # Remote SSH username
    log_dir="logs",             # Directory for logs
    use_cache=True              # Enable response caching
)
```

Anthropic also accepts `thinking` (e.g. `{"type": "adaptive"}`) and `prompt_caching` (on by default).

## Environment Variables

Required environment variables based on provider:

- OpenAI: `OPENAI_API_KEY`
- Anthropic: `ANTHROPIC_API_KEY`
- Google Gemini: `GEMINI_API_KEY`
- OpenRouter: `OPENROUTER_API_KEY` (optionally `OPENROUTER_SITE_URL` and `OPENROUTER_SITE_NAME`)
- Remote Ollama: requires an SSH key to be loaded in SSH agent

A `.env.local` file in the working directory is loaded automatically.

## Development

This project uses Poetry for dependency management:

```bash
# Install dependencies
poetry install

# Run tests
poetry run pytest

# Format code
poetry run black .

# Run linter
poetry run flake8
```

## License

Apache License 2.0 - See LICENSE file for details.