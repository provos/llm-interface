import os
import re
from typing import Any, Dict, Literal, Optional

from .anthropic import AnthropicWrapper
from .gemini import GeminiWrapper
from .llm_interface import LLMInterface
from .openai import OpenAIWrapper
from .openai_responses import OpenAIResponsesWrapper
from .openrouter import OpenRouterWrapper
from .remote_ollama import RemoteOllama
from .ssh import SSHConnection


# OpenAI models from before structured outputs; everything newer supports them
_NO_STRUCTURED_OUTPUT = re.compile(
    r"(ft:)?(gpt-3\.5|gpt-4($|[-:])|gpt-4o-2024-05-13|chatgpt-4o|o1-mini|o1-preview)"
)


def supports_structured_output(model_name: str) -> bool:
    """
    Check if an OpenAI model supports structured outputs.

    Args:
        model_name: Name of the OpenAI model

    Returns:
        bool: False for the legacy models that predate structured outputs
    """
    return _NO_STRUCTURED_OUTPUT.match(model_name) is None


def llm_from_config(
    provider: Literal[
        "ollama", "remote_ollama", "openai", "anthropic", "gemini", "openrouter"
    ] = "ollama",
    model_name: str = "llama3",
    max_tokens: int = 16384,
    host: Optional[str] = None,
    hostname: Optional[str] = None,
    username: Optional[str] = None,
    log_dir: str = "logs",
    use_cache: bool = True,
    timeout: float = 600.0,
    json_mode: Optional[bool] = None,
    structured_outputs: Optional[bool] = None,
    thinking: Optional[Dict[str, Any]] = None,
    effort: Optional[str] = None,
    prompt_caching: bool = True,
    max_tool_rounds: int = 5,
    openai_api: Literal["responses", "chat"] = "responses",
) -> LLMInterface:
    """
    Creates and configures a language model interface based on specified provider and parameters.

    This function initializes a LLMInterface instance with the appropriate wrapper/client
    based on the selected provider (ollama, remote_ollama, openai, anthropic, gemini or openrouter).

    Args:
        provider (Literal["ollama", "remote_ollama", "openai", "anthropic", "gemini", "openrouter"]): The LLM provider to use.
            Defaults to "ollama".
        model_name (str): Name of the model to use. Defaults to "llama3".
        max_tokens (int): Maximum number of tokens for model responses, including
            the tokens a model spends on reasoning. Defaults to 16384.
        host (Optional[str]): Host address for local ollama instance. Only used with "ollama" provider.
        hostname (Optional[str]): Remote hostname for SSH connection. Required for "remote_ollama".
        username (Optional[str]): Username for SSH connection. Required for "remote_ollama".
        log_dir (str): Directory for storing logs. Defaults to "logs".
        use_cache (bool): Whether to cache model responses. Defaults to True.
        timeout (float): Timeout in seconds for model requests. Defaults to 600.0.
        json_mode (Optional[bool]): Whether to override JSON mode support. Defaults to None.
        structured_outputs (Optional[bool]): Whether to override structured output support. Defaults to None.
        thinking (Optional[Dict[str, Any]]): Extended thinking configuration forwarded to
            `AnthropicWrapper` (e.g. {"type": "adaptive"}). Only used by the "anthropic" provider.
        effort (Optional[str]): Reasoning effort, passed to the provider unchanged
            (e.g. "low", "medium", "high"); which values exist depends on the model.
            Defaults to None, the model default. Not used by the ollama providers.
        prompt_caching (bool): Whether `AnthropicWrapper` should send top-level `cache_control`.
            Defaults to True. Only used by the "anthropic" provider.
        max_tool_rounds (int): Maximum number of tool-call round-trips forwarded to
            `LLMInterface`. Defaults to 5. Not used by the ollama providers.
        openai_api (Literal["responses", "chat"]): Which OpenAI API the "openai"
            provider talks to. "responses" (the default) supports reasoning
            together with function tools; "chat" is the Chat Completions API.

    Returns:
        LLMInterface: Configured interface for interacting with the specified LLM.

    Raises:
        ValueError: If required API keys are not found in environment variables,
            or if an invalid provider is specified.

    Examples:
        >>> # Create an OpenAI interface
        >>> llm = llm_from_config(provider="openai", model_name="gpt-6-luna")

        >>> # Create a local Ollama interface
        >>> llm = llm_from_config(provider="ollama", model_name="llama2")

        >>> # Create a remote Ollama interface
        >>> llm = llm_from_config(
        ...     provider="remote_ollama",
        ...     hostname="example.com",
        ...     username="user"
        ... )
    """
    llm: LLMInterface

    # what every hosted provider needs
    common: Dict[str, Any] = {
        "model_name": model_name,
        "log_dir": log_dir,
        "use_cache": use_cache,
        "timeout": timeout,
        "max_tool_rounds": max_tool_rounds,
        "effort": effort,
    }

    match provider:
        case "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key is None:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            wrapper_class = (
                OpenAIResponsesWrapper if openai_api == "responses" else OpenAIWrapper
            )
            wrapper = wrapper_class(
                api_key=api_key,
                max_tokens=max_tokens,
                timeout=timeout,
                reasoning_effort=effort,
            )

            support_structured_outputs = supports_structured_output(model_name)
            support_json_mode = model_name not in ["o1-mini", "o1-preview"]
            support_system_prompt = model_name not in ["o1-mini", "o1-preview"]

            llm = LLMInterface(
                client=wrapper,
                support_json_mode=support_json_mode,
                support_structured_outputs=support_structured_outputs,
                support_system_prompt=support_system_prompt,
                **common,
            )
        case "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if api_key is None:
                raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
            wrapper = AnthropicWrapper(
                api_key=api_key,
                max_tokens=max_tokens,
                timeout=timeout,
                prompt_caching=prompt_caching,
                thinking=thinking,
                effort=effort,
            )
            llm = LLMInterface(
                client=wrapper,
                support_json_mode=True,
                support_structured_outputs=True,
                thinking=thinking,
                **common,
            )
        case "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key is None:
                raise ValueError("GEMINI_API_KEY not found in environment variables")
            wrapper = GeminiWrapper(
                api_key=api_key,
                max_tokens=max_tokens,
                timeout=timeout,
                effort=effort,
            )
            llm = LLMInterface(
                client=wrapper,
                support_json_mode=True,
                support_structured_outputs=True,  # Gemini supports structured outputs
                support_system_prompt=True,
                **common,
            )
        case "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY")
            if api_key is None:
                raise ValueError(
                    "OPENROUTER_API_KEY not found in environment variables"
                )

            # Get optional site info from env vars for analytics/rankings
            site_url = os.getenv("OPENROUTER_SITE_URL")
            site_name = os.getenv("OPENROUTER_SITE_NAME")

            wrapper = OpenRouterWrapper(
                api_key=api_key,
                max_tokens=max_tokens,
                site_url=site_url,
                site_name=site_name,
                timeout=timeout,
                effort=effort,
            )

            llm = LLMInterface(
                client=wrapper,
                support_json_mode=True,
                support_structured_outputs=True,
                support_system_prompt=True,
                **common,
            )
        case "ollama" | "remote_ollama":
            # Enable structured outputs for Llama 3+ models
            supports_structured = True
            if provider == "remote_ollama":
                ssh = SSHConnection(
                    hostname=hostname,
                    username=username,
                )
                client = RemoteOllama(ssh_connection=ssh, model_name=model_name)
            else:
                client = None
            requires_thinking = model_name.lower().startswith("deepseek-r")
            llm = LLMInterface(
                model_name=model_name,
                log_dir=log_dir,
                client=client,
                host=host,
                support_json_mode=True,
                support_structured_outputs=supports_structured,
                requires_thinking=requires_thinking,
                use_cache=use_cache,
                timeout=timeout,
            )
        case _:
            raise ValueError(f"Invalid LLM provider in config: {provider}")

    # Override JSON mode and structured output support if specified
    if json_mode is not None:
        llm.support_json_mode = json_mode
    if structured_outputs is not None:
        llm.support_structured_outputs = structured_outputs

    return llm
