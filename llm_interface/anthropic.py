# Copyright 2024 Niels Provos
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import logging
from typing import Any, Dict, Iterable, List, Optional, Set

import httpx2
from anthropic import (
    Anthropic,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    transform_schema,
)
from ollama import ListResponse

from . import errors
from .errors import error_response, refusal_response
from .schema import get_format_instructions, response_json_schema
from .utils import (
    ANTHROPIC,
    PROVIDER_ITEMS,
    clean_api_key,
    encode_image_to_base64,
    get_provider_items,
    image_media_type,
    redact_api_key,
    tag_provider_items,
    warn_temperature_ignored,
)

# `error.type` decides before the HTTP status does: an error in the middle of a
# stream arrives with status 200
_ERROR_TYPES = {
    "rate_limit_error": errors.RATE_LIMIT,
    "overloaded_error": errors.SERVER,
    "api_error": errors.SERVER,
    "timeout_error": errors.TIMEOUT,
}
# these look like rate limits but do not clear by waiting
_SPEND_LIMITS = ("enforced_spend_limit_reached", "contract_spend_limit_reached")

# Claude 5.5 and earlier reject requests with more strict tools than this
_MAX_STRICT_TOOLS = 20


def translate_tools_for_anthropic(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Translate a list of tools from Ollama/API format to Anthropic format.

    Args:
        tools (List[Tool]): List of tool objects from the Ollama/API.

    Returns:
        List[Dict[str, Any]]: Translated tools ready for Anthropic API consumption.
    """
    anthropic_tools = []
    num_strict = sum(bool(tool["function"].get("strict")) for tool in tools)

    for tool in tools:
        function = tool["function"]
        input_schema = function["parameters"]
        strict = {}
        if function.get("strict") and num_strict <= _MAX_STRICT_TOOLS:
            strict = {"strict": True}
            # closes every object and moves keywords that strict mode rejects
            # into the descriptions
            input_schema = transform_schema(input_schema)
        anthropic_tools.append(
            {
                "name": function["name"],
                "description": function["description"],
                "input_schema": input_schema,
                **strict,
            }
        )

    return anthropic_tools


def translate_messages_for_anthropic(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Translate messages from Ollama/API format to Anthropic format.

    An assistant message carrying N tool_calls becomes ONE assistant message
    whose content is an optional text block (only when the message has
    non-empty content) followed by N `tool_use` blocks. When the message still
    carries the content blocks that Claude answered with (thinking included),
    those are replayed verbatim instead. Consecutive `tool` role
    messages are merged into a single `user` message containing one
    `tool_result` block per call - Anthropic requires every tool_result for a
    turn to be returned together. Plain user/assistant/system-free
    conversations pass through unchanged, so this function is safe to call
    unconditionally.

    Args:
        messages (List[Dict[str, Any]]): List of message dictionaries in Ollama format

    Returns:
        List[Dict[str, Any]]: Translated messages in Anthropic format
    """
    translated_messages: List[Dict[str, Any]] = []
    # Reference to the content list of the most recently appended tool_result
    # group, so consecutive tool messages get merged into one user message.
    current_tool_result_group: Optional[List[Dict[str, Any]]] = None

    for msg in messages:
        if msg["role"] == "user":
            content: Any = msg["content"]
            if msg.get("images"):
                content = [{"type": "text", "text": content}] if content else []
                content.extend(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "data": encode_image_to_base64(image),
                            "media_type": image_media_type(image),
                        },
                    }
                    for image in msg["images"]
                )
            translated_messages.append({"role": "user", "content": content})
            current_tool_result_group = None

        elif msg["role"] == "assistant" and (
            items := get_provider_items(msg, ANTHROPIC)
        ):
            # Claude's own blocks go back exactly as they came: the API rejects
            # edited thinking.
            translated_messages.append({"role": "assistant", "content": items})
            current_tool_result_group = None

        elif msg["role"] == "assistant" and msg.get("tool_calls"):
            # Convert every tool call made in this turn into one tool_use block
            # on a single assistant message.
            content = []
            if msg.get("content"):
                content.append({"type": "text", "text": msg["content"]})

            for tool_call in msg["tool_calls"]:
                function = tool_call["function"]
                tool_input = function["arguments"]
                if isinstance(tool_input, str):
                    try:
                        tool_input = json.loads(tool_input)
                    except json.JSONDecodeError:
                        # keep the transcript replayable: Anthropic needs an
                        # object here, and the tool result already reports the
                        # parse failure to the model
                        logging.warning(
                            "Unparseable tool arguments for %s; sending raw string",
                            function["name"],
                        )
                        tool_input = {"raw_arguments": tool_input}
                content.append(
                    {
                        "type": "tool_use",
                        "id": tool_call["id"],
                        "name": function["name"],
                        "input": tool_input,
                    }
                )

            translated_messages.append({"role": "assistant", "content": content})
            current_tool_result_group = None

        elif msg["role"] == "tool":
            # Convert tool response to Anthropic's tool_result format, merging
            # consecutive tool messages into one user message.
            tool_result: Dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": msg["content"],
            }
            if msg.get("is_error"):
                tool_result["is_error"] = True

            if current_tool_result_group is not None:
                current_tool_result_group.append(tool_result)
            else:
                current_tool_result_group = [tool_result]
                translated_messages.append(
                    {"role": "user", "content": current_tool_result_group}
                )

        elif msg["role"] == "assistant":
            # Assistant messages with plain string content pass through.
            translated_messages.append({"role": "assistant", "content": msg["content"]})
            current_tool_result_group = None
        else:
            raise ValueError(f"Unknown message role: {msg['role']}")

    return translated_messages


def convert_anthropic_models_to_ollama_response(models: Iterable[Any]) -> ListResponse:
    """
    Converts Anthropic models to Ollama format.

    Args:
        models: The `ModelInfo` objects from Anthropic's models API.

    Returns:
        An instance of ollama's ListResponse.
    """
    ollama_models = []
    for model_info in models:
        model = {
            "model": model_info.id,
            "modified_at": model_info.created_at,
            "digest": "unknown",
            "size": 0,
            "details": {
                "parent_model": "",
                "format": "unknown",
                "family": "claude",
                "families": ["claude"],
                "parameter_size": "unknown",
                "quantization_level": "unknown",
                "display_name": model_info.display_name,
            },
        }
        ollama_models.append(ListResponse.Model(**model))

    return ListResponse(models=ollama_models)


def _usage_info(usage: Any) -> Dict[str, int]:
    """Token counts in our format; counts that the API leaves out become 0."""
    prompt_tokens = usage.input_tokens or 0
    completion_tokens = usage.output_tokens or 0
    details = usage.output_tokens_details
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cached_tokens": usage.cache_read_input_tokens or 0,
        "cache_creation_tokens": usage.cache_creation_input_tokens or 0,
        "reasoning_tokens": (details.thinking_tokens or 0) if details else 0,
    }


def _status_error_type(e: APIStatusError) -> str:
    should_retry = e.response.headers.get("x-should-retry")
    if e.error_code in _SPEND_LIMITS or should_retry == "false":
        return errors.REQUEST

    status = e.status_code
    if e.type == "invalid_request_error" and not 400 <= status < 500:
        status = 400  # in the middle of a stream it is 200
    error_type = _ERROR_TYPES.get(e.type) or errors.error_type_for_status(status)
    if error_type == errors.REQUEST and should_retry == "true":
        return errors.SERVER
    return error_type


def _status_error(e: APIStatusError, api_key: str) -> Dict[str, Any]:
    """The error dict for an error that the API reported."""
    return error_response(
        redact_api_key(f"Anthropic API error: {e}", api_key),
        _status_error_type(e),
        retry_after=errors.parse_retry_after(e.response.headers),
    )


class AnthropicWrapper:
    def __init__(
        self,
        api_key: str,
        max_tokens: int = 4096,
        timeout: float = 600.0,
        prompt_caching: bool = True,
        thinking: Optional[Dict[str, Any]] = None,
        effort: Optional[str] = None,
    ):
        """
        Args:
            api_key (str): Anthropic API key.
            max_tokens (int): Default max_tokens for requests. Requests always
                stream, so large values are safe.
            timeout (float): Request timeout in seconds.
            prompt_caching (bool): When True (the default), every request carries
                top-level `cache_control={"type": "ephemeral"}`, which auto-caches
                the last cacheable block - useful for a growing tool-call
                transcript.
            thinking (Optional[Dict[str, Any]]): Thinking configuration, e.g.
                {"type": "adaptive"}. Sent as it is.
            effort (Optional[str]): One of low|medium|high|xhigh|max. Forwarded as
                `output_config.effort`.
        """
        api_key = clean_api_key(api_key, "Anthropic")
        # LLMInterface does the retrying
        self.client = Anthropic(api_key=api_key, timeout=timeout, max_retries=0)
        self.max_tokens = max_tokens
        self.prompt_caching = prompt_caching
        self.thinking = thinking
        self.effort = effort
        self._temperature_warned: Set[str] = set()  # model names

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Conduct a chat conversation using the Anthropic API.

        Args:
            messages (list[Mapping[str, str]]): A list of message dictionaries, each containing 'role' and 'content'.
            tools (Optional[List[Dict[str, Any]]]): Tool definitions in Ollama/OpenAI format.
            **kwargs: Additional arguments, including:
                - model (str): The Anthropic model to use.
                - max_tokens (int): Overrides the instance's max_tokens.
                - options (dict): A "temperature" in it is ignored, because the
                  API no longer accepts one.
                - response_schema (Type[BaseModel]): The answer is JSON text for
                  this model. The API enforces the schema when it can express it;
                  otherwise the system prompt describes it.
                - tool_choice (str | dict): "none" -> {"type": "none"},
                  "auto" -> {"type": "auto"}, or a dict passed through as-is.

        Returns:
            A dictionary containing the Anthropic response formatted to match Ollama's expected output.
        """
        model = kwargs.get("model", "claude-opus-5-6")
        params: Dict[str, Any] = {
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "messages": translate_messages_for_anthropic(
                [msg for msg in messages if msg["role"] != "system"]
            ),
            "model": model,
        }
        system = next(
            (msg["content"] for msg in messages if msg["role"] == "system"), ""
        )

        output_config: Dict[str, Any] = {}
        if self.effort is not None:
            output_config["effort"] = self.effort

        response_schema = kwargs.get("response_schema")
        if response_schema is not None:
            # The strict schema requires every property; Claude may silently
            # skip the others.
            schema, strict = response_json_schema(response_schema)
            if strict:
                output_config["format"] = {
                    "type": "json_schema",
                    "schema": transform_schema(schema),
                }
            else:
                # The API would silently return {} for open-ended fields. The
                # system prompt must not change between the rounds of a
                # conversation, so this is there even while tools are called.
                instructions = get_format_instructions(response_schema)
                system = f"{system}\n\n{instructions}" if system else instructions

        if system and system.strip():  # the API rejects a blank one
            params["system"] = system
        if output_config:
            params["output_config"] = output_config
        if self.thinking is not None:
            params["thinking"] = self.thinking
        if self.prompt_caching:
            # Auto-caches the last cacheable block - what a growing
            # tool-call transcript wants.
            params["cache_control"] = {"type": "ephemeral"}

        temperature = (kwargs.get("options") or {}).get("temperature")
        if temperature is not None:
            warn_temperature_ignored(model, self._temperature_warned)

        if tools:
            params["tools"] = translate_tools_for_anthropic(tools)

        # tool_choice: "none"/"auto" strings map to Anthropic's dict form; a
        # dict is passed through untouched.
        tool_choice = kwargs.get("tool_choice")
        if tool_choice in ("none", "auto"):
            params["tool_choice"] = {"type": tool_choice}
        elif isinstance(tool_choice, dict):
            params["tool_choice"] = tool_choice

        # Every request streams, which avoids the SDK's timeout guard on large
        # `max_tokens` values.
        try:
            with self.client.messages.stream(**params) as stream:
                try:
                    response = stream.get_final_message()
                except ValueError as e:
                    return error_response(
                        f"Anthropic response could not be parsed: {e}",
                        errors.PROVIDER_SPECIFIC,
                    )
                except AssertionError:  # the SDK's check that a message arrived
                    response = None
        except (APITimeoutError, httpx2.TimeoutException) as e:
            return error_response(f"Anthropic API timeout: {e}", errors.TIMEOUT)
        except (APIConnectionError, httpx2.TransportError) as e:
            return error_response(
                f"Anthropic API connection error: {e}", errors.CONNECTION
            )
        except APIStatusError as e:
            return _status_error(e, self.client.api_key)

        if response is None or response.stop_reason is None:
            return error_response(
                "Anthropic API connection error: the stream ended early",
                errors.CONNECTION,
            )
        return self._convert_response(response, response_schema is not None)

    @staticmethod
    def _convert_response(response: Any, structured: bool) -> Dict[str, Any]:
        """Convert a complete message to the format that LLMInterface expects.

        ``stop_reason`` comes first: unless it is one of the good ones, the
        content may be cut short and its tool calls must not run.
        """
        usage = _usage_info(response.usage)
        stop_reason = response.stop_reason

        if stop_reason == "refusal":
            details = response.stop_details
            explanation = details.explanation if details else None
            return refusal_response(explanation or "refused", usage)
        if stop_reason in ("max_tokens", "model_context_window_exceeded"):
            return error_response(
                f"Response exceeded the maximum allowed length ({stop_reason}).",
                errors.LENGTH,
                usage,
            )
        if stop_reason not in ("end_turn", "stop_sequence", "tool_use"):
            return error_response(
                f"Response is not usable ({stop_reason}).",
                errors.PROVIDER_SPECIFIC,
                usage,
            )

        texts = [block.text for block in response.content if block.type == "text"]
        tool_calls = [
            {
                "id": block.id,
                "name": block.name,
                "arguments": block.input,  # Anthropic uses 'input' instead of 'arguments'
            }
            for block in response.content
            if block.type == "tool_use"
        ]
        if stop_reason == "tool_use" and tool_calls:
            # verbatim, except that the API does not take back empty text blocks
            items = [
                block.to_dict()
                for block in response.content
                if block.type != "text" or block.text
            ]
            return {
                "message": {
                    "content": "".join(texts),
                    "tool_calls": tool_calls,
                    PROVIDER_ITEMS: tag_provider_items(ANTHROPIC, items),
                },
                "usage": usage,
                "done": False,
            }

        # structured output is in the last text block
        content = "".join(texts[-1:] if structured else texts)
        if not content.strip():
            return error_response("Response is empty.", errors.PROVIDER_SPECIFIC, usage)
        return {"message": {"content": content}, "usage": usage, "done": True}

    def list(self) -> ListResponse:
        """
        Returns a list of available Anthropic models in Ollama format.
        Uses the Anthropic API to get the current list of models.
        """
        # iterating fetches further pages, if any
        models = self.client.models.list(limit=1000)
        return convert_anthropic_models_to_ollama_response(models)
