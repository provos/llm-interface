# Copyright 2025 Niels Provos
#
# Licensed under the Apache License, Version 2.0 (the "License");
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests
from ollama import ListResponse

from . import errors
from .errors import error_response, refusal_response
from .schema import get_format_instructions, response_json_schema
from .utils import (
    OPENROUTER,
    PROVIDER_ITEMS,
    clean_api_key,
    get_provider_items,
    image_content,
    mentions_json,
    redact_api_key,
    redact_failure,
    tag_provider_items,
    translate_tool_call,
)

# Base URL for OpenRouter API
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"

# errors can carry a whole response of the provider behind OpenRouter, or a web page
MAX_ERROR_LENGTH = 1000


def translate_tools_for_openrouter(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Translates a conversation into OpenRouter's (OpenAI compatible) messages.
    The input is not modified, and keys the API does not know are left out.
    """
    return [_translate_message(message) for message in messages]


def _translate_message(message: Dict[str, Any]) -> Dict[str, Any]:
    result = {
        key: message[key]
        for key in ("role", "content", "name", "tool_call_id")
        if key in message
    }

    if message.get("images"):
        result["content"] = image_content(message.get("content"), message["images"])

    if message.get("tool_calls"):
        result["tool_calls"] = [translate_tool_call(c) for c in message["tool_calls"]]
        reasoning = get_provider_items(message, OPENROUTER)
        if reasoning:
            # providers verify these, so they go back exactly as received
            result["reasoning_details"] = reasoning

    return result


def _is_claude(model: str) -> bool:
    # "~anthropic/...-latest" are aliases for the newest model of a family
    return model.startswith(("anthropic/", "~anthropic/"))


def _add_system_text(messages: List[Dict[str, Any]], text: str) -> None:
    """Appends to the system message of translated messages, adding one if needed."""
    for message in messages:
        if message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = content + [{"type": "text", "text": text}]
            else:
                message["content"] = f"{content}\n\n{text}" if content else text
            return
    messages.insert(0, {"role": "system", "content": text})


def _as_dict(value: Any) -> Dict[str, Any]:
    """Guards against parts of a response that do not have the documented shape."""
    return value if isinstance(value, dict) else {}


def _error_type_for_code(code: Any) -> str:
    """The error type for an HTTP status, or for the ``code`` of an error that
    arrived in the body of a successful response."""
    try:
        return errors.error_type_for_status(int(code))
    except (TypeError, ValueError):
        return errors.SERVER  # unknown failures on the provider's side


def _describe_error(error: Any) -> str:
    """The provider's own words from an ``error`` entry of a response."""
    if not isinstance(error, dict):
        return str(error or "unknown error")
    text = str(error.get("message") or "unknown error")
    raw = str(_as_dict(error.get("metadata")).get("raw") or "")
    return f"{text} ({raw})" if raw else text


def _provider_error(
    error: Any,
    code: Any,
    message: str,
    usage: Optional[Dict[str, int]] = None,
    retry_after: Optional[float] = None,
) -> Dict[str, Any]:
    """The result for a failure that OpenRouter reports, either with an HTTP
    status or in the body of a successful response."""
    # what OpenRouter says happened is more precise than the status
    kind = _as_dict(_as_dict(error).get("metadata")).get("error_type")
    if kind == "refusal":
        return refusal_response(_describe_error(error), usage)
    if kind == "content_policy_violation":
        return error_response(message, errors.CONTENT_FILTER, usage)
    return error_response(message, _error_type_for_code(code), usage, retry_after)


def _http_error(response: requests.Response) -> Dict[str, Any]:
    try:
        error = response.json()["error"]
        detail = _describe_error(error)
    except (ValueError, KeyError, TypeError):  # e.g. a gateway's HTML page
        error = None
        detail = response.text or response.reason

    return _provider_error(
        error,
        response.status_code,
        f"OpenRouter API error {response.status_code}: {detail}",
        retry_after=errors.parse_retry_after(response.headers),
    )


def _parse_usage(usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    usage = _as_dict(usage)
    prompt = _as_dict(usage.get("prompt_tokens_details"))
    completion = _as_dict(usage.get("completion_tokens_details"))
    return {
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": usage.get("completion_tokens") or 0,
        "total_tokens": usage.get("total_tokens") or 0,
        "cached_tokens": prompt.get("cached_tokens") or 0,
        "cache_creation_tokens": prompt.get("cache_write_tokens") or 0,
        "reasoning_tokens": completion.get("reasoning_tokens") or 0,
    }


def _parse_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """Turns the body of a successful response into the wrapper's result."""
    usage = _parse_usage(data.get("usage"))
    logging.info("OpenRouter usage: %s", usage)

    choices = data.get("choices")
    choice = _as_dict(choices[0] if isinstance(choices, list) and choices else None)
    finish_reason = choice.get("finish_reason")

    # a 200 can still carry a failure of the provider behind OpenRouter
    error = data.get("error") or choice.get("error")
    if error or finish_reason == "error":
        return _provider_error(
            error,
            _as_dict(error).get("code"),
            f"OpenRouter API error: {_describe_error(error)}",
            usage,
        )
    if not choice:
        return error_response(
            "No response choices from OpenRouter", errors.SERVER, usage
        )

    message = _as_dict(choice.get("message"))
    content = message.get("content") or ""
    tool_calls = message.get("tool_calls") or []
    if not (
        isinstance(content, str)
        and isinstance(tool_calls, list)
        and all(
            _as_dict(_as_dict(call).get("function")).get("name") for call in tool_calls
        )
    ):
        return error_response(
            "Malformed response from OpenRouter", errors.SERVER, usage
        )

    if message.get("refusal"):
        return refusal_response(message["refusal"], usage)
    if finish_reason == "length":
        return error_response(
            "Response exceeded the maximum length", errors.LENGTH, usage
        )
    if finish_reason == "content_filter":
        return error_response("Response was filtered", errors.CONTENT_FILTER, usage)

    if not tool_calls and not content.strip():
        return error_response(
            f"Empty response from OpenRouter (finish_reason: {finish_reason})",
            errors.PROVIDER_SPECIFIC,
            usage,
        )

    result: Dict[str, Any] = {"content": content}
    if tool_calls:
        logging.info("Received tool calls from OpenRouter: %s", tool_calls)
        result["tool_calls"] = [
            {
                "id": call.get("id", ""),
                "name": call["function"]["name"],
                # providers send "" for a call without arguments
                "arguments": call["function"].get("arguments") or "{}",
            }
            for call in tool_calls
        ]
        if message.get("reasoning_details"):
            result[PROVIDER_ITEMS] = tag_provider_items(
                OPENROUTER, message["reasoning_details"]
            )
    return {"message": result, "usage": usage, "done": not tool_calls}


def convert_openrouter_models_to_ollama_response(
    openrouter_models_data,
) -> ListResponse:
    """
    Converts OpenRouter models data into Ollama's ListResponse format.

    Args:
        openrouter_models_data: The response from OpenRouter's models endpoint.

    Returns:
        An instance of Ollama's ListResponse.
    """
    ollama_models = []
    for model in openrouter_models_data:
        # Extract model ID, handling both formats OpenRouter might return
        model_id = model.get("id", model.get("name", "unknown"))

        # Use creation timestamp if available, otherwise current time
        if "created" in model and model["created"]:
            # Convert Unix timestamp to datetime
            modified_at = datetime.fromtimestamp(model["created"], timezone.utc)
        else:
            modified_at = datetime.now(timezone.utc)

        # Extract architecture details
        architecture = model.get("architecture", {})

        # Create model details matching the required Pydantic structure
        # Only include the fields defined in ModelDetails
        details = {
            "parent_model": "",  # OpenRouter doesn't provide parent model info
            "format": architecture.get("tokenizer", "unknown"),
            "family": "openrouter",
            "families": ["openrouter"],
            "parameter_size": "unknown",
            "quantization_level": "unknown",
        }

        # Create the model entry
        ollama_model = {
            "model": model_id,
            "modified_at": modified_at,
            "digest": "openrouter-" + model_id,  # Create a unique digest
            "size": 0,
            "details": details,
        }
        ollama_models.append(ListResponse.Model(**ollama_model))

    return ListResponse(models=ollama_models)


class OpenRouterWrapper:
    def __init__(
        self,
        api_key: str,
        max_tokens: int = 16384,
        site_url: str = None,
        site_name: str = None,
        timeout: float = 600.0,
        effort: Optional[str] = None,
    ):
        """
        Initialize an OpenRouterWrapper client.

        Args:
            api_key (str): The OpenRouter API key
            max_tokens (int, optional): Maximum number of tokens for responses. Defaults to 16384.
            site_url (str, optional): Site URL for rankings on openrouter.ai. Defaults to None.
            site_name (str, optional): Site name for rankings on openrouter.ai. Defaults to None.
            timeout (float, optional): Timeout in seconds for API requests. Defaults to 600.0.
            effort (str, optional): Reasoning effort. Defaults to None, the model default.
        """
        self.api_key = clean_api_key(api_key, "OpenRouter")
        self.max_tokens = max_tokens
        self.session = requests.Session()
        self.timeout = timeout
        self.effort = effort
        # (model, has tools, has response format) combinations that no provider
        # serves when a temperature is requested
        self._rejects_temperature: set = set()

        # Set up headers
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # Add optional headers for site identification
        if site_url:
            headers["HTTP-Referer"] = site_url
        if site_name:
            headers["X-OpenRouter-Title"] = site_name

        self.session.headers.update(headers)

    def list(self) -> ListResponse:
        """
        List available models from OpenRouter.

        Returns:
            ListResponse: Ollama-compatible response containing model information.
        """
        try:
            response = self.session.get(
                f"{OPENROUTER_API_BASE}/models", timeout=self.timeout
            )
            response.raise_for_status()

            # OpenRouter's models endpoint returns either a "data" array or an array directly
            data = response.json()
            models_data = data.get("data", data) if isinstance(data, dict) else data

            return convert_openrouter_models_to_ollama_response(models_data)
        except Exception as e:
            logging.error("Error fetching OpenRouter models: %s", e)
            # Return empty list on error
            return ListResponse(models=[])

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Send a chat request to OpenRouter API.

        Args:
            messages (List[Dict[str, Any]]): List of message dictionaries with 'role' and 'content' keys.
            tools (Optional[List[Dict[str, Any]]], optional): List of tools available to the model.
            **kwargs: Additional parameters for the API call: model, max_tokens,
                options (temperature), format, response_schema and tool_choice.

        Returns:
            Dict[str, Any]: The response from OpenRouter API formatted to be compatible with Ollama.
        """
        request = self._build_request(messages, tools, kwargs)
        model = request.get("model")
        # providers differ in what they support together
        features = (model, "tools" in request, "response_format" in request)
        if features in self._rejects_temperature:
            request.pop("temperature", None)

        result, status = self._send(request)

        # With require_parameters, a parameter that no provider of the model
        # supports is a routing error. For current models that is temperature.
        if status == 404 and "temperature" in request:
            del request["temperature"]
            result, _ = self._send(request)
            if "error" not in result and features not in self._rejects_temperature:
                self._rejects_temperature.add(features)
                logging.warning(
                    "%s does not accept a temperature; leaving it out from now on",
                    model,
                )

        return redact_failure(result, self.api_key, MAX_ERROR_LENGTH)

    def _build_request(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "messages": translate_tools_for_openrouter(messages),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            # Only use providers that support all parameters we request
            "provider": {"require_parameters": True},
        }

        claude = _is_claude(kwargs.get("model", ""))
        if "model" in kwargs:
            request["model"] = kwargs["model"]
            if claude:
                # Anthropic only caches prompts when asked to
                request["cache_control"] = {"type": "ephemeral"}

        if tools:
            request["tools"] = tools
            if "tool_choice" in kwargs:
                request["tool_choice"] = kwargs["tool_choice"]
            logging.info(
                "Using tools: %s", [t.get("function", {}).get("name") for t in tools]
            )

        if "temperature" in kwargs.get("options", {}):
            request["temperature"] = kwargs["options"]["temperature"]

        if self.effort:
            request["reasoning"] = {"effort": self.effort}

        if kwargs.get("response_schema"):
            schema, strict = response_json_schema(kwargs["response_schema"])
            if claude and not strict:
                # Claude silently returns {} for open-ended fields of a schema, so
                # describe it instead. The system message must not change between
                # the rounds of a tool conversation, or the prompt cache is lost.
                _add_system_text(
                    request["messages"],
                    get_format_instructions(kwargs["response_schema"]),
                )
            else:
                request["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structured_response",
                        "strict": strict,
                        "schema": schema,
                    },
                }
        elif kwargs.get("format") == "json" and mentions_json(messages):
            request["response_format"] = {"type": "json_object"}

        return request

    def _send(self, request: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[int]]:
        """Returns the result and the HTTP status, None if there was no response."""
        logging.debug("OpenRouter API request: %s", request)
        try:
            # the body is read here too, so this covers failures while reading it
            response = self.session.post(
                f"{OPENROUTER_API_BASE}/chat/completions",
                json=request,
                timeout=self.timeout,
            )
        # a connect timeout is also a ConnectionError, so timeouts come first
        except requests.exceptions.Timeout as e:
            error = error_response(f"OpenRouter request timed out: {e}", errors.TIMEOUT)
            return error, None
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ContentDecodingError,
        ) as e:
            error = error_response(
                f"OpenRouter connection error: {e}", errors.CONNECTION
            )
            return error, None
        except requests.exceptions.RequestException as e:
            error = error_response(f"OpenRouter request failed: {e}", errors.REQUEST)
            return error, None

        status = response.status_code
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            body = redact_api_key(response.text, self.api_key)
            logging.debug("OpenRouter API response %s: %s", status, body[:1000])
        if not response.ok:
            return _http_error(response), status

        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            message = f"OpenRouter sent an undecodable response: {response.text}"
            return error_response(message, errors.SERVER), status
        return _parse_response(data), status
