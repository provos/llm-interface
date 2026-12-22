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
import re
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
)

from ollama import ListResponse
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
)

from . import errors
from .errors import error_response, refusal_response
from .schema import response_json_schema
from .utils import (
    clean_api_key,
    image_content,
    mentions_json,
    redact_api_key,
    translate_tool_call,
)


def translate_tools_for_openai(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Messages in the form the Chat Completions API accepts, without mutating the
    caller's messages or message dicts.

    Only the keys the API knows are sent, dict-valued `function.arguments` of
    assistant tool calls are stringified, and `images` (file paths) on a message
    become content parts.
    """
    translated_messages: List[Dict[str, Any]] = []

    for message in messages:
        role = message.get("role")
        if role == "tool":
            if not message.get("tool_call_id"):
                raise ValueError(
                    "A tool message must carry the tool_call_id it answers; "
                    f"got {message!r}"
                )
            translated_messages.append(
                {
                    "role": "tool",
                    "content": message.get("content", ""),
                    "tool_call_id": message["tool_call_id"],
                }
            )
            continue

        new_message = {"role": role, "content": message.get("content", "")}
        if message.get("name"):
            new_message["name"] = message["name"]
        if message.get("images"):
            new_message["content"] = image_content(
                new_message["content"], message["images"]
            )
        if message.get("tool_calls"):
            new_message["tool_calls"] = [
                translate_tool_call(tool_call) for tool_call in message["tool_calls"]
            ]
        translated_messages.append(new_message)

    return translated_messages


def schema_name(schema: type) -> str:
    """A model's name as the API accepts it, e.g. ``Page_Item_`` for Page[Item]."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", schema.__name__)[:64]


# 429 codes and types that waiting does not fix; so are *_spend_limit_exceeded
_EXHAUSTED = {
    "insufficient_quota",
    "billing_not_active",
    "credit_balance_exhausted",
    "organization_usage_limit_exceeded",
}


def _status_error_type(e: APIStatusError) -> str:
    if e.response.headers.get("x-should-retry") == "false":
        return errors.REQUEST
    if e.status_code == 429 and any(
        value in _EXHAUSTED or str(value).endswith("_spend_limit_exceeded")
        for value in (e.code, e.type)
    ):
        return errors.REQUEST
    return errors.error_type_for_status(e.status_code)


def api_error_response(e: Exception, api_key: str) -> Dict[str, Any]:
    """The error dict for what the SDK raises for an API call: its API errors, or
    a decoding error for a body it could not read."""
    if isinstance(e, APITimeoutError):
        return error_response("The request timed out.", errors.TIMEOUT)
    if isinstance(e, APIConnectionError):
        return error_response(f"Connection error: {e}", errors.CONNECTION)

    message = redact_api_key(f"API error: {e}", api_key)
    if not isinstance(e, APIStatusError):
        # e.g. a response the SDK cannot make sense of
        return error_response(message, errors.SERVER)
    return error_response(
        message,
        _status_error_type(e),
        retry_after=errors.parse_retry_after(e.response.headers),
    )


class Fallback(NamedTuple):
    """A request parameter that some models reject, and what to send instead."""

    warning: str
    rejected: Callable[[BadRequestError, Dict[str, Any]], bool]
    apply: Callable[[Dict[str, Any]], Dict[str, Any]]
    # what the rejection is remembered under; None: does not apply to the request
    key: Callable[[Dict[str, Any]], Optional[Hashable]]


def _model_and_effort(params: Dict[str, Any]) -> Hashable:
    effort = params.get("reasoning_effort") or params.get("reasoning", {}).get("effort")
    return params["model"], effort


def _rejects_temperature(e: BadRequestError, params: Dict[str, Any]) -> bool:
    if "temperature" not in params or e.code in (
        # a value out of range says nothing about the model
        "decimal_above_max_value",
        "decimal_below_min_value",
    ):
        return False
    return e.param == "temperature" or (not e.param and "temperature" in str(e))


DROP_TEMPERATURE = Fallback(
    warning="does not accept this temperature; leaving it out",
    rejected=_rejects_temperature,
    apply=lambda params: {k: v for k, v in params.items() if k != "temperature"},
    key=_model_and_effort,
)

# e.g. "Function tools with reasoning_effort are not supported for gpt-5.6-luna in
# /v1/chat/completions. To use function tools, use /v1/responses or set
# reasoning_effort to 'none'."
NO_EFFORT_WITH_TOOLS = Fallback(
    warning="only accepts function tools with reasoning_effort 'none' on chat "
    "completions",
    rejected=lambda e, params: bool(params.get("tools"))
    and params.get("reasoning_effort") != "none"
    and "reasoning_effort" in str(e)
    and "not supported" in str(e),
    apply=lambda params: {**params, "reasoning_effort": "none"},
    key=lambda params: params["model"] if params.get("tools") else None,
)


# what an SDK call raises when the request fails; the decoding errors are for a
# body that is not what its content type says
REQUEST_FAILURES = (APIError, json.JSONDecodeError, UnicodeDecodeError)


def bad_body_response() -> Dict[str, Any]:
    return error_response("The response body was not an API response.", errors.SERVER)


def create_with_fallbacks(
    create: Callable[..., Any],
    params: Dict[str, Any],
    fallbacks: Sequence[Fallback],
    known: Set[Hashable],
) -> Any:
    """``create(**params)``, adjusting what the model rejects and retrying once per
    fallback. Fallbacks that led to success are remembered in ``known`` and applied
    up front from then on.

    Later fallbacks depend on what earlier ones change (whether a temperature is
    accepted depends on the reasoning effort). So they are matched against a
    rejection first, and one that applies voids what was concluded about those
    after it. If an adjusted request is rejected for a reason no fallback handles,
    the first rejection is raised.
    """
    used: List[Fallback] = []
    first_error: Optional[BadRequestError] = None
    while True:
        attempt = params
        for fallback in fallbacks:
            if fallback in used or (fallback, fallback.key(attempt)) in known:
                attempt = fallback.apply(attempt)
        try:
            response = create(**attempt)
            break
        except BadRequestError as e:
            first_error = first_error or e
            for fallback in reversed(fallbacks):
                if fallback not in used and fallback.rejected(e, attempt):
                    break
            else:
                try:
                    raise first_error
                finally:  # as below
                    first_error = None
            earlier = fallbacks[: fallbacks.index(fallback)]
            used = [f for f in used if f in earlier] + [fallback]

    # its traceback would keep this frame, and so the request, alive until a gc
    first_error = None
    for fallback in used:
        entry = (fallback, fallback.key(attempt))
        if entry not in known:
            known.add(entry)
            logging.warning("%s %s", attempt["model"], fallback.warning)
    return response


def convert_openai_models_to_ollama_response(openai_models_data) -> ListResponse:
    """
    Converts the output of openai.client.list() into ollama's ListResponse format.

    Args:
        openai_models_data: The output of openai.client.list(), which is a SyncPage[Model] object.

    Returns:
        An instance of ollama's ListResponse.
    """
    ollama_models = []
    for openai_model in openai_models_data.data:
        # Convert creation time to datetime with UTC timezone
        modified_at = datetime.fromtimestamp(openai_model.created, tz=timezone.utc)

        # Create model details matching Ollama's format
        details = {
            "parent_model": "",
            "format": "unknown",
            "family": "openai",
            "families": ["openai"],
            "parameter_size": "unknown",
            "quantization_level": "unknown",
        }

        model = {
            "model": openai_model.id,
            "modified_at": modified_at,
            "digest": "unknown",
            "size": 0,
            "details": details,
        }
        ollama_models.append(ListResponse.Model(**model))

    return ListResponse(models=ollama_models)


def usage_counts(usage: Any, prompt: str, completion: str) -> Dict[str, int]:
    """The shared usage dict; the two APIs differ in what they call ``prompt`` and
    ``completion`` tokens. Counts the API does not report are 0."""

    def count(obj: Any, name: str) -> int:
        return getattr(obj, name, None) or 0

    prompt_details = getattr(usage, f"{prompt}_tokens_details", None)
    completion_details = getattr(usage, f"{completion}_tokens_details", None)
    return {
        "prompt_tokens": count(usage, f"{prompt}_tokens"),
        "completion_tokens": count(usage, f"{completion}_tokens"),
        "total_tokens": count(usage, "total_tokens"),
        "cached_tokens": count(prompt_details, "cached_tokens"),
        "cache_creation_tokens": count(prompt_details, "cache_write_tokens"),
        "reasoning_tokens": count(completion_details, "reasoning_tokens"),
    }


def length_response(usage: Dict[str, int]) -> Dict[str, Any]:
    return error_response(
        "Response exceeded the maximum allowed length.", errors.LENGTH, usage
    )


def content_filter_response(usage: Dict[str, int]) -> Dict[str, Any]:
    return error_response(
        "Content was rejected by the content filter.", errors.CONTENT_FILTER, usage
    )


def answer_response(
    content: str,
    tool_calls: List[Dict[str, Any]],
    refusal: Optional[str],
    done: bool,
    usage: Dict[str, int],
) -> Dict[str, Any]:
    """The response for an answer the API reports as complete: tool calls, text,
    a refusal, or (an error) nothing at all."""
    if not tool_calls:
        if refusal:
            return refusal_response(refusal, usage)
        if not content.strip():
            return error_response(
                "The response was empty.", errors.PROVIDER_SPECIFIC, usage
            )
    message: Dict[str, Any] = {"content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"message": message, "usage": usage, "done": done and not tool_calls}


class OpenAIWrapper:
    def __init__(
        self,
        api_key: str,
        max_tokens: int = 4096,
        timeout: float = 600.0,
        reasoning_effort: Optional[str] = None,
    ):
        """
        Args:
            api_key (str): OpenAI API key.
            max_tokens (int): Default ``max_completion_tokens`` for requests.
            timeout (float): Request timeout in seconds.
            reasoning_effort (Optional[str]): Forwarded as ``reasoning_effort`` on
                every request for reasoning models (e.g. "none", "low", "medium",
                "high"). None leaves the model default.
        """
        api_key = clean_api_key(api_key, "OpenAI")
        # LLMInterface does the retrying
        self.client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        # parameters models rejected, see create_with_fallbacks
        self._rejected: Set[Hashable] = set()

    def list(self) -> ListResponse:
        return convert_openai_models_to_ollama_response(self.client.models.list())

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Conduct a chat conversation using the OpenAI API, with optional structured output.

        This method interfaces with the OpenAI API to provide conversational capabilities.
        It supports structured outputs using Pydantic models to ensure responses adhere
        to specific JSON schemas if a `response_schema` is provided.

        Args:
            messages: Conversation in the shared message format (system, user with
                optional ``images`` paths, assistant with optional tool_calls, tool).
            tools: Tools in the ``{"type": "function", "function": {...}}`` shape.
            **kwargs: ``model``, ``max_tokens``, ``options`` (temperature),
                ``response_schema`` (Pydantic model), ``format`` ("json", only
                applied when a message mentions JSON), ``tool_choice``.

        Returns:
            The shared response dict: ``message`` (content, tool_calls), ``usage``,
            ``done``; or ``error``/``refusal`` entries. API failures are returned,
            not raised.
        """
        params: Dict[str, Any] = {
            "model": kwargs.get("model", "gpt-6-luna"),
            "messages": translate_tools_for_openai(messages),
            "max_completion_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if tools:
            # the shared tool format is the OpenAI function format
            params["tools"] = tools
        if "temperature" in kwargs.get("options", {}):
            params["temperature"] = kwargs["options"]["temperature"]
        if kwargs.get("tool_choice") is not None:
            params["tool_choice"] = kwargs["tool_choice"]
        if self.reasoning_effort is not None:
            params["reasoning_effort"] = self.reasoning_effort

        if "response_schema" in kwargs:
            schema, strict = response_json_schema(kwargs["response_schema"])
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name(kwargs["response_schema"]),
                    "schema": schema,
                    "strict": strict,
                },
            }
        elif kwargs.get("format") == "json" and mentions_json(
            messages, ("system", "developer", "user", "assistant")
        ):
            params["response_format"] = {"type": "json_object"}

        logging.debug("API parameters: %s", params)

        try:
            response = create_with_fallbacks(
                self.client.chat.completions.create,
                params,
                (NO_EFFORT_WITH_TOOLS, DROP_TEMPERATURE),
                self._rejected,
            )
        except REQUEST_FAILURES as e:
            return api_error_response(e, self.client.api_key)

        return self._translate_response(response)

    @staticmethod
    def _translate_response(response: Any) -> Dict[str, Any]:
        choices = getattr(response, "choices", None)
        if not isinstance(choices, list) or any(
            getattr(choice, "message", None) is None for choice in choices
        ):
            return bad_body_response()
        usage = usage_counts(response.usage, "prompt", "completion")
        logging.info("Usage details - %s", usage)

        if not response.choices:
            return error_response(
                "The response was empty.", errors.PROVIDER_SPECIFIC, usage
            )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            return length_response(usage)
        if choice.finish_reason == "content_filter":
            return content_filter_response(usage)

        message = choice.message
        tool_calls = [
            {
                "id": tool_call.id,
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            }
            for tool_call in message.tool_calls or []
        ]
        return answer_response(
            message.content or "",
            tool_calls,
            message.refusal,
            choice.finish_reason == "stop",
            usage,
        )
