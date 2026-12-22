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
"""OpenAI Responses API wrapper.

The Responses API is where OpenAI's reasoning models expose reasoning together
with function tools (chat completions only allows tools with
``reasoning_effort="none"``). Requests are stateless (``store=False``): the whole
transcript is translated into input items on every round, and the items the
model produced in a tool-calling turn (reasoning, function calls) are replayed
verbatim on the next round so the model keeps its reasoning across tool calls.
"""

import logging
from typing import Any, Dict, Hashable, List, Optional, Set, Tuple

from ollama import ListResponse
from openai import OpenAI

from . import errors
from .errors import error_response
from .openai import (
    DROP_TEMPERATURE,
    Fallback,
    REQUEST_FAILURES,
    answer_response,
    api_error_response,
    bad_body_response,
    content_filter_response,
    convert_openai_models_to_ollama_response,
    create_with_fallbacks,
    length_response,
    schema_name,
    usage_counts,
)
from .schema import response_json_schema
from .utils import (
    OPENAI_RESPONSES,
    PROVIDER_ITEMS,
    clean_api_key,
    get_provider_items,
    image_data_url,
    mentions_json,
    redact_failure,
    tag_provider_items,
    translate_tool_call,
)

# models without reasoning (e.g. gpt-4.1) refuse to be asked for it
DROP_INCLUDE = Fallback(
    warning="has no encrypted reasoning; no longer asking for it",
    rejected=lambda e, params: "include" in params
    and "encrypted content is not supported" in str(e).lower(),
    apply=lambda params: {k: v for k, v in params.items() if k != "include"},
    key=lambda params: params["model"],
)

# `response.error.code` of a failed response; anything else is a bad request
_FAILED_CODES = {
    "server_error": errors.SERVER,
    "vector_store_timeout": errors.SERVER,
    "rate_limit_exceeded": errors.RATE_LIMIT,
}


def translate_tools_for_responses(
    tools: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Chat-completions style tools (``{"type": "function", "function": {...}}``)
    to the flat Responses API shape."""
    translated = []
    for tool in tools or []:
        function = tool.get("function", tool)
        translated.append(
            {
                "type": "function",
                "name": function["name"],
                "description": function.get("description", ""),
                "parameters": function.get(
                    "parameters", {"type": "object", "properties": {}}
                ),
                "strict": bool(function.get("strict", False)),
            }
        )
    return translated


def translate_messages_for_responses(
    messages: List[Dict[str, Any]],
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Ollama/API style messages to (instructions, input items).

    System messages become the ``instructions`` string; an assistant turn with
    tool calls becomes its replayed provider items when it has them, otherwise
    one ``function_call`` item per call; tool messages become
    ``function_call_output`` items.
    """
    instruction_parts: List[str] = []
    items: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            if msg.get("content"):
                instruction_parts.append(msg["content"])
        elif role == "user":
            if msg.get("images"):
                content: List[Dict[str, Any]] = [
                    {"type": "input_text", "text": msg.get("content", "")}
                ]
                content.extend(
                    {"type": "input_image", "image_url": image_data_url(path)}
                    for path in msg["images"]
                )
                items.append({"role": "user", "content": content})
            else:
                items.append({"role": "user", "content": msg.get("content", "")})
        elif role == "assistant" and msg.get("tool_calls"):
            replay = get_provider_items(msg, OPENAI_RESPONSES)
            if replay:
                items.extend(replay)
                continue
            if msg.get("content"):
                items.append({"role": "assistant", "content": msg["content"]})
            for tool_call in msg["tool_calls"]:
                call_id = tool_call.get("id")
                if not call_id:
                    raise ValueError(
                        "An assistant tool call must carry the id its result "
                        f"answers; got {tool_call!r}"
                    )
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        **translate_tool_call(tool_call)["function"],
                    }
                )
        elif role == "tool":
            if not msg.get("tool_call_id"):
                raise ValueError(
                    "A tool message must carry the tool_call_id it answers; "
                    f"got {msg!r}"
                )
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": str(msg.get("content", "")),
                }
            )
        elif role == "assistant":
            items.append({"role": "assistant", "content": msg.get("content", "")})
        else:
            raise ValueError(f"Unsupported message role: {role!r}")

    instructions = "\n\n".join(instruction_parts) or None
    return instructions, items


class OpenAIResponsesWrapper:
    """Client for the OpenAI Responses API with the same ``chat()`` contract as
    the other wrappers."""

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
            max_tokens (int): Default ``max_output_tokens`` for requests.
            timeout (float): Request timeout in seconds.
            reasoning_effort (Optional[str]): ``reasoning.effort`` for every
                request ("none", "low", "medium", "high", ...). None leaves the
                model default.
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
        One request to the Responses API.

        Args:
            messages: Conversation in the shared message format (system, user,
                assistant with optional tool_calls, tool).
            tools: Tools in the ``{"type": "function", "function": {...}}`` shape.
            **kwargs: ``model``, ``max_tokens``, ``options`` (temperature),
                ``response_schema`` (Pydantic model: json_schema output), ``format``
                ("json", only applied when an input message mentions JSON),
                ``tool_choice``.

        Returns:
            The shared response dict: ``message`` (content, tool_calls,
            provider_items), ``usage``, ``done``; or ``error``/``refusal`` entries.
            API failures are returned, not raised.
        """
        instructions, input_items = translate_messages_for_responses(messages)

        params: Dict[str, Any] = {
            "model": kwargs.get("model", "gpt-6-luna"),
            "input": input_items,
            "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
            # stateless: the transcript is replayed in full on every round
            "store": False,
        }
        if instructions:
            params["instructions"] = instructions
        if tools:
            params["tools"] = translate_tools_for_responses(tools)
        if kwargs.get("tool_choice") is not None:
            params["tool_choice"] = kwargs["tool_choice"]
        if "temperature" in kwargs.get("options", {}):
            params["temperature"] = kwargs["options"]["temperature"]
        if self.reasoning_effort is not None:
            params["reasoning"] = {"effort": self.reasoning_effort}
        if self.reasoning_effort != "none":
            # replay needs it; OpenAI's docs disagree on whether it is sent unasked
            params["include"] = ["reasoning.encrypted_content"]
        if "response_schema" in kwargs:
            schema, strict = response_json_schema(kwargs["response_schema"])
            params["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": schema_name(kwargs["response_schema"]),
                    "schema": schema,
                    "strict": strict,
                }
            }
        # unlike chat completions, the instructions do not count
        elif kwargs.get("format") == "json" and mentions_json(
            messages, ("user", "assistant")
        ):
            params["text"] = {"format": {"type": "json_object"}}

        logging.debug("Responses API parameters: %s", params)

        try:
            response = create_with_fallbacks(
                self.client.responses.create,
                params,
                (DROP_INCLUDE, DROP_TEMPERATURE),
                self._rejected,
            )
        except REQUEST_FAILURES as e:
            return api_error_response(e, self.client.api_key)

        return redact_failure(self._translate_response(response), self.client.api_key)

    @staticmethod
    def _translate_response(response: Any) -> Dict[str, Any]:
        output = getattr(response, "output", None)
        if not isinstance(output, list):
            return bad_body_response()
        tool_calls: List[Dict[str, Any]] = []
        texts: List[str] = []
        final_texts: List[str] = []  # of the messages marked as the answer
        refusal: Optional[str] = None
        for item in output:
            if item.type == "function_call":
                tool_calls.append(
                    {"id": item.call_id, "name": item.name, "arguments": item.arguments}
                )
            elif item.type == "message":
                for part in item.content or []:
                    if part.type == "output_text":
                        texts.append(part.text)
                        if item.phase == "final_answer":
                            final_texts.append(part.text)
                    elif part.type == "refusal":
                        refusal = part.refusal

        usage_info = usage_counts(response.usage, "input", "output")

        if response.status == "failed":
            code = getattr(response.error, "code", None)
            return error_response(
                f"Response failed: {getattr(response.error, 'message', code)}",
                _FAILED_CODES.get(code, errors.REQUEST) if code else errors.SERVER,
                usage_info,
            )
        if response.status == "cancelled":
            return error_response(
                "The response was cancelled.", errors.SERVER, usage_info
            )
        if response.status == "incomplete":
            reason = getattr(response.incomplete_details, "reason", None)
            if reason == "max_output_tokens":
                return length_response(usage_info)
            if reason == "content_filter":
                return content_filter_response(usage_info)
            return error_response(
                f"Incomplete response: {reason}", errors.PROVIDER_SPECIFIC, usage_info
            )

        result = answer_response(
            # commentary before the answer is not part of it
            "".join(final_texts or texts),
            tool_calls,
            refusal,
            response.status == "completed",
            usage_info,
        )
        if tool_calls:
            # everything the model emitted this turn (reasoning, calls, text with
            # its phase), replayed verbatim on the next request
            result["message"][PROVIDER_ITEMS] = tag_provider_items(
                OPENAI_RESPONSES,
                [
                    item.model_dump(mode="json", by_alias=True, exclude_none=True)
                    for item in output
                ],
            )
        return result
