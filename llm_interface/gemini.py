# Copyright 2025 Niels Provos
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

import base64
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from ollama import ListResponse

from . import errors
from .errors import error_response
from .utils import (
    GEMINI,
    PROVIDER_ITEMS,
    clean_api_key,
    get_provider_items,
    image_media_type,
    redact_api_key,
    tag_provider_items,
    warn_temperature_ignored,
)

# Gemini 3 and later reject a tool call without its thought signature. For calls
# that Gemini did not make, the API documents this value to skip the check. The
# SDK base64-encodes signatures, so it is decoded here to arrive as written.
_SKIP_SIGNATURE_CHECK = base64.urlsafe_b64decode("skip_thought_signature_validator")

# What a finish reason other than STOP means; the ones not listed are bad answers
# (malformed or unexpected tool calls, ...) that are worth another try.
_FINISH_ERRORS = {
    "MAX_TOKENS": errors.LENGTH,
    "CONTINUATION": errors.LENGTH,
    "SAFETY": errors.CONTENT_FILTER,
    "RECITATION": errors.CONTENT_FILTER,
    "LANGUAGE": errors.CONTENT_FILTER,
    "BLOCKLIST": errors.CONTENT_FILTER,
    "PROHIBITED_CONTENT": errors.CONTENT_FILTER,
    "SPII": errors.CONTENT_FILTER,
    "MODEL_ARMOR": errors.CONTENT_FILTER,
    "ESCALATION": errors.CONTENT_FILTER,
    "IMAGE_SAFETY": errors.CONTENT_FILTER,
    "IMAGE_PROHIBITED_CONTENT": errors.CONTENT_FILTER,
    "IMAGE_RECITATION": errors.CONTENT_FILTER,
    # the request or the account is at fault, not the answer
    "MISSING_THOUGHT_SIGNATURE": errors.REQUEST,
    "PUP_LIMITED_DISABLED": errors.REQUEST,
}


def _gemini_version(model: str) -> Tuple[int, int]:
    """(major, minor) of a model name. Unversioned Gemini names such as
    "gemini-helium" are current models, so they compare as newer than any version;
    other model families compare as older."""
    name = model.split("/")[-1]
    match = re.match(r"gemini-(\d+)(?:\.(\d+))?", name)
    if match:
        return int(match[1]), int(match[2] or 0)
    return (999, 0) if name.startswith("gemini-") else (0, 0)


def _wrap_refs(node: Any) -> Any:
    """A copy of a JSON schema in which no ``$ref`` has siblings such as a
    description, which Gemini does not allow; it moves into an ``anyOf``."""
    if isinstance(node, list):
        return [_wrap_refs(item) for item in node]
    if not isinstance(node, dict):
        return node
    node = {key: _wrap_refs(value) for key, value in node.items()}
    if isinstance(node.get("$ref"), str) and any(
        not key.startswith("$") for key in node
    ):
        node = {"anyOf": [{"$ref": node.pop("$ref")}], **node}
    return node


def translate_tools_for_gemini(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Translates tools from Ollama format to Gemini format.
    """
    declarations = []
    for tool in tools:
        function = tool["function"]
        declaration = {
            "name": function["name"],
            "description": function.get("description", ""),
        }
        if function.get("parameters"):
            declaration["parameters_json_schema"] = _wrap_refs(function["parameters"])
        declarations.append(declaration)
    return [{"function_declarations": declarations}]


def translate_messages_for_gemini(
    messages: List[Dict[str, Any]],
) -> Tuple[Optional[str], List[types.Content]]:
    """
    Translates messages from Ollama format to (system instruction, contents).

    An assistant turn with tool calls becomes the parts Gemini produced when the
    message has them, otherwise one function call per tool call. The results of a
    turn become a single content, in the order of the calls.
    """
    system_parts: List[str] = []
    contents: List[types.Content] = []
    positions: Dict[str, int] = {}  # of the calls in the last assistant turn, by id
    sent_calls: List[types.FunctionCall] = []  # the same calls as Gemini sees them
    results: List[Dict[str, Any]] = []

    for i, msg in enumerate(messages):
        role = msg["role"]
        if role == "system":
            if msg.get("content"):
                system_parts.append(msg["content"])
        elif role == "tool":
            results.append(msg)
            if i + 1 == len(messages) or messages[i + 1]["role"] != "tool":
                parts = _function_response_parts(results, positions, sent_calls)
                contents.append(types.Content(role="user", parts=parts))
                results = []
        else:
            items = get_provider_items(msg, GEMINI)
            if items:
                # signatures are base64 text here, which only JSON input decodes
                content = types.Content.model_validate_json(
                    json.dumps({"role": "model", "parts": items})
                )
            else:
                content = types.Content(
                    role="user" if role == "user" else "model",
                    parts=_message_parts(msg),
                )
            if content.parts:  # Gemini rejects contents without parts
                contents.append(content)
            if msg.get("tool_calls"):
                calls = [part for part in content.parts if part.function_call]
                if not calls[0].thought_signature:
                    calls[0].thought_signature = _SKIP_SIGNATURE_CHECK
                sent_calls = [part.function_call for part in calls]
                positions = {
                    tool_call["id"]: n
                    for n, tool_call in enumerate(msg["tool_calls"])
                    if tool_call.get("id")
                }

    return "\n\n".join(system_parts) or None, contents


def _message_parts(msg: Dict[str, Any]) -> List[types.Part]:
    """The parts for a message that Gemini did not write: text, images and calls."""
    parts = []
    # a user message is never dropped, so Gemini always has a turn to answer
    text = msg.get("content") or ""
    if text or (msg["role"] == "user" and not msg.get("images")):
        parts.append(types.Part(text=text))
    for image in msg.get("images") or []:
        parts.append(
            types.Part.from_bytes(
                data=Path(image).read_bytes(), mime_type=image_media_type(image)
            )
        )
    for tool_call in msg.get("tool_calls") or []:
        function = tool_call.get("function", tool_call)
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass  # wrapped below; the model sees what it wrote
        if arguments and not isinstance(arguments, dict):
            arguments = {"arguments": arguments}
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=tool_call.get("id") or None,
                    name=function["name"],
                    args=arguments or {},
                )
            )
        )
    return parts


def _function_response_parts(
    results: List[Dict[str, Any]],
    positions: Dict[str, int],
    calls: List[types.FunctionCall],
) -> List[types.Part]:
    """The parts for the results of one assistant turn, in the order of its calls.
    A result without a known id answers the call at its own position."""
    ordered = sorted(
        (
            (positions.get(result.get("tool_call_id"), i), result)
            for i, result in enumerate(results)
        ),
        key=lambda item: item[0],
    )
    parts = []
    for position, result in ordered:
        # an id that LLMInterface got but Gemini did not send is not sent back
        call = calls[position] if position < len(calls) else types.FunctionCall()
        content = "" if result.get("content") is None else str(result["content"])
        parts.append(
            types.Part(
                function_response=types.FunctionResponse(
                    id=call.id,
                    name=call.name or result.get("name"),
                    response={"error" if result.get("is_error") else "output": content},
                )
            )
        )
    return parts


def convert_gemini_models_to_ollama_response(models_data) -> ListResponse:
    """
    Converts Gemini model data to Ollama's ListResponse format.
    """
    ollama_models = []
    for model in models_data:
        # Use current time as modified_at since Gemini doesn't provide this
        modified_at = datetime.now(timezone.utc)

        model_data = {
            "model": model.name,
            "modified_at": modified_at,
            "digest": "unknown",
            "size": 0,
            "details": {
                "parent_model": "",
                "format": "unknown",
                "family": "gemini",
                "families": ["gemini"],
                "parameter_size": "unknown",
                "quantization_level": "unknown",
            },
        }
        ollama_models.append(ListResponse.Model(**model_data))

    return ListResponse(models=ollama_models)


def _api_error(e: genai_errors.APIError, api_key: str) -> Dict[str, Any]:
    # google.rpc.RetryInfo somewhere in the body of the error
    delay = re.search(r'"retryDelay": "([\d.]+)s"', json.dumps(e.details))
    return error_response(
        redact_api_key(f"Gemini API error: {e}", api_key),
        errors.error_type_for_status(e.code),
        retry_after=float(delay[1]) if delay else None,
    )


class GeminiWrapper:
    def __init__(
        self,
        api_key: str,
        max_tokens: int = 4096,
        timeout: float = 600.0,
        effort: Optional[str] = None,
    ):
        self.api_key = clean_api_key(api_key, "Gemini")
        # Without vertexai=False, GOOGLE_GENAI_USE_VERTEXAI in the environment would
        # send the API key to Vertex AI. The SDK does not retry unless told to.
        self.client = genai.Client(
            api_key=self.api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                api_version="v1beta", timeout=int(timeout * 1000)  # milliseconds
            ),
        )
        self.max_tokens = max_tokens
        self.effort = effort
        self._temperature_warned: Set[str] = set()

    def list(self) -> ListResponse:
        """List available models in Ollama format."""
        models = self.client.models.list()
        return convert_gemini_models_to_ollama_response(models)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Conduct a chat conversation using the Gemini API.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            tools: Optional list of tool definitions
            **kwargs: ``model``, ``max_tokens``, ``options`` (temperature),
                ``response_schema`` (Pydantic model), ``tool_choice`` ("none" stops
                the model from calling tools).

        Returns:
            The shared response dict: ``message`` (content, tool_calls,
            provider_items), ``usage``, ``done``; or an ``error`` entry.

        Raises:
            ValueError: For a response_schema together with tools on a model before
                Gemini 3.
        """
        model = kwargs.get("model", "gemini-3.8-flash")
        system_instruction, contents = translate_messages_for_gemini(messages)
        if not contents and system_instruction:
            # Gemini needs something to answer
            contents = [
                types.Content(role="user", parts=[types.Part(text=system_instruction)])
            ]
            system_instruction = None

        config: Dict[str, Any] = {
            "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
            "system_instruction": system_instruction,
        }

        temperature = kwargs.get("options", {}).get("temperature")
        if temperature is not None:
            if _gemini_version(model) < (3, 5):
                config["temperature"] = temperature
            else:
                warn_temperature_ignored(model, self._temperature_warned)

        if self.effort is not None:
            config["thinking_config"] = {"thinking_level": self.effort}

        if tools:
            config["tools"] = translate_tools_for_gemini(tools)
            # LLMInterface runs the tools
            config["automatic_function_calling"] = {"disable": True}
            # the default mode depends on whether there is a schema as well
            if kwargs.get("tool_choice") == "none":
                config["tool_config"] = {"function_calling_config": {"mode": "NONE"}}

        schema = kwargs.get("response_schema")
        if schema is not None:
            if tools and _gemini_version(model) < (3, 0):
                raise ValueError(
                    "Gemini models before Gemini 3 do not support structured output "
                    "with function calling/tools."
                )
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = _wrap_refs(schema.model_json_schema())

        try:
            response = self.client.models.generate_content(
                model=model, contents=contents, config=config
            )
        except genai_errors.APIError as e:
            return _api_error(e, self.api_key)
        except json.JSONDecodeError as e:
            return error_response(f"The response is not JSON: {e}", errors.SERVER)
        # google-genai 2.x uses httpx, 3.x httpx2
        except (httpx.TimeoutException, httpx2.TimeoutException):
            return error_response("Request timed out.", errors.TIMEOUT)
        except (httpx.RequestError, httpx2.RequestError) as e:
            return error_response(f"Connection error: {e}", errors.CONNECTION)

        return self._translate_response(response)

    @staticmethod
    def _translate_response(response: types.GenerateContentResponse) -> Dict[str, Any]:
        metadata = (
            response.usage_metadata or types.GenerateContentResponseUsageMetadata()
        )
        thoughts = metadata.thoughts_token_count or 0
        usage = {
            "prompt_tokens": metadata.prompt_token_count or 0,
            "completion_tokens": (metadata.candidates_token_count or 0) + thoughts,
            "total_tokens": metadata.total_token_count or 0,
            "cached_tokens": metadata.cached_content_token_count or 0,
            "cache_creation_tokens": 0,  # not reported
            "reasoning_tokens": thoughts,
        }

        feedback = response.prompt_feedback
        if feedback and feedback.block_reason:
            return error_response(
                f"The prompt was blocked: {feedback.block_reason.value} "
                f"{feedback.block_reason_message or ''}".rstrip(),
                errors.CONTENT_FILTER,
                usage,
            )
        if not response.candidates:
            return error_response(
                "The response has no answer.", errors.PROVIDER_SPECIFIC, usage
            )

        candidate = response.candidates[0]
        reason = candidate.finish_reason.value if candidate.finish_reason else "STOP"
        if reason != "STOP":
            return error_response(
                f"The answer is incomplete: {reason} "
                f"{candidate.finish_message or ''}".rstrip(),
                _FINISH_ERRORS.get(reason, errors.PROVIDER_SPECIFIC),
                usage,
            )

        parts = response.parts or []
        text = "".join(part.text for part in parts if part.text and not part.thought)
        tool_calls = [
            {
                "id": part.function_call.id or f"call_{uuid.uuid4().hex}",
                "name": part.function_call.name,
                "arguments": json.dumps(part.function_call.args or {}),
            }
            for part in parts
            if part.function_call
        ]
        if not tool_calls and not text.strip():
            return error_response(
                "The answer is empty.", errors.PROVIDER_SPECIFIC, usage
            )

        message: Dict[str, Any] = {"content": text}
        if tool_calls:
            message["tool_calls"] = tool_calls
            # everything the model produced, thought signatures included
            items = [part.model_dump(mode="json", exclude_none=True) for part in parts]
            message[PROVIDER_ITEMS] = tag_provider_items(
                GEMINI,
                [item for item in items if item],
            )
        return {"message": message, "usage": usage, "done": not tool_calls}
