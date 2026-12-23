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

"""The tests talk to the real SDK over a fake transport, so they check the JSON
that would go to Google and work with google-genai 2.x (httpx) and 3.x (httpx2)."""

import base64
import copy
import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import patch

import httpx
import httpx2
import pytest
from pydantic import BaseModel, Field

from llm_interface import errors, tool
from llm_interface.gemini import (
    GeminiWrapper,
    convert_gemini_models_to_ollama_response,
)
from llm_interface.llm_interface import LLMInterface
from llm_interface.utils import PROVIDER_ITEMS, tag_provider_items

URL = "https://generativelanguage.googleapis.com/v1beta/models"
PNG = b"\x89PNG\r\n\x1a\n\xfb\xff\xfe"
JPEG = b"\xff\xd8\xff\xe0rest"
USER = {"role": "user", "content": "Hello"}
USER_CONTENT = {"role": "user", "parts": [{"text": "Hello"}]}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "The location"},
                "unit": {"type": "string", "default": None},
            },
            "required": ["location"],
            "additionalProperties": False,
        },
    },
}


class Person(BaseModel):
    name: str
    age: int


def candidate(*parts, finish_reason="STOP", usage=None):
    answer = {
        "content": {"role": "model", "parts": list(parts)},
        "finishReason": finish_reason,
    }
    return {"candidates": [answer], "usageMetadata": usage or {}}


class FakeGemini:
    """Answers the requests of a GeminiWrapper and records them."""

    def __init__(self, api_key="test-key", **kwargs):
        self.wrapper = GeminiWrapper(api_key=api_key, **kwargs)
        api_client = self.wrapper.client._api_client
        # the SDK version decides which of the two libraries it uses
        self.http = (
            httpx if isinstance(api_client._httpx_client, httpx.Client) else httpx2
        )
        api_client._httpx_client = self.http.Client(
            transport=self.http.MockTransport(self._handle)
        )
        self.requests = []
        self.replies = []

    def _handle(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        if isinstance(body, str):
            return self.http.Response(status, text=body)
        return self.http.Response(status, json=body)

    def reply(self, body, status=200):
        self.replies.append((status, body))
        return self

    def answer(self, *parts, finish_reason="STOP", usage=None):
        return self.reply(candidate(*parts, finish_reason=finish_reason, usage=usage))

    def chat(self, messages=None, **kwargs):
        return self.wrapper.chat(messages=messages or [USER], **kwargs)

    def body(self, index=-1):
        return json.loads(self.requests[index].content)

    def interface(self, tmp_path, **kwargs):
        return LLMInterface(
            model_name="gemini-3.8-flash",
            log_dir=str(tmp_path),
            client=self.wrapper,
            support_structured_outputs=True,
            use_cache=False,
            **kwargs,
        )


@pytest.fixture
def gemini():
    return FakeGemini()


def text(value):
    return {"text": value}


def call(name, args=None, id=None, signature=None):
    function_call = {"name": name, "args": args or {}}
    if id:
        function_call["id"] = id
    part = {"functionCall": function_call}
    if signature:
        part["thoughtSignature"] = signature
    return part


def result(name, response, id=None):
    function_response = {"name": name, "response": response}
    if id:
        function_response["id"] = id
    return {"functionResponse": function_response}


# Client


def test_client_ignores_the_vertex_environment(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "some-project")
    gemini = FakeGemini(timeout=30.5).answer(text("Hi"))
    gemini.chat()

    request = gemini.requests[0]
    assert str(request.url) == f"{URL}/gemini-3.8-flash:generateContent"
    assert request.headers["x-goog-api-key"] == "test-key"
    options = gemini.wrapper.client._api_client._http_options
    assert options.timeout == 30500  # milliseconds
    assert set(request.extensions["timeout"].values()) == {30.5}  # seconds


def test_list_reads_every_page(gemini):
    gemini.reply({"models": [{"name": "models/a"}], "nextPageToken": "t"})
    gemini.reply({"models": [{"name": "models/b"}]})
    assert [m.model for m in gemini.wrapper.list().models] == ["models/a", "models/b"]


@patch("llm_interface.gemini.datetime")
def test_convert_gemini_models_to_ollama_response(mock_datetime):
    now = datetime(2025, 4, 19, 12, 0, 0, tzinfo=timezone.utc)
    mock_datetime.now.return_value = now
    response = convert_gemini_models_to_ollama_response(
        [SimpleNamespace(name="models/gemini-3.8-flash")]
    )
    assert response.models[0].model == "models/gemini-3.8-flash"
    assert response.models[0].modified_at == now
    assert response.models[0].details.family == "gemini"


# Requests


def test_plain_chat(gemini):
    gemini.answer(
        text("Hi "),
        {"text": "secret", "thought": True},
        text("there!"),
        usage={
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "thoughtsTokenCount": 7,
            "cachedContentTokenCount": 4,
            "totalTokenCount": 22,
        },
    )
    assert gemini.chat(model="models/gemini-4-carbon", max_tokens=99) == {
        "message": {"content": "Hi there!"},
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 12,
            "total_tokens": 22,
            "cached_tokens": 4,
            "cache_creation_tokens": 0,
            "reasoning_tokens": 7,
        },
        "done": True,
    }
    assert str(gemini.requests[0].url) == f"{URL}/gemini-4-carbon:generateContent"
    assert gemini.body() == {
        "contents": [USER_CONTENT],
        "generationConfig": {"maxOutputTokens": 99},
    }


def test_system_prompts_become_the_system_instruction(gemini):
    gemini.answer(text("Hi"))
    gemini.chat(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "system", "content": ""},
            USER,
            {"role": "assistant", "content": "Hi"},
            {"role": "assistant", "content": ""},
            {"role": "system", "content": "Be kind."},
            USER,
        ]
    )
    body = gemini.body()
    assert body["systemInstruction"]["parts"] == [text("Be concise.\n\nBe kind.")]
    assert body["contents"] == [
        USER_CONTENT,
        {"role": "model", "parts": [text("Hi")]},
        USER_CONTENT,
    ]


def test_system_prompt_alone_is_sent_as_the_question(gemini):
    gemini.answer(text("Hi"))
    gemini.chat([{"role": "system", "content": "Hello"}])
    assert gemini.body()["contents"] == [USER_CONTENT]
    assert "systemInstruction" not in gemini.body()


def test_empty_user_message_is_still_the_last_turn(gemini):
    empty = {"role": "user", "content": ""}
    gemini.answer(text("Hi")).answer(text("Hi"))
    gemini.chat([{"role": "system", "content": "Be kind."}, empty])
    assert gemini.body()["contents"] == [{"role": "user", "parts": [text("")]}]
    assert gemini.body()["systemInstruction"]["parts"] == [text("Be kind.")]

    gemini.chat([USER, {"role": "assistant", "content": "Hi"}, empty])
    assert gemini.body()["contents"][1:] == [
        {"role": "model", "parts": [text("Hi")]},
        {"role": "user", "parts": [text("")]},
    ]


def test_tools_request(gemini):
    gemini.answer(text("Hi")).answer(text("Hi"))
    no_parameters = {"function": {"name": "now", "description": "Get the time"}}
    tools = [WEATHER_TOOL, no_parameters]
    before = copy.deepcopy(tools)

    gemini.chat(tools=tools)
    assert gemini.body() == {
        "contents": [USER_CONTENT],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Get the current weather",
                        "parameters_json_schema": WEATHER_TOOL["function"][
                            "parameters"
                        ],
                    },
                    {"name": "now", "description": "Get the time"},
                ]
            }
        ],
        # no toolConfig: Gemini's default mode depends on the use of a schema
        "generationConfig": {"maxOutputTokens": 4096},
    }

    gemini.chat(tools=tools, tool_choice="none")
    assert gemini.body()["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}
    assert gemini.body()["tools"] == gemini.body(0)["tools"]
    assert tools == before


def test_images(gemini, tmp_path):
    (tmp_path / "a.jpg").write_bytes(PNG)  # the content decides, not the name
    (tmp_path / "b.jpg").write_bytes(JPEG)
    images = [str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")]
    gemini.answer(text("A boat"))
    gemini.chat(
        [
            {"role": "user", "content": "What is this?", "images": images},
            {"role": "assistant", "tool_calls": [{"id": "1", "name": "f"}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"},
        ],
        tools=[WEATHER_TOOL],
    )
    contents = gemini.body()["contents"]
    question, png, jpeg = contents[0]["parts"]
    assert question == text("What is this?")
    for part, media_type, data in ((png, "image/png", PNG), (jpeg, "image/jpeg", JPEG)):
        blob = part["inlineData"]
        # google-genai 2.x and 3.x spell it differently; the API takes both
        assert (blob.get("mimeType") or blob.get("mime_type")) == media_type
        assert base64.urlsafe_b64decode(blob["data"]) == data
    assert contents[1]["parts"][0]["functionCall"]["name"] == "f"
    assert contents[2]["parts"] == [result("f", {"output": "ok"}, id="1")]


@pytest.mark.parametrize(
    "model,sent",
    [
        ("gemini-2.5-flash", True),
        ("models/gemini-2.0-flash-001", True),
        ("gemini-3-pro-preview", True),
        ("gemini-3.1-flash-lite", True),
        ("gemma-3-27b-it", True),
        ("gemini-3.5-flash-lite", False),
        ("models/gemini-3.8-flash", False),
        ("gemini-4-carbon", False),
        ("gemini-10-flash", False),
        ("gemini-helium", False),
        ("models/gemini-flash-latest", False),
    ],
)
def test_temperature(gemini, caplog, model, sent):
    gemini.answer(text("Hi")).answer(text("Hi"))
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            gemini.chat(model=model, options={"temperature": 0.0})
    assert ("temperature" in gemini.body()["generationConfig"]) == sent
    warnings = [r for r in caplog.records if "temperature" in r.getMessage()]
    assert len(warnings) == (0 if sent else 1)


def test_effort_is_the_thinking_level():
    gemini = FakeGemini(effort="medium").answer(text("Hi"))
    gemini.chat()
    assert gemini.body()["generationConfig"]["thinkingConfig"] == {
        "thinking_level": "MEDIUM"
    }


# Structured output


class Node(BaseModel):
    scores: Dict[str, int]
    children: List["Node"] = []
    note: Optional[str] = None


@pytest.mark.parametrize("schema", [Person, Node])
def test_structured_output_sends_the_plain_schema(gemini, schema):
    gemini.answer(text('{"name": "Bob", "age": 30}'))
    response = gemini.chat(response_schema=schema)
    assert response["message"]["content"] == '{"name": "Bob", "age": 30}'
    assert gemini.body()["generationConfig"] == {
        "maxOutputTokens": 4096,
        "responseMimeType": "application/json",
        "responseJsonSchema": schema.model_json_schema(),
    }


class Address(BaseModel):
    city: str


class Customer(BaseModel):
    home: Address = Field(description="where they live")
    work: Address


def test_references_have_no_siblings(gemini):
    gemini.answer(text("{}"))
    function = {"name": "save", "parameters": Customer.model_json_schema()}
    gemini.chat(tools=[{"function": function}], response_schema=Customer)
    expected = Customer.model_json_schema()
    ref = {"$ref": "#/$defs/Address"}
    assert expected["properties"] == {
        "home": {**ref, "description": "where they live"},
        "work": ref,
    }
    expected["properties"]["home"] = {
        "anyOf": [ref],
        "description": "where they live",
    }
    body = gemini.body()
    declaration = body["tools"][0]["functionDeclarations"][0]
    assert body["generationConfig"]["responseJsonSchema"] == expected
    assert declaration["parameters_json_schema"] == expected
    assert function["parameters"] == Customer.model_json_schema()


@pytest.mark.parametrize("model", ["gemini-3-flash-preview", "gemini-helium"])
def test_structured_output_with_tools(gemini, model):
    gemini.answer(text("{}"))
    gemini.chat(model=model, tools=[WEATHER_TOOL], response_schema=Person)
    body = gemini.body()
    assert body["tools"] and "toolConfig" not in body
    assert body["generationConfig"]["responseJsonSchema"] == (
        Person.model_json_schema()
    )


def test_structured_output_with_tools_needs_gemini_3(gemini):
    with pytest.raises(ValueError, match="before Gemini 3"):
        gemini.chat(
            model="models/gemini-2.5-pro", tools=[WEATHER_TOOL], response_schema=Person
        )
    assert not gemini.requests


# Tool calls


def test_parallel_calls_are_replayed_verbatim(gemini):
    model_parts = [
        {"text": "Let me think", "thought": True},
        text("Checking."),
        call("get_weather", {"location": "SF", "unit": None}, "id-1", "-_8="),
        call("get_weather", {"location": "NY"}, "id-2"),
        {"text": "", "thoughtSignature": "AAAA"},
    ]
    gemini.answer(*model_parts)
    response = gemini.chat(tools=[WEATHER_TOOL])
    message = response["message"]
    assert response["done"] is False
    assert message["content"] == "Checking."
    assert message["tool_calls"] == [
        {
            "id": "id-1",
            "name": "get_weather",
            "arguments": '{"location": "SF", "unit": null}',
        },
        {"id": "id-2", "name": "get_weather", "arguments": '{"location": "NY"}'},
    ]

    # the state survives JSON, and the results may come in any order
    messages = [
        USER,
        {"role": "assistant", **json.loads(json.dumps(message))},
        {"role": "tool", "tool_call_id": "id-2", "content": "rain", "is_error": True},
        {"role": "tool", "tool_call_id": "id-1", "content": '{"temp": 1.10}'},
        USER,
    ]
    before = copy.deepcopy(messages)
    gemini.answer(text("Done"))
    gemini.chat(messages, tools=[WEATHER_TOOL])
    assert gemini.body()["contents"] == [
        USER_CONTENT,
        {"role": "model", "parts": model_parts},
        {
            "role": "user",
            "parts": [
                result("get_weather", {"output": '{"temp": 1.10}'}, "id-1"),
                result("get_weather", {"error": "rain"}, "id-2"),
            ],
        },
        USER_CONTENT,
    ]
    assert messages == before


def test_replay_of_unsigned_calls_and_empty_parts(gemini):
    gemini.answer({}, call("a", id="1"), call("b", id="2"))
    message = gemini.chat(tools=[WEATHER_TOOL])["message"]
    gemini.answer(text("Done"))
    gemini.chat([USER, {"role": "assistant", **message}])
    assert gemini.body()["contents"][1]["parts"] == [
        call("a", id="1", signature="skip_thought_signature_validator"),
        call("b", id="2"),
    ]


def test_generated_ids_are_not_sent(gemini):
    gemini.answer(call("a", signature="AAAA"), call("b"))
    message = gemini.chat(tools=[WEATHER_TOOL])["message"]
    ids = [tool_call["id"] for tool_call in message["tool_calls"]]
    assert len(set(ids)) == 2 and all(ids)

    gemini.answer(text("Done"))
    gemini.chat(
        [
            USER,
            {"role": "assistant", **message},
            {"role": "tool", "tool_call_id": ids[1], "content": "B"},
            {"role": "tool", "tool_call_id": ids[0], "content": "A"},
        ]
    )
    assert gemini.body()["contents"][1:] == [
        {"role": "model", "parts": [call("a", signature="AAAA"), call("b")]},
        {
            "role": "user",
            "parts": [result("a", {"output": "A"}), result("b", {"output": "B"})],
        },
    ]


def test_calls_from_elsewhere_skip_the_signature_check(gemini):
    gemini.answer(text("Done"))
    gemini.chat(
        [
            USER,
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {"id": "1", "function": {"name": "a", "arguments": '{"x": 1}'}},
                    {"id": "2", "function": {"name": "b", "arguments": "{broken"}},
                ],
                PROVIDER_ITEMS: tag_provider_items("anthropic", [{"type": "thinking"}]),
            },
            {"role": "tool", "tool_call_id": "1", "content": "A"},
            {"role": "tool", "tool_call_id": "2", "content": None},
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "c", "arguments": {}}},
                    {"function": {"name": "d", "arguments": {}}},
                ],
            },
            {"role": "tool", "name": "c", "content": 3},
            {"role": "tool", "content": "D"},
        ]
    )
    skip = "skip_thought_signature_validator"
    assert gemini.body()["contents"][1:] == [
        {
            "role": "model",
            "parts": [
                text("Checking."),
                call("a", {"x": 1}, "1", signature=skip),
                call("b", {"arguments": "{broken"}, "2"),
            ],
        },
        {
            "role": "user",
            "parts": [
                result("a", {"output": "A"}, "1"),
                result("b", {"output": ""}, "2"),
            ],
        },
        {"role": "model", "parts": [call("c", signature=skip), call("d")]},
        {
            "role": "user",
            "parts": [result("c", {"output": "3"}), result("d", {"output": "D"})],
        },
    ]


def test_tool_loop_over_several_rounds(gemini, tmp_path):
    @tool(name="secret")
    def secret(name: str) -> str:
        """Return the secret of a person."""
        if name == "eve":
            raise RuntimeError("no such person")
        return "forty-one"

    first = [
        call("secret", {"name": "bob"}, "1", "AAAA"),
        call("secret", {"name": "eve"}, "2"),
    ]
    second = [call("secret", {"name": "bob"}, "3", "BBBB")]
    gemini.answer(*first).answer(*second).answer(text('{"name": "Bob", "age": 41}'))
    llm = gemini.interface(tmp_path, max_tool_rounds=2)
    person = llm.generate_pydantic("Who?", Person, system="Be nice.", tools=[secret])

    assert person == Person(name="Bob", age=41)
    contents = gemini.body()["contents"]
    assert contents[1] == {"role": "model", "parts": first}
    assert contents[2]["parts"] == [
        result("secret", {"output": "forty-one"}, "1"),
        result(
            "secret", {"error": "Error: Tool execution failed: no such person"}, "2"
        ),
    ]
    assert contents[3] == {"role": "model", "parts": second}
    assert contents[4]["parts"] == [result("secret", {"output": "forty-one"}, "3")]
    assert "limit" in contents[5]["parts"][0]["text"]
    assert ["toolConfig" in gemini.body(i) for i in range(3)] == [False, False, True]
    assert gemini.body()["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}


# Bad answers


@pytest.mark.parametrize(
    "reason,error_type",
    [
        ("MAX_TOKENS", errors.LENGTH),
        ("CONTINUATION", errors.LENGTH),
        ("SAFETY", errors.CONTENT_FILTER),
        ("RECITATION", errors.CONTENT_FILTER),
        ("PROHIBITED_CONTENT", errors.CONTENT_FILTER),
        ("MODEL_ARMOR", errors.CONTENT_FILTER),
        ("MALFORMED_FUNCTION_CALL", errors.PROVIDER_SPECIFIC),
        ("UNEXPECTED_TOOL_CALL", errors.PROVIDER_SPECIFIC),
        ("OTHER", errors.PROVIDER_SPECIFIC),
        ("MISSING_THOUGHT_SIGNATURE", errors.REQUEST),
        ("PUP_LIMITED_DISABLED", errors.REQUEST),
    ],
)
def test_finish_reasons(gemini, reason, error_type):
    gemini.answer(
        text("part of"),
        call("f"),
        finish_reason=reason,
        usage={"promptTokenCount": 3, "thoughtsTokenCount": 4},
    )
    response = gemini.chat()
    assert response["error_type"] == error_type
    assert reason in response["error"]
    assert response["usage"]["completion_tokens"] == 4
    assert "message" not in response


@pytest.mark.parametrize(
    "body,error_type",
    [
        ({}, errors.PROVIDER_SPECIFIC),
        ({"candidates": []}, errors.PROVIDER_SPECIFIC),
        ({"candidates": [{"finishReason": "STOP"}]}, errors.PROVIDER_SPECIFIC),
        ({"candidates": [{"finishReason": "MAX_TOKENS"}]}, errors.LENGTH),
        (
            {"candidates": [{"content": {"role": "model"}, "finishReason": "STOP"}]},
            errors.PROVIDER_SPECIFIC,
        ),
        (
            {"candidates": [{"content": {"parts": [{"text": "x", "thought": True}]}}]},
            errors.PROVIDER_SPECIFIC,
        ),
        (
            {"candidates": [{"content": {"parts": [{"text": " \n"}]}}]},
            errors.PROVIDER_SPECIFIC,
        ),
        ({"promptFeedback": {"blockReason": "SAFETY"}}, errors.CONTENT_FILTER),
    ],
)
def test_no_answer(gemini, body, error_type):
    response = gemini.reply(body).chat()
    assert response["error_type"] == error_type
    assert response["content"] is None and response["done"] is False
    assert set(response["usage"].values()) == {0}


# Failures


def api_error(code, status, details=(), message="went wrong"):
    return {
        "error": {
            "code": code,
            "message": message,
            "status": status,
            "details": list(details),
        }
    }


def test_billing_error_is_not_a_rate_limit(gemini):
    response = gemini.reply(api_error(402, "RESOURCE_EXHAUSTED"), status=402).chat()
    assert response["error_type"] == errors.REQUEST
    assert "retry_after" not in response


def test_rate_limit_carries_the_retry_delay(gemini):
    details = [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": []},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34.07s"},
    ]
    gemini.reply(api_error(429, "RESOURCE_EXHAUSTED", details), status=429)
    assert gemini.chat()["retry_after"] == 34.07


@pytest.mark.parametrize("status", [200, 502])
def test_a_page_instead_of_json_is_a_server_error(gemini, status):
    response = gemini.reply("<html>Bad gateway</html>", status=status).chat()
    assert response["error_type"] == errors.SERVER


@pytest.mark.parametrize("library", [httpx, httpx2])
def test_transport_errors(gemini, library):
    gemini.replies = [
        library.ReadTimeout("slow"),
        library.ConnectError("refused"),
        library.RemoteProtocolError("disconnected"),
    ]
    types = [gemini.chat()["error_type"] for _ in range(3)]
    assert types == [errors.TIMEOUT, errors.CONNECTION, errors.CONNECTION]


def test_programming_errors_are_not_hidden(gemini):
    with pytest.raises(FileNotFoundError):
        gemini.chat([{**USER, "images": ["/does/not/exist.png"]}])
