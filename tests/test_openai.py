"""Chat Completions wrapper, driven through the real SDK over a fake transport."""

import base64
import json
from datetime import datetime, timezone
from typing import Generic, TypeVar

import httpx2
import pytest
from pydantic import BaseModel, create_model

from llm_interface import errors
from llm_interface.llm_interface import LLMInterface
from llm_interface.llm_tool import create_tool
from llm_interface.openai import OpenAIWrapper, translate_tools_for_openai

T = TypeVar("T")
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
JPEG = b"\xff\xd8\xff" + b"\x00" * 8
USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 20,
    "total_tokens": 30,
    "prompt_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 4},
    "completion_tokens_details": {"reasoning_tokens": 7},
}
TOOLS = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]
HI = [{"role": "user", "content": "hi"}]


def use_transport(wrapper, handler):
    # a copy keeps the settings of the wrapper's own client
    wrapper.client = wrapper.client.copy(
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
    )
    return wrapper


class FakeAPI:
    """Answers requests from a queue: a dict is a 200 body, a tuple is
    (status, error dict[, headers]), an exception is raised by the transport."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.last_headers = None

    def __call__(self, request):
        self.last_headers = request.headers
        self.requests.append(json.loads(request.content) if request.content else None)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, tuple):
            status, error, *headers = reply
            return httpx2.Response(
                status, json={"error": error}, headers=headers[0] if headers else {}
            )
        return httpx2.Response(200, json=reply)

    def install(self, wrapper):
        return use_transport(wrapper, self)


def completion(content="hello", finish="stop", usage=USAGE, **message):
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, **message},
            }
        ],
        "usage": usage,
    }


def call(call_id, name, arguments="{}"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def chat(*replies, messages=HI, wrapper_args=None, **kwargs):
    api = FakeAPI(*replies)
    wrapper = api.install(OpenAIWrapper(api_key="k", **(wrapper_args or {})))
    return wrapper.chat(messages, **kwargs), api.requests


def test_request_and_response_shape():
    response, requests = chat(
        completion(), max_tokens=50, options={"temperature": 0.5}, tool_choice="none"
    )
    assert requests == [
        {
            "model": "gpt-6-luna",
            "messages": HI,
            "max_completion_tokens": 50,
            "temperature": 0.5,
            "tool_choice": "none",
        }
    ]
    assert response == {
        "message": {"content": "hello"},
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
            "cached_tokens": 3,
            "cache_creation_tokens": 4,
            "reasoning_tokens": 7,
        },
        "done": True,
    }


def test_missing_usage_counts_as_zero():
    response, _ = chat(completion(usage=None))
    assert set(response["usage"].values()) == {0}


@pytest.mark.parametrize(
    "reply, error_type",
    [
        (completion("trunc", finish="length"), errors.LENGTH),
        (completion(None, finish="content_filter"), errors.CONTENT_FILTER),
        (completion(""), errors.PROVIDER_SPECIFIC),
        ({**completion(), "choices": []}, errors.PROVIDER_SPECIFIC),
    ],
)
def test_incomplete_answers_are_errors(reply, error_type):
    response, _ = chat(reply)
    assert response["error_type"] == error_type
    assert response["content"] is None
    assert response["usage"]["total_tokens"] == 30
    assert "refusal" not in response


def test_refusal():
    response, _ = chat(completion(None, refusal="no"))
    assert response["refusal"] == "no"
    assert "error" not in response


@pytest.mark.parametrize(
    "reply, error_type",
    [
        (httpx2.ReadTimeout("slow"), errors.TIMEOUT),
        (httpx2.ConnectError("down"), errors.CONNECTION),
        ((429, {"message": "t"}, {"x-should-retry": "false"}), errors.REQUEST),
        ((503, {"message": "t"}, {"x-should-retry": "false"}), errors.REQUEST),
        ((429, {"message": "b", "type": "billing_not_active"}), errors.REQUEST),
        ((429, {"message": "c", "code": "credit_balance_exhausted"}), errors.REQUEST),
        (
            (429, {"message": "u", "code": "organization_usage_limit_exceeded"}),
            errors.REQUEST,
        ),
        (
            (429, {"message": "s", "code": "project_spend_limit_exceeded"}),
            errors.REQUEST,
        ),
        ((429, {"message": "q", "code": "insufficient_quota"}), errors.REQUEST),
    ],
)
def test_api_errors(reply, error_type):
    response, requests = chat(reply)
    assert response["error_type"] == error_type
    assert response["content"] is None and response["usage"] is None
    assert len(requests) == 1


@pytest.mark.parametrize(
    "headers, expected",
    [
        ({"retry-after": "7"}, 7.0),
        ({"retry-after-ms": "1500", "retry-after": "2"}, 1.5),
        ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),
    ],
)
def test_retry_after(headers, expected):
    response, _ = chat((429, {"message": "slow"}, headers))
    assert response.get("retry_after") == expected


def test_programming_errors_surface():
    with pytest.raises(TypeError):
        chat(completion(), tools=[{"type": object()}])


BAD_BODIES = [
    (b"<html>", "text/html"),
    (b"{bad", "application/json"),
    (b"\xff", "application/json"),
    (b"null", "application/json"),
    (b'{"error": {"message": "x"}}', "application/json"),
]


def raw_reply(wrapper, body, content_type):
    def handler(request):
        headers = {"content-type": content_type}
        return httpx2.Response(200, content=body, headers=headers)

    return use_transport(wrapper, handler)


@pytest.mark.parametrize(
    "body, content_type",
    BAD_BODIES + [(b'{"choices": [{}]}', "application/json")],
)
def test_unreadable_200_body(body, content_type):
    wrapper = raw_reply(OpenAIWrapper(api_key="k"), body, content_type)
    assert wrapper.chat(HI)["error_type"] == errors.SERVER


class Item(BaseModel):
    x: int


class Page(BaseModel, Generic[T]):
    items: list[T]


@pytest.mark.parametrize(
    "model, name",
    [
        (Page[Item], "Page_Item_"),
        (create_model("A" * 70, x=(int, ...)), "A" * 64),
    ],
)
def test_schema_names_are_made_acceptable(model, name):
    _, requests = chat(completion("{}"), response_schema=model)
    assert requests[0]["response_format"]["json_schema"]["name"] == name


class Flat(BaseModel):
    file: str = ""
    relevant: bool


class Open(BaseModel):
    values: dict[str, int]


@pytest.mark.parametrize("model, strict", [(Flat, True), (Open, False)])
def test_structured_output_is_json_text(model, strict):
    response, requests = chat(completion('{"a": 1}'), response_schema=model)
    schema = requests[0]["response_format"]["json_schema"]
    assert schema["strict"] is strict
    assert schema["name"] == model.__name__
    assert response["message"]["content"] == '{"a": 1}'


@pytest.mark.parametrize(
    "messages, expected",
    [
        (HI, None),
        ([{"role": "system", "content": "Answer in Json"}] + HI, "json_object"),
        (HI + [{"role": "tool", "tool_call_id": "c", "content": "json"}], None),
    ],
)
def test_json_mode_only_when_messages_mention_json(messages, expected):
    _, requests = chat(completion(), messages=messages, format="json")
    assert requests[0].get("response_format", {}).get("type") == expected


def test_images_keep_tool_calls_and_tool_messages(tmp_path):
    png, jpg = tmp_path / "a.jpg", tmp_path / "b.png"  # names lie, data decides
    png.write_bytes(PNG)
    jpg.write_bytes(JPEG)
    messages = [
        {"role": "user", "content": "look", "images": [str(png), str(jpg)]},
        {"role": "assistant", "content": "", "tool_calls": [call("c1", "ping")]},
        {"role": "tool", "tool_call_id": "c1", "name": "ping", "content": "pong"},
    ]
    _, requests = chat(completion(), messages=messages)
    user, assistant, tool = requests[0]["messages"]
    assert [p["type"] for p in user["content"]] == ["text", "image_url", "image_url"]
    assert user["content"][1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(PNG).decode()
    )
    assert user["content"][2]["image_url"]["url"].startswith("data:image/jpeg;")
    assert assistant["tool_calls"] == [call("c1", "ping")]
    assert tool == {"role": "tool", "tool_call_id": "c1", "content": "pong"}
    assert messages[0]["content"] == "look"


def test_tool_loop_with_parallel_calls_errors_and_plain_text_results():
    def ping(n: int) -> str:
        """Ping."""
        if n == 2:
            raise RuntimeError("broken")
        return f"pong {n}"

    api = FakeAPI(
        completion(
            None,
            finish="tool_calls",
            tool_calls=[
                call("c1", "ping", '{"n": 1}'),
                call("c2", "ping", '{"n": 2}'),
            ],
        ),
        completion(
            None, finish="tool_calls", tool_calls=[call("c3", "ping", '{"n": 3}')]
        ),
        completion("done"),
    )
    llm = LLMInterface(
        model_name="m",
        client=api.install(OpenAIWrapper(api_key="k")),
        use_cache=False,
    )
    assert llm.chat(HI, tools=[create_tool(ping)], allow_json_mode=False) == "done"

    sent = api.requests[-1]["messages"]
    assert [m["role"] for m in sent] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
    ]
    assert [c["id"] for c in sent[1]["tool_calls"]] == ["c1", "c2"]
    assert sent[2]["content"] == "pong 1"
    assert sent[3]["content"].startswith("Error:")
    assert sent[3].keys() == {"role", "tool_call_id", "content"}
    assert sent[5]["tool_call_id"] == "c3"


def test_foreign_state_and_unknown_keys_are_not_sent():
    messages = [
        {
            "role": "assistant",
            "content": "x",
            "provider_items": {"provider": "anthropic", "items": []},
            "thinking": "secret",
        }
    ]
    assert translate_tools_for_openai(messages) == [
        {"role": "assistant", "content": "x"}
    ]


def test_dict_arguments_are_stringified_without_mutating_the_caller():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call("c1", "f", {"a": 1}), call("c2", "g", {"b": 2})],
        }
    ]
    translated = translate_tools_for_openai(messages)
    assert [c["function"]["arguments"] for c in translated[0]["tool_calls"]] == [
        '{"a": 1}',
        '{"b": 2}',
    ]
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}


def test_tool_message_without_call_id_fails_fast():
    with pytest.raises(ValueError):
        translate_tools_for_openai([{"role": "tool", "content": "x"}])


def test_list_models():
    model = {"id": "gpt-6", "created": 1687882411, "object": "model", "owned_by": "o"}
    api = FakeAPI({"object": "list", "data": [model]})
    listed = api.install(OpenAIWrapper(api_key="k")).list()["models"]
    assert [m["model"] for m in listed] == ["gpt-6"]
    assert listed[0]["modified_at"] == datetime.fromtimestamp(
        1687882411, tz=timezone.utc
    )
    assert listed[0]["details"]["family"] == "openai"


def test_message_name_is_kept_and_blank_answers_are_empty():
    named = [{"role": "user", "content": "hi", "name": "ann"}]
    response, requests = chat(completion(" \n"), messages=named)
    assert requests[0]["messages"] == named
    assert response["error_type"] == errors.PROVIDER_SPECIFIC
