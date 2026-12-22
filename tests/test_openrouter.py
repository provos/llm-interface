import base64
import copy
import json
from typing import Dict, List, Optional

import pytest
import requests
from pydantic import BaseModel
from requests.adapters import BaseAdapter
from urllib3.exceptions import ProtocolError, ReadTimeoutError

from llm_interface import errors
from llm_interface.llm_interface import LLMInterface
from llm_interface.llm_tool import tool
from llm_interface.openrouter import (
    MAX_ERROR_LENGTH,
    OpenRouterWrapper,
    convert_openrouter_models_to_ollama_response,
    translate_tools_for_openrouter,
)

URL = "https://openrouter.ai/api/v1/chat/completions"
PNG = b"\x89PNG\r\n\x1a\n-png"
JPEG = b"\xff\xd8\xff-jpeg"
USER = [{"role": "user", "content": "Hello"}]
TOOLS = [{"type": "function", "function": {"name": "get_n", "parameters": {}}}]
DETAILS = [
    {"type": "reasoning.text", "text": "hm", "signature": "s", "index": 0},
    {"type": "reasoning.encrypted", "data": "xyz", "id": "a", "index": 1},
]


class Address(BaseModel):
    city: str
    zip_code: Optional[str] = None


class Person(BaseModel):
    name: str
    addresses: List[Address]


class OpenEnded(BaseModel):
    values: Dict[str, int]


class FakeTransport(BaseAdapter):
    """Answers requests from a queue of replies: (status, body[, headers]) or an
    exception to raise."""

    def __init__(self):
        super().__init__()
        self.replies = []
        self.requests = []

    def send(self, request, **kwargs):
        self.requests.append((request, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        status, body, *headers = reply
        response = requests.Response()
        response.status_code = status
        response.url = request.url
        response.request = request
        response.headers.update(headers[0] if headers else {})
        if isinstance(body, _BrokenBody):
            response.raw = body
        else:
            text = body if isinstance(body, str) else json.dumps(body)
            response._content = text.encode()
            response.encoding = "utf-8"
        return response

    def close(self):
        pass

    def bodies(self):
        return [json.loads(request.body) for request, _ in self.requests]


class _BrokenBody:
    """A raw response whose body cannot be read."""

    def __init__(self, error):
        self.error = error

    def stream(self, *args, **kwargs):
        raise self.error

    def release_conn(self):
        pass


def make_wrapper(*replies, api_key="test-key", **kwargs):
    wrapper = OpenRouterWrapper(api_key=api_key, **kwargs)
    transport = FakeTransport()
    transport.replies.extend(replies)
    wrapper.session.mount("https://", transport)
    return wrapper, transport


def answer(content="hi", finish_reason="stop", usage=None, **message):
    body = {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content, **message},
            }
        ]
    }
    if usage is not None:
        body["usage"] = usage
    return 200, body


def call(call_id, name="get_n", arguments='{"name": "a"}'):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


ROUTING_404 = (404, {"error": {"message": "No endpoints found", "code": 404}})


def test_request_shape_and_defaults():
    wrapper, transport = make_wrapper(
        answer(), site_url="https://example.com", site_name="Example"
    )
    result = wrapper.chat(messages=USER, model="openai/gpt-6-luna")

    assert result["message"] == {"content": "hi"}
    assert result["done"] is True
    request, send_kwargs = transport.requests[0]
    assert request.url == URL
    assert send_kwargs["timeout"] == 600.0
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["X-OpenRouter-Title"] == "Example"
    assert request.headers["HTTP-Referer"] == "https://example.com"
    assert "X-Title" not in request.headers
    assert transport.bodies()[0] == {
        "model": "openai/gpt-6-luna",
        "messages": USER,
        "max_tokens": 16384,
        "provider": {"require_parameters": True},
    }


def test_optional_parameters():
    wrapper, transport = make_wrapper(
        answer(), answer(), effort="low", timeout=7, max_tokens=99
    )
    wrapper.chat(
        messages=USER,
        model="anthropic/claude-sonnet-5.6",
        tools=TOOLS,
        tool_choice="none",
        options={"temperature": 0.0},
    )
    wrapper.chat(messages=USER, model="m", tools=[], tool_choice="none")

    first, second = transport.bodies()
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["reasoning"] == {"effort": "low"}
    assert first["temperature"] == 0.0
    assert first["tools"] == TOOLS
    assert first["tool_choice"] == "none"
    assert first["max_tokens"] == 99
    assert transport.requests[0][1]["timeout"] == 7
    assert not {"tools", "tool_choice", "cache_control", "temperature"} & set(second)


def test_structured_output_with_tools():
    wrapper, transport = make_wrapper(answer("{}"), answer("{}"))
    wrapper.chat(messages=USER, response_schema=Person, tools=TOOLS)
    wrapper.chat(messages=USER, response_schema=OpenEnded)

    strict, loose = [body["response_format"] for body in transport.bodies()]
    assert strict["type"] == "json_schema"
    assert strict["json_schema"]["strict"] is True
    address = strict["json_schema"]["schema"]["$defs"]["Address"]
    assert address["additionalProperties"] is False
    assert address["required"] == ["city", "zip_code"]
    assert transport.bodies()[0]["tools"] == TOOLS
    assert loose["json_schema"]["strict"] is False
    assert loose["json_schema"]["schema"] == OpenEnded.model_json_schema()


def test_json_object_only_when_messages_mention_json():
    wrapper, transport = make_wrapper(answer(), answer(), answer())
    wrapper.chat(messages=USER, format="json")
    wrapper.chat(messages=[{"role": "system", "content": "Use JSON"}], format="json")
    wrapper.chat(
        messages=[{"role": "user", "content": [{"type": "text", "text": "a json"}]}],
        format="json",
    )

    formats = [body.get("response_format") for body in transport.bodies()]
    assert formats == [None, {"type": "json_object"}, {"type": "json_object"}]


def test_images_do_not_mutate_the_caller(tmp_path):
    (tmp_path / "a.jpg").write_bytes(PNG)  # the content decides, not the name
    (tmp_path / "b.png").write_bytes(JPEG)
    paths = [str(tmp_path / "a.jpg"), str(tmp_path / "b.png")]
    messages = [
        {"role": "user", "content": "Compare", "images": paths},
        {"role": "assistant", "content": "", "tool_calls": [call("1", arguments={})]},
        {"role": "tool", "tool_call_id": "1", "name": "get_n", "content": "plain"},
        {"role": "user", "content": "", "images": paths[:1], "unknown": True},
    ]
    original = copy.deepcopy(messages)

    result = translate_tools_for_openrouter(messages)

    assert messages == original
    png = "data:image/png;base64," + base64.b64encode(PNG).decode()
    jpeg = "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
    assert result[0] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare"},
            {"type": "image_url", "image_url": {"url": png}},
            {"type": "image_url", "image_url": {"url": jpeg}},
        ],
    }
    assert result[1]["tool_calls"] == [call("1", arguments="{}")]
    assert result[2] == messages[2]
    assert result[3] == {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": png}}],
    }


def test_provider_state_of_others_is_not_sent():
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("1")],
        "provider_items": {"provider": "anthropic", "items": [{"type": "thinking"}]},
        "thinking": "secret",
    }

    [result] = translate_tools_for_openrouter([message])

    assert set(result) == {"role", "content", "tool_calls"}


@tool(name="get_n")
def get_n(name: str) -> str:
    """Return a number.

    Args:
        name: whose
    """
    if name == "boom":
        raise ValueError("no such person")
    return f"plain text for {name}"


def make_llm(tmp_path, *replies, **kwargs):
    wrapper, transport = make_wrapper(*replies)
    llm = LLMInterface(
        model_name="google/gemini-3.8-flash",
        client=wrapper,
        log_dir=str(tmp_path),
        use_cache=False,
        support_structured_outputs=True,
        retry_delay=0,
        **kwargs,
    )
    return llm, transport


def test_multi_round_tools_replay_reasoning(tmp_path):
    (tmp_path / "a.png").write_bytes(PNG)
    first_calls = [call("1"), call("2", arguments='{"name": "boom"}')]
    llm, transport = make_llm(
        tmp_path,
        answer(
            None, "tool_calls", tool_calls=first_calls, reasoning_details=DETAILS[:1]
        ),
        answer("", "tool_calls", tool_calls=[call("3")], reasoning_details=DETAILS),
        answer("done"),
    )
    messages = [{"role": "user", "content": "go", "images": [str(tmp_path / "a.png")]}]
    original = copy.deepcopy(messages)

    assert llm.chat(messages, tools=[get_n], allow_json_mode=False) == "done"

    assert messages == original
    sent = transport.bodies()[-1]["messages"]
    assert [m["role"] for m in sent] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
    ]
    assert sent[0]["content"][1]["type"] == "image_url"
    assert sent[1]["tool_calls"] == first_calls
    assert sent[1]["reasoning_details"] == DETAILS[:1]
    assert sent[2]["content"] == "plain text for a"
    assert sent[3]["tool_call_id"] == "2"
    assert sent[3]["content"].startswith("Error: ")
    assert "is_error" not in sent[3]
    assert sent[4]["reasoning_details"] == DETAILS


def test_reasoning_is_only_kept_on_tool_turns():
    wrapper, _ = make_wrapper(answer(reasoning_details=DETAILS))
    assert wrapper.chat(messages=USER)["message"] == {"content": "hi"}


def test_call_without_arguments():
    wrapper, _ = make_wrapper(
        answer(None, "tool_calls", tool_calls=[call("1", arguments="")])
    )
    result = wrapper.chat(messages=USER, tools=TOOLS)
    assert result["message"] == {
        "content": "",
        "tool_calls": [{"id": "1", "name": "get_n", "arguments": "{}"}],
    }


def test_usage():
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 50},
        "completion_tokens_details": {"reasoning_tokens": 7},
    }
    wrapper, _ = make_wrapper(
        answer(usage=usage),
        answer(
            usage={
                "prompt_tokens": None,
                "prompt_tokens_details": None,
                "completion_tokens_details": {"reasoning_tokens": None},
            }
        ),
    )
    assert wrapper.chat(messages=USER)["usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cached_tokens": 40,
        "cache_creation_tokens": 50,
        "reasoning_tokens": 7,
    }
    assert set(wrapper.chat(messages=USER)["usage"].values()) == {0}


def test_http_error():
    body = {
        "error": {
            "message": "Provider returned error",
            "code": 429,
            "metadata": {"raw": "quota exhausted"},
        }
    }
    wrapper, _ = make_wrapper((429, body, {"Retry-After": "12"}))

    result = wrapper.chat(messages=USER)

    assert result["error_type"] == errors.RATE_LIMIT
    assert result["error"] == (
        "OpenRouter API error 429: Provider returned error (quota exhausted)"
    )
    assert result["retry_after"] == 12.0
    assert result["usage"] is None
    assert result["content"] is None and result["done"] is False


@pytest.mark.parametrize(
    "body", ["<html>Bad gateway</html>", '["x"]', '{"detail": "x"}']
)
def test_http_error_with_unexpected_body(body):
    wrapper, _ = make_wrapper((502, body, {"Retry-After": "Wed, 21 Oct 2026"}))
    result = wrapper.chat(messages=USER)
    assert result["error_type"] == errors.SERVER
    assert body in result["error"]
    assert "retry_after" not in result


@pytest.mark.parametrize(
    "error,error_type",
    [
        ({"code": 429, "message": "slow down"}, errors.RATE_LIMIT),
        ({"code": "400", "message": "slow down"}, errors.REQUEST),
        ({"code": "server_error", "message": "slow down"}, errors.SERVER),
        ({"message": "slow down"}, errors.SERVER),
    ],
)
@pytest.mark.parametrize("where", ["top", "choice", "choice_with_text"])
def test_errors_inside_a_200(where, error, error_type):
    if where == "top":
        body = {"error": error}
    else:
        message = {"content": "partial" if where == "choice_with_text" else None}
        choice = {"error": error, "finish_reason": "error", "message": message}
        body = {"choices": [choice], "usage": {"prompt_tokens": 3}}
    wrapper, _ = make_wrapper((200, body))

    result = wrapper.chat(messages=USER)

    assert result["error_type"] == error_type
    assert "slow down" in result["error"]
    assert result["usage"]["prompt_tokens"] == (0 if where == "top" else 3)


def test_finish_reason_error_without_details():
    wrapper, _ = make_wrapper(answer("partial", "error"))
    assert wrapper.chat(messages=USER)["error_type"] == errors.SERVER


@pytest.mark.parametrize(
    "reply,error_type",
    [
        (answer("trunc", "length"), errors.LENGTH),
        (answer(None, "length", tool_calls=[call("1")]), errors.LENGTH),
        (answer("", "content_filter"), errors.CONTENT_FILTER),
        (answer(None), errors.PROVIDER_SPECIFIC),
        (answer("  \n"), errors.PROVIDER_SPECIFIC),
        ((200, {"choices": []}), errors.SERVER),
        ((200, "not json"), errors.SERVER),
        ((200, "[]"), errors.SERVER),
        (
            (200, {"choices": [{"message": "text"}], "usage": "none"}),
            errors.PROVIDER_SPECIFIC,
        ),
    ],
)
def test_incomplete_answers(reply, error_type):
    wrapper, _ = make_wrapper(reply)
    result = wrapper.chat(messages=USER)
    assert result["error_type"] == error_type
    assert "refusal" not in result


def test_refusal():
    wrapper, _ = make_wrapper(answer(None, refusal="I will not"))
    result = wrapper.chat(messages=USER)
    assert result["refusal"] == "I will not"
    assert result["content"] is None and result["done"] is False
    assert "error" not in result


@pytest.mark.parametrize(
    "raised,error_type",
    [
        (requests.exceptions.ConnectTimeout("t"), errors.TIMEOUT),
        (requests.exceptions.ReadTimeout("t"), errors.TIMEOUT),
        (requests.exceptions.ConnectionError("c"), errors.CONNECTION),
        (requests.exceptions.InvalidHeader("bad key"), errors.REQUEST),
        ((200, _BrokenBody(ReadTimeoutError(None, URL, "slow"))), errors.CONNECTION),
        ((200, _BrokenBody(ProtocolError("cut off"))), errors.CONNECTION),
    ],
)
def test_transport_errors(raised, error_type):
    wrapper, _ = make_wrapper(raised)
    result = wrapper.chat(messages=USER)
    assert result["error_type"] == error_type
    assert result["usage"] is None


def test_programming_errors_are_not_hidden():
    wrapper, _ = make_wrapper(KeyError("bug"))
    with pytest.raises(KeyError):
        wrapper.chat(messages=USER)


def test_temperature_rejected_once_then_left_out(caplog):
    wrapper, transport = make_wrapper(ROUTING_404, answer(), answer(), answer())
    options = {"temperature": 0.0}

    assert "error" not in wrapper.chat(messages=USER, model="a", options=options)
    wrapper.chat(messages=USER, model="a", options=options)
    wrapper.chat(messages=USER, model="b", options=options)

    sent = ["temperature" in body for body in transport.bodies()]
    assert sent == [True, False, False, True]
    assert caplog.text.count("does not accept a temperature") == 1
    first, retry = transport.bodies()[:2]
    del first["temperature"]
    assert retry == first


def test_rejected_temperature_is_remembered_per_request_features():
    wrapper, transport = make_wrapper(
        ROUTING_404, answer(), answer(), answer("{}"), answer()
    )
    kwargs = {"messages": USER, "model": "a", "options": {"temperature": 0.0}}

    wrapper.chat(**kwargs)
    wrapper.chat(tools=TOOLS, **kwargs)
    wrapper.chat(response_schema=Person, **kwargs)
    wrapper.chat(**kwargs)

    sent = ["temperature" in body for body in transport.bodies()]
    assert sent == [True, False, True, True, False]


def test_400_with_temperature_is_not_retried():
    wrapper, transport = make_wrapper((400, {"error": {"message": "bad"}}))
    result = wrapper.chat(messages=USER, options={"temperature": 0.0})
    assert result["error_type"] == errors.REQUEST
    assert len(transport.requests) == 1


def test_temperature_retry_that_fails_reports_that_error():
    second = (404, {"error": {"message": "blocked by data policy"}})
    wrapper, transport = make_wrapper(ROUTING_404, second, answer())
    options = {"temperature": 0.0}

    result = wrapper.chat(messages=USER, model="a", options=options)
    assert "blocked by data policy" in result["error"]
    assert result["error_type"] == errors.REQUEST

    wrapper.chat(messages=USER, model="a", options=options)
    assert "temperature" in transport.bodies()[-1]


def test_404_without_temperature_is_not_retried():
    wrapper, transport = make_wrapper(ROUTING_404)
    assert wrapper.chat(messages=USER)["error_type"] == errors.REQUEST
    assert len(transport.requests) == 1


def test_list():
    models = {"data": [{"id": "a/b", "created": 1700000000}]}
    wrapper, transport = make_wrapper((200, models), (500, "down"))

    assert [m.model for m in wrapper.list().models] == ["a/b"]
    assert transport.requests[0][0].url == "https://openrouter.ai/api/v1/models"
    assert transport.requests[0][1]["timeout"] == 600.0
    assert wrapper.list().models == []


def test_convert_models():
    [model] = convert_openrouter_models_to_ollama_response(
        [{"name": "x/y", "architecture": {"tokenizer": "GPT"}}]
    ).models
    assert model.model == "x/y"
    assert model.digest == "openrouter-x/y"
    assert model.details.format == "GPT"
    assert model.details.families == ["openrouter"]


@pytest.mark.parametrize(
    "model",
    ["anthropic/claude-haiku-5.5", "~anthropic/claude-sonnet-latest"],
)
def test_claude_gets_open_ended_schemas_in_the_system_message(model):
    wrapper, transport = make_wrapper(answer("{}"), answer("{}"), answer("{}"))
    messages = [{"role": "system", "content": "Be brief."}, *USER]
    original = copy.deepcopy(messages)

    wrapper.chat(messages=messages, model=model, response_schema=OpenEnded)
    wrapper.chat(messages=messages, model=model, response_schema=OpenEnded)
    wrapper.chat(messages=USER, model=model, response_schema=OpenEnded)

    assert messages == original
    first, second, without_system = transport.bodies()
    instructions = LLMInterface.get_format_instructions(OpenEnded)
    system = {"role": "system", "content": f"Be brief.\n\n{instructions}"}
    assert first["messages"] == [system, *USER]
    assert second["messages"][0] == system
    assert without_system["messages"] == [
        {"role": "system", "content": instructions},
        *USER,
    ]
    assert "response_format" not in first
    assert first["cache_control"] == {"type": "ephemeral"}


def test_claude_keeps_strict_schemas_and_others_loose_ones():
    wrapper, transport = make_wrapper(answer("{}"), answer("{}"))
    wrapper.chat(
        messages=USER, model="anthropic/claude-sonnet-5.6", response_schema=Person
    )
    wrapper.chat(messages=USER, model="openai/gpt-6-luna", response_schema=OpenEnded)

    for body in transport.bodies():
        assert body["response_format"]["type"] == "json_schema"
        assert body["messages"] == USER


@pytest.mark.parametrize("status", [200, 403])
@pytest.mark.parametrize("kind", ["refusal", "content_policy_violation"])
def test_error_type_beats_status(status, kind):
    error = {"code": 403, "message": "no", "metadata": {"error_type": kind}}
    wrapper, _ = make_wrapper((status, {"error": error}))

    result = wrapper.chat(messages=USER)

    if kind == "refusal":
        assert result["refusal"] == "no"
        assert "error" not in result
    else:
        assert result["error_type"] == errors.CONTENT_FILTER


@pytest.mark.parametrize(
    "reply",
    [
        (200, {"choices": [None]}),
        (200, {"choices": {"a": 1}}),
        (200, {"error": {"message": "x", "metadata": "text"}}),
        (500, {"error": {"message": "x", "metadata": ["text"]}}),
        answer(None, "tool_calls", tool_calls=[{"id": "1"}]),
        answer(None, "tool_calls", tool_calls=[None]),
        answer(["part"]),
    ],
)
def test_malformed_responses(reply):
    wrapper, _ = make_wrapper(reply)
    result = wrapper.chat(messages=USER)
    assert result["error_type"] == errors.SERVER


def _long_detail(text, **metadata):
    return {"error": {"message": "failed", "metadata": {"raw": text, **metadata}}}


@pytest.mark.parametrize(
    "reply",
    [
        lambda text: (500, _long_detail(text)),
        lambda text: (500, text),
        lambda text: (200, text),
        lambda text: (200, _long_detail(text)),
        lambda text: (200, _long_detail(text, error_type="refusal")),
        lambda text: answer(None, refusal=text),
    ],
    ids=["http", "http_page", "undecodable", "in_200", "in_200_refusal", "refusal"],
)
def test_long_details_are_truncated_without_leaving_part_of_the_key(reply):
    key = "sk-or-0123456789abcdef"
    # wherever the text is cut, it is in the middle of a key
    text = f"{key}," * 200
    wrapper, _ = make_wrapper(reply(text), api_key=key)
    result = wrapper.chat(messages=USER)
    message = result.get("error") or result["refusal"]
    assert "[api key]" in message
    assert "sk-or" not in message
    assert len(message) == MAX_ERROR_LENGTH + 3 and message.endswith("...")
