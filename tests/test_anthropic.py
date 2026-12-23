import base64
import copy
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import httpx2
from anthropic import DefaultHttpxClient
from pydantic import BaseModel, Field

import llm_interface.errors as errors
from llm_interface import LLMInterface, tool
from llm_interface.anthropic import (
    AnthropicWrapper,
    translate_messages_for_anthropic,
    translate_tools_for_anthropic,
)
from llm_interface.utils import ANTHROPIC, OPENROUTER, PROVIDER_ITEMS

USER = [{"role": "user", "content": "Hi"}]

THINKING = {"type": "thinking", "thinking": "", "signature": "c2ln"}
REDACTED = {"type": "redacted_thinking", "data": "b3BhcXVl"}


def text(value: str) -> Dict[str, Any]:
    return {"type": "text", "text": value}


def tool_use(call_id: str, name: str, **arguments: Any) -> Dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def _event(name: str, **data: Any) -> str:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"


def _block_events(index: int, block: Dict[str, Any]) -> str:
    """One content block, split into deltas the way the API streams it."""
    start = dict(block)
    deltas = []
    if block["type"] == "text":
        start["text"] = ""
        half = len(block["text"]) // 2
        for part in (block["text"][:half], block["text"][half:]):
            deltas.append({"type": "text_delta", "text": part})
    elif block["type"] == "tool_use":
        start["input"] = {}
        raw = block["input"]
        raw = raw if isinstance(raw, str) else json.dumps(raw)
        deltas.append({"type": "input_json_delta", "partial_json": raw})
    elif block["type"] == "thinking":
        start.update(thinking="", signature="")
        deltas.append({"type": "thinking_delta", "thinking": block["thinking"]})
        deltas.append({"type": "signature_delta", "signature": block["signature"]})
    return (
        _event("content_block_start", index=index, content_block=start)
        + "".join(_event("content_block_delta", index=index, delta=d) for d in deltas)
        + _event("content_block_stop", index=index)
    )


def sse(**body: Any) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, **body)


def reply(
    *blocks: Dict[str, Any],
    stop_reason: Optional[str] = "end_turn",
    stop_details: Optional[Dict[str, Any]] = None,
    usage: Optional[Dict[str, Any]] = None,
    error: Optional[Dict[str, Any]] = None,
) -> httpx2.Response:
    """A streamed message. With ``error`` it fails after the content blocks; with
    ``stop_reason=None`` the connection ends there."""
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    body = _event("message_start", message=message)
    body += "".join(_block_events(i, block) for i, block in enumerate(blocks))
    if error:
        body += _event("error", error=error)
    elif stop_reason:
        delta = {"stop_reason": stop_reason, "stop_sequence": None}
        delta["stop_details"] = stop_details
        body += _event(
            "message_delta", delta=delta, usage={"output_tokens": 5, **(usage or {})}
        )
        body += _event("message_stop")
    return sse(content=body)


def failure(status: int, error_type: str, headers=None, **details) -> httpx2.Response:
    error = {"type": error_type, "message": "failed", **details}
    return httpx2.Response(
        status, headers=headers, json={"type": "error", "error": error}
    )


class FakeApi:
    """Answers the HTTP requests of the real SDK client with prepared responses."""

    def __init__(self, *responses: Any):
        self.responses = list(responses)
        self.requests: List[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    @property
    def bodies(self) -> List[Dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def wrapper(self, api_key="test", **kwargs) -> AnthropicWrapper:
        wrapper = AnthropicWrapper(api_key=api_key, **kwargs)
        # a copy keeps the settings of the wrapper's own client
        wrapper.client = wrapper.client.copy(
            http_client=DefaultHttpxClient(transport=httpx2.MockTransport(self))
        )
        return wrapper

    def llm(self, **kwargs) -> LLMInterface:
        return LLMInterface(
            model_name="claude-test",
            client=self.wrapper(**kwargs),
            support_structured_outputs=True,
            use_cache=False,
            retry_delay=0,
            log_dir=tempfile.gettempdir(),
        )


class Address(BaseModel):
    city: str
    zip_code: Optional[str] = Field(None, max_length=9)


class Person(BaseModel):
    name: str
    addresses: List[Address]


class Scores(BaseModel):
    scores: Dict[str, int]


@tool(name="get_weather")
def get_weather(city: str) -> str:
    """Get the weather.

    Args:
        city: the city
    """
    if city == "Atlantis":
        raise RuntimeError("no such city")
    return f"sunny in {city}"


class TestRequest(unittest.TestCase):
    def send(self, messages=USER, wrapper_args=None, **kwargs) -> Dict[str, Any]:
        api = FakeApi(reply(text("ok")))
        response = api.wrapper(**(wrapper_args or {})).chat(messages, **kwargs)
        self.assertNotIn("error", response)
        return api.bodies[0]

    def test_plain_request(self):
        messages = [{"role": "system", "content": "Be brief."}, *USER]
        body = self.send(messages, model="claude-x", max_tokens=99)
        self.assertEqual(
            body,
            {
                "model": "claude-x",
                "max_tokens": 99,
                "system": "Be brief.",
                "messages": USER,
                "cache_control": {"type": "ephemeral"},
                "stream": True,
            },
        )

    def test_default_model_is_current(self):
        self.assertEqual(self.send()["model"], "claude-opus-5-6")

    def test_blank_system_prompt_is_not_sent(self):
        for system in ("", " \n"):
            body = self.send([{"role": "system", "content": system}, *USER])
            self.assertNotIn("system", body)

    def test_max_tokens_of_the_instance(self):
        self.assertEqual(self.send(wrapper_args={"max_tokens": 77})["max_tokens"], 77)

    def test_prompt_caching_disabled(self):
        body = self.send(wrapper_args={"prompt_caching": False})
        self.assertNotIn("cache_control", body)

    def test_thinking_and_effort(self):
        body = self.send(
            wrapper_args={"thinking": {"type": "adaptive"}, "effort": "high"}
        )
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertEqual(body["output_config"], {"effort": "high"})

    def test_temperature_is_never_sent_and_warned_about_once_per_model(self):
        api = FakeApi(*(reply(text("ok")) for _ in range(4)))
        wrapper = api.wrapper()
        with self.assertLogs(level="WARNING") as logs:
            for model in ("a", "a", "b"):
                wrapper.chat(USER, model=model, options={"temperature": 0.0})
        self.assertEqual(len(logs.output), 2)
        with self.assertNoLogs(level="WARNING"):
            wrapper.chat(USER, model="c", options={})
        for body in api.bodies:
            self.assertNotIn("temperature", body)

    def test_tool_choice(self):
        explicit = {"type": "auto", "disable_parallel_tool_use": True}
        for choice, expected in (
            ("none", {"type": "none"}),
            ("auto", {"type": "auto"}),
            (explicit, explicit),
        ):
            with self.subTest(choice=choice):
                body = self.send(tools=[get_weather.to_dict()], tool_choice=choice)
                self.assertEqual(body["tool_choice"], expected)
        self.assertNotIn("tool_choice", self.send())

    def test_schema_is_sent_as_output_config_format(self):
        body = self.send(response_schema=Person, wrapper_args={"effort": "low"})
        self.assertNotIn("output_format", body)
        self.assertNotIn("system", body)
        self.assertEqual(body["output_config"]["effort"], "low")
        output_format = body["output_config"]["format"]
        self.assertEqual(output_format["type"], "json_schema")
        schema = output_format["schema"]
        self.assertIs(schema["additionalProperties"], False)
        address = schema["$defs"]["Address"]
        self.assertIs(address["additionalProperties"], False)
        # a constraint that the API does not support moves to the description
        self.assertNotIn("maxLength", json.dumps(address).split("description")[0])

    def test_optional_fields_are_required_but_nullable(self):
        class Note(BaseModel):
            remark: Optional[str] = None
            address: Optional[Address] = None
            name: str
            count: int = 3

        body = self.send(response_schema=Note)
        schema = body["output_config"]["format"]["schema"]
        self.assertEqual(schema["required"], ["remark", "address", "name", "count"])
        for name in ("remark", "address"):
            self.assertIn({"type": "null"}, schema["properties"][name]["anyOf"])
        self.assertEqual(schema["$defs"]["Address"]["required"], ["city", "zip_code"])

    def test_open_ended_schema_goes_to_the_system_prompt(self):
        body = self.send(
            [{"role": "system", "content": "Be brief."}, *USER],
            response_schema=Scores,
            wrapper_args={"effort": "low"},
        )
        self.assertEqual(body["output_config"], {"effort": "low"})
        self.assertTrue(body["system"].startswith("Be brief.\n\n"))
        self.assertIn('"scores"', body["system"])
        self.assertIn('"scores"', self.send(response_schema=Scores)["system"])

    def test_images(self):
        # the extension of the second file is wrong on purpose
        images = {"a.png": b"\x89PNG\r\n\x1a\nxx", "b.png": b"\xff\xd8\xffxx"}
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for name, data in images.items():
                paths.append(os.path.join(directory, name))
                with open(paths[-1], "wb") as image_file:
                    image_file.write(data)
            messages = [
                {"role": "user", "content": "Look", "images": paths},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": "f", "arguments": {}},
                        }
                    ],
                },
                {"role": "tool", "name": "f", "tool_call_id": "t1", "content": "42"},
                {"role": "user", "content": "", "images": paths[:1]},
            ]
            before = copy.deepcopy(messages)
            body = self.send(messages, tools=[get_weather.to_dict()])
        self.assertEqual(messages, before)

        first, second, third, last = body["messages"]
        self.assertEqual(first["content"][0], text("Look"))
        self.assertEqual(
            [
                (part["source"]["media_type"], part["source"]["data"])
                for part in first["content"][1:]
            ],
            [
                ("image/png", base64.b64encode(images["a.png"]).decode()),
                ("image/jpeg", base64.b64encode(images["b.png"]).decode()),
            ],
        )
        self.assertEqual(second["content"], [tool_use("t1", "f")])
        self.assertEqual(third["content"][0]["type"], "tool_result")
        # the API rejects empty text blocks
        self.assertEqual([part["type"] for part in last["content"]], ["image"])


class TestResponse(unittest.TestCase):
    def receive(self, *args, schema=None, **kwargs) -> Dict[str, Any]:
        api = FakeApi(reply(*args, **kwargs))
        return api.wrapper().chat(USER, response_schema=schema)

    def test_text_and_usage(self):
        response = self.receive(
            THINKING,
            text("Hello, "),
            text("world"),
            usage={
                "output_tokens": 100,
                "cache_read_input_tokens": 5000,
                "cache_creation_input_tokens": 700,
                "output_tokens_details": {"thinking_tokens": 80},
            },
        )
        self.assertEqual(response["message"], {"content": "Hello, world"})
        self.assertTrue(response["done"])
        self.assertEqual(
            response["usage"],
            {
                "prompt_tokens": 10,
                "completion_tokens": 100,
                "total_tokens": 110,
                "cached_tokens": 5000,
                "cache_creation_tokens": 700,
                "reasoning_tokens": 80,
            },
        )

    def test_stop_sequence_is_a_complete_answer(self):
        response = self.receive(text("ok"), stop_reason="stop_sequence")
        self.assertEqual(response["message"]["content"], "ok")
        self.assertTrue(response["done"])

    def test_missing_usage_counts_are_zero(self):
        usage = {
            "output_tokens": None,
            "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
            "output_tokens_details": None,
        }
        response = self.receive(text("ok"), usage=usage)
        self.assertEqual(
            response["usage"],
            {
                "prompt_tokens": 10,
                "completion_tokens": 0,
                "total_tokens": 10,
                "cached_tokens": 0,
                "cache_creation_tokens": 0,
                "reasoning_tokens": 0,
            },
        )

    def test_structured_answer_is_the_last_text_block(self):
        answer = '{"name": "Ann", "addresses": []}'
        response = self.receive(text("Let me see."), text(answer), schema=Person)
        self.assertEqual(response["message"]["content"], answer)

    def test_refusal(self):
        for details, expected in (
            ({"type": "refusal", "category": "x", "explanation": "policy"}, "policy"),
            ({"type": "refusal", "category": None, "explanation": None}, "refused"),
            (None, "refused"),
        ):
            with self.subTest(details=details):
                response = self.receive(
                    text("Sure"), stop_reason="refusal", stop_details=details
                )
                self.assertEqual(response["refusal"], expected)
                self.assertNotIn("error", response)
                self.assertNotIn("message", response)
                self.assertEqual(response["usage"]["completion_tokens"], 5)

    def test_incomplete_answers_are_errors_and_run_no_tools(self):
        for stop_reason, error_type in (
            ("max_tokens", errors.LENGTH),
            ("model_context_window_exceeded", errors.LENGTH),
            ("schema_enforcement_failed", errors.PROVIDER_SPECIFIC),
            ("pause_turn", errors.PROVIDER_SPECIFIC),
            ("something_new", errors.PROVIDER_SPECIFIC),
        ):
            for schema in (None, Person):
                with self.subTest(stop_reason=stop_reason, schema=schema):
                    response = self.receive(
                        text('{"name": '),
                        tool_use("t1", "get_weather", city="Oslo"),
                        stop_reason=stop_reason,
                        schema=schema,
                    )
                    self.assertEqual(response["error_type"], error_type)
                    self.assertIn(stop_reason, response["error"])
                    self.assertNotIn("message", response)
                    self.assertFalse(response["done"])
                    self.assertEqual(response["usage"]["completion_tokens"], 5)

    def test_empty_answers_are_errors(self):
        for blocks, stop_reason in (
            ([], "end_turn"),
            ([THINKING, text(" ")], "end_turn"),
            ([], "tool_use"),
            # a tool call only counts when Claude stopped for it
            ([tool_use("t1", "get_weather", city="Oslo")], "end_turn"),
        ):
            with self.subTest(blocks=blocks, stop_reason=stop_reason):
                response = self.receive(*blocks, stop_reason=stop_reason)
                self.assertEqual(response["error_type"], errors.PROVIDER_SPECIFIC)
                self.assertNotIn("message", response)

    def test_tool_arguments_that_are_not_json(self):
        block = {"type": "tool_use", "id": "t1", "name": "f", "input": "{nope"}
        response = self.receive(block, stop_reason="tool_use")
        self.assertEqual(response["error_type"], errors.PROVIDER_SPECIFIC)
        self.assertIn("could not be parsed", response["error"])


class TestErrors(unittest.TestCase):
    def error(self, response: Any) -> Dict[str, Any]:
        result = FakeApi(response).wrapper().chat(USER)
        self.assertIn("error", result)
        self.assertIsNone(result["content"])
        self.assertFalse(result["done"])
        return result

    def test_http_errors(self):
        for status, name, expected in (
            (400, "invalid_request_error", errors.REQUEST),
            (401, "authentication_error", errors.REQUEST),
            (402, "billing_error", errors.REQUEST),
            (404, "not_found_error", errors.REQUEST),
            (408, "invalid_request_error", errors.TIMEOUT),
            (409, "conflict_error", errors.SERVER),
            (413, "request_too_large", errors.REQUEST),
            (429, "rate_limit_error", errors.RATE_LIMIT),
            (500, "api_error", errors.SERVER),
            (500, "timeout_error", errors.TIMEOUT),
            (503, "something_new", errors.SERVER),
            (529, "overloaded_error", errors.SERVER),
        ):
            with self.subTest(status=status, name=name):
                response = self.error(failure(status, name))
                self.assertEqual(response["error_type"], expected)
                self.assertNotIn("retry_after", response)

    def test_http_errors_without_a_json_body(self):
        for status, expected in (
            (408, errors.TIMEOUT),
            (413, errors.REQUEST),
            (429, errors.RATE_LIMIT),
            (502, errors.SERVER),
        ):
            with self.subTest(status=status):
                response = self.error(httpx2.Response(status, text="<html>"))
                self.assertEqual(response["error_type"], expected)

    def test_retry_after(self):
        for value, expected in (("7", 7.0), ("soon", None)):
            with self.subTest(value=value):
                response = self.error(
                    failure(429, "rate_limit_error", {"retry-after": value})
                )
                self.assertEqual(response.get("retry_after"), expected)

    def test_errors_that_waiting_does_not_fix(self):
        for code in ("enforced_spend_limit_reached", "contract_spend_limit_reached"):
            with self.subTest(code=code):
                spend_cap = failure(
                    429, "rate_limit_error", details={"error_code": code}
                )
                self.assertEqual(self.error(spend_cap)["error_type"], errors.REQUEST)

    def test_should_retry_header_wins(self):
        for value, status, name, expected in (
            ("false", 500, "api_error", errors.REQUEST),
            ("true", 400, "invalid_request_error", errors.SERVER),
            ("true", 429, "rate_limit_error", errors.RATE_LIMIT),
        ):
            with self.subTest(value=value, status=status):
                response = self.error(failure(status, name, {"x-should-retry": value}))
                self.assertEqual(response["error_type"], expected)

    def test_errors_in_the_middle_of_a_stream(self):
        for name, expected in (
            ("overloaded_error", errors.SERVER),
            ("rate_limit_error", errors.RATE_LIMIT),
            ("api_error", errors.SERVER),
            ("timeout_error", errors.TIMEOUT),
            ("invalid_request_error", errors.REQUEST),
            ("something_new", errors.SERVER),
        ):
            with self.subTest(name=name):
                response = self.error(
                    reply(text("Hel"), error={"type": name, "message": "failed"})
                )
                self.assertEqual(response["error_type"], expected)

    def test_timeout_and_connection_errors(self):
        for exception, expected in (
            (httpx2.ReadTimeout("slow"), errors.TIMEOUT),
            (httpx2.ConnectError("down"), errors.CONNECTION),
        ):
            with self.subTest(exception=exception):
                self.assertEqual(self.error(exception)["error_type"], expected)

    def test_connection_lost_in_the_middle_of_a_stream(self):
        for exception, expected in (
            (httpx2.ReadTimeout("slow"), errors.TIMEOUT),
            (httpx2.RemoteProtocolError("reset"), errors.CONNECTION),
        ):

            class Broken(httpx2.SyncByteStream):
                def __iter__(self):
                    yield reply(text("Hel"), stop_reason=None).content
                    raise exception

            with self.subTest(exception=exception):
                response = self.error(sse(stream=Broken()))
                self.assertEqual(response["error_type"], expected)

    def test_stream_that_ends_early(self):
        for response in (reply(text("Hel"), stop_reason=None), sse()):
            self.assertEqual(self.error(response)["error_type"], errors.CONNECTION)

    def test_programming_errors_are_not_hidden(self):
        wrapper = FakeApi().wrapper()
        with patch.object(
            type(wrapper.client.messages),
            "stream",
            autospec=True,
            side_effect=TypeError,
        ):
            with self.assertRaises(TypeError):
                wrapper.chat(USER)


class TestConversation(unittest.TestCase):
    """The wrapper together with the tool loop and retries of LLMInterface."""

    def test_tool_rounds_replay_the_blocks_of_the_response(self):
        first = [
            THINKING,
            REDACTED,
            text("Checking."),
            tool_use("t1", "get_weather", city="Oslo"),
            tool_use("t2", "get_weather", city="Atlantis"),
        ]
        second = [
            {**THINKING, "thinking": "One more.", "signature": "Mm5k"},
            tool_use("t3", "get_weather", city="Rome"),
        ]
        api = FakeApi(
            reply(*first, stop_reason="tool_use"),
            reply(*second, stop_reason="tool_use"),
            reply(THINKING, text("Sunny.")),
        )
        answer = api.llm().chat(
            [{"role": "system", "content": "Use tools."}, *USER], tools=[get_weather]
        )
        self.assertEqual(answer, "Sunny.")

        one, two, three = api.bodies
        self.assertIs(one["tools"][0]["strict"], True)
        results = [
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": "sunny in Oslo",
            },
            {
                "type": "tool_result",
                "tool_use_id": "t2",
                "content": "Error: Tool execution failed: no such city",
                "is_error": True,
            },
        ]
        self.assertEqual(
            two["messages"],
            [
                *USER,
                {"role": "assistant", "content": first},
                {"role": "user", "content": results},
            ],
        )
        self.assertEqual(three["messages"][3]["content"], second)
        # append-only: nothing that was sent before changes
        self.assertEqual(three["messages"][:3], two["messages"])
        for body in (two, three):
            for key in ("system", "tools"):
                self.assertEqual(body[key], one[key])

    def test_empty_text_blocks_are_not_replayed(self):
        call = tool_use("t1", "get_weather", city="Oslo")
        # the API takes back blank text, but not empty text
        api = FakeApi(
            reply(text(""), THINKING, text(" "), call, stop_reason="tool_use"),
            reply(text("Sunny.")),
        )
        api.llm().chat(USER, tools=[get_weather])
        self.assertEqual(
            api.bodies[1]["messages"][1]["content"], [THINKING, text(" "), call]
        )

    def test_forced_final_answer_keeps_the_tools(self):
        api = FakeApi(
            reply(tool_use("t1", "get_weather", city="Oslo"), stop_reason="tool_use"),
            reply(text("Sunny.")),
        )
        answer = api.llm().chat(USER, tools=[get_weather], max_tool_rounds=1)
        self.assertEqual(answer, "Sunny.")
        first, final = api.bodies
        self.assertEqual(final["tool_choice"], {"type": "none"})
        self.assertEqual(final["tools"], first["tools"])

    def test_open_ended_schema_with_tools(self):
        api = FakeApi(
            reply(tool_use("t1", "get_weather", city="Oslo"), stop_reason="tool_use"),
            reply(text('Here you go:\n```json\n{"scores": {"Oslo": 7}}\n```')),
        )
        result = api.llm().generate_pydantic(
            "Rate Oslo", Scores, system="Rate.", tools=[get_weather]
        )
        self.assertEqual(result, Scores(scores={"Oslo": 7}))
        self.assertEqual(api.bodies[0]["system"], api.bodies[1]["system"])
        self.assertNotIn("output_config", api.bodies[0])

    def test_unusable_answer_is_asked_for_again(self):
        good = reply(text('{"name": "Ann", "addresses": []}'))
        for bad in (
            reply(text('{"na'), stop_reason="schema_enforcement_failed"),
            reply(text('{"na'), stop_reason="max_tokens"),
            reply(),
        ):
            api = FakeApi(bad, copy.deepcopy(good))
            result = api.llm().generate_pydantic("Who?", Person)
            self.assertEqual(result, Person(name="Ann", addresses=[]))
            self.assertEqual(len(api.requests), 2)

    def test_overload_in_the_stream_is_retried(self):
        overloaded = {"type": "overloaded_error", "message": "Overloaded"}
        api = FakeApi(reply(error=overloaded), reply(text("ok")))
        self.assertEqual(api.llm().chat(USER), "ok")


class TestListModels(unittest.TestCase):
    def test_all_pages(self):
        def page(model_id: str, has_more: bool) -> httpx2.Response:
            model = {
                "type": "model",
                "id": model_id,
                "display_name": model_id.upper(),
                "created_at": "2026-02-28T00:00:00Z",
            }
            ids = {"first_id": model_id, "last_id": model_id}
            return httpx2.Response(
                200, json={"data": [model], "has_more": has_more, **ids}
            )

        api = FakeApi(page("claude-a", True), page("claude-b", False))
        response = api.wrapper().list()

        self.assertEqual([m.model for m in response.models], ["claude-a", "claude-b"])
        self.assertEqual(api.requests[0].url.params["limit"], "1000")
        self.assertEqual(api.requests[1].url.params["after_id"], "claude-a")
        model = response.models[0]
        self.assertEqual(model.modified_at, datetime(2026, 2, 28, tzinfo=timezone.utc))
        self.assertEqual(model.digest, "unknown")
        self.assertEqual(model.size, 0)
        self.assertEqual(model.details.family, "claude")
        self.assertEqual(model.details.families, ["claude"])
        self.assertEqual(model.details.format, "unknown")


class TestTranslateMessagesForAnthropic(unittest.TestCase):
    """Tests for translate_messages_for_anthropic covering multi tool-call
    turns, merged tool_result groups, and the no-op case."""

    def test_translate_multiple_tool_calls_single_message(self):
        messages = [
            {"role": "user", "content": "What's the weather in two cities?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"location": "SF"},
                        },
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"location": "NYC"},
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny in SF"},
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "content": "Error: tool failed",
                "is_error": True,
            },
        ]

        translated = translate_messages_for_anthropic(messages)

        # user, assistant (2 tool_use blocks), ONE merged tool_result message
        self.assertEqual(len(translated), 3)

        assistant_msg = translated[1]
        self.assertEqual(assistant_msg["role"], "assistant")
        tool_use_blocks = [
            b for b in assistant_msg["content"] if b["type"] == "tool_use"
        ]
        self.assertEqual(len(tool_use_blocks), 2)
        # The fabricated <thinking> text block must be gone entirely.
        self.assertFalse(any(b["type"] == "text" for b in assistant_msg["content"]))
        self.assertEqual(tool_use_blocks[0]["input"], {"location": "SF"})
        self.assertEqual(tool_use_blocks[1]["input"], {"location": "NYC"})

        tool_result_msg = translated[2]
        self.assertEqual(tool_result_msg["role"], "user")
        self.assertEqual(len(tool_result_msg["content"]), 2)
        self.assertEqual(tool_result_msg["content"][0]["tool_use_id"], "call_1")
        self.assertNotIn("is_error", tool_result_msg["content"][0])
        self.assertEqual(tool_result_msg["content"][1]["tool_use_id"], "call_2")
        self.assertTrue(tool_result_msg["content"][1]["is_error"])

    def test_translate_string_tool_arguments_parsed_to_dict(self):
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "SF"}',
                        },
                    }
                ],
            }
        ]
        translated = translate_messages_for_anthropic(messages)
        tool_use_block = translated[0]["content"][0]
        self.assertIsInstance(tool_use_block["input"], dict)
        self.assertEqual(tool_use_block["input"], {"location": "SF"})

    def test_translate_noop_for_plain_conversation(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        translated = translate_messages_for_anthropic(messages)
        self.assertEqual(translated, messages)

    def test_translate_non_consecutive_tool_messages_not_merged(self):
        messages = [
            {"role": "tool", "tool_call_id": "call_1", "content": "first"},
            {"role": "user", "content": "in between"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second"},
        ]
        translated = translate_messages_for_anthropic(messages)
        # Two separate tool_result groups since they aren't consecutive.
        self.assertEqual(len(translated), 3)
        self.assertEqual(len(translated[0]["content"]), 1)
        self.assertEqual(translated[1]["role"], "user")
        self.assertEqual(len(translated[2]["content"]), 1)

    def test_every_assistant_message_ends_a_tool_result_group(self):
        def result(call_id):
            return {"role": "tool", "tool_call_id": call_id, "content": "x"}

        function = {"name": "f", "arguments": {}}
        calls = {"content": "", "tool_calls": [{"id": "t2", "function": function}]}
        state = {"provider": ANTHROPIC, "items": [tool_use("t2", "f")]}
        for assistant in (
            {"content": "Done"},
            calls,
            {**calls, PROVIDER_ITEMS: state},
        ):
            with self.subTest(assistant=assistant):
                translated = translate_messages_for_anthropic(
                    [result("t1"), {"role": "assistant", **assistant}, result("t2")]
                )
                self.assertEqual(
                    [message["role"] for message in translated],
                    ["user", "assistant", "user"],
                )
                self.assertEqual(translated[2]["content"][0]["tool_use_id"], "t2")

    def test_unknown_role(self):
        with self.assertRaisesRegex(ValueError, "Unknown message role: critic"):
            translate_messages_for_anthropic([{"role": "critic", "content": "x"}])

    def test_state_of_another_provider_and_unknown_keys_are_not_sent(self):
        call = {
            "id": "t1",
            "type": "function",
            "function": {"name": "f", "arguments": {"a": 1}},
        }
        state = {"provider": OPENROUTER, "items": [{"type": "reasoning.text"}]}
        messages = [
            {"role": "user", "content": "Hi", "extra": 1},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call],
                PROVIDER_ITEMS: state,
            },
            {"role": "tool", "name": "f", "tool_call_id": "t1", "content": "1"},
            {"role": "assistant", "content": "Done", "extra": 1},
        ]
        translated = translate_messages_for_anthropic(messages)
        self.assertEqual(translated[0], {"role": "user", "content": "Hi"})
        self.assertEqual(translated[1]["content"], [tool_use("t1", "f", a=1)])
        self.assertEqual(translated[3], {"role": "assistant", "content": "Done"})

        state.update(provider=ANTHROPIC, items=[THINKING, tool_use("t1", "f", a=1)])
        translated = translate_messages_for_anthropic(messages)
        self.assertEqual(translated[1]["content"], state["items"])


class TestTranslateToolsForAnthropic(unittest.TestCase):
    def test_strict_tool_gets_additional_properties_false(self):
        tools = [
            {
                "function": {
                    "name": "get_weather",
                    "description": "desc",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                    "strict": True,
                }
            }
        ]
        translated = translate_tools_for_anthropic(tools)
        self.assertTrue(translated[0]["strict"])
        self.assertFalse(translated[0]["input_schema"]["additionalProperties"])

    def test_non_strict_tool_has_no_strict_keys(self):
        tools = [
            {
                "function": {
                    "name": "get_weather",
                    "description": "desc",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
            }
        ]
        translated = translate_tools_for_anthropic(tools)
        self.assertNotIn("strict", translated[0])
        self.assertNotIn("additionalProperties", translated[0]["input_schema"])

    def test_too_many_strict_tools_are_sent_non_strict(self):
        strict = get_weather.to_dict()
        self.assertIs(strict["function"]["strict"], True)
        function = {k: v for k, v in strict["function"].items() if k != "strict"}
        plain = {"type": "function", "function": function}

        translated = translate_tools_for_anthropic([strict] * 20 + [plain])
        self.assertEqual(sum("strict" in t for t in translated), 20)
        translated = translate_tools_for_anthropic([strict] * 21)
        self.assertEqual(sum("strict" in t for t in translated), 0)

    def test_unsupported_keywords_of_a_strict_tool_move_to_the_description(self):
        parameters = {
            "type": "object",
            "properties": {"n": {"type": "integer", "minimum": 1}},
            "required": ["n"],
        }
        function = {"name": "f", "description": "d", "parameters": parameters}
        before = copy.deepcopy(parameters)
        strict, plain = translate_tools_for_anthropic(
            [{"function": {**function, "strict": True}}, {"function": function}]
        )
        self.assertNotIn("minimum", strict["input_schema"]["properties"]["n"])
        self.assertIn(
            "minimum", strict["input_schema"]["properties"]["n"]["description"]
        )
        self.assertEqual(plain["input_schema"], parameters)
        self.assertEqual(parameters, before)


class TestUnparseableToolArguments(unittest.TestCase):
    def test_raw_string_arguments_do_not_crash_translation(self):
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{not json"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "Error: bad args"},
        ]
        translated = translate_messages_for_anthropic(messages)
        tool_use = translated[0]["content"][-1]
        self.assertEqual(tool_use["type"], "tool_use")
        self.assertEqual(tool_use["input"], {"raw_arguments": "{not json"})


if __name__ == "__main__":
    unittest.main()
