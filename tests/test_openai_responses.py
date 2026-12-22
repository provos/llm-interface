import base64
import unittest

import httpx2
import pytest
from pydantic import BaseModel
from test_openai import BAD_BODIES, HI, JPEG, PNG, FakeAPI, raw_reply

from llm_interface import errors
from llm_interface.llm_interface import LLMInterface
from llm_interface.llm_tool import create_tool
from llm_interface.openai_responses import (
    OpenAIResponsesWrapper,
    translate_messages_for_responses,
    translate_tools_for_responses,
)
from llm_interface.utils import (
    ANTHROPIC,
    OPENAI_RESPONSES,
    get_provider_items,
    PROVIDER_ITEMS,
    tag_provider_items,
)


def response(output, status="completed", reason=None, error=None, usage=True):
    return {
        "id": "resp",
        "object": "response",
        "created_at": 0,
        "model": "m",
        "status": status,
        "error": error,
        "incomplete_details": {"reason": reason} if reason else None,
        "output": output,
        "usage": (
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
                "input_tokens_details": {
                    "cached_tokens": 3,
                    "cache_write_tokens": 5,
                },
                "output_tokens_details": {"reasoning_tokens": 7},
            }
            if usage
            else None
        ),
    }


def message(part, phase=None):
    item = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [part],
    }
    return {**item, "phase": phase} if phase else item


def text(value, phase=None):
    return message({"type": "output_text", "text": value, "annotations": []}, phase)


def function_call(call_id, name, arguments="{}"):
    return {
        "type": "function_call",
        "id": "fc_" + call_id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "enc",
}


def chat(*replies, messages=HI, effort=None, **kwargs):
    api = FakeAPI(*replies)
    wrapper = api.install(OpenAIResponsesWrapper(api_key="k", reasoning_effort=effort))
    return wrapper.chat(messages, **kwargs), api.requests


class TestTranslation(unittest.TestCase):
    def test_tools_are_flattened(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        flat = translate_tools_for_responses(tools)
        self.assertEqual(flat[0]["name"], "read_file")
        self.assertEqual(flat[0]["type"], "function")
        self.assertFalse(flat[0]["strict"])
        self.assertNotIn("function", flat[0])

    def test_messages_become_instructions_and_items(self):
        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": {"path": "a"}},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "read_file",
                "content": "text",
            },
            {"role": "assistant", "content": "done"},
        ]
        instructions, items = translate_messages_for_responses(messages)
        self.assertEqual(instructions, "Be brief.")
        self.assertEqual(items[0], {"role": "user", "content": "hi"})
        self.assertEqual(
            items[1],
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": '{"path": "a"}',
            },
        )
        self.assertEqual(
            items[2],
            {"type": "function_call_output", "call_id": "call_1", "output": "text"},
        )
        self.assertEqual(items[3], {"role": "assistant", "content": "done"})

    def test_provider_items_are_replayed_instead_of_rebuilt(self):
        replay = [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "x"},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "f",
                "arguments": "{}",
            },
        ]
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "f", "arguments": {}}}
                ],
                PROVIDER_ITEMS: tag_provider_items(OPENAI_RESPONSES, replay),
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ]
        _, items = translate_messages_for_responses(messages)
        self.assertEqual(items[:2], replay)
        self.assertEqual(items[2]["type"], "function_call_output")

        # another provider's state is ignored and the call rebuilt
        messages[0][PROVIDER_ITEMS] = tag_provider_items(ANTHROPIC, replay)
        _, items = translate_messages_for_responses(messages)
        self.assertEqual(
            [i["type"] for i in items], ["function_call", "function_call_output"]
        )

    def test_tool_message_without_call_id_fails_fast(self):
        with self.assertRaises(ValueError):
            translate_messages_for_responses([{"role": "tool", "content": "x"}])

    def test_assistant_tool_call_without_id_fails_fast(self):
        with self.assertRaises(ValueError):
            translate_messages_for_responses(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "f", "arguments": {}}}],
                    }
                ]
            )


class Answer(BaseModel):
    file: str = ""
    relevant: bool


class Open(BaseModel):
    values: dict[str, int]


def test_request_shape_and_tool_call_response():
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]
    result, requests = chat(
        response([REASONING, function_call("call_1", "ping")]),
        messages=[{"role": "system", "content": "sys"}] + HI,
        effort="medium",
        tools=tools,
        response_schema=Answer,
        max_tokens=500,
    )
    params = requests[0]
    assert params["model"] == "gpt-6-luna"
    assert params["instructions"] == "sys"
    assert params["input"] == HI
    assert params["store"] is False
    assert params["include"] == ["reasoning.encrypted_content"]
    assert params["reasoning"] == {"effort": "medium"}
    assert params["max_output_tokens"] == 500
    assert params["tools"][0]["name"] == "ping"
    assert params["text"]["format"]["strict"] is True
    assert params["text"]["format"]["schema"]["required"] == ["file", "relevant"]
    assert result["message"]["tool_calls"] == [
        {"id": "call_1", "name": "ping", "arguments": "{}"}
    ]
    assert result["usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cached_tokens": 3,
        "cache_creation_tokens": 5,
        "reasoning_tokens": 7,
    }
    assert result["done"] is False


def test_open_ended_schema_is_not_strict():
    result, requests = chat(response([text('{"values": {}}')]), response_schema=Open)
    assert requests[0]["text"]["format"]["strict"] is False
    assert result["message"] == {"content": '{"values": {}}'}
    assert result["done"] is True


def test_tool_choice_temperature_and_strictness_are_sent():
    tools = [
        {"type": "function", "function": {"name": "a", "strict": True}},
        {"type": "function", "function": {"name": "b"}},
    ]
    _, requests = chat(
        response([text("x")]),
        tools=tools,
        tool_choice="none",
        options={"temperature": 0.3},
    )
    assert requests[0]["tool_choice"] == "none"
    assert requests[0]["temperature"] == 0.3
    assert [t["strict"] for t in requests[0]["tools"]] == [True, False]


def test_rebuilt_tool_turn_keeps_the_assistant_text():
    calls = [{"id": "c1", "function": {"name": "f", "arguments": {}}}]
    turn = {"role": "assistant", "content": "Looking.", "tool_calls": calls}
    _, items = translate_messages_for_responses([turn])
    assert items[0] == {"role": "assistant", "content": "Looking."}
    assert items[1]["type"] == "function_call"


@pytest.mark.parametrize(
    "output, content",
    [
        (
            [text("Adding.", "commentary"), text('{"a": 1}', "final_answer")],
            '{"a": 1}',
        ),
        ([text("one ", "commentary"), text("two", "commentary")], "one two"),
        ([text("one "), text("two")], "one two"),
    ],
)
def test_only_the_final_answer_is_the_content(output, content):
    result, _ = chat(response(output))
    assert result["message"]["content"] == content


def test_replayed_items_use_the_api_names():
    first = {**function_call("c1", "f"), "async": True}
    result, _ = chat(response([first]))
    assert get_provider_items(result["message"], OPENAI_RESPONSES) == [first]


@pytest.mark.parametrize(
    "body, content_type", BAD_BODIES + [(b"{}", "application/json")]
)
def test_unreadable_200_body(body, content_type):
    wrapper = raw_reply(OpenAIResponsesWrapper(api_key="k"), body, content_type)
    assert wrapper.chat(HI)["error_type"] == errors.SERVER


@pytest.mark.parametrize(
    "messages, expected",
    [
        (HI, None),
        ([{"role": "user", "content": "as JSON"}], "json_object"),
        # the API does not count the instructions
        ([{"role": "system", "content": "JSON"}] + HI, None),
    ],
)
def test_json_mode_only_when_input_mentions_json(messages, expected):
    _, requests = chat(response([text("x")]), messages=messages, format="json")
    assert requests[0].get("text", {}).get("format", {}).get("type") == expected


def test_images(tmp_path):
    png, jpg = tmp_path / "a.png", tmp_path / "b.jpg"
    png.write_bytes(PNG)
    jpg.write_bytes(JPEG)
    messages = [
        {"role": "user", "content": "look", "images": [str(png), str(jpg)]},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "plain text"},
    ]
    _, requests = chat(response([text("x")]), messages=messages)
    user, called, output = requests[0]["input"]
    assert [p.get("image_url", "")[:23] for p in user["content"]] == [
        "",
        "data:image/png;base64,i",
        "data:image/jpeg;base64,",
    ]
    assert user["content"][1]["image_url"].endswith(base64.b64encode(PNG).decode())
    assert called["type"] == "function_call"
    assert output["output"] == "plain text"


@pytest.mark.parametrize(
    "reply, error_type",
    [
        (response([], "incomplete", "max_output_tokens"), errors.LENGTH),
        (response([text("a")], "incomplete", "content_filter"), errors.CONTENT_FILTER),
        (response([text("a")], "incomplete", "other"), errors.PROVIDER_SPECIFIC),
        (response([]), errors.PROVIDER_SPECIFIC),
        (response([REASONING]), errors.PROVIDER_SPECIFIC),
        (response([], "cancelled"), errors.SERVER),
        (response([], "failed"), errors.SERVER),
        (
            response([], "failed", error={"code": "server_error", "message": "m"}),
            errors.SERVER,
        ),
        (
            response([], "failed", error={"code": "rate_limit_exceeded"}),
            errors.RATE_LIMIT,
        ),
        (response([], "failed", error={"code": "invalid_prompt"}), errors.REQUEST),
        (httpx2.ReadTimeout("slow"), errors.TIMEOUT),
        (httpx2.ConnectError("down"), errors.CONNECTION),
        ((429, {"message": "q", "type": "insufficient_quota"}), errors.REQUEST),
    ],
)
def test_errors(reply, error_type):
    result, _ = chat(reply)
    assert result["error_type"] == error_type
    assert result["content"] is None
    assert "refusal" not in result


def test_failed_response_does_not_disclose_the_key():
    key = "sk-secret-0123456789"
    error = {"code": "server_error", "message": f"bad key {key}"}
    api = FakeAPI(response([], "failed", error=error))
    wrapper = api.install(OpenAIResponsesWrapper(api_key=key))
    result = wrapper.chat(HI, model="m")
    assert result["error"] == "Response failed: bad key [api key]"


def test_refusal_and_missing_usage():
    part = {"type": "refusal", "refusal": "no"}
    result, _ = chat(response([message(part)], usage=False))
    assert result["refusal"] == "no"
    assert set(result["usage"].values()) == {0}


def test_multi_round_tools_replay_output_verbatim():
    def ping(n: int) -> str:
        """Ping."""
        return f"pong {n}"

    first = [
        REASONING,
        text("Let me ping.", phase="commentary"),
        function_call("c1", "ping", '{"n": 1}'),
        function_call("c2", "ping", '{"n": 2}'),
    ]
    second = [
        {**REASONING, "id": "rs_2"},
        function_call("c3", "nope"),
    ]
    api = FakeAPI(response(first), response(second), response([text("done")]))
    llm = LLMInterface(
        model_name="m",
        client=api.install(OpenAIResponsesWrapper(api_key="k")),
        use_cache=False,
    )
    assert llm.chat(HI, tools=[create_tool(ping)], allow_json_mode=False) == "done"

    sent = api.requests[-1]["input"]
    assert sent[1:5] == first
    assert [i["output"] for i in sent[5:7]] == ["pong 1", "pong 2"]
    assert sent[7:9] == second
    assert sent[9]["call_id"] == "c3"
    assert sent[9]["output"].startswith("Error:")


def test_system_messages_and_tool_results_are_normalised():
    messages = [
        {"role": "system", "content": "one"},
        {"role": "system", "content": ""},
        {"role": "system", "content": "two"},
        {"role": "tool", "tool_call_id": "c1", "content": 7},
    ]
    instructions, items = translate_messages_for_responses(messages)
    assert instructions == "one\n\ntwo"
    assert items[0]["output"] == "7"


def test_effort_none_skips_reasoning_include():
    _, requests = chat(response([text("x")]), effort="none")
    assert requests[0]["reasoning"] == {"effort": "none"}
    assert "include" not in requests[0]


def test_tool_round_replays_encrypted_reasoning():
    def ping() -> str:
        """Ping."""
        return "pong"

    first = [REASONING, function_call("c1", "ping")]
    api = FakeAPI(response(first), response([text("done")]))
    wrapper = api.install(OpenAIResponsesWrapper(api_key="k"))
    llm = LLMInterface(model_name="m", client=wrapper, use_cache=False)
    assert llm.chat(HI, tools=[create_tool(ping)], allow_json_mode=False) == "done"
    assert api.requests[1]["include"] == ["reasoning.encrypted_content"]
    assert api.requests[1]["input"][1] == REASONING
    assert api.requests[1]["input"][1]["encrypted_content"] == "enc"


NO_INCLUDE = (400, {"message": "Encrypted content is not supported with this model."})


def test_rejected_include_is_dropped_and_remembered_per_model():
    ok = response([text("x")])
    api = FakeAPI(NO_INCLUDE, ok, ok, ok, ok)
    wrapper = api.install(OpenAIResponsesWrapper(api_key="k"))
    assert wrapper.chat(HI, model="a")["done"]
    wrapper.chat(HI, model="a")
    wrapper.reasoning_effort = "low"  # whatever the effort
    wrapper.chat(HI, model="a")
    wrapper.chat(HI, model="b")
    assert ["include" in r for r in api.requests] == [True, False, False, False, True]


class RecordingClient:
    """A client that first asks for a tool, then answers; records what it was sent."""

    state = tag_provider_items(ANTHROPIC, [{"type": "thinking", "signature": "s"}])

    def __init__(self):
        self.calls = []

    def chat(self, messages, tools=None, **kwargs):
        self.calls.append([dict(m) for m in messages])
        if len(self.calls) == 1:
            return {
                "message": {
                    "content": "Let me ping.",
                    "tool_calls": [{"id": "call_1", "name": "ping", "arguments": "{}"}],
                    PROVIDER_ITEMS: self.state,
                },
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
                "done": False,
            }
        return {
            "message": {"content": "pong!"},
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "done": True,
        }


class TestProviderItemsRoundTrip(unittest.TestCase):
    def test_tool_loop_keeps_provider_items_on_the_assistant_turn(self):
        def ping() -> str:
            """Ping."""
            return "pong"

        client = RecordingClient()
        llm = LLMInterface(model_name="m", client=client, use_cache=False)
        answer = llm.chat(
            [{"role": "user", "content": "go"}], tools=[create_tool(ping)]
        )

        self.assertEqual(answer, "pong!")
        second = client.calls[1]
        assistant = [m for m in second if m.get("role") == "assistant"][0]
        self.assertEqual(assistant[PROVIDER_ITEMS], RecordingClient.state)
        self.assertEqual(assistant["content"], "Let me ping.")
        self.assertEqual(second[-1]["role"], "tool")


if __name__ == "__main__":
    unittest.main()
