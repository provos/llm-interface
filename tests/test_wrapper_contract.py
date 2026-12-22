"""What every hosted provider's wrapper must do, whatever its API looks like.

Each wrapper runs with its real SDK or HTTP client over the fake transport of its own
test module, and is driven through LLMInterface where possible.
"""

import base64
import copy
import json
import logging
from types import SimpleNamespace
from typing import Dict, List

import pytest
import test_anthropic
import test_gemini
import test_openai
import test_openai_responses
import test_openrouter
from pydantic import BaseModel
from test_openai_reasoning import NO_TEMPERATURE

from llm_interface import ModelError, ProviderError, errors
from llm_interface.llm_interface import LLMInterface
from llm_interface.llm_tool import tool
from llm_interface.openai import OpenAIWrapper
from llm_interface.openai_responses import OpenAIResponsesWrapper
from llm_interface.testing.helpers import MockCache
from llm_interface.token_usage import TokenUsage

KEY = "sk-secret-0123456789"
MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hello"},
]


class Address(BaseModel):
    city: str
    zip_code: str = ""


class Person(BaseModel):
    name: str
    addresses: List[Address]


class Scores(BaseModel):
    scores: Dict[str, int]


PERSON = Person(name="Ann", addresses=[Address(city="Oslo")])


@tool(name="lookup")
def lookup(person: str) -> str:
    """Looks up a person.

    Args:
        person: the name
    """
    if person == "nobody":
        raise KeyError(person)
    return f"found {person}"


def state(number: int) -> str:
    """What a provider wants back verbatim after tool round ``number``."""
    return base64.b64encode(f"state of round {number}".encode()).decode()


# Every entry below says how to put a wrapper on its fake transport and how the
# provider spells the same few replies: connect(key, replies) returns the wrapper,
# a function for the request bodies so far, and one for the headers of the last request.


def _anthropic():
    api = test_anthropic

    def connect(key, replies):
        fake = api.FakeApi(*replies)
        wrapper = fake.wrapper(api_key=key)
        return wrapper, lambda: fake.bodies, lambda: fake.requests[-1].headers

    return SimpleNamespace(
        connect=connect,
        model="claude-opus-5-6",
        answer=lambda text: api.reply(api.text(text)),
        calls=lambda number, *names: api.reply(
            {"type": "thinking", "thinking": "", "signature": state(number)},
            *(api.tool_use(f"{number}-{n}", "lookup", person=n) for n in names),
            stop_reason="tool_use",
        ),
        too_long=lambda text: api.reply(api.text(text), stop_reason="max_tokens"),
        refusal=lambda: api.reply(stop_reason="refusal"),
        failure=lambda status, message: api.failure(status, "", message=message),
        temperature_rejection=None,  # never sent
    )


def _openai_api(wrapper_class, **replies):
    def connect(key, replies):
        fake = test_openai.FakeAPI(*replies)
        wrapper = fake.install(wrapper_class(api_key=key))
        return wrapper, lambda: fake.requests, lambda: fake.last_headers

    return SimpleNamespace(
        connect=connect,
        model="gpt-6-luna",
        failure=lambda status, message: (status, {"message": message}),
        temperature_rejection=NO_TEMPERATURE,
        **replies,
    )


def _openai():
    api = test_openai
    return _openai_api(
        OpenAIWrapper,
        answer=api.completion,
        # chat completions have no state besides the calls
        calls=lambda number, *names: api.completion(
            None,
            "tool_calls",
            tool_calls=[
                api.call(f"{state(number)}-{n}", "lookup", json.dumps({"person": n}))
                for n in names
            ],
        ),
        too_long=lambda text: api.completion(text, "length"),
        refusal=lambda: api.completion(None, refusal="no"),
    )


def _openai_responses():
    api = test_openai_responses
    return _openai_api(
        OpenAIResponsesWrapper,
        answer=lambda text: api.response([api.text(text)]),
        calls=lambda number, *names: api.response(
            [
                {**api.REASONING, "encrypted_content": state(number)},
                *(
                    api.function_call(
                        f"{number}-{n}", "lookup", json.dumps({"person": n})
                    )
                    for n in names
                ),
            ]
        ),
        too_long=lambda text: api.response(
            [api.text(text)], "incomplete", "max_output_tokens"
        ),
        refusal=lambda: api.response(
            [api.message({"type": "refusal", "refusal": "no"})]
        ),
    )


def _gemini():
    api = test_gemini

    def connect(key, replies):
        fake = api.FakeGemini(api_key=key)
        fake.replies = list(replies)
        return (
            fake.wrapper,
            lambda: [json.loads(r.content) for r in fake.requests],
            lambda: fake.requests[-1].headers,
        )

    def reply(*parts, **kwargs):
        return 200, api.candidate(*parts, **kwargs)

    return SimpleNamespace(
        connect=connect,
        model="gemini-3.8-flash",
        answer=lambda text: reply(api.text(text)),
        calls=lambda number, *names: reply(
            *(
                api.call("lookup", {"person": n}, f"{number}-{n}", state(number))
                for n in names
            )
        ),
        too_long=lambda text: reply(api.text(text), finish_reason="MAX_TOKENS"),
        refusal=lambda: reply(finish_reason="SAFETY"),
        failure=lambda status, message: (
            status,
            api.api_error(status, "X", message=message),
        ),
        temperature_rejection=None,  # not sent to current models
    )


def _openrouter():
    api = test_openrouter

    def connect(key, replies):
        wrapper, transport = api.make_wrapper(*replies, api_key=key)
        return wrapper, transport.bodies, lambda: transport.requests[-1][0].headers

    return SimpleNamespace(
        connect=connect,
        model="anthropic/claude-opus-5.6",
        answer=api.answer,
        calls=lambda number, *names: api.answer(
            None,
            "tool_calls",
            tool_calls=[
                api.call(f"{number}-{n}", "lookup", json.dumps({"person": n}))
                for n in names
            ],
            reasoning_details=[{"type": "reasoning.encrypted", "data": state(number)}],
        ),
        too_long=lambda text: api.answer(text, "length"),
        refusal=lambda: api.answer(None, refusal="no"),
        failure=lambda status, message: (
            status,
            {"error": {"code": status, "message": message}},
        ),
        temperature_rejection=api.ROUTING_404,
    )


@pytest.fixture(
    params=[_anthropic, _openai, _openai_responses, _gemini, _openrouter],
    ids=lambda provider: provider.__name__[1:],
)
def provider(request):
    return request.param()


@pytest.fixture
def connect(provider, tmp_path):
    """An LLMInterface that gets the given replies, and its request bodies."""

    def connect(*replies, key=KEY):
        wrapper, bodies, _ = provider.connect(key, replies)
        llm = LLMInterface(
            model_name=provider.model,
            client=wrapper,
            log_dir=str(tmp_path),
            use_cache=False,
            support_structured_outputs=True,
            max_retries=2,
            retry_delay=0,
        )
        llm.disk_cache = MockCache()
        return llm, bodies

    return connect


def test_plain_answer_is_returned_and_cached(provider, connect):
    llm, bodies = connect(provider.answer("hello"))
    messages = copy.deepcopy(MESSAGES)
    assert [llm.chat(messages) for _ in range(2)] == ["hello", "hello"]
    assert len(bodies()) == 1
    assert messages == MESSAGES


def test_response_shape(provider, connect):
    llm, _ = connect(
        provider.answer("hello"), provider.calls(1, "Ann"), provider.too_long("he")
    )
    answer, calls, error = (
        llm.client.chat(messages=MESSAGES, model=provider.model) for _ in range(3)
    )

    assert answer["message"] == {"content": "hello"} and answer["done"] is True
    assert calls["message"]["content"] == "" and calls["done"] is False
    (tool_call,) = calls["message"]["tool_calls"]
    assert tool_call.keys() == {"id", "name", "arguments"}
    assert error["content"] is None and error["done"] is False
    for response in (answer, calls, error):
        assert response["usage"].keys() == TokenUsage.model_fields.keys()
        assert all(type(count) is int for count in response["usage"].values())


@pytest.mark.parametrize("expected", [PERSON, Scores(scores={"a": 1})])
def test_structured_answer(provider, connect, expected):
    llm, bodies = connect(provider.answer(expected.model_dump_json()))
    assert llm.generate_pydantic("Who?", type(expected), system="s") == expected
    (body,) = bodies()
    assert list(type(expected).model_fields)[0] in json.dumps(body)


def test_tool_rounds_replay_the_provider_state(provider, connect):
    llm, bodies = connect(
        provider.calls(1, "Ann", "nobody"),
        provider.calls(2, "Bob"),
        provider.answer(PERSON.model_dump_json()),
    )
    messages = copy.deepcopy(MESSAGES)
    answer = llm.chat(messages, tools=[lookup], response_schema=Person)

    assert Person.model_validate_json(answer) == PERSON
    assert messages == MESSAGES
    first, second, third = (json.dumps(body) for body in bodies())
    assert state(1) not in first
    assert state(1) in second and state(2) not in second
    assert state(1) in third and state(2) in third
    assert "found Ann" in second and "Error: " in second
    assert "found Ann" in third and "found Bob" in third
    assert "provider_items" not in third


@pytest.mark.parametrize(
    "bad",
    [
        # complete JSON, so only the provider's word says that it is not
        lambda provider: provider.too_long(PERSON.model_dump_json()),
        lambda provider: provider.answer(""),
        lambda provider: provider.refusal(),
    ],
    ids=["too_long", "empty", "refusal"],
)
def test_unusable_answer_is_never_returned_or_cached(provider, connect, bad):
    llm, _ = connect(bad(provider))
    with pytest.raises(ModelError) as raised:
        llm.chat(MESSAGES, response_schema=Person)
    assert not isinstance(raised.value, ProviderError)
    # a refusal may be stored, but only as a refusal
    assert all("refusal" in entry for entry in llm.disk_cache.store.values())

    llm, bodies = connect(bad(provider), bad(provider), bad(provider))
    assert llm.generate_pydantic("Who?", Person) is None
    assert len(bodies()) == 3

    llm, _ = connect(bad(provider), provider.answer(PERSON.model_dump_json()))
    assert llm.generate_pydantic("Who?", Person) == PERSON


def test_only_llm_interface_retries(provider, connect):
    llm, bodies = connect(*(provider.failure(503, "busy") for _ in range(9)))
    with pytest.raises(ProviderError) as raised:
        llm.generate_pydantic("Who?", Person)
    assert raised.value.error_type == errors.SERVER
    assert len(bodies()) == 1 + llm.max_retries

    llm, bodies = connect(provider.failure(503, "busy"), provider.answer("hello"))
    assert llm.chat(MESSAGES) == "hello"
    assert len(bodies()) == 2


def test_rejected_key_fails_at_once_and_is_not_disclosed(provider, connect, caplog):
    caplog.set_level(logging.DEBUG)
    llm, bodies = connect(provider.failure(401, f"bad key {KEY}, sorry"))
    with pytest.raises(ProviderError, match="bad key .*, sorry") as raised:
        llm.generate_pydantic("Who?", Person)
    assert raised.value.error_type == errors.REQUEST
    assert len(bodies()) == 1
    assert KEY not in str(raised.value)
    assert "bad key" in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize(
    "status, error_type",
    [
        (400, errors.REQUEST),
        (402, errors.REQUEST),
        (403, errors.REQUEST),
        (404, errors.REQUEST),
        (422, errors.REQUEST),
        (408, errors.TIMEOUT),
        (504, errors.TIMEOUT),
        (409, errors.SERVER),
        (429, errors.RATE_LIMIT),
        (500, errors.SERVER),
        (529, errors.SERVER),
    ],
)
def test_error_types(provider, connect, status, error_type):
    llm, _ = connect(provider.failure(status, "failed"))
    response = llm.client.chat(messages=MESSAGES, model=provider.model)
    assert response["error_type"] == error_type
    assert "failed" in response["error"]
    assert response["content"] is None and response["usage"] is None


def test_temperature_never_fails_a_call(provider, connect, caplog):
    rejection = provider.temperature_rejection
    replies = [provider.answer("hello"), provider.answer("again")]
    llm, bodies = connect(*([rejection] if rejection else []), *replies)
    assert llm.chat(MESSAGES, temperature=0.3) == "hello"
    assert '"temperature"' not in json.dumps(bodies()[-1])

    # the model is known by now
    sent = len(bodies())
    assert llm.chat(MESSAGES, temperature=0.4) == "again"
    assert len(bodies()) == sent + 1
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "temperature" in warnings[0].getMessage()


def test_key_is_stripped(provider):
    wrapper, _, headers = provider.connect(f" {KEY}\n", [provider.answer("hello")])
    answer = wrapper.chat(messages=MESSAGES, model=provider.model)
    assert answer["message"]["content"] == "hello"
    assert {KEY, f"Bearer {KEY}"} & set(headers().values())


@pytest.mark.parametrize("key", ["sec\nret", "sec\x00ret", "s\u00e9cret"])
def test_unusable_key_is_refused_without_quoting_it(connect, key):
    with pytest.raises(ValueError, match="invalid characters") as raised:
        connect(key=key)
    assert key not in str(raised.value) and repr(key)[1:-1] not in str(raised.value)
