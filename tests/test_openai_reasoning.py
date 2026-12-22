"""Reasoning effort, and the parameters some models reject."""

import logging

import pytest
from test_openai import HI, TOOLS, FakeAPI, completion
from test_openai_responses import response, text

from llm_interface import errors
from llm_interface.llm_config import supports_structured_output
from llm_interface.openai import OpenAIWrapper
from llm_interface.openai_responses import OpenAIResponsesWrapper

NO_EFFORT = (
    400,
    {
        "message": "Function tools with reasoning_effort are not supported for "
        "gpt-5.6-luna in /v1/chat/completions. To use function tools, use "
        "/v1/responses or set reasoning_effort to 'none'.",
        "param": "reasoning_effort",
    },
)
NO_TEMPERATURE = (
    400,
    {
        "message": "Unsupported value: 'temperature' does not support 0.0 with this "
        "model. Only the default (1) value is supported.",
        "param": "temperature",
    },
)


def wrapper_for(api, effort=None):
    return api.install(OpenAIWrapper(api_key="k", reasoning_effort=effort))


def sent(api):
    return [(r.get("reasoning_effort"), r.get("temperature")) for r in api.requests]


def test_effort_is_forwarded():
    api = FakeAPI(completion(), completion())
    wrapper_for(api, "none").chat(HI)
    wrapper_for(api).chat(HI)
    assert sent(api) == [("none", None), (None, None)]


def test_effort_with_tools_retries_with_none_and_remembers():
    api = FakeAPI(NO_EFFORT, *[completion() for _ in range(4)])
    wrapper = wrapper_for(api, "low")
    wrapper.chat(HI, tools=TOOLS, model="a")
    wrapper.chat(HI, tools=TOOLS, model="a")
    wrapper.chat(HI, model="a")  # without tools the effort stays
    wrapper.chat(HI, tools=TOOLS, model="b")  # remembered per model
    assert [effort for effort, _ in sent(api)] == ["low", "none", "none", "low", "low"]


def test_rejected_temperature_is_dropped_warned_once_and_remembered(caplog):
    api = FakeAPI(NO_TEMPERATURE, *[completion() for _ in range(3)], NO_TEMPERATURE)
    wrapper = wrapper_for(api)
    options = {"temperature": 0.0}
    with caplog.at_level(logging.WARNING):
        assert wrapper.chat(HI, model="a", options=options)["done"]
        wrapper.chat(HI, model="a", options=options)
        wrapper.chat(HI, model="b", options=options)
    assert [t for _, t in sent(api)] == [0.0, None, None, 0.0]
    assert options == {"temperature": 0.0}
    assert caplog.text.count("temperature; leaving it out") == 1


@pytest.mark.parametrize(
    "error",
    [
        {"param": "temperature", "code": "decimal_above_max_value"},
        {"param": "response_format", "message": "bad schema key 'temperature'"},
    ],
)
def test_unrelated_temperature_rejections_are_not_retried(error):
    api = FakeAPI((400, {"message": "temperature", **error}))
    response = wrapper_for(api).chat(HI, options={"temperature": 3.0})
    assert response["error_type"] == errors.REQUEST
    assert len(api.requests) == 1


def test_temperature_is_remembered_per_effort():
    api = FakeAPI(NO_TEMPERATURE, completion(), completion())
    wrapper = wrapper_for(api, "low")
    wrapper.chat(HI, model="a", options={"temperature": 0.0})
    wrapper.reasoning_effort = "none"
    wrapper.chat(HI, model="a", options={"temperature": 0.0})
    assert sent(api)[-1] == ("none", 0.0)


def test_switching_effort_restores_the_temperature():
    api = FakeAPI(NO_TEMPERATURE, NO_EFFORT, completion(), completion(), completion())
    wrapper = wrapper_for(api)
    for _ in range(2):
        assert wrapper.chat(HI, tools=TOOLS, options={"temperature": 0.2})["done"]
    wrapper.chat(HI, options={"temperature": 0.2})
    assert sent(api) == [
        (None, 0.2),
        (None, None),
        ("none", 0.2),
        ("none", 0.2),
        (None, 0.2),
    ]


def test_temperature_dropped_for_another_effort_is_sent_with_none():
    api = FakeAPI(NO_TEMPERATURE, completion(), NO_EFFORT, completion())
    wrapper = wrapper_for(api)
    wrapper.chat(HI, options={"temperature": 0.2})
    wrapper.chat(HI, tools=TOOLS, options={"temperature": 0.2})
    assert sent(api)[2:] == [(None, None), ("none", 0.2)]


def test_temperature_rejected_with_none_too():
    api = FakeAPI(NO_EFFORT, NO_TEMPERATURE, completion(), completion())
    wrapper = wrapper_for(api, "low")
    for _ in range(2):
        response = wrapper.chat(
            HI, tools=TOOLS, model="a", options={"temperature": 0.0}
        )
        assert response["done"]
    assert sent(api)[2:] == [("none", None), ("none", None)]


def test_an_unhandled_rejection_of_the_retry_reports_the_first_error():
    no_none = (400, {"message": "'none' is unsupported", "param": "reasoning_effort"})
    api = FakeAPI(NO_EFFORT, no_none, completion())
    wrapper = wrapper_for(api, "low")
    response = wrapper.chat(HI, tools=TOOLS)
    assert "use /v1/responses" in response["error"]
    wrapper.chat(HI, tools=TOOLS)
    assert sent(api)[-1] == ("low", None)


def test_rejected_temperature_is_remembered_per_model_and_effort_in_responses():
    api = FakeAPI(NO_TEMPERATURE, response([text("x")]), response([text("x")]))
    wrapper = api.install(OpenAIResponsesWrapper(api_key="k", reasoning_effort="low"))
    wrapper.chat(HI, model="a", options={"temperature": 0.3})
    wrapper.reasoning_effort = "none"
    wrapper.chat(HI, model="a", options={"temperature": 0.3})
    assert [r.get("temperature") for r in api.requests] == [0.3, None, 0.3]


def test_nothing_is_remembered_when_the_retry_fails():
    api = FakeAPI(NO_TEMPERATURE, (500, {"message": "boom"}), completion())
    wrapper = wrapper_for(api)
    response = wrapper.chat(HI, options={"temperature": 0.0})
    assert response["error_type"] == errors.SERVER
    wrapper.chat(HI, options={"temperature": 0.0})
    assert sent(api)[-1] == (None, 0.0)


@pytest.mark.parametrize(
    "rejection, effort", [(NO_EFFORT, "none"), ((400, {"message": "other"}), "low")]
)
def test_other_rejections_are_not_retried(rejection, effort):
    api = FakeAPI(rejection)
    response = wrapper_for(api, effort).chat(
        HI, tools=TOOLS, options={"temperature": 0.0}
    )
    assert response["error_type"] == errors.REQUEST
    assert len(api.requests) == 1


def test_supports_structured_output():
    for name in ("gpt-5", "gpt-5.6-luna", "gpt-6", "gpt-4o"):
        assert supports_structured_output(name), name
    assert not supports_structured_output("gpt-3.5-turbo")


def test_a_temperature_complaint_naming_the_effort_keeps_the_effort():
    message = "'temperature' is not supported with this reasoning_effort."
    api = FakeAPI((400, {"message": message}), completion())
    wrapper_for(api, "low").chat(HI, tools=TOOLS, options={"temperature": 0.2})
    assert sent(api)[-1] == ("low", None)


@pytest.mark.parametrize(
    "error",
    [
        {"message": "Invalid reasoning_effort value."},
        {"message": "temperature", "code": "decimal_below_min_value"},
    ],
)
def test_bad_values_are_not_retried(error):
    api = FakeAPI((400, error))
    response = wrapper_for(api, "low").chat(
        HI, tools=TOOLS, options={"temperature": -1.0}
    )
    assert response["error_type"] == errors.REQUEST
    assert len(api.requests) == 1
