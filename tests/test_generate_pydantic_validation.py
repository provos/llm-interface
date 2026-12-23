import unittest
from typing import List

from pydantic import BaseModel, ConfigDict, Field

from llm_interface import ProviderError, errors
from llm_interface.llm_interface import LLMInterface
from llm_interface.llm_tool import create_tool


class Answer(BaseModel):
    value: int


class AlwaysAnswers:
    """A client that returns a well-formed answer every time."""

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools=None, **kwargs):
        self.calls += 1
        return {
            "message": {"content": '{"value": 1}'},
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "done": True,
        }


class TestValidationExhausted(unittest.TestCase):
    def test_returns_none_when_every_attempt_fails_validation(self):
        client = AlwaysAnswers()
        llm = LLMInterface(
            model_name="m",
            client=client,
            use_cache=False,
            support_structured_outputs=True,
        )
        result = llm.generate_pydantic(
            prompt_template="q",
            output_schema=Answer,
            extra_validation=lambda r: "still wrong",
        )
        self.assertIsNone(result)
        self.assertEqual(client.calls, 3)

    def test_returns_the_answer_once_validation_passes(self):
        client = AlwaysAnswers()
        llm = LLMInterface(
            model_name="m",
            client=client,
            use_cache=False,
            support_structured_outputs=True,
        )
        seen = []

        def validate(r):
            seen.append(r)
            return None if len(seen) >= 2 else "not yet"

        result = llm.generate_pydantic(
            prompt_template="q", output_schema=Answer, extra_validation=validate
        )
        self.assertEqual(result, Answer(value=1))
        self.assertEqual(client.calls, 2)


class Replies:
    """A client that returns the given responses in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def chat(self, messages, tools=None, **kwargs):
        self.requests.append(messages)
        return self.responses.pop(0)


def text(content):
    return {"message": {"content": content}}


def generate(client, schema=Answer, tools=None, system="", **flags):
    flags.setdefault("support_structured_outputs", True)
    llm = LLMInterface(
        model_name="m", client=client, use_cache=False, max_retries=0, **flags
    )
    return llm.generate_pydantic(
        prompt_template="q", output_schema=schema, tools=tools, system=system
    )


class TestTolerantParsing(unittest.TestCase):
    def test_fences_and_prose_do_not_cost_another_request(self):
        for content in (
            '```json\n{"value": 1}\n```',
            '```\n{"value": 1}\n```',
            'Here you go:\n{"value": 1}\nAnything else?',
        ):
            for structured in (True, False):
                with self.subTest(content=content, structured=structured):
                    client = Replies(text(content))
                    result = generate(client, support_structured_outputs=structured)
                    self.assertEqual(result, Answer(value=1))

    def test_stray_braces_are_not_an_all_defaults_answer(self):
        class Defaults(BaseModel):
            items: List[str] = []

        client = Replies(text("I cannot help with that. {}"), text('{"items": ["a"]}'))
        self.assertEqual(generate(client, Defaults), Defaults(items=["a"]))
        # without the prose it is what the model answered
        self.assertEqual(generate(Replies(text("{}")), Defaults), Defaults())

    def test_model_objects_are_still_accepted(self):
        self.assertEqual(generate(Replies(text(Answer(value=1)))), Answer(value=1))

    def test_missing_content_is_retried(self):
        for structured in (True, False):
            with self.subTest(structured=structured):
                client = Replies(text(None), text('{"value": 1}'))
                result = generate(client, support_structured_outputs=structured)
                self.assertEqual(result, Answer(value=1))


class TestSystemPrompt(unittest.TestCase):
    def test_none_sends_no_system_message(self):
        for system, roles in ((None, ["user"]), ("", ["system", "user"])):
            with self.subTest(system=system):
                client = Replies(text('{"value": 1}'))
                self.assertEqual(generate(client, system=system), Answer(value=1))
                self.assertEqual([m["role"] for m in client.requests[0]], roles)


class TestErrorPropagation(unittest.TestCase):
    def test_provider_failures_reach_the_caller(self):
        for error_type in (
            errors.TIMEOUT,
            errors.CONNECTION,
            errors.RATE_LIMIT,
            errors.SERVER,
            errors.REQUEST,
            errors.HTTP,
        ):
            with self.subTest(error_type=error_type):
                client = Replies({"error": "down", "error_type": error_type})
                with self.assertRaises(ProviderError) as context:
                    generate(client)
                self.assertEqual(context.exception.error_type, error_type)
                self.assertIn("down", str(context.exception))
                self.assertEqual(len(client.requests), 1)

    def test_bad_answers_are_asked_for_again(self):
        for failure in (
            {"error": "e"},
            {"error": "e", "error_type": errors.LENGTH},
            {"error": "e", "error_type": errors.CONTENT_FILTER},
            {"error": "e", "error_type": errors.PROVIDER_SPECIFIC},
            {"refusal": "e", "content": None},
        ):
            with self.subTest(failure=failure):
                client = Replies(failure, text('{"value": 1}'))
                self.assertEqual(generate(client), Answer(value=1))
                self.assertIsNone(generate(Replies(*[failure] * 3)))

    def test_retries_continue_after_the_tool_calls(self):
        def ping() -> str:
            """Ping."""
            return "pong"

        tool_call = {
            "message": {
                "content": "",
                "tool_calls": [{"id": "1", "name": "ping", "arguments": "{}"}],
            }
        }
        for failure in ({"error": "e", "error_type": errors.LENGTH}, text("prose")):
            with self.subTest(failure=failure):
                client = Replies(tool_call, failure, text('{"value": 1}'))
                result = generate(client, tools=[create_tool(ping)])
                self.assertEqual(result, Answer(value=1))
                self.assertEqual(
                    [m["role"] for m in client.requests[-1]],
                    ["system", "user", "assistant", "tool", "assistant", "user"],
                )


class TestInjectedThinking(unittest.TestCase):
    class Aliased(BaseModel):
        model_config = ConfigDict(extra="allow")
        value: int = Field(alias="Value", description="The value")

    def test_aliased_fields(self):
        expected = self.Aliased(Value=1)
        schemas = []

        class ObjectClient:
            def chat(self, messages, response_schema, **kwargs):
                schemas.append(response_schema)
                return text(response_schema(thinking="hm", Value=1))

        for client in (
            Replies(text('{"thinking": "hm", "Value": 1}')),
            Replies(text('{"Value": 1}')),
            ObjectClient(),
        ):
            with self.subTest(client=type(client).__name__):
                result = generate(client, self.Aliased, requires_thinking=True)
                self.assertIs(type(result), self.Aliased)
                self.assertEqual(result.model_dump(), expected.model_dump())

        # the model is asked for the names that validation expects
        properties = schemas[0].model_json_schema()["properties"]
        self.assertEqual(list(properties), ["thinking", "Value"])
        self.assertEqual(properties["Value"]["description"], "The value")


if __name__ == "__main__":
    unittest.main()
