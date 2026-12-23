import unittest
from typing import Dict
from unittest.mock import patch

from pydantic import BaseModel, Field, field_validator

from llm_interface import ModelError, ProviderError
from llm_interface.llm_interface import LLMInterface
from llm_interface.llm_tool import create_tool
from llm_interface.testing.helpers import MockCache

MESSAGES = [{"role": "user", "content": "q"}]


class Answer(BaseModel):
    value: int = Field(alias="Value")


class Scores(BaseModel):
    scores: Dict[str, int]


class Client:
    def __init__(self, *contents):
        self.contents = list(contents)
        self.calls = 0

    def chat(self, messages, tools=None, **kwargs):
        self.calls += 1
        return {
            "message": {"content": self.contents.pop(0)},
            "usage": {"prompt_tokens": None, "completion_tokens": None},
        }


def interface(client, cache=None, **kwargs):
    llm = LLMInterface(
        model_name="m",
        client=client,
        use_cache=False,
        support_structured_outputs=True,
        **kwargs,
    )
    llm.disk_cache = cache or MockCache()
    return llm


class TestResponseCache(unittest.TestCase):
    def test_answer_that_does_not_fit_the_schema_is_not_stored(self):
        good = '{"Value": 1}'
        llm = interface(Client("no json", good))
        self.assertEqual(llm.chat(MESSAGES, response_schema=Answer), "no json")
        self.assertEqual(llm.disk_cache.store, {})
        for _ in range(2):
            self.assertEqual(llm.chat(MESSAGES, response_schema=Answer), good)
        self.assertEqual(llm.client.calls, 2)

    def test_empty_answers_are_not_stored(self):
        llm = interface(Client(None, "", " \n", "text"))
        for expected in (None, "", "", "text", "text"):
            self.assertEqual(llm.chat(MESSAGES), expected)
            self.assertEqual(len(llm.disk_cache.store), 1 if expected else 0)
        self.assertEqual(llm.client.calls, 4)

    def test_stored_entry_that_does_not_fit_is_a_miss(self):
        llm = interface(Client('{"scores": {"a": 1}}', '{"Value": 1}'))
        llm.chat(MESSAGES, response_schema=Scores)
        # same prompt, other schema
        response = llm.chat(MESSAGES, response_schema=Answer)
        self.assertEqual(response, '{"Value": 1}')

    def test_stored_model_objects(self):
        """Entries written by versions before 0.3.0."""

        class OldAnswer(BaseModel):
            value: str = Field(alias="Value")

        class Hidden(Answer):
            note: str = Field("", exclude=True)

        fresh = '{"Value": 2, "scores": {"a": 1}}'
        for schema, stored, expected in (
            (Answer, Answer(Value=1), '{"Value":1}'),
            # the class changed, or is another one, since the entry was written
            (Answer, Answer.model_construct(value="1"), fresh),
            (Answer, OldAnswer(Value="1"), fresh),
            (Answer, Answer.model_construct(), fresh),
            (Answer, Scores(scores={}), fresh),
            # converting it would lose the excluded value
            (Hidden, Hidden(Value=1, note="n"), fresh),
            # open-ended, and not asked for
            (Scores, Scores(scores={}), fresh),
            (None, Answer(Value=1), fresh),
        ):
            with self.subTest(schema=schema, stored=stored):
                llm = interface(Client(fresh))
                key = llm._create_prompt_hash("m", "userq", "")
                llm.disk_cache.set(key, {"message": {"content": stored}})
                response = llm.chat(MESSAGES, response_schema=schema)
                self.assertEqual(response, expected)
                self.assertEqual(llm.client.calls, 1 if expected is fresh else 0)

    def test_stored_cut_off_answer_is_a_miss(self):
        call = {"id": "1", "name": "f", "arguments": "{}"}
        for entry, is_hit in (
            ({"message": {"content": "cut o"}, "done": False}, False),
            ({"message": {"content": "whole"}, "done": True}, True),
            ({"message": {"content": "unknown"}}, True),
            # an answer although the model also asked for a tool again
            ({"message": {"content": "a", "tool_calls": [call]}, "done": False}, True),
        ):
            with self.subTest(entry=entry):
                llm = interface(Client("fresh"))
                key = llm._create_prompt_hash("m", "userq", "")
                llm.disk_cache.set(key, entry)
                expected = entry["message"]["content"] if is_hit else "fresh"
                self.assertEqual(llm.chat(MESSAGES), expected)

        llm = interface(Client())
        llm.disk_cache.set(key, {"refusal": "no", "content": None, "done": False})
        with self.assertRaisesRegex(ModelError, "no"):
            llm.chat(MESSAGES)

    def test_unreadable_entry_is_a_miss(self):
        llm = interface(Client("text"))
        with patch.object(llm.disk_cache, "get", side_effect=AttributeError("gone")):
            self.assertEqual(llm.chat(MESSAGES), "text")

    def test_validator_that_fails_unexpectedly_is_not_an_answer(self):
        class Fragile(BaseModel):
            value: int

            @field_validator("value")
            @classmethod
            def check(cls, value):
                raise RuntimeError("bug in a validator")

        llm = interface(Client('{"value": 1}'))
        response = llm.chat(MESSAGES, response_schema=Fragile)
        self.assertEqual(response, '{"value": 1}')
        self.assertEqual(llm.disk_cache.store, {})

    def test_answer_without_the_injected_thinking_is_stored(self):
        llm = interface(Client('{"scores": {"a": 1}}'), requires_thinking=True)
        for _ in range(2):
            result = llm.generate_pydantic(prompt_template="q", output_schema=Scores)
            self.assertEqual(result, Scores(scores={"a": 1}))
        self.assertEqual(llm.client.calls, 1)

    def test_plain_text_with_an_unused_schema_is_stored(self):
        llm = interface(Client("prose"))
        for _ in range(2):
            llm.chat(MESSAGES, response_schema=Answer, allow_json_mode=False)
        self.assertEqual(llm.client.calls, 1)

    def test_effort_is_part_of_the_key_only_when_set(self):
        cache = MockCache()
        interface(Client("default"), cache).chat(MESSAGES)
        (key,) = cache.store
        # the key other versions used for the same request
        llm = interface(Client())
        self.assertEqual(key, llm._create_prompt_hash("m", "userq", ""))

        high = interface(Client("high"), cache, effort="high")
        low = interface(Client("low"), cache, effort="low")
        self.assertEqual(high.chat(MESSAGES), "high")
        self.assertEqual(low.chat(MESSAGES), "low")
        self.assertNotEqual(
            llm._create_prompt_hash("m", "q", "", effort="high"),
            llm._create_prompt_hash("m", "q", "", cache_salt="high"),
        )

    def test_thinking_is_part_of_the_key_only_when_set(self):
        keys = []
        for thinking in (
            None,
            {"type": "enabled", "budget": 1},
            {"budget": 1, "type": "enabled"},
            {"type": "adaptive"},
        ):
            llm = interface(Client("x"), thinking=thinking)
            llm.chat(MESSAGES)
            keys.extend(llm.disk_cache.store)
        self.assertEqual(keys[0], llm._create_prompt_hash("m", "userq", ""))
        self.assertEqual(keys[1], keys[2])
        self.assertEqual(len(set(keys)), 3)


class TestForcedFinalAnswer(unittest.TestCase):
    def _chat(self, final_content):
        def ping() -> str:
            """Ping."""
            return "pong"

        class ToolHappyClient:
            def chat(self, messages, tools=None, **kwargs):
                final = kwargs.get("tool_choice") == "none"
                return {
                    "message": {
                        "content": final_content if final else "",
                        "tool_calls": [{"id": "1", "name": "ping", "arguments": "{}"}],
                    }
                }

        llm = interface(ToolHappyClient(), max_tool_rounds=1)
        try:
            return llm.chat(MESSAGES, tools=[create_tool(ping)])
        finally:
            self.stored = llm.disk_cache.store

    def test_only_tool_calls_is_an_error(self):
        for content in (None, "", "\n"):
            with self.subTest(content=content):
                with self.assertRaisesRegex(ModelError, "final answer") as context:
                    self._chat(content)
                self.assertNotIsInstance(context.exception, ProviderError)
                self.assertEqual(self.stored, {})

    def test_text_next_to_tool_calls_is_an_answer(self):
        self.assertEqual(self._chat("done"), "done")


if __name__ == "__main__":
    unittest.main()
