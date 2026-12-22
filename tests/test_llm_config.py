import unittest
from unittest.mock import patch  # Added patch

# Added llm_from_config import
from llm_interface.llm_config import llm_from_config, supports_structured_output


class TestLLMConfig(unittest.TestCase):
    def test_current_and_unknown_models_support_structured_outputs(self):
        for model in (
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4o-mini-2024-07-18",
            "gpt-4o-2024-08-06",
            "gpt-4.1",
            "gpt-4.1-mini-2025-04-14",
            "gpt-5",
            "gpt-5.6-luna",
            "gpt-10-ultra-2030-01-01",
            "o1",
            "o1-2024-12-17",
            "o3",
            "o3-mini",
            "o4-mini",
            "ft:gpt-4o-mini-2024-07-18:org::id",
            "unknown-model",
        ):
            with self.subTest(model=model):
                self.assertTrue(supports_structured_output(model))

    def test_legacy_models_do_not_support_structured_outputs(self):
        for model in (
            "gpt-3.5-turbo",
            "gpt-4",
            "gpt-4-0613",
            "gpt-4-turbo",
            "gpt-4o-2024-05-13",
            "o1-mini",
            "o1-mini-2024-09-12",
            "o1-preview",
            "ft:gpt-3.5-turbo-0125:org::id",
            "ft:gpt-4:org::id",
        ):
            with self.subTest(model=model):
                self.assertFalse(supports_structured_output(model))

    @patch("llm_interface.llm_config.os.getenv", return_value="key")
    def test_settings_reach_every_hosted_provider(self, _):
        for provider, extra in (
            ("openai", {}),
            ("openai", {"openai_api": "chat"}),
            ("anthropic", {}),
            ("gemini", {}),
            ("openrouter", {}),
        ):
            with self.subTest(provider=provider, **extra):
                llm = llm_from_config(
                    provider=provider,
                    model_name="m",
                    effort="high",
                    timeout=12.0,
                    max_tool_rounds=9,
                    **extra,
                )
                wrapper = llm.client
                self.assertEqual(llm.effort, "high")
                self.assertEqual(llm.max_tool_rounds, 9)
                self.assertEqual(wrapper.max_tokens, 16384)
                effort = getattr(wrapper, "effort", None) or wrapper.reasoning_effort
                self.assertEqual(effort, "high")
                if provider == "openrouter":
                    self.assertEqual(wrapper.timeout, 12.0)
                elif provider != "gemini":
                    self.assertEqual(wrapper.client.timeout, 12.0)
                    # LLMInterface owns the retries
                    self.assertEqual(wrapper.client.max_retries, 0)

    @patch("llm_interface.llm_config.os.getenv", return_value="key")
    def test_thinking_reaches_the_cache_key_for_anthropic_only(self, _):
        thinking = {"type": "adaptive"}
        for provider, expected in (("anthropic", thinking), ("openai", None)):
            with self.subTest(provider=provider):
                llm = llm_from_config(
                    provider=provider, model_name="m", thinking=thinking
                )
                self.assertEqual(llm.thinking, expected)

    @patch("llm_interface.llm_config.os.getenv", return_value="key")
    @patch("llm_interface.llm_config.GeminiWrapper")
    def test_timeout_reaches_gemini(self, mock_wrapper, _):
        llm_from_config(provider="gemini", model_name="m", timeout=12.0)
        self.assertEqual(mock_wrapper.call_args.kwargs["timeout"], 12.0)

    @patch("llm_interface.llm_config.os.getenv")
    def test_support_flags_defaults(self, mock_getenv):
        """Test the default support flags set by llm_from_config for various providers."""
        # Mock getenv to return a dummy API key for providers that require it
        mock_getenv.return_value = "dummy_api_key"

        # OpenAI - Supports structured, supports JSON
        llm_openai_struct = llm_from_config(
            provider="openai", model_name="gpt-4o-2024-08-06"
        )
        self.assertTrue(llm_openai_struct.support_structured_outputs)
        self.assertTrue(llm_openai_struct.support_json_mode)

        # OpenAI - Does NOT support structured, supports JSON
        llm_openai_no_struct = llm_from_config(
            provider="openai", model_name="gpt-4o-2024-05-13"
        )
        self.assertFalse(llm_openai_no_struct.support_structured_outputs)
        self.assertTrue(llm_openai_no_struct.support_json_mode)

        # OpenAI - o1-mini (special case) - No structured, No JSON
        llm_openai_o1_mini = llm_from_config(provider="openai", model_name="o1-mini")
        self.assertFalse(
            llm_openai_o1_mini.support_structured_outputs
        )  # supports_structured_output returns False
        self.assertFalse(
            llm_openai_o1_mini.support_json_mode
        )  # Explicitly set to False in llm_config

        # Anthropic - supports both JSON mode and structured outputs via
        # client.messages.parse (AnthropicWrapper)
        llm_anthropic = llm_from_config(
            provider="anthropic", model_name="claude-3-opus-20240229"
        )
        self.assertTrue(llm_anthropic.support_json_mode)
        self.assertTrue(llm_anthropic.support_structured_outputs)

        # Gemini - Supports JSON, Supports Structured
        llm_gemini = llm_from_config(provider="gemini", model_name="gemini-pro")
        self.assertTrue(llm_gemini.support_json_mode)
        self.assertTrue(llm_gemini.support_structured_outputs)

        # OpenRouter - Supports JSON, Supports Structured
        llm_openrouter = llm_from_config(
            provider="openrouter", model_name="google/gemini-flash-1.5"
        )
        self.assertTrue(llm_openrouter.support_json_mode)
        self.assertTrue(llm_openrouter.support_structured_outputs)

        # Ollama - Supports JSON, Supports Structured
        llm_ollama = llm_from_config(provider="ollama", model_name="llama3")
        self.assertTrue(llm_ollama.support_json_mode)
        self.assertTrue(llm_ollama.support_structured_outputs)

    @patch("llm_interface.llm_config.os.getenv")
    def test_support_flags_override_true(self, mock_getenv):
        """Test overriding support flags to True."""
        mock_getenv.return_value = "dummy_api_key"

        # Override Anthropic (defaults: json=False, structured=False)
        llm_anthropic = llm_from_config(
            provider="anthropic",
            model_name="claude-3-opus-20240229",
            json_mode=True,  # Override
            structured_outputs=True,  # Override
        )
        self.assertTrue(llm_anthropic.support_json_mode)
        self.assertTrue(llm_anthropic.support_structured_outputs)

        # Override OpenAI o1-mini (defaults: json=False, structured=False)
        llm_o1_mini = llm_from_config(
            provider="openai",
            model_name="o1-mini",
            json_mode=True,  # Override
            structured_outputs=True,  # Override
        )
        self.assertTrue(llm_o1_mini.support_json_mode)
        self.assertTrue(llm_o1_mini.support_structured_outputs)

    @patch("llm_interface.llm_config.os.getenv")
    def test_support_flags_override_false(self, mock_getenv):
        """Test overriding support flags to False."""
        mock_getenv.return_value = "dummy_api_key"

        # Override Ollama (defaults: json=True, structured=True)
        llm_ollama = llm_from_config(
            provider="ollama",
            model_name="llama3",
            json_mode=False,  # Override
            structured_outputs=False,  # Override
        )
        self.assertFalse(llm_ollama.support_json_mode)
        self.assertFalse(llm_ollama.support_structured_outputs)

        # Override Gemini (defaults: json=True, structured=True)
        llm_gemini = llm_from_config(
            provider="gemini",
            model_name="gemini-pro",
            json_mode=False,  # Override
            structured_outputs=False,  # Override
        )
        self.assertFalse(llm_gemini.support_json_mode)
        self.assertFalse(llm_gemini.support_structured_outputs)


if __name__ == "__main__":
    unittest.main()
