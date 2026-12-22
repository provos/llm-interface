# Changelog

## 0.3.0

Works with the current models from OpenAI, Anthropic, Google and OpenRouter.

### Breaking changes

- **Failures of the hosted providers now raise `ProviderError`.** Timeouts, connection problems, rate limits, server errors, bad keys and rejected requests used to end as `None` from `generate_pydantic` on some providers, or as an SDK exception. Catch `ProviderError` where you need to retry or record the failure. It is a subclass of `ModelError`, so existing `except ModelError` around `chat` still catches it. `None` now only means the model gave no valid answer.
- **`chat(response_schema=...)` returns JSON text.** Anthropic and OpenAI Chat Completions used to return a model object. Use `generate_pydantic`, or call `Schema.model_validate_json()` on the result.
- **Cut-off, filtered and empty answers are errors** instead of being returned as if complete. If you see length errors, raise `max_tokens`.
- **`max_tokens` defaults to 16384** (was 4096) in `llm_from_config`, because it also has to hold reasoning tokens. Pass the old value if you relied on it as a cost limit.
- **Newer SDKs are required:** `openai` 3.x, `anthropic` 2.22+ (below 3), `google-genai` 3.x (2.x on Python 3.10). Update any pins of your own.
- **`temperature` may have no effect.** It is left out for Anthropic and Gemini 3.5+, and dropped for OpenAI and OpenRouter models that reject it. Do not rely on it for determinism.
- **`supports_structured_output()` is now a short list of old models to exclude.** Unknown model names count as supported. Pass `structured_outputs=False` to override.

### Fixes

- Anthropic: every call failed with current API and SDK versions; thinking is now kept between tool rounds; `Dict` and other open-ended fields no longer come back empty; images are sent with their real type; the model list is complete.
- Gemini: multi-turn tool use works with current models (thought signatures, several calls in one turn, plain-text tool results); a `GOOGLE_GENAI_USE_VERTEXAI` environment variable no longer redirects requests; the system prompt is sent as such; errors are reported instead of raised raw; thinking tokens are counted.
- OpenRouter: current models no longer fail because of `temperature`; nested structured output works on stricter models; reasoning is kept between tool rounds; error messages are no longer discarded; the timeout is applied; your messages are no longer modified.
- OpenAI: tool calls are no longer lost in conversations with images; refusals are reported; JSON mode is only requested when the messages mention JSON.
- `effort`, `timeout` and `max_tool_rounds` now reach all four hosted providers.
- Failed, empty and invalid responses are not cached. Old cache entries are checked before use, and cut-off answers in them are asked for again. This does not work for OpenRouter and Gemini, whose old entries do not say whether the answer was complete: delete `.response_cache` if you had `max_tokens` problems with them.

### Additions

- `ProviderError`, exported from `llm_interface`, with an `error_type`.
- `effort` for Gemini and OpenRouter.
- Gemini 3 and newer can combine tools with structured output.
- Retries honour the delay the provider asks for.

The cache key now includes `effort` and `thinking`, so calls that set them are sent again once.

### Not verified

The direct OpenAI and direct Google Gemini APIs were not tested with live calls. The OpenAI code was exercised through OpenRouter. Treat both as untested against the real service.
