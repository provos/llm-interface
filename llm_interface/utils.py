# Copyright 2024 Niels Provos
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import base64
import json
import logging
import mimetypes
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set

# Key on an assistant message with tool calls that holds what the provider needs
# back verbatim on the next request (reasoning, signatures, ...):
# {"provider": <one of the tags below>, "items": [plain dicts]}. LLMInterface keeps
# it on the transcript; a wrapper replays only items that carry its own tag.
PROVIDER_ITEMS = "provider_items"
ANTHROPIC = "anthropic"
GEMINI = "gemini"
OPENAI_RESPONSES = "openai_responses"
OPENROUTER = "openrouter"


def tag_provider_items(provider: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The value a wrapper puts under PROVIDER_ITEMS on its response message."""
    return {"provider": provider, "items": items}


def get_provider_items(
    message: Dict[str, Any], provider: str
) -> Optional[List[Dict[str, Any]]]:
    """The items a message carries for ``provider``; None when it has none or
    when they came from another provider."""
    state = message.get(PROVIDER_ITEMS)
    if isinstance(state, dict) and state.get("provider") == provider:
        return state.get("items")
    return None


def clean_api_key(api_key: str, provider: str) -> str:
    """The key without surrounding whitespace; one read from a file often ends in a
    newline. HTTP libraries quote an invalid header value in their errors, which
    would put the key in logs, so a key that cannot be a header is refused here."""
    api_key = api_key.strip()
    if not (api_key.isascii() and api_key.isprintable()):
        raise ValueError(f"The {provider} API key contains invalid characters")
    return api_key


def redact_api_key(text: str, api_key: str) -> str:
    """The text of an error without the key, which an endpoint may echo."""
    # very short keys are not real ones
    return text.replace(api_key, "[api key]") if len(api_key) >= 8 else text


def redact_failure(
    response: Dict[str, Any], api_key: str, max_length: Optional[int] = None
) -> Dict[str, Any]:
    """Removes the key from the error or refusal of a wrapper's response, and then
    shortens it: a key that was cut in half would not be recognized."""
    for key in ("error", "refusal"):
        if key in response:
            text = redact_api_key(str(response[key]), api_key)
            if max_length is not None and len(text) > max_length:
                text = text[:max_length] + "..."
            response[key] = text
    return response


def warn_temperature_ignored(model: str, warned: Set[str]) -> None:
    """Warns once per model; ``warned`` remembers the models."""
    if model not in warned:
        warned.add(model)
        logging.warning("%s does not support a temperature; ignoring it", model)


def encode_image_to_base64(image_path: str) -> str:
    """
    Encode an image file to base64 string.

    Args:
        image_path (str): Path to the image file

    Returns:
        str: Base64 encoded string of the image
    """
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def image_media_type(image_path: str) -> str:
    """
    The media type of an image file, e.g. "image/png".

    Providers reject images whose declared type does not match the data, so the
    content decides; the file extension is only used for other formats.

    Args:
        image_path (str): Path to the image file

    Returns:
        str: The media type, "image/jpeg" if it cannot be determined
    """
    with open(image_path, "rb") as image_file:
        header = image_file.read(12)
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if header[:4] == b"RIFF" and header[8:] == b"WEBP":
        return "image/webp"
    return mimetypes.guess_type(image_path)[0] or "image/jpeg"


def image_data_url(image_path: str) -> str:
    """The content of an image file as a ``data:`` URL."""
    media_type = image_media_type(image_path)
    return f"data:{media_type};base64,{encode_image_to_base64(image_path)}"


def image_content(text: Optional[str], image_paths: List[str]) -> List[Dict[str, Any]]:
    """The content of a chat completions message with images."""
    # an empty text part is rejected by some providers
    parts: List[Dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    parts.extend(
        {"type": "image_url", "image_url": {"url": image_data_url(path)}}
        for path in image_paths
    )
    return parts


def translate_tool_call(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    """A tool call as chat completions take it, with the arguments as JSON text."""
    function = tool_call.get("function", tool_call)
    arguments = function.get("arguments", {})
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {
        "id": tool_call.get("id", ""),
        "type": "function",
        "function": {"name": function["name"], "arguments": arguments},
    }


def mentions_json(
    messages: List[Dict[str, Any]], roles: Optional[Sequence[str]] = None
) -> bool:
    """Whether a message (of one of the roles, if given) says JSON, which OpenAI and
    others require before they accept the ``json_object`` format."""
    return any(
        "json" in str(message.get("content") or "").lower()
        for message in messages
        if roles is None or message.get("role") in roles
    )


def setup_logging(
    logs_dir: str = "logs",
    logs_prefix="general_log",
    logger_name: Optional[str] = None,
    level: Optional[int] = logging.INFO,
) -> logging.Logger:
    os.makedirs(logs_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(logs_dir, f"{logs_prefix}_{timestamp}.log")

    logger = logging.getLogger(name=logger_name)
    logger.handlers = []
    logger.setLevel(level)

    # Create file handler but don't create the file until the first emit
    file_handler = logging.FileHandler(log_file, mode="w", delay=True)
    file_handler.setLevel(level)

    # Create formatter and add it to the handler
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger
