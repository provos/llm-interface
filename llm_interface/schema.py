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
"""JSON schemas for the providers' strict structured-output and tool modes."""

import json
from typing import Any, Dict, FrozenSet, Tuple, Type, Union

from openai import pydantic_function_tool
from pydantic import BaseModel

# https://platform.openai.com/docs/guides/structured-outputs#supported-schemas
_STRICT_FORMATS = frozenset(
    {
        "date-time",
        "time",
        "date",
        "duration",
        "email",
        "hostname",
        "ipv4",
        "ipv6",
        "uuid",
    }
)
_NOT_STRICT_KEYWORDS = frozenset(
    {"definitions", "oneOf", "not", "patternProperties", "uniqueItems"}
)


def strict_json_schema(model: Type[BaseModel]) -> Dict[str, Any]:
    """The schema of a model in the form strict mode wants: every object closed
    and every property required. Only call it when ``supports_strict(model)``."""
    return pydantic_function_tool(model)["function"]["parameters"]


def response_json_schema(model: Type[BaseModel]) -> Tuple[Dict[str, Any], bool]:
    """``(schema, strict)`` for a response model: the strict schema when strict
    mode can express the model, otherwise its plain JSON schema."""
    if supports_strict(model):
        return strict_json_schema(model), True
    return model.model_json_schema(), False


def supports_strict(schema: Union[Type[BaseModel], Dict[str, Any]]) -> bool:
    """Whether strict mode can express a Pydantic model or a raw JSON schema.

    It cannot express open-ended data (``Dict[...]``, ``Any``, bare objects or
    arrays), recursion, ``oneOf`` unions, sets, string formats such as ``uri``,
    ``definitions`` instead of ``$defs``, or anything but a plain object at the top. Providers reject such schemas or,
    worse, silently return empty objects for them.
    """
    root = schema if isinstance(schema, dict) else schema.model_json_schema()
    if root.get("type") != "object" or "anyOf" in root:
        return False
    return _is_expressible(root, root, frozenset())


def _is_expressible(node: Any, root: Dict[str, Any], open_refs: FrozenSet[str]) -> bool:
    """``open_refs`` holds the references being expanded on the way to ``node``,
    so a definition that is merely used twice does not look recursive."""
    if not isinstance(node, dict):
        return False

    if _NOT_STRICT_KEYWORDS & node.keys() or len(node.get("allOf", [])) > 1:
        return False

    ref = node.get("$ref")
    if ref is not None:
        return ref not in open_refs and _is_expressible(
            _resolve_ref(ref, root), root, open_refs | {ref}
        )

    if "format" in node and node["format"] not in _STRICT_FORMATS:
        return False

    variants = node.get("anyOf", []) + node.get("allOf", [])
    if not all(_is_expressible(variant, root, open_refs) for variant in variants):
        return False

    node_type = node.get("type")
    if node_type is None:
        return bool(variants)  # a schema without any type accepts everything
    types = [node_type] if isinstance(node_type, str) else node_type
    if "object" in types and not (
        "properties" in node
        and node.get("additionalProperties", False) is False
        and all(
            _is_expressible(prop, root, open_refs)
            for prop in node["properties"].values()
        )
    ):
        return False
    return "array" not in types or _is_expressible(node.get("items"), root, open_refs)


def _resolve_ref(ref: str, root: Dict[str, Any]) -> Any:
    """The target of a local reference such as ``#/$defs/Name``, or None."""
    prefix, *path = ref.split("/")
    node: Any = root if prefix == "#" else None
    for key in path:
        node = node.get(key) if isinstance(node, dict) else None
    return node


# Adapted from the LangChain framework.
# Original source: https://github.com/langchain-ai/langchain
# License: MIT (https://github.com/langchain-ai/langchain/blob/master/LICENSE)
_FORMAT_INSTRUCTIONS = """The output should be formatted as a JSON instance that conforms to the JSON schema below.

As an example, for the schema {{"properties": {{"foo": {{"title": "Foo", "description": "a list of strings", "type": "array", "items": {{"type": "string"}}}}}}, "required": ["foo"]}}
the object {{"foo": ["bar", "baz"]}} is a well-formatted instance of the schema. The object {{"properties": {{"foo": ["bar", "baz"]}}}} is not well-formatted.

Here is the output schema:
```
{schema}
```
"""


def get_format_instructions(model: Type[BaseModel]) -> str:
    """Instructions for a prompt that ask for JSON output matching a model."""
    schema = model.model_json_schema()
    schema.pop("title", None)
    schema.pop("type", None)
    return _FORMAT_INSTRUCTIONS.format(schema=json.dumps(schema, ensure_ascii=False))
