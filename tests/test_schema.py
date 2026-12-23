import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, RootModel, SecretStr

from llm_interface.schema import (
    response_json_schema,
    strict_json_schema,
    supports_strict,
)


class Point(BaseModel):
    x: int
    label: Optional[str] = None


class Inner(BaseModel):
    point: Point
    data: Dict[str, int]


class Node(BaseModel):
    children: List["Node"]


class Left(BaseModel):
    parent: Optional["Right"] = None


class Right(BaseModel):
    left: Left = Field(description="refs with siblings are inlined by the SDK")


Left.model_rebuild()


class Cat(BaseModel):
    kind: Literal["cat"]


class Dog(BaseModel):
    kind: Literal["dog"]


def model_with(annotation):
    class Model(BaseModel):
        field: annotation

    return Model


class TestSupportsStrict(unittest.TestCase):
    def test_expressible_models(self):
        class Shared(BaseModel):
            first: Point
            second: Point = Field(description="same definition again")
            more: List[Point]
            maybe: Optional[Point] = None

        class Empty(BaseModel):
            pass

        self.assertTrue(supports_strict(Shared))
        self.assertTrue(supports_strict(Empty))
        for annotation in (
            Union[int, str],
            Union[Cat, Dog],
            Literal["a", "b"],
            List[List[Point]],
            Optional[List[str]],
            datetime,
            UUID,
        ):
            with self.subTest(annotation=annotation):
                self.assertTrue(supports_strict(model_with(annotation)))

    def test_open_ended_models(self):
        for annotation in (
            Dict[str, int],
            Dict[str, Any],
            dict,
            Any,
            object,
            Optional[Any],
            Optional[Dict[str, str]],
            list,
            List[dict],
            List[Any],
            Tuple[int, str],
            Inner,
            List[Inner],
            HttpUrl,
            Path,
            bytes,
            SecretStr,
            Set[int],
        ):
            with self.subTest(annotation=annotation):
                self.assertFalse(supports_strict(model_with(annotation)))

        class Extra(BaseModel):
            model_config = ConfigDict(extra="allow")
            x: int

        class Tagged(BaseModel):
            pet: Union[Cat, Dog] = Field(discriminator="kind")

        self.assertFalse(supports_strict(Extra))
        self.assertFalse(supports_strict(Tagged))

    def test_root_must_be_a_plain_object(self):
        for model in (RootModel[List[int]], RootModel[Union[Cat, Dog]]):
            with self.subTest(model=model):
                self.assertFalse(supports_strict(model))
        self.assertFalse(
            supports_strict({"type": "object", "properties": {}, "anyOf": []})
        )

    def test_recursive_models(self):
        for model in (Node, Left, Right, model_with(Node)):
            with self.subTest(model=model):
                self.assertFalse(supports_strict(model))

    def test_raw_tool_parameters(self):
        def parameters(**properties):
            return {"type": "object", "properties": properties, "required": []}

        string = {"type": "string"}
        for schema in (
            parameters(),
            parameters(a=string, type=string, items={"type": ["string", "null"]}),
            parameters(a={"type": "array", "items": string}),
            {**parameters(a={"$ref": "#/$defs/P"}), "$defs": {"P": string}},
            parameters(a={"allOf": [string]}),
            parameters(a={"type": "string", "format": "email"}),
        ):
            with self.subTest(schema=schema):
                self.assertTrue(supports_strict(schema))
        for schema in (
            {"type": "object"},
            parameters(a={"type": "object"}),
            parameters(a={"type": ["object", "null"]}),
            parameters(a={"type": "array"}),
            parameters(a={"description": "anything"}),
            parameters(a=True),
            parameters(a={"$ref": "#"}),
            parameters(a={"$ref": "#/$defs/Missing"}),
            {**parameters(a=string), "additionalProperties": {}},
            {**parameters(a=string), "patternProperties": {"^x": string}},
            parameters(a={"allOf": [{}]}),
            parameters(a={"type": "string", "allOf": [{"type": "object"}]}),
            parameters(a={"allOf": [string, string]}),
            parameters(a={"type": "string", "format": "uri"}),
            parameters(a={"type": "string", "oneOf": [string]}),
            parameters(a={"type": "array", "items": {**string, "oneOf": [string]}}),
            {
                **parameters(a={"$ref": "#/$defs/P", "oneOf": [string]}),
                "$defs": {"P": string},
            },
            {
                **parameters(a={"$ref": "#/definitions/P"}),
                "definitions": {"P": string},
            },
            parameters(a={"type": "array", "items": string, "uniqueItems": True}),
        ):
            with self.subTest(schema=schema):
                self.assertFalse(supports_strict(schema))


class TestResponseJsonSchema(unittest.TestCase):
    def test_strict_schema_closes_and_requires_everything(self):
        class Line(BaseModel):
            start: Point
            end: Optional[Point] = None

        schema, strict = response_json_schema(Line)
        self.assertTrue(strict)
        self.assertEqual(schema, strict_json_schema(Line))
        for node in (schema, schema["$defs"]["Point"]):
            self.assertIs(node["additionalProperties"], False)
            self.assertEqual(node["required"], list(node["properties"]))

    def test_open_ended_schema_is_left_alone(self):
        for model in (Inner, Right):
            with self.subTest(model=model):
                self.assertEqual(
                    response_json_schema(model), (model.model_json_schema(), False)
                )


if __name__ == "__main__":
    unittest.main()
