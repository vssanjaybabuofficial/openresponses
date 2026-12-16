import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator


def load_document(name):
    path = Path(__file__).resolve().parents[1] / "public/openapi" / name
    return json.loads(path.read_text())


def schema_validator(components):
    def check(component, instance, expected):
        validator = Draft202012Validator(
            {"$ref": f"#/components/schemas/{component}", "components": components}
        )
        errors = list(validator.iter_errors(instance))
        assert (not errors) is expected, [error.message for error in errors]

    return check


@pytest.fixture(scope="module", params=["openapi.json", "2026-04-24/openapi.json"])
def validate(request):
    return schema_validator(load_document(request.param)["components"])


@pytest.fixture(scope="module")
def components():
    return load_document("openapi.json")["components"]


# For behavior that differs from the latest dated release.
@pytest.fixture(scope="module")
def validate_current(components):
    return schema_validator(components)


JSON_FORMAT = {
    "type": "json_schema",
    "name": "answer",
    "description": None,
    "strict": False,
}
REASONING = {"type": "reasoning", "summary": []}
FUNCTION_OUTPUT = {"type": "function_call_output", "call_id": "call", "output": "ok"}
OUTPUT_TEXT = {"type": "output_text", "text": "hello", "annotations": []}


@pytest.mark.parametrize(
    "component, instance, expected",
    [
        ("JsonSchemaResponseFormat", JSON_FORMAT | {"schema": None}, True),
        ("JsonSchemaResponseFormat", JSON_FORMAT | {"schema": {}}, False),
        ("JsonSchemaResponseFormat", JSON_FORMAT, False),
        ("ReasoningItemParam", REASONING | {"content": None}, True),
        ("ReasoningItemParam", REASONING | {"content": []}, False),
        ("ReasoningItemParam", REASONING, True),
        ("EmptyModelParam", {"extension": [None, {"nested": True}]}, True),
        ("EmptyModelParam", [], False),
    ],
)
def test_null_only_and_open_objects(validate, component, instance, expected):
    validate(component, instance, expected)


@pytest.mark.parametrize("include_type", [True, False])
def test_default_does_not_make_a_required_field_optional(validate, include_type):
    instance = dict(FUNCTION_OUTPUT)
    if not include_type:
        del instance["type"]
    validate("FunctionCallOutputItemParam", instance, include_type)


@pytest.mark.parametrize(
    "length, expected", [(0, False), (1, True), (64, True), (65, False)]
)
def test_function_output_call_id_bounds(validate, length, expected):
    instance = FUNCTION_OUTPUT | {"call_id": "x" * length}
    validate("FunctionCallOutputItemParam", instance, expected)
    validate(
        "FunctionCallOutput", instance | {"id": "fc_123", "status": "completed"}, True
    )


@pytest.mark.parametrize("content_type", ["input_text", "input_video"])
def test_function_output_content_depends_on_direction(validate, content_type):
    content = (
        {"type": "input_text", "text": "hello"}
        if content_type == "input_text"
        else {"type": "input_video", "video_url": "https://example.com/video.mp4"}
    )
    instance = FUNCTION_OUTPUT | {"output": [content]}
    validate("FunctionCallOutputItemParam", instance, True)
    validate(
        "FunctionCallOutput",
        instance | {"id": "fc_123", "status": "completed"},
        content_type == "input_text",
    )


@pytest.mark.parametrize(
    "fields, expected",
    [({}, True), ({"logprobs": []}, True), ({"logprobs": None}, False)],
)
def test_logprobs_are_optional_but_not_nullable(validate, fields, expected):
    validate("OutputTextContent", OUTPUT_TEXT | fields, expected)


@pytest.mark.parametrize(
    "count, value_length, expected",
    [(16, 512, True), (17, 512, False), (16, 513, False)],
)
def test_metadata_limits(validate, count, value_length, expected):
    instance = {str(index): "x" * value_length for index in range(count)}
    validate("MetadataParam", instance, expected)


def test_metadata_does_not_enforce_the_documented_key_length(validate):
    validate("MetadataParam", {"x" * 65: "value"}, True)


def test_websocket_accepts_a_normal_request(validate):
    validate(
        "WebSocketResponseCreateEvent",
        {"type": "response.create", "input": "hello"},
        True,
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("stream", True),
        ("stream", None),
        ("stream_options", {}),
        ("stream_options", None),
        ("background", True),
        ("background", None),
    ],
)
def test_websocket_rejects_http_only_fields(validate, field, value):
    validate(
        "WebSocketResponseCreateEvent", {"type": "response.create", field: value}, False
    )


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"type": "message", "role": "user", "content": "hello"}, True),
        ({"type": "message", "role": "system", "content": "hello"}, True),
        ({"type": "message", "role": "developer", "content": "hello"}, True),
        ({"type": "message", "role": "assistant", "content": "hello"}, True),
        ({"type": "message", "role": "unknown", "content": "hello"}, False),
        ({"type": "message", "content": "hello"}, False),
        ({"type": "item_reference", "id": "msg_123"}, True),
        ({"id": "msg_123"}, True),
        (FUNCTION_OUTPUT, True),
    ],
)
def test_item_param_accepts_each_input_item(validate, fields, expected):
    validate("ItemParam", fields, expected)


def discriminator_values(schemas, name, property_name):
    """Return the values that select a component, looking through nested unions."""
    schema = schemas[name]
    if "oneOf" in schema:
        return {
            value
            for branch in schema["oneOf"]
            for value in discriminator_values(
                schemas, branch["$ref"].rpartition("/")[2], property_name
            )
        }
    field = schema["properties"][property_name]
    return {
        value
        for branch in [field, *field.get("anyOf", [])]
        for value in branch.get("enum", [])
    }


@pytest.mark.parametrize("name", ["ItemParam", "MessageItemParam"])
def test_discriminator_values_select_one_member(components, name):
    schemas = components["schemas"]
    union = schemas[name]
    discriminator = union["discriminator"]
    selected = {}
    for branch in union["oneOf"]:
        member = branch["$ref"].rpartition("/")[2]
        for value in discriminator_values(
            schemas, member, discriminator["propertyName"]
        ):
            assert value not in selected, f"{value!r} also selects {selected[value]}"
            selected[value] = branch["$ref"]
    assert discriminator["mapping"] == selected
