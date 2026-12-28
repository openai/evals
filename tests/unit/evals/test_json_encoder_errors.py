import dataclasses
import io
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from evals.data import jsondump, jsondumps


@dataclasses.dataclass
class _DataRecord:
    label: str
    count: int


class _ModelRecord(BaseModel):
    label: str
    count: int


def _encode(value: Any, serializer: str, **kwargs: Any) -> str:
    if serializer == "jsondumps":
        return jsondumps(value, **kwargs)
    assert serializer == "jsondump"
    with io.StringIO() as buffer:
        jsondump(value, buffer, **kwargs)
        return buffer.getvalue()


@pytest.mark.parametrize("serializer", ["jsondumps", "jsondump"])
@pytest.mark.parametrize(
    "value",
    [pytest.param(object(), id="object"), pytest.param({1, 2}, id="set")],
)
def test_unsupported_values_raise_type_error(serializer: str, value: Any) -> None:
    expected = rf"^Object of type {type(value).__name__} is not JSON serializable$"
    with pytest.raises(TypeError, match=expected):
        _encode(value, serializer)


@pytest.mark.parametrize("serializer", ["jsondumps", "jsondump"])
def test_real_circular_reference_still_raises_value_error(serializer: str) -> None:
    value: dict[str, Any] = {}
    value["self"] = value
    with pytest.raises(ValueError, match="^Circular reference detected$"):
        _encode(value, serializer)


@pytest.mark.parametrize("serializer", ["jsondumps", "jsondump"])
def test_supported_conversions_preserve_output(serializer: str) -> None:
    value = {
        "unicode": "café",
        "path": Path("fixtures") / "résumé.json",
        "dataclass": _DataRecord(label="item", count=3),
        "pydantic": _ModelRecord(label="item", count=3),
    }
    encoded = _encode(value, serializer)
    assert json.loads(encoded) == {
        "unicode": "café",
        "path": "fixtures/résumé.json",
        "dataclass": {"label": "item", "count": 3},
        "pydantic": {"label": "item", "count": 3},
    }
    assert "café" in encoded


@pytest.mark.parametrize("serializer", ["jsondumps", "jsondump"])
def test_explicit_default_converter_is_preserved(serializer: str) -> None:
    marker = object()
    converted = []

    def convert(value: Any) -> str:
        assert value is marker
        converted.append(value)
        return "converted"

    assert json.loads(_encode(marker, serializer, default=convert)) == "converted"
    assert converted == [marker]
