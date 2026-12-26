import dataclasses
import json
from typing import Optional, Text

import pytest
from pydantic import BaseModel

from evals.data import get_jsonls, iter_jsonls, jsondumps


class MyPydanticClass(BaseModel):
    first_name: Text
    last_name: Text


@dataclasses.dataclass
class MyDataClass:
    first_name: Text
    last_name: Text
    sub_class: Optional[MyPydanticClass] = None


def test_jsondumps():
    assert '{"first_name": "a", "last_name": "b", "sub_class": null}' == jsondumps(
        MyDataClass(first_name="a", last_name="b")
    )
    assert '{"first_name": "a", "sub_class": null}' == jsondumps(
        MyDataClass(first_name="a", last_name="b"), exclude_keys=["last_name"]
    )
    assert '{"first_name": "a", "last_name": "b"}' == jsondumps(
        MyPydanticClass(first_name="a", last_name="b")
    )
    assert '{"first_name": "a"}' == jsondumps(
        MyPydanticClass(first_name="a", last_name="b"), exclude_keys=["last_name"]
    )
    assert '{"first_name": "a", "last_name": "b"}' == jsondumps(
        {"first_name": "a", "last_name": "b"}
    )
    assert '{"first_name": "a"}' == jsondumps(
        {"first_name": "a", "last_name": "b"}, exclude_keys=["last_name"]
    )
    assert '{"first_name": "a", "sub_class": {"first_name": "a"}}' == jsondumps(
        MyDataClass("a", "b", MyPydanticClass(first_name="a", last_name="b")),
        exclude_keys=["last_name"],
    )


def test_iter_jsonls_nested_directories(tmp_path):
    root = tmp_path / "dataset"
    child = root / "child"
    deep = child / "deep"
    deep.mkdir(parents=True)
    (root / "root.jsonl").write_text('{"id": 1}\n')
    (child / "nested.jsonl").write_text('{"id": 2}\n')
    (deep / "deeper.jsonl").write_text('{"id": 3}\n')
    (child / "notes.txt").write_text("not JSON")
    extra = tmp_path / "extra.jsonl"
    extra.write_text('{"id": 4}\n')

    assert sorted(row["id"] for row in iter_jsonls(str(root))) == [1, 2, 3]
    paths = [str(extra), str(root)]
    rows = get_jsonls(paths)
    assert rows[0] == {"id": 4}
    assert len(rows) == 4
    assert get_jsonls(paths, line_limit=2) == rows[:2]


def test_iter_jsonls_stops_before_invalid_nested_row(tmp_path):
    child = tmp_path / "child"
    child.mkdir()
    (child / "rows.jsonl").write_text('{"id": 1}\ninvalid\n')
    assert list(iter_jsonls(str(tmp_path), line_limit=1)) == [{"id": 1}]
    with pytest.raises(json.JSONDecodeError):
        list(iter_jsonls(str(tmp_path)))


def test_iter_jsonls_skips_directory_symlink_cycle(tmp_path):
    (tmp_path / "row.jsonl").write_text('{"id": 1}\n')
    try:
        (tmp_path / "cycle").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")

    assert list(iter_jsonls(str(tmp_path), line_limit=2)) == [{"id": 1}]


@pytest.mark.parametrize("load", [iter_jsonls, get_jsonls])
def test_jsonls_directory_symlink_alias(tmp_path, load):
    child = tmp_path / "child.jsonl"
    child.mkdir()
    (child / "rows.jsonl").write_text('{"id": 1}\n', encoding="utf-8")
    alias = tmp_path / "alias.jsonl"
    try:
        alias.symlink_to(child, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks unavailable")

    assert list(load([str(tmp_path)])) == [{"id": 1}]
    assert list(load([str(alias)])) == [{"id": 1}]


@pytest.mark.parametrize("load", [iter_jsonls, get_jsonls])
def test_jsonls_file_symlink_alias(tmp_path, load):
    root = tmp_path / "dataset"
    root.mkdir()
    source = tmp_path / "rows.jsonl"
    source.write_text('{"id": 1}\n', encoding="utf-8")
    alias = root / "alias.jsonl"
    try:
        alias.symlink_to(source)
    except (OSError, NotImplementedError):
        pytest.skip("File symlinks unavailable")

    assert list(load([str(root)])) == [{"id": 1}]
