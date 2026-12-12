from pathlib import Path
from typing import Any, Type

from mock import patch
from pytest import mark, raises

from evals.api import DummyCompletionFn
from evals.elsuite.basic.match import Match
from evals.record import DummyRecorder
from evals.utils.test import TestCompletionFn


@mark.parametrize(
    "completion, ideal, expected_match",
    [
        ("world", "world", True),
    ],
)
def test_eval_sample(
    completion: str,
    ideal: list[str],
    expected_match: bool,
):
    eval = Match(
        completion_fns=[TestCompletionFn(completion)],
        samples_jsonl="",
        eval_registry_path=Path("."),
    )

    recorder = DummyRecorder(None)
    with recorder.as_default_recorder("x"), patch.object(
        recorder, "record_match", wraps=recorder.record_match
    ) as record_match:
        eval.eval_sample(dict(input="Hello", ideal=ideal), None)
        record_match.assert_called_once_with(
            expected_match, expected=[ideal], picked=completion, sampled=completion, options=[ideal]
        )


@mark.parametrize(
    "completion, ideal, expected_match",
    [
        ("world", ["world"], True),
    ],
)
def test_eval_sample_2(
    completion: str,
    ideal: list[str],
    expected_match: bool,
):
    eval = Match(
        completion_fns=[TestCompletionFn(completion)],
        samples_jsonl="",
        eval_registry_path=Path("."),
    )

    recorder = DummyRecorder(None)
    with recorder.as_default_recorder("x"), patch.object(
        recorder, "record_match", wraps=recorder.record_match
    ) as record_match:
        eval.eval_sample(dict(input="Hello", ideal=ideal), None)
        record_match.assert_called_once_with(
            expected_match, expected=ideal, picked=completion, sampled=completion, options=ideal
        )


@mark.parametrize(
    "sample, expected_error",
    [
        (None, AssertionError),
        ("", AssertionError),
        (dict(ideal=42), AssertionError),
        (dict(input="world"), AssertionError),
    ],
)
def test_eval_sample_raises(sample: Any, expected_error: Type):
    eval = Match(
        completion_fns=[DummyCompletionFn()],
        samples_jsonl="",
        eval_registry_path=Path("."),
    )

    with raises(expected_error):
        eval.eval_sample(sample, None)


@mark.parametrize("max_tokens", [None, 48])
def test_eval_sample_forwards_configured_completion_budget(max_tokens):
    completion_fn = TestCompletionFn("world")
    settings = {} if max_tokens is None else {"max_tokens": max_tokens}
    match_eval = Match(
        completion_fns=[completion_fn],
        samples_jsonl="",
        eval_registry_path=Path("."),
        **settings,
    )
    recorder = DummyRecorder(None)
    with recorder.as_default_recorder("x"), patch.object(
        TestCompletionFn, "__call__", wraps=completion_fn.__call__
    ) as complete:
        match_eval.eval_sample({"input": "Hello", "ideal": "world"}, None)
        complete.assert_called_once_with(prompt="Hello", temperature=0.0, **settings)
