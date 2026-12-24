from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "response, expected",
    [
        ("1 2 3", (1, 2, 3)),
        ("1,2,3", (1, 2, 3)),
        ("[1,2,3]", (1, 2, 3)),
        ('"1","2","3"', (1, 2, 3)),
        ("-1,-2,-3", (-1, -2, -3)),
        ("42", (42,)),
    ],
)
def test_function_deduction_parser_preserves_integer_separators(
    response: str, expected: tuple[int, ...], monkeypatch: Any
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from evals.elsuite.function_deduction.eval import FunctionDeductionEval

    evaluator = object.__new__(FunctionDeductionEval)

    assert evaluator._parse_raw_response(response) == expected


@pytest.mark.parametrize(
    "response, success, format_errors",
    [
        ("[1,2,3]", True, 0),
        ("1.2, 3", False, 1),
        ("1e2, 3", False, 1),
        ("1/2, 3", False, 1),
    ],
)
def test_function_deduction_scores_integer_triples_only(
    monkeypatch: Any, response: str, success: bool, format_errors: int
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from evals.elsuite.function_deduction.eval import FunctionDeductionEval, Sample

    evaluator = object.__new__(FunctionDeductionEval)
    evaluator.n_rounds = 1
    evaluator.mode = "hard"
    sample = Sample(sample_ix=0, code="x", complexity=1, range=[0, 100], values=list(range(101)))
    rng = Mock()
    rng.sample.return_value = [1, 2, 3]
    metrics = {}
    monkeypatch.setattr("evals.record.record_metrics", metrics.update)

    evaluator.eval_sample(lambda _: SimpleNamespace(output=response), sample, rng)

    assert metrics["success"] is success
    assert metrics["incorrect_format_rounds"] == format_errors
    assert metrics["guess_rounds"] == 1 - format_errors
