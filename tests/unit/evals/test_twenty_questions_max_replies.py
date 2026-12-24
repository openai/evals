from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest


def _make_eval(max_questions: int, max_replies: int, monkeypatch: Any):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from evals.api import DummyCompletionFn
    from evals.elsuite.twenty_questions.eval import TwentyQuestions

    return TwentyQuestions(
        completion_fns=[DummyCompletionFn()],
        samples_jsonl="unused",
        gamemaster_spec="dummy",
        max_questions=max_questions,
        max_replies=max_replies,
        eval_registry_path=Path("."),
    )


def test_twenty_questions_preserves_equal_max_replies(monkeypatch: Any) -> None:
    evaluator = _make_eval(max_questions=20, max_replies=20, monkeypatch=monkeypatch)

    assert evaluator.max_replies == 20


def test_twenty_questions_expands_only_lower_max_replies(monkeypatch: Any) -> None:
    evaluator = _make_eval(max_questions=20, max_replies=19, monkeypatch=monkeypatch)

    assert evaluator.max_replies == 40


@pytest.mark.parametrize(
    "guesses, correct, score",
    [
        (["pear", "plum", "apple"], False, 0),
        (["pear", "apple"], True, 2),
    ],
)
def test_equal_reply_limit_only_scores_guesses_within_budget(
    monkeypatch: Any, guesses: list[str], correct: bool, score: int
) -> None:
    evaluator = _make_eval(max_questions=2, max_replies=2, monkeypatch=monkeypatch)

    solver = Mock(side_effect=[SimpleNamespace(output=f"[GUESS {word}]") for word in guesses])
    record = Mock()
    monkeypatch.setattr("evals.record.record_match", record)

    evaluator.eval_sample(solver, {"word": "apple", "difficulty": 1}, evaluator.rng)

    assert solver.call_count == 2
    record.assert_called_once()
    result = record.call_args.kwargs
    assert result["num_questions"] == 0
    assert result["correct"] is correct
    assert result["score"] == score
