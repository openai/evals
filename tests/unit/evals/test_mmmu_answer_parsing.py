from pathlib import Path
from typing import Optional
from unittest.mock import Mock, patch

from pytest import mark

from evals.elsuite.mmmu.eval import MMMU, Sample, _extract_multiple_choice_answer


@mark.parametrize(
    "text, expected",
    [
        ("ANSWER: A", "A"),
        ("Reasoning first.\nANSWER: B.", "B"),
        ("ANSWER: AB", None),
        ("ANSWER: A1", None),
        ("ANSWER: E", None),
        ("ANSWER: A, then ANSWER: E", "A"),
        ("NOANSWER: A", None),
        ("ANSWER: A\nActually, ANSWER: B", "B"),
        ("No explicit answer", None),
    ],
)
def test_extract_multiple_choice_answer_uses_final_valid_marker(
    text: str, expected: Optional[str]
) -> None:
    assert _extract_multiple_choice_answer(text, "ABCD") == expected


@mark.parametrize(
    "labels, output, correct",
    [
        ("ABCDE", "ANSWER: E", True),
        ("ABCDE", "ANSWER: E. Actually, ANSWER: B", False),
        ("ABCDE", "ANSWER: E. Actually, ANSWER: F", True),
        ("ABC", "ANSWER: C. Actually, ANSWER: D", True),
        ("ABCDE", "No guess", True),
    ],
)
def test_mmmu_uses_the_available_choices(labels: str, output: str, correct: bool) -> None:
    completion = Mock()
    completion.return_value.get_completions.return_value = [output]
    evaluator = MMMU(
        completion_fns=[completion], dataset="", subject="math", eval_registry_path=Path(".")
    )
    sample = Sample(
        question="Question",
        answers=list(labels),
        label=len(labels) - 1,
        question_type="multiple-choice",
        **{f"image_{i}": None for i in range(1, 8)},
    )
    rng = Mock()  # Keep the options in their original order.
    rng.randint.return_value = sample.label

    with patch("evals.elsuite.mmmu.eval.record_match") as record:
        evaluator.eval_sample(sample, rng)

    prompt = completion.call_args.kwargs["prompt"][0]["content"][0]["text"]
    assert f"one of {','.join(labels)}:" in prompt
    assert record.call_args.args[0] is correct
    if output == "No guess":
        rng.randint.assert_called_once_with(0, len(labels) - 1)
    else:
        rng.randint.assert_not_called()
