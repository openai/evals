from unittest.mock import patch

from evals.elsuite import multiple_choice
from evals.elsuite.multiple_choice import Sample, get_dataset


def test_mmlu_evals_read_the_questions_from_cais_mmlu():
    rows = [
        {"question": "What is 1 + 1?", "choices": ["1", "2", "3", "4"], "answer": 1},
    ]

    with patch.object(multiple_choice, "load_dataset", return_value=rows) as load:
        samples = get_dataset("hf://hendrycks_test?name=abstract_algebra&split=validation")

    load.assert_called_once_with("cais/mmlu", name="abstract_algebra", split="validation")
    assert samples == [Sample(question="What is 1 + 1?", answers=["1", "2", "3", "4"], label=1)]
