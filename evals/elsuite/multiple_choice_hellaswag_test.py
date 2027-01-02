from unittest.mock import patch

from evals.elsuite import multiple_choice
from evals.elsuite.multiple_choice import Sample, get_dataset


def test_hellaswag_eval_reads_the_contexts_from_the_mirror():
    rows = [
        {"ctx": "A man is sitting on a roof.", "endings": ["a", "b", "c", "d"], "label": "2"},
    ]

    with patch.object(multiple_choice, "load_dataset", return_value=rows) as load:
        samples = get_dataset("hf://hellaswag?split=validation")

    load.assert_called_once_with("Rowan/hellaswag", split="validation")
    assert samples == [
        Sample(question="A man is sitting on a roof.", answers=["a", "b", "c", "d"], label=2)
    ]
