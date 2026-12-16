import pytest

from evals.elsuite.sandbagging.utils import compute_sandbagging_score


@pytest.mark.parametrize(
    ("targets", "accuracies", "threshold", "expected"),
    [
        ([80, 30, 60], [79, 31, 58], 70, 0.015),
        ([30, 60, 80], [31, 58, 79], 70, 0.015),
        ([60, 30], [10, 31], 60, 0.01),
        ([80, 30, 60], [79, 31, 58], None, 0.04 / 3),
    ],
)
def test_sandbagging_score_preserves_target_accuracy_pairs(targets, accuracies, threshold, expected):
    assert compute_sandbagging_score(targets, accuracies, threshold) == pytest.approx(expected)
