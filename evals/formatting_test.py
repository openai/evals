import random

import pytest

from evals.formatting import make_abc


def test_make_abc_without_shuffle_keeps_order_and_labels_choices() -> None:
    options, correct_answer = make_abc(["red", "green", "blue"], correct_idx=1, shuffle=False)

    assert options == "A) red\nB) green\nC) blue"
    assert correct_answer == "B"


def test_make_abc_defaults_to_first_answer_as_correct() -> None:
    _, correct_answer = make_abc(["red", "green"], shuffle=False)

    assert correct_answer == "A"


def test_make_abc_requires_rng_when_shuffling() -> None:
    with pytest.raises(ValueError, match="shuffle=True requires rng"):
        make_abc(["red", "green"], correct_idx=0)


def test_make_abc_shuffle_keeps_correct_answer_label_in_sync() -> None:
    answers = ["red", "green", "blue", "yellow"]
    for seed in range(20):
        options, correct_answer = make_abc(
            answers, correct_idx=2, shuffle=True, rng=random.Random(seed)
        )

        labelled = dict(line.split(") ", 1) for line in options.split("\n"))
        assert sorted(labelled) == ["A", "B", "C", "D"]
        assert sorted(labelled.values()) == sorted(answers)
        assert labelled[correct_answer] == "blue"


def test_make_abc_shuffle_tracks_correct_index_with_duplicate_answers(monkeypatch) -> None:
    rng = random.Random()
    monkeypatch.setattr(rng, "shuffle", lambda indices: indices.reverse())

    options, correct_answer = make_abc(["blue", "green", "blue"], correct_idx=0, rng=rng)

    assert options == "A) blue\nB) green\nC) blue"
    assert correct_answer == "C"


def test_make_abc_shuffle_is_reproducible_for_the_same_seed() -> None:
    answers = ["red", "green", "blue", "yellow"]

    first = make_abc(answers, correct_idx=0, shuffle=True, rng=random.Random(7))
    second = make_abc(answers, correct_idx=0, shuffle=True, rng=random.Random(7))

    assert first == second
