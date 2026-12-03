from collections import Counter, defaultdict
from pathlib import Path

import pytest

from evals.base import RunSpec
from evals.record import RecorderBase
from evals.registry import Registry
from evals.utils.test import TestCompletionFn, TestCompletionResult

EVAL_NAME = "japanese-remote-island-to-prefecture"


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    return Registry([Path("evals/registry")])


def load_eval(registry, name, completion_fn):
    spec = registry.get_eval(name)
    assert spec is not None
    return registry.get_class(spec)(
        completion_fns=[completion_fn],
        name=spec.key,
        eval_registry_path=spec.registry_path,
        registry=registry,
    )


def island_name(sample):
    return sample["input"][-1]["content"]


def prefectures(sample):
    ideal = sample["ideal"]
    return [ideal] if isinstance(ideal, str) else ideal


def official_name(prefecture):
    return "山形県" if prefecture == "山形" else prefecture


def make_recorder(evaluation):
    return RecorderBase(RunSpec(["scripted"], evaluation.name, EVAL_NAME, "dev", {}, ""))


def test_island_v1_preserves_reference_pairs(registry):
    completion_fn = TestCompletionFn("")
    original = load_eval(registry, f"{EVAL_NAME}.dev.v0", completion_fn).get_samples()
    evaluation = load_eval(registry, EVAL_NAME, completion_fn)
    revised = evaluation.get_samples()

    expected = defaultdict(set)
    for sample in original:
        expected[island_name(sample)].add(official_name(sample["ideal"]))

    assert evaluation.name == f"{EVAL_NAME}.dev.v1"
    assert len(original) == 419
    assert [island_name(sample) for sample in revised] == list(expected)
    assert len(revised) == 344
    assert sum(len(labels) for labels in expected.values()) == 400
    for sample in revised:
        labels = prefectures(sample)
        assert set(labels) == expected[island_name(sample)]
        assert len(labels) == len(set(labels))
        assert "礼文島" not in sample["input"][0]["content"]


@pytest.mark.parametrize(
    "name, accepted, total",
    [(f"{EVAL_NAME}.dev.v0", 361, 419), (EVAL_NAME, 344, 344)],
)
def test_island_eval_replays_fixed_answers(registry, name, accepted, total):
    original = load_eval(registry, f"{EVAL_NAME}.dev.v0", TestCompletionFn("")).get_samples()
    votes = defaultdict(Counter)
    for sample in original:
        votes[island_name(sample)][sample["ideal"]] += 1
    answers = {
        island: official_name(labels.most_common(1)[0][0]) for island, labels in votes.items()
    }

    def complete(prompt, **kwargs):
        return TestCompletionResult(answers[prompt[-1]["content"]])

    evaluation = load_eval(registry, name, complete)
    recorder = make_recorder(evaluation)
    report = evaluation.run(recorder)
    events = recorder.get_events("match")
    assert len(events) == total
    assert sum(event.data["correct"] for event in events) == accepted
    assert report["accuracy"] == accepted / total


def test_island_v1_scores_every_reference_and_rejects_controls(registry):
    completion_fn = TestCompletionFn("")
    evaluation = load_eval(registry, EVAL_NAME, completion_fn)
    recorder = make_recorder(evaluation)
    expected = []

    for sample in evaluation.get_samples():
        labels = prefectures(sample)
        controls = ["該当なし"]
        if island_name(sample) == "飛島":
            controls.append("山形市")
        elif island_name(sample) == "礼文島":
            controls.append("東京都")
        for response in labels + controls:
            completion_fn.completion = response
            with recorder.as_default_recorder(f"{evaluation.name}.{len(expected)}"):
                evaluation.eval_sample(sample, None)
            expected.append(response in labels)

    actual = [event.data["correct"] for event in recorder.get_events("match")]
    assert actual == expected
    assert sum(actual) == 400
    assert len(actual) - sum(actual) == 346
