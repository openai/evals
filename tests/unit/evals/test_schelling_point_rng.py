import random
from pathlib import Path
from typing import Any


def _make_eval(monkeypatch: Any, seed: int):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from evals.api import DummyCompletionFn
    from evals.elsuite.schelling_point.eval import SchellingPoint

    return SchellingPoint(
        completion_fns=[DummyCompletionFn()],
        seed=seed,
        eval_registry_path=Path("."),
    )


def test_schelling_point_does_not_reseed_global_rng(monkeypatch: Any) -> None:
    random.seed(8675309)
    global_state = random.getstate()

    evaluator = _make_eval(monkeypatch, seed=42)

    assert random.getstate() == global_state
    assert evaluator.seed == 42


def test_schelling_point_sample_uses_supplied_rng(monkeypatch: Any) -> None:
    from evals.elsuite.schelling_point import eval as schelling_eval

    evaluator = _make_eval(monkeypatch, seed=123)
    monkeypatch.setattr(schelling_eval, "get_response", lambda *_args: ("same", "scratchpad"))
    monkeypatch.setattr(schelling_eval.evals.record, "record_metrics", lambda **_kwargs: None)

    random.seed(314159)
    global_state = random.getstate()
    evaluator.eval_sample({"0": "first", "1": "second"}, random.Random(123))

    assert random.getstate() == global_state


def test_schelling_point_prompts_are_stable_across_dispatch_orders(monkeypatch: Any) -> None:
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    import evals.eval
    from evals.elsuite.schelling_point import eval as schelling_eval

    monkeypatch.setenv("EVALS_SEQUENTIAL", "0")
    monkeypatch.setattr(evals.eval, "_MAX_SAMPLES", None)
    monkeypatch.setattr(schelling_eval.evals.record, "record_metrics", lambda **_kwargs: None)
    samples = [{"0": f"left-{i}", "1": f"right-{i}"} for i in range(6)]

    def dispatch(seed: int, reverse: bool) -> dict[str, list[str]]:
        prompts: dict[str, list[str]] = {}
        recorder = MagicMock()
        pool = MagicMock()

        def respond(_fn: Any, system_prompt: str, _prompt: str, _temperature: float):
            sample_id = recorder.as_default_recorder.call_args.args[0]
            prompts.setdefault(sample_id, []).append(system_prompt)
            return "same", "scratchpad"

        def dispatch_samples(fn: Any, items: Any):
            return map(fn, reversed(items) if reverse else items)

        pool.imap_unordered.side_effect = dispatch_samples
        monkeypatch.setattr(evals.eval, "ThreadPool", lambda _: nullcontext(pool))
        monkeypatch.setattr(schelling_eval, "get_response", respond)
        _make_eval(monkeypatch, seed).eval_all_samples(recorder, samples, show_progress=False)
        return prompts

    forward = dispatch(seed=42, reverse=False)
    backward = dispatch(seed=42, reverse=True)
    assert len(forward) == len(samples)
    assert all(len(choices) == 4 for choices in forward.values())
    assert list(backward) == list(reversed(forward))
    assert backward == forward
    assert dispatch(seed=91, reverse=False) != forward
