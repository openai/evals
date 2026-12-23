import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest

import evals.eval as eval_module
from evals.api import DummyCompletionFn


class _AsyncProgressEval(eval_module.Eval):
    def eval_sample(self, sample, rng):
        raise NotImplementedError

    def run(self, recorder):
        raise NotImplementedError


@pytest.mark.parametrize(("max_samples", "expected_total"), [(0, 0), (2, 2), (None, 5)])
def test_async_progress_total_uses_scheduled_work_count(monkeypatch, max_samples, expected_total):
    monkeypatch.setattr(eval_module, "_MAX_SAMPLES", max_samples)

    progress_totals = []

    def fake_tqdm(iterable, *, total, disable):
        progress_totals.append(total)
        return iterable

    monkeypatch.setattr(eval_module, "tqdm", fake_tqdm)

    evaluator = _AsyncProgressEval(
        completion_fns=[DummyCompletionFn()],
        eval_registry_path=Path("."),
        registry=Mock(),
    )
    completed = []

    async def eval_fn(item):
        completed.append(item)
        return item[1], None

    asyncio.run(
        evaluator.async_eval_all_samples(
            eval_fn,
            samples=list(range(5)),
            show_progress=True,
        )
    )

    assert len(completed) == expected_total
    assert progress_totals == [expected_total]
