from evals.base import BaseEvalSpec, RunSpec
from evals.record import DummyRecorder
from evals.registry import registry


def test_dummy_recorder_handles_a_base_eval_without_metrics(monkeypatch):
    run_spec = RunSpec(
        completion_fns=["dummy"],
        eval_name="no_metrics.test",
        base_eval="no_metrics",
        split="test",
        run_config={},
        created_by="test",
    )
    recorder = DummyRecorder(run_spec, log=False)
    monkeypatch.setattr(registry, "get_base_eval", lambda name: BaseEvalSpec(id=name))

    with recorder.as_default_recorder("sample"):
        recorder.record_match(True, expected="a", picked="a")

    assert [event.type for event in recorder.get_events("match")] == ["match"]
