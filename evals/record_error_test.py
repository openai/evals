import json

from evals.base import RunSpec
from evals.record import LocalRecorder


def test_record_error_keeps_the_message(tmp_path):
    run_spec = RunSpec(
        completion_fns=["test"],
        eval_name="record.test",
        base_eval="record",
        split="test",
        run_config={},
        created_by="test",
    )
    log_path = tmp_path / "log.jsonl"
    recorder = LocalRecorder(str(log_path), run_spec)

    with recorder.as_default_recorder("sample"):
        recorder.record_error("could not grade the sample", ValueError("bad json"))
    recorder.flush_events()

    events = [
        json.loads(line) for line in log_path.read_text().splitlines() if line.strip()
    ]
    error_events = [event for event in events if event.get("type") == "error"]

    assert len(error_events) == 1
    data = error_events[0]["data"]
    assert data["msg"] == "could not grade the sample"
    assert data["message"] == "bad json"
    assert data["type"] == "ValueError"
