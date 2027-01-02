import json
import math
from pathlib import Path

from evals.base import RunSpec
from evals.elsuite.translate import Translate
from evals.record import LocalRecorder
from evals.utils.test import TestCompletionFn


def test_run_with_no_samples(tmp_path: Path):
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("")
    run_spec = RunSpec(
        completion_fns=["test"],
        eval_name="translate.test",
        base_eval="translate",
        split="test",
        run_config={},
        created_by="test",
    )
    recorder = LocalRecorder(str(tmp_path / "log.jsonl"), run_spec)
    eval = Translate(
        completion_fns=[TestCompletionFn("Hola")],
        samples_jsonl=str(samples_path),
        eval_registry_path=tmp_path,
        name="translate.test",
    )

    result = eval.run(recorder)

    assert math.isnan(result["accuracy"])
    assert math.isnan(result["sacrebleu_score"])
