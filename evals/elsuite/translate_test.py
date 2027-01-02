import json
from pathlib import Path

from evals.base import RunSpec
from evals.elsuite.translate import Translate
from evals.record import LocalRecorder
from evals.utils.test import TestCompletionFn


def run_translate(tmp_path: Path, samples: list[dict], completion: str = "Hola") -> dict:
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(sample) for sample in samples) + "\n")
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
        completion_fns=[TestCompletionFn(completion)],
        samples_jsonl=str(samples_path),
        eval_registry_path=tmp_path,
        name="translate.test",
    )
    return eval.run(recorder)


def test_run_with_single_reference(tmp_path):
    result = run_translate(tmp_path, [{"input": "Hello", "ideal": "Hola"}])

    assert result["accuracy"] == 1.0
    assert isinstance(result["sacrebleu_score"], float)


def test_run_with_multiple_references(tmp_path):
    result = run_translate(
        tmp_path,
        [{"input": "Hello", "ideal": ["Hola", "Buenas tardes"]}],
    )

    assert result["accuracy"] == 1.0
    assert isinstance(result["sacrebleu_score"], float)


def test_run_with_mixed_reference_counts(tmp_path):
    result = run_translate(
        tmp_path,
        [
            {"input": "Hello", "ideal": ["Hola", "Buenas tardes"]},
            {"input": "Hi", "ideal": "Hola"},
        ],
    )

    assert result["accuracy"] == 1.0
    assert isinstance(result["sacrebleu_score"], float)
