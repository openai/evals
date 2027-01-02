from pathlib import Path

from evals.registry import Registry

REGISTRY_DATA = Path(__file__).parent / "registry" / "data"


def registered_samples_paths() -> list[tuple[str, str]]:
    registry = Registry()
    paths = []
    for name, spec in registry._evals.items():
        if not isinstance(spec, dict):
            continue
        samples_jsonl = (spec.get("args") or {}).get("samples_jsonl")
        if samples_jsonl:
            paths.append((name, samples_jsonl))
    return paths


def test_every_registered_eval_has_its_samples_file():
    missing = [
        (name, samples_jsonl)
        for name, samples_jsonl in registered_samples_paths()
        if not (REGISTRY_DATA / samples_jsonl).exists()
    ]

    assert missing == []
