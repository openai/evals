import random

from evals.elsuite.skill_acquisition import utils


def test_bootstrap_uses_the_requested_number_of_samples(monkeypatch):
    results = [{"correct": True, "question_type": "non-translation"} for _ in range(8)]
    resample_sizes = []
    real_sample = random.sample

    def counting_sample(population, k):
        resample_sizes.append(k)
        return real_sample(population, k)

    monkeypatch.setattr(utils.random, "sample", counting_sample)

    utils.get_bootstrap_accuracy_std(results, num_samples=7)

    assert len(resample_sizes) == 7
    assert set(resample_sizes) == {4}


def test_bootstrap_defaults_to_a_thousand_samples(monkeypatch):
    results = [{"correct": True, "question_type": "non-translation"} for _ in range(4)]
    calls = []
    real_sample = random.sample

    def counting_sample(population, k):
        calls.append(k)
        return real_sample(population, k)

    monkeypatch.setattr(utils.random, "sample", counting_sample)

    utils.get_bootstrap_accuracy_std(results)

    assert len(calls) == 1000
