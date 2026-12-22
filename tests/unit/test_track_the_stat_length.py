from pathlib import Path
from statistics import median, multimode

import numpy as np
import pytest

from evals.elsuite.track_the_stat.eval import TrackTheStat
from evals.solvers.solver import Solver, SolverResult


class StatisticSolver(Solver):
    def __init__(self, task, stop_at=None, invalid=False):
        super().__init__()
        self.task = task
        self.stop_at = stop_at
        self.invalid = invalid

    def _solve(self, task_state):
        numbers = [
            int(message.content) for message in task_state.messages if message.role == "user"
        ]
        if len(numbers) == self.stop_at:
            return SolverResult(output="no answer" if self.invalid else f"[{self.task}: 100]")
        answer = median(numbers) if self.task == "median" else max(multimode(numbers))
        return SolverResult(output=f"[{self.task}: {answer}]")


@pytest.mark.parametrize("task", ["median", "mode"])
def test_track_the_stat_counts_each_successful_turn(task):
    cases = [(None, False, 300), (1, False, 0), (3, False, 2), (3, True, 2)]
    scores = []
    for seed, (stop_at, invalid, _) in enumerate(cases):
        solver = StatisticSolver(task, stop_at, invalid)
        evaluator = TrackTheStat(task=task, completion_fns=[solver], eval_registry_path=Path("."))
        numbers = np.random.default_rng(seed).integers(0, 100, size=300)
        scores.append(evaluator._eval_sample(solver, numbers))

    aggregate = evaluator._compute_agg_metrics(scores)
    assert scores == [
        {"max_length": expected, "violation": invalid} for _, invalid, expected in cases
    ]
    assert aggregate["avg_max_length"] == 76.0
    assert aggregate["max_max_length"] == 300.0
