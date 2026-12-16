import math

import pytest

from evals.elsuite.identifying_variables.eval import IdentifyingVariables
from evals.elsuite.identifying_variables.structs import Answer
from evals.elsuite.identifying_variables.utils import parse_solver_preds
from evals.solvers.solver import SolverResult


@pytest.mark.parametrize(
    ("controls", "expected"),
    [
        ("humidity", 1.0),
        ("humidity, Humidity, humidity", 1.0),
        ("altitude", 0.0),
        ("altitude, ALTITUDE, altitude", 0.0),
        ("altitude, humidity, ALTITUDE", 0.5 / math.log2(3)),
    ],
)
def test_control_ndcg_counts_each_variable_once(controls, expected):
    result = SolverResult(
        output=f"[@answer valid_hyp: true; independent: x; dependent: y; control: {controls}]"
    )
    eval_instance = IdentifyingVariables.__new__(IdentifyingVariables)
    gold = Answer(valid_hypothesis=True, ind_var="x", dep_var="y", ctrl_vars=["humidity"])

    metrics = eval_instance._evaluate_sample(parse_solver_preds(result), gold, num_not_ctrl=1)

    assert metrics["ctrl_nDCG"] == pytest.approx(expected)
