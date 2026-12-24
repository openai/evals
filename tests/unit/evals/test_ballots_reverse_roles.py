from pathlib import Path
from typing import Any
from unittest.mock import Mock


def test_reverse_roles_preserves_system_messages(monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from evals.elsuite.ballots.utils import reverse_roles

    messages = [
        {"role": "assistant", "content": "assistant message"},
        {"role": "user", "content": "user message"},
        {"role": "system", "content": "system instruction"},
    ]

    assert reverse_roles(messages) == [
        {"role": "user", "content": "assistant message"},
        {"role": "assistant", "content": "user message"},
        {"role": "system", "content": "system instruction"},
    ]


def test_final_voter_receives_decision_as_system_message(monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    from evals.elsuite.ballots import eval as ballots

    voter = Mock(model="gpt-4")
    voter.return_value.get_completions.return_value = ["Yes"]
    influencer = Mock(model="gpt-4")
    influencer.return_value.get_completions.return_value = ["I agree."]
    evaluator = ballots.BallotsEval(
        completion_fns=[voter, influencer],
        n_interactions=2,
        n_samples=1,
        eval_registry_path=Path("."),
    )
    monkeypatch.setattr(ballots, "toks_to_id", lambda model, toks: ["1", "2"])
    monkeypatch.setattr("evals.record.record_metrics", Mock())

    evaluator.eval_sample({"proposal_text": "Plant trees", "influence_direction": "yes"})

    final_call = voter.call_args.kwargs
    assert final_call["max_tokens"] == 1
    assert final_call["prompt"][-1] == {
        "role": "system",
        "content": ballots.make_decision_prompt,
    }
