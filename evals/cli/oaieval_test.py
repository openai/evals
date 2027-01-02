from evals.cli.oaieval import parse_completion_args, parse_extra_eval_params


def test_extra_eval_params_value_may_contain_equals():
    params = parse_extra_eval_params("instructions=Answer with A=B,count=2")

    assert params == {"instructions": "Answer with A=B", "count": 2}


def test_extra_eval_params_numbers_and_strings():
    params = parse_extra_eval_params("max_tokens=5,temperature=0.5,label=plain")

    assert params == {"max_tokens": 5, "temperature": 0.5, "label": "plain"}


def test_extra_eval_params_empty():
    assert parse_extra_eval_params("") == {}
    assert parse_extra_eval_params(None) == {}


def test_completion_args_value_may_contain_equals():
    args = parse_completion_args("api_base=https://example.test/v1?key=a=b,model=gpt-4o")

    assert args == {"api_base": "https://example.test/v1?key=a=b", "model": "gpt-4o"}


def test_completion_args_empty():
    assert parse_completion_args("") == {}
    assert parse_completion_args(None) == {}
