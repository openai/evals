from unittest.mock import MagicMock, patch

import pytest

from evals.completion_fns import openai as openai_completion_fn
from evals.completion_fns.openai import OpenAIChatCompletionFn, OpenAICompletionFn
from evals.record import DummyRecorder
from evals.utils.api_utils import EVALS_THREAD_TIMEOUT


def fake_response():
    raw = MagicMock()
    raw.choices = []
    raw.model = "test-model"
    raw.usage = None
    return raw


@pytest.mark.parametrize("completion_fn_cls", [OpenAIChatCompletionFn, OpenAICompletionFn])
def test_client_is_bounded_by_the_documented_thread_timeout(completion_fn_cls):
    completion_fn = completion_fn_cls(model="test-model", api_key="sk-test")
    recorder = DummyRecorder(None)

    with (
        patch.object(openai_completion_fn, "OpenAI") as openai_cls,
        patch.object(
            openai_completion_fn,
            "openai_completion_create_retrying",
            return_value=fake_response(),
        ),
        patch.object(
            openai_completion_fn,
            "openai_chat_completion_create_retrying",
            return_value=fake_response(),
        ),
        recorder.as_default_recorder("sample"),
    ):
        completion_fn("hello")

    assert openai_cls.call_args.kwargs["timeout"] == EVALS_THREAD_TIMEOUT
