from typing import Any

from sacrebleu.metrics.bleu import BLEU

import evals
import evals.metrics
from evals.api import CompletionFn
from evals.prompt.base import is_chat_prompt


def _as_reference_list(expected: Any) -> list[str]:
    """Return one sample's reference answers as a list.

    ``record_match`` unwraps a single-element list, so a sample with one
    reference answer is recorded as a string and a sample with several is
    recorded as a list.

    Args:
        expected: The ``expected`` value recorded for one match event.

    Returns:
        The sample's reference answers as a list of strings.
    """
    if isinstance(expected, (list, tuple)):
        return list(expected)
    return [expected]


def _reference_streams(references: list[list[str]]) -> list[list[str]]:
    """Transpose per-sample references into sacrebleu reference streams.

    sacrebleu expects one stream per reference index, and every stream holds
    one reference for each hypothesis. Samples with fewer reference answers
    repeat their last one so the streams line up with the hypotheses.

    Args:
        references: Reference answers for each evaluated sample.

    Returns:
        Reference streams in the shape sacrebleu's ``corpus_score`` expects.
    """
    num_streams = max(len(sample_references) for sample_references in references)
    return [
        [
            sample_references[min(index, len(sample_references) - 1)]
            for sample_references in references
        ]
        for index in range(num_streams)
    ]


class Translate(evals.Eval):
    def __init__(
        self,
        completion_fns: list[CompletionFn],
        samples_jsonl: str,
        *args,
        max_tokens: int = 500,
        num_few_shot: int = 0,
        few_shot_jsonl: str = None,
        **kwargs,
    ):
        super().__init__(completion_fns, *args, **kwargs)
        assert len(completion_fns) == 1, "Translate only supports one completion fn"
        self.max_tokens = max_tokens
        self.samples_jsonl = samples_jsonl

        self.num_few_shot = num_few_shot
        if self.num_few_shot > 0:
            assert few_shot_jsonl is not None, "few shot requires few shot sample dataset"
            self.few_shot_jsonl = few_shot_jsonl
            self.few_shot = evals.get_jsonl(self._prefix_registry_path(self.few_shot_jsonl))

        self.bleu = BLEU(effective_order=True)

    def eval_sample(self, sample: Any, *_):
        prompt = sample["input"]
        expected = sample["ideal"]
        if self.num_few_shot > 0:
            assert is_chat_prompt(sample["input"]), "few shot requires chat prompt"
            prompt = sample["input"][:-1]
            for s in self.few_shot[: self.num_few_shot]:
                prompt += s["sample"]
            prompt += sample["input"][-1:]

        if isinstance(expected, tuple):
            expected = list(expected)
        elif not isinstance(expected, list):
            expected = [expected]

        result = self.completion_fn(
            prompt=prompt,
            max_tokens=self.max_tokens,
        )
        sampled = result.get_completions()[0]

        score = None
        if expected is not None:
            score = self.bleu.sentence_score(sampled, expected).score
            evals.record.record_metrics(sacrebleu_sentence_score=score)

            match = score > 30

            if score is not None:
                evals.record.record_match(
                    match, expected=expected, sampled=sampled, sacrebleu_sentence_score=score
                )
            return match

    def run(self, recorder):
        samples = self.get_samples()
        self.eval_all_samples(recorder, samples)
        events = recorder.get_events("match")

        sampled = list(map(lambda e: e.data["sampled"], events))
        references = [_as_reference_list(e.data["expected"]) for e in events]
        sacrebleu_score = BLEU().corpus_score(sampled, _reference_streams(references)).score

        return {
            "accuracy": evals.metrics.get_accuracy(events),
            "sacrebleu_score": sacrebleu_score,
        }
