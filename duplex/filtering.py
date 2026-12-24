from collections import Counter
from collections.abc import Sequence
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bert_score import BERTScorer

THRESHOLDS = {"rewrite": 0.89, "sentgen": 0.89, "compress": 0.91}
PROMPT_MARKERS = (
    "Task:", "Instruction:", "Input:", "Output:", "Gold Target:",
    "Proxy Output:", "Now evaluate",
)


def validity_reason(prediction: str, slm_answer: str) -> str:
    """Return the first rejection reason, or an empty string for a valid answer."""
    text = " ".join(prediction.split())
    tokens = text.split()
    if not tokens:
        return "empty_prediction"
    if any(marker in text for marker in PROMPT_MARKERS):
        return "prompt_leak"
    if len(tokens) > 64:
        return "too_long"
    reference_length = len(slm_answer.split())
    if reference_length >= 4 and not 0.25 <= len(tokens) / reference_length <= 3:
        return "length_ratio"
    counts = Counter(token.lower() for token in tokens)
    if max(counts.values()) >= 8 or (len(tokens) >= 10 and len(counts) / len(tokens) < 0.25):
        return "severe_repetition"
    return ""


def retain_indices(
    proxy_answers: Sequence[str],
    slm_answers: Sequence[str],
    *,
    task: str,
    scorer: "BERTScorer",
    batch_size: int = 16,
) -> tuple[int, ...]:
    """Return zero-based indices into the shared, ordered public inputs.

    The second sequence contains frozen DP-SLM answers.
    The scorer receives only candidates that pass the validity checks.
    """
    if task not in THRESHOLDS or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Unknown task or invalid batch size.")
    if len(proxy_answers) != len(slm_answers):
        raise ValueError("Expected one proxy and one SLM answer per input.")

    valid = [
        i for i, (prediction, target) in enumerate(zip(proxy_answers, slm_answers))
        if not validity_reason(prediction, target)
    ]
    retained = []
    for start in range(0, len(valid), batch_size):
        group = valid[start:start + batch_size]
        _, _, f1 = scorer.score(
            [" ".join(proxy_answers[i].split()) for i in group],
            [" ".join(slm_answers[i].split()) for i in group],
            batch_size=batch_size,
        )
        for i, score in zip(group, f1.detach().cpu().tolist(), strict=True):
            if not isfinite(score):
                raise ValueError("Nonfinite BERTScore F1.")
            if score >= THRESHOLDS[task]:
                retained.append(i)
    if not retained:
        raise ValueError("No input passed the fixed agreement threshold.")
    return tuple(retained)
