from collections.abc import Callable, Iterable
from dataclasses import dataclass

from torch import nn

Support = tuple[str, ...]
ByteCost = Callable[[Support], int]


@dataclass(frozen=True)
class Subspace:
    label: str
    names: Support


@dataclass(frozen=True)
class Option:
    candidate: Subspace
    cumulative_support: Support
    payload_bytes: int


def gpt2_candidates(model: nn.Module) -> tuple[Subspace, ...]:
    """f_n freezes the first n blocks. Full also includes the embeddings."""
    transformer = getattr(model, "transformer", None)
    if not hasattr(transformer, "h") or not hasattr(transformer, "ln_f"):
        raise ValueError("Expected GPT-2 blocks and a final layer norm.")

    # named_parameters lists a tied input/output embedding.
    names = tuple(dict(model.named_parameters()))
    blocks = len(transformer.h)
    candidates = []
    for n in range(1, blocks):
        prefixes = tuple(f"transformer.h.{i}." for i in range(n, blocks)) + ("transformer.ln_f.",)
        support = tuple(k for k in names if k.startswith(prefixes))
        candidates.append(Subspace(f"f{n}", support))
    candidates.append(Subspace("Full", names))
    return tuple(candidates)


def feasible_subspaces(
    parameter_names: Iterable[str],
    candidates: Iterable[Subspace],
    cumulative_support: Iterable[str],
    budget_bytes: int,
    payload_size: ByteCost,
) -> tuple[Option, ...]:
    """Keep A if Comm(U ∪ A) fits. Preserve model order and candidate order."""
    if type(budget_bytes) is not int or budget_bytes < 0:
        raise ValueError("Expected a nonnegative integer budget in bytes.")
    order = tuple(parameter_names)
    known = set(order)
    old = set(cumulative_support)
    if len(order) != len(known) or not old <= known:
        raise ValueError("Invalid parameter layout or cumulative support.")

    def cost(support: Support) -> int:
        size = payload_size(support)
        if type(size) is not int or size < 0:
            raise ValueError("Invalid serialized byte count.")
        return size

    previous = cost(tuple(k for k in order if k in old))
    if previous > budget_bytes:
        raise ValueError("The existing support already exceeds the budget.")

    options = []
    labels = set()
    for candidate in candidates:
        names = set(candidate.names)
        if not names or len(names) != len(candidate.names) or not names <= known:
            raise ValueError("Each candidate needs distinct, known parameters.")
        if candidate.label in labels:
            raise ValueError("Duplicate subspace label.")
        labels.add(candidate.label)
        union = old | names
        support = tuple(k for k in order if k in union)
        size = cost(support)
        if size < max(previous, cost(tuple(k for k in order if k in names))):
            raise ValueError("The byte cost must be monotone under union.")
        if size <= budget_bytes:
            options.append(Option(candidate, support, size))
    return tuple(options)
