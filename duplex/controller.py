from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from .subspaces import Option, Support

Weights = Mapping[str, Tensor]
PublicLoss = Callable[[Weights], Tensor]


@dataclass(frozen=True)
class Selection:
    winner: Option
    shortlist: tuple[str, ...]
    predicted: dict[str, float]
    measured: dict[str, float]


def _scalar(value: Tensor) -> Tensor:
    if value.numel() != 1 or not bool(torch.isfinite(value).all()):
        raise ValueError("The public objective must return a finite scalar.")
    return value.reshape(())


def _predict(
    loss: Tensor,
    active: Support,
    weights: Weights,
    direction: Weights,
    options: tuple[Option, ...],
    eta: float,
) -> dict[str, float]:
    """Use one public gradient and one projected Hessian-vector product per option."""
    params = tuple(weights[k] for k in active)
    grads: dict[str, Tensor | None] = dict.fromkeys(active)
    if loss.requires_grad:
        grad = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        grads = dict(zip(active, grad))

    predictions = {}
    for i, option in enumerate(options):
        candidate = option.candidate
        names = candidate.names
        products = (grads[k] * direction[k] for k in names if grads[k] is not None)
        dot = sum((term.sum() for term in products), loss.new_zeros(()))
        curvature = 0.0
        if dot.requires_grad:
            # Differentiate only along the selected coordinates; d is fixed.
            hvp = torch.autograd.grad(
                dot, tuple(weights[k] for k in names),
                retain_graph=i + 1 < len(options), allow_unused=True,
            )
            terms = (h * direction[k] for k, h in zip(names, hvp) if h is not None)
            curvature = sum((term.sum() for term in terms), loss.new_zeros(())).item()
            del hvp
        delta = -eta * dot.item() + 0.5 * eta**2 * curvature
        if not isfinite(delta):
            raise ValueError("Nonfinite predicted loss change.")
        predictions[candidate.label] = delta
    return predictions


def select_subspace(
    parameters: Weights,
    options: Iterable[Option],
    direction: Weights,
    public_loss: PublicLoss,
    *,
    step_size: float,
    top_k: int = 3,
) -> Selection:
    """Refine the lowest predicted changes by measuring the same public objective.

    Pass the options returned by feasible_subspaces and one shared direction
    before step-size scaling. public_loss must be a deterministic, differentiable
    function of the supplied weights. No candidate is committed here.
    """
    options = tuple(options)
    if not options or len({o.candidate.label for o in options}) != len(options):
        raise ValueError("Expected nonempty options with unique labels.")
    if type(top_k) is not int or top_k < 1 or not isfinite(step_size) or step_size <= 0:
        raise ValueError("Expected a positive integer top_k and a positive step size.")

    required = set().union(*(o.candidate.names for o in options))
    if not required or not required <= parameters.keys() or not required <= direction.keys():
        raise ValueError("Missing parameters or shared direction coordinates.")
    active = tuple(k for k in parameters if k in required)
    d = {k: direction[k].detach() for k in active}
    weights = {k: p.detach().requires_grad_(k in required) for k, p in parameters.items()}
    for k in active:
        p, v = weights[k], d[k]
        if p.shape != v.shape or p.device != v.device or p.dtype != v.dtype:
            raise ValueError(f"Direction mismatch for {k}.")
        if not bool(torch.isfinite(v).all()):
            raise ValueError("Nonfinite update direction.")

    # A stable sort breaks exact ties by bytes and then original candidate order.
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        loss = _scalar(public_loss(weights))
        baseline = loss.item()
        predicted = _predict(loss, active, weights, d, options, step_size)
        del loss
        ranked = sorted(options, key=lambda o: (predicted[o.candidate.label], o.payload_bytes))
        shortlist = ranked[:top_k]

        measured = {}
        with torch.no_grad():
            for option in shortlist:
                trial = weights.copy()
                for k in option.candidate.names:
                    trial[k] = torch.add(weights[k], d[k], alpha=-step_size)
                delta = _scalar(public_loss(trial)).item() - baseline
                if not isfinite(delta):
                    raise ValueError("Nonfinite measured loss change.")
                measured[option.candidate.label] = delta
                del trial

    winner = min(
        (o for o in options if o.candidate.label in measured),
        key=lambda o: (measured[o.candidate.label], o.payload_bytes),
    )
    return Selection(winner, tuple(measured), predicted, measured)
