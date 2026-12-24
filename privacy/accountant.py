from __future__ import annotations

import importlib.metadata
import math
from numbers import Integral, Real
from typing import Iterable

DEFAULT_ORDERS = tuple([1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)))
ACCOUNTANT_NAME = "Opacus Poisson Gaussian RDP; default orders and tight conversion"


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _orders(values):
    orders = tuple(_real(value, "order") for value in values)
    if not orders or any(value <= 1 for value in orders):
        raise ValueError("RDP orders must be nonempty and greater than one")
    return orders


def _analysis():
    try:
        from opacus.accountants.analysis import rdp
    except ImportError as error:
        raise RuntimeError("This protocol requires Opacus RDP accounting; no fallback is used.") from error
    return rdp


def accountant_metadata():
    return {"name": ACCOUNTANT_NAME, "opacus_version": importlib.metadata.version("opacus"),
            "orders": list(DEFAULT_ORDERS)}


def rdp_curve(q, sigma, steps, orders=DEFAULT_ORDERS):
    q, sigma = _real(q, "q"), _real(sigma, "sigma")
    if not 0 <= q <= 1 or sigma <= 0:
        raise ValueError("q must be in [0, 1] and sigma must be positive")
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    orders = _orders(orders)
    if q == 0 or steps == 0:
        return (0.0,) * len(orders)
    values = _analysis().compute_rdp(q=q, noise_multiplier=sigma, steps=int(steps), orders=orders)
    return tuple(float(value) for value in values)


def _validate_curve(curve: Iterable[Real]) -> tuple[float, ...]:
    try:
        values = tuple(curve)
    except TypeError:
        raise ValueError("an RDP curve must be a nonempty iterable") from None
    if not values:
        raise ValueError("an RDP curve must be nonempty")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("RDP values must be nonnegative real numbers or +inf")
        try:
            value = float(value)
        except OverflowError:
            raise ValueError("RDP values must be representable real numbers") from None
        if math.isnan(value) or value < 0:
            raise ValueError("RDP values must be nonnegative real numbers or +inf")
        result.append(value)
    return tuple(result)


def compose(*rdp_curves: Iterable[Real]) -> tuple[float, ...]:
    """Add one or more RDP curves before converting to (epsilon, delta).

    All curves must have the same length and correspond to the same orders
    in the same order. Order alignment is the caller's responsibility. This
    is sequential composition, not a claim of parallel/disjoint composition.
    """
    if not rdp_curves:
        raise ValueError("compose requires at least one RDP curve")
    curves = tuple(_validate_curve(curve) for curve in rdp_curves)
    if any(len(curve) != len(curves[0]) for curve in curves):
        raise ValueError("RDP curves must have the same length and order alignment")
    result = []
    for entries in zip(*curves):
        try:
            result.append(math.fsum(entries))
        except OverflowError:
            result.append(math.inf)
    return tuple(result)


def epsilon_from_rdp(orders, curve, delta=1e-5):
    orders, curve = _orders(orders), tuple(float(value) for value in curve)
    delta = _real(delta, "delta")
    if not 0 < delta < 1 or len(orders) != len(curve):
        raise ValueError("delta must be in (0, 1), with one cost per RDP order")
    if any(math.isnan(value) or value < 0 for value in curve):
        raise ValueError("RDP costs must be nonnegative")
    if all(value == 0 for value in curve):
        return 0.0
    epsilon, _ = _analysis().get_privacy_spent(orders=orders, rdp=curve, delta=delta)
    return float(epsilon)


def client_epsilon(slm, proxy, *, delta=1e-5, orders=DEFAULT_ORDERS):
    """Compose two (sampling probability, noise multiplier, steps) tuples."""
    orders = _orders(orders)
    teacher_cost = rdp_curve(*slm, orders=orders)
    proxy_cost = rdp_curve(*proxy, orders=orders)
    return epsilon_from_rdp(orders, compose(teacher_cost, proxy_cost), delta)


def paper_budgets():
    """One run per client and setting. The two settings are alternatives."""
    slm = (0.016, 1.5, 1250)
    return {
        "strict": client_epsilon(slm, (0.008, 0.9463, 1250)),
        "wide": client_epsilon(slm, (0.008, 0.7198, 1250)),
    }
