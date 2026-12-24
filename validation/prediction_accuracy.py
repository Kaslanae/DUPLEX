from collections.abc import Iterable
from math import fsum, isfinite


def prediction_accuracy(pairs: Iterable[tuple[float, float]]) -> dict:
    """Pairs are (predicted change, measured change) in the same loss units."""
    rows = [(float(x), float(y)) for x, y in pairs]
    if not rows or not all(isfinite(x) and isfinite(y) for x, y in rows):
        raise ValueError("Expected nonempty, finite prediction pairs.")
    count = len(rows)
    mean = fsum(y for _, y in rows) / count
    sse = fsum((x - y)**2 for x, y in rows)
    sst = fsum((y - mean)**2 for _, y in rows)
    matches = sum((x > 0) - (x < 0) == (y > 0) - (y < 0) for x, y in rows)
    return {
        "n": count,
        "mae": fsum(abs(x - y) for x, y in rows) / count,
        "prediction_r2_identity": 1 - sse / sst if sst else None,
        "sign_agreement_percent": 100 * matches / count,
    }
