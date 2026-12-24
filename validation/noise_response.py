from collections.abc import Iterable, Mapping
from math import fsum
from numbers import Integral


def noise_response(selections: Iterable[str], dimensions: Mapping[str, int]) -> dict:
    """Summarize one task and noise level. Count coordinates."""
    labels = tuple(selections)
    if not labels or "Full" not in dimensions:
        raise ValueError("Expected selections and a Full dimension.")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1
           for n in dimensions.values()):
        raise ValueError("Expected positive integer parameter counts.")
    full = dimensions["Full"]
    if max(dimensions.values()) > full or not set(labels) <= dimensions.keys():
        raise ValueError("Unknown selection or inconsistent full dimension.")
    return {
        "steps": len(labels),
        "mean_update_percent_full": 100 * fsum(dimensions[k] / full for k in labels) / len(labels),
        "full_selection_percent": 100 * labels.count("Full") / len(labels),
    }
