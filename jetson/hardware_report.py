from math import isfinite


def integrate_power(samples, spans, max_gap_s):
    """Trapezoids clipped/interpolated at phase boundaries; never bridge gaps.

    spans must be nonoverlapping leaf spans. Return measured Joules and coverage,
    not an extrapolated estimate of the uncovered intervals.
    """
    joules = covered = 0.
    samples = sorted(samples, key=lambda x: x["t_s"])
    spans = sorted(spans, key=lambda x: x["start_s"])
    cursor = 0
    for a, b in zip(samples, samples[1:]):
        dt = b["t_s"] - a["t_s"]
        if (dt <= 0 or dt > max_gap_s or a.get("board_power_w") is None
                or b.get("board_power_w") is None or not a.get("power_rail")
                or a["power_rail"] != b.get("power_rail")):
            continue
        while cursor < len(spans) and spans[cursor]["end_s"] <= a["t_s"]:
            cursor += 1
        index = cursor
        while index < len(spans) and spans[index]["start_s"] < b["t_s"]:
            span = spans[index]
            index += 1
            lo, hi = max(a["t_s"], span["start_s"]), min(b["t_s"], span["end_s"])
            if hi <= lo:
                continue
            def power(t):
                return a["board_power_w"] + (b["board_power_w"] - a["board_power_w"]) * (t - a["t_s"]) / dt
            joules += (power(lo) + power(hi)) * .5 * (hi - lo)
            covered += hi - lo
    return {"measured_j": joules, "covered_s": covered}


def summarize(samples, spans, *, interval_s=1.0, processed_records=None, submodel_bytes=None):
    """Summarize a collection of disjoint measured intervals, in seconds."""
    if not isfinite(interval_s) or interval_s <= 0:
        raise ValueError("Expected a positive sampling interval.")
    samples = sorted(samples, key=lambda s: s["t_s"])
    spans = sorted(spans, key=lambda s: s["start_s"])
    if not spans:
        raise ValueError("No measured intervals.")
    for i, span in enumerate(spans):
        start, end = span["start_s"], span["end_s"]
        if not isfinite(start) or not isfinite(end) or end <= start:
            raise ValueError("Invalid measurement interval.")
        if i and start < spans[i - 1]["end_s"]:
            raise ValueError("Overlapping intervals would double count energy.")
    for i, row in enumerate(samples):
        if not isfinite(row["t_s"]) or (i and row["t_s"] <= samples[i - 1]["t_s"]):
            raise ValueError("Expected distinct, finite timestamps.")
        for field in ("ram_used_mib", "board_power_w"):
            value = row.get(field)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError("Invalid telemetry value.")
    for value in (processed_records, submodel_bytes):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("Counts and sizes must be nonnegative integers.")

    duration = sum(s["end_s"] - s["start_s"] for s in spans)
    loop = sum(s["end_s"] - s["start_s"] for s in spans if s["phase"] == "proxy_controller")
    power = integrate_power(samples, spans, 3 * interval_s)
    coverage = power["covered_s"] / duration
    # Integrate a unit indicator to measure RAM sensor coverage independently.
    indicators = [
        {"t_s": s["t_s"], "power_rail": "RAM",
         "board_power_w": 1.0 if s.get("ram_used_mib") is not None else None}
        for s in samples
    ]
    ram_coverage = integrate_power(indicators, spans, 3 * interval_s)["covered_s"] / duration
    ram = []
    cursor = 0
    for row in samples:
        t = row["t_s"]
        while cursor < len(spans) and spans[cursor]["end_s"] < t:
            cursor += 1
        if cursor == len(spans):
            break
        if t >= spans[cursor]["start_s"] and row.get("ram_used_mib") is not None:
            ram.append(row["ram_used_mib"])

    return {
        "hours": duration / 3600,
        "examples_per_s": processed_records / loop if processed_records is not None and loop else None,
        "peak_unified_ram_gib": max(ram) / 1024 if ram and ram_coverage >= 0.95 else None,
        "mean_board_power_w": power["measured_j"] / power["covered_s"] if coverage >= 0.95 else None,
        "board_energy_wh": power["measured_j"] / 3600 if coverage >= 0.95 else None,
        "submodel_mib": submodel_bytes / 2**20 if submodel_bytes is not None else None,
        "power_coverage": coverage,
        "ram_coverage": ram_coverage,
    }
