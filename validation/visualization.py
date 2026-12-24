from math import isfinite

import numpy as np

from .prediction_accuracy import prediction_accuracy


def plot_validation(response, gaps, pairs):
    """Plot response[task][sigma] (%), gaps[task][step] (gap_summary),
    and an iterable of (predicted, measured) loss changes.
    """
    import matplotlib.pyplot as plt

    tasks = list(response)
    if not tasks or set(tasks) != set(gaps):
        raise ValueError("Provide the same nonempty task set for both panels.")
    sigmas = sorted(response[tasks[0]])
    steps = sorted(gaps[tasks[0]])
    if not sigmas or not steps:
        raise ValueError("Missing noise levels or measurement steps.")
    for task in tasks:
        if sorted(response[task]) != sigmas or sorted(gaps[task]) != steps:
            raise ValueError("Mismatched noise levels or measurement steps.")
        if not all(0 <= value <= 100 for value in response[task].values()):
            raise ValueError("Update sizes must be percentages.")
        for row in gaps[task].values():
            if not all(isfinite(row[k]) and row[k] >= 0 for k in
                       ("kappa", "magnitude_contribution", "direction_contribution")):
                raise ValueError("Expected finite, nonnegative discrepancy components.")

    pairs = list(pairs)
    score = prediction_accuracy(pairs)["prediction_r2_identity"]
    fig = plt.figure(figsize=(12, 3.8), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1.2, 1.2, 1))
    a = fig.add_subplot(grid[:, 0])
    b1 = fig.add_subplot(grid[0, 1])
    b2 = fig.add_subplot(grid[1, 1])
    c = fig.add_subplot(grid[:, 2])
    colors = ["#0072B2", "#E67830", "#009E89"]
    width = 0.8 / len(tasks)
    positions = np.arange(len(sigmas))
    for i, task in enumerate(tasks):
        color = colors[i % len(colors)]
        a.bar(positions + (i - (len(tasks) - 1) / 2) * width,
              [response[task][s] for s in sigmas], width, color=color,
              edgecolor="black", linewidth=0.5, label=task)
        b2.plot(steps, [gaps[task][s]["kappa"] for s in steps], marker="o",
                markersize=3, color=color)
    a.set_xticks(positions, [str(s) for s in sigmas])
    a.set(title="(a) Noise response", ylabel="Update size (% of Full)",
          xlabel="Noise multiplier")
    a.legend(frameon=False, fontsize=8)
    bottom = np.zeros(len(tasks))
    for label, color in [("Magnitude", "#FFD580"), ("Direction", "#6599B7")]:
        field = label.lower() + "_contribution"
        values = np.array([np.mean([gaps[t][s][field] for s in steps]) for t in tasks])
        b1.bar(tasks, values, bottom=bottom, color=color, label=label,
               edgecolor="black", linewidth=0.5)
        bottom += values
    b1.set(title="(b) Gradient discrepancy", ylabel="Mean κ²")
    b1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.2), ncol=2,
              frameon=False, fontsize=8)
    b2.set(xlabel="Committed updates", ylabel="κ", xticks=steps)

    x, y = np.asarray(pairs, dtype=float).T
    c.hexbin(x, y, gridsize=50, mincnt=1, cmap="Blues", bins="log")
    limits = [min(x.min(), y.min()), max(x.max(), y.max())]
    c.plot(limits, limits, "--", color="black", linewidth=0.8)
    c.set(title="(c) Update prediction", xlabel="Predicted loss change",
          ylabel="Measured loss change", aspect="equal")
    if score is not None:
        c.text(0.04, 0.96, f"R² = {score:.3f}", transform=c.transAxes, va="top")
    return fig
