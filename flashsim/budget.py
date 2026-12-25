"""Stop a balanced calibration when no valid suffix can change its selected label."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import inf
from statistics import median

from .autotune import _checked_seconds, _suite_inputs, orders, select_suite


def _bounds(times, missing):
    # The fixed-horizon median is monotone in every duration. Zero and
    # infinity are bounds only. Neither is passed to the calibration policy.
    return {
        k: (median(values + [0] * missing), median(values + [inf] * missing))
        for k, values in times.items()
    }


def certify(
    labels: Sequence[str],
    workloads: Mapping[str, Sequence[dict]],
    expected: Mapping[str, str],
    *,
    rounds: int,
    weights: Mapping[str, float] | None = None,
    max_slowdown: float = 0.02,
) -> dict:
    """Check a complete balanced prefix of a predeclared select_suite schedule.

    A non-None selected label holds for every valid completion of the
    fixed horizon. Bounds are sufficient, potentially conservative. This
    certifies the selection only. It cannot validate unexecuted work.
    """
    next(orders(labels, rounds))  # Check the target design too.
    report = select_suite(labels, workloads, expected, weights=weights, max_slowdown=max_slowdown)
    blocks = report["blocks"]
    missing = rounds - blocks
    if missing < 0:
        raise ValueError("more blocks than planned")
    if not missing:
        return {
            "selected": report["selected"],
            "blocks": blocks,
            "rounds": rounds,
            "reason": "complete",
        }

    inputs = {name: {k: [] for k in labels} for name in expected}
    totals = {k: [] for k in labels}
    for rows in zip(*(workloads[name] for name in expected), strict=True):
        label = rows[0]["case"]
        for name, row in zip(expected, rows):
            inputs[name][label].append(row["seconds"])
        # Keep the exact input order and arithmetic of select_suite.
        totals[label].append(
            sum(report["weights"][name] * row["seconds"] for name, row in zip(expected, rows))
        )
    lower_upper = _bounds(totals, missing)
    limits = [_bounds(series, missing) for series in inputs.values()]
    base = labels[0]
    low, high = lower_upper[base]
    possible = [base]
    certain = [base]
    for k in labels[1:]:
        wins = report["wins"][k]
        lo, hi = lower_upper[k]
        if (
            (wins + missing) * 4 >= 3 * rounds
            and lo <= 0.97 * high
            and all(b[k][0] <= b[base][1] * (1 + max_slowdown) for b in limits)
        ):
            possible.append(k)
        if (
            wins * 4 >= 3 * rounds
            and hi <= 0.97 * low
            and all(b[k][1] <= b[base][0] * (1 + max_slowdown) for b in limits)
        ):
            certain.append(k)

    selected = None
    for k in certain:
        # k must always lie within the 2% band of the fastest eligible
        # median. Every earlier possible winner must always lie outside
        # that band. The fastest eligible median is at most k's median.
        worst = lower_upper[k][1]
        earlier = possible[: possible.index(k)]
        if all(worst <= 1.02 * lower_upper[j][0] for j in possible if j != k) and all(
            lower_upper[j][0] > 1.02 * worst for j in earlier
        ):
            selected = k
            break
    return {
        "selected": selected,
        "blocks": blocks,
        "rounds": rounds,
        "reason": "certified" if selected is not None else "undecided",
        "possible": possible,
        "certain": certain,
    }


def calibrate(
    labels: Sequence[str],
    trial: Callable[[str, str], dict],
    expected: Mapping[str, str],
    *,
    rounds: int,
    weights: Mapping[str, float] | None = None,
    max_slowdown: float = 0.02,
) -> dict:
    """Run checked trials, stopping only at balanced checkpoints of at least four blocks."""
    labels = list(labels)
    expected = dict(expected)
    counts = _suite_inputs(expected, weights, max_slowdown)
    names = list(expected)
    n = len(labels)
    period = 2 * n if n % 2 else n
    workloads = {name: [] for name in names}
    for block, order in enumerate(orders(labels, rounds), 1):
        start = (block - 1) % len(names)
        for name in names[start:] + names[:start]:
            for k in order:
                row = dict(trial(k, name))
                _checked_seconds(row, expected[name])
                workloads[name].append(dict(row, case=k, block=block))
        if block >= 4 and block % period == 0:
            result = certify(
                labels,
                workloads,
                expected,
                rounds=rounds,
                weights=counts,
                max_slowdown=max_slowdown,
            )
            if result["selected"] is not None:
                return {
                    "labels": labels,
                    "signatures": expected,
                    "workloads": workloads,
                    "weights": counts,
                    "max_slowdown": max_slowdown,
                    "decision": result,
                }
    raise AssertionError("missing final checkpoint")
