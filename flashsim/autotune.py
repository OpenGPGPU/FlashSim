"""Calibrate checked simulation variants on the same design and stimulus."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from math import isfinite
from statistics import median


def orders(labels: Sequence[str], rounds: int) -> Iterator[list[str]]:
    """Rotate a Williams design, adding reversed rotations for odd counts."""
    n = len(labels)
    if n < 2 or any(not isinstance(s, str) or not s for s in labels) or len(set(labels)) != n:
        raise ValueError("need at least two distinct candidate names")
    period = n if n % 2 == 0 else 2 * n
    if not isinstance(rounds, int) or rounds < 4 or rounds % period:
        raise ValueError(f"use at least four blocks and a multiple of {period}")
    indices = [0] + [(i + 1) // 2 if i % 2 else n - i // 2 for i in range(1, n)]
    for r in range(rounds):
        row = [labels[(i + r) % n] for i in indices]
        yield row[::-1] if n % 2 and r % period >= n else row


def _checked_seconds(trial: dict, expected: str) -> float:
    if not isinstance(expected, str) or not expected or trial.get("signature") != expected:
        raise ValueError("changed work or observation signature")
    seconds = trial.get("seconds")
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid simulation duration")
    return seconds


def select(labels: Sequence[str], rows: Sequence[dict], expected: str) -> dict:
    """Recompute a choice from complete, ordered calibration observations.

    The first label is the fallback. A challenger needs a 3% median
    reduction and wins in at least three quarters of paired blocks.
    Within 2% of the fastest eligible median, prefer the earlier label.
    """
    if not labels or len(rows) % len(labels):
        raise ValueError("incomplete calibration")
    rounds = len(rows) // len(labels)
    times = {k: [] for k in labels}
    it = iter(rows)
    for block, order in enumerate(orders(labels, rounds), 1):
        for k in order:
            row = next(it)
            if row.get("case") != k or row.get("block") != block:
                raise ValueError("wrong calibration order")
            times[k].append(_checked_seconds(row, expected))
    first = labels[0]
    medians = {k: median(v) for k, v in times.items()}
    wins = {k: sum(t < ref for t, ref in zip(times[k], times[first])) for k in labels[1:]}
    eligible = [first] + [k for k, w in wins.items()
                          if w * 4 >= 3 * rounds and medians[k] <= 0.97 * medians[first]]
    best = min(medians[k] for k in eligible)
    selected = next(k for k in eligible if medians[k] <= 1.02 * best)
    return dict(selected=selected, medians=medians, wins=wins, blocks=rounds)


def calibrate(labels: Sequence[str], trial: Callable[[str], dict], expected: str,
              *, rounds: int) -> dict:
    """Run an application-supplied checked trial for each candidate and block.

    The callback must verify the DUT and return seconds and a deterministic
    signature of the observed work. Use an independent reference for
    expected. Pass only calibration inputs here and test the choice later.
    """
    labels = list(labels)
    rows = []
    for block, order in enumerate(orders(labels, rounds), 1):
        for label in order:
            row = dict(trial(label))
            _checked_seconds(row, expected)
            rows.append(dict(row, case=label, block=block))
    return dict(labels=labels, signature=expected, rows=rows,
                choice=select(labels, rows, expected))
