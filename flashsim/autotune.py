"""Calibrate checked simulation variants on the same design and stimulus."""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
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
    return _rank(labels, times)


def _rank(labels: Sequence[str], times: dict[str, list[float]],
          blocked: Collection[str] = ()) -> dict:
    first = labels[0]
    rounds = len(times[first])
    medians = {k: median(v) for k, v in times.items()}
    wins = {k: sum(t < ref for t, ref in zip(times[k], times[first])) for k in labels[1:]}
    eligible = [first] + [k for k, w in wins.items()
                          if k not in blocked and w * 4 >= 3 * rounds
                          and medians[k] <= 0.97 * medians[first]]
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


def _suite_inputs(expected: Mapping[str, str], weights: Mapping[str, float] | None,
                  max_slowdown: float) -> dict[str, float]:
    if not expected or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                           for k, v in expected.items()):
        raise ValueError("need named workloads with independent reference signatures")
    if (type(max_slowdown) not in (int, float) or not isfinite(max_slowdown)
            or max_slowdown < 0):
        raise ValueError("invalid per-workload slowdown limit")
    if weights is None:
        return dict.fromkeys(expected, 1.0)
    if (weights.keys() != expected.keys() or any(
            type(w) not in (int, float) or not isfinite(w) or w <= 0 for w in weights.values())):
        raise ValueError("need a positive weight for each workload")
    return dict(weights)


def select_suite(labels: Sequence[str], workloads: Mapping[str, Sequence[dict]],
                 expected: Mapping[str, str], *, weights: Mapping[str, float] | None = None,
                 max_slowdown: float = 0.02) -> dict:
    """Choose one configuration per DUT for several calibration stimuli.

    Validate each workload independently with select(). Use matching block
    numbers and case order throughout. The objective is the median of the
    weighted sums of times *within* blocks. Weights describe how many times
    a workload runs in the target mix and default to one each. A candidate
    cannot exceed the fallback median for any input by more than the given
    fraction, even if that input has a small weight. Keep test inputs out.
    """
    counts = _suite_inputs(expected, weights, max_slowdown)
    if workloads.keys() != expected.keys():
        raise ValueError("workloads must match the reference set")
    reports = {name: select(labels, workloads[name], key) for name, key in expected.items()}
    if len({r["blocks"] for r in reports.values()}) != 1:
        raise ValueError("workloads have different block counts")
    blocked: dict[str, list[str]] = {}
    for name, report in reports.items():
        medians = report["medians"]
        limit = medians[labels[0]] * (1 + max_slowdown)
        for k in labels[1:]:
            if medians[k] > limit:
                blocked.setdefault(k, []).append(name)
    times: dict[str, list[float]] = {k: [] for k in labels}
    # select() verified the same block and case sequence in every series.
    for rows in zip(*(workloads[name] for name in expected), strict=True):
        total = sum(counts[name] * row["seconds"] for name, row in zip(expected, rows))
        if not isfinite(total) or total <= 0:
            raise ValueError("invalid weighted simulation duration")
        times[rows[0]["case"]].append(total)
    return dict(**_rank(labels, times, blocked), workloads=reports, weights=counts,
                max_slowdown=max_slowdown, blocked=blocked)


def calibrate_suite(labels: Sequence[str], trial: Callable[[str, str], dict],
                    expected: Mapping[str, str], *, rounds: int,
                    weights: Mapping[str, float] | None = None,
                    max_slowdown: float = 0.02) -> dict:
    """Run trial(candidate, workload) on a balanced order for each input.

    As in calibrate(), the caller checks DUT correctness and returns a
    signature of the observed work plus elapsed seconds. Rotate the input
    order across blocks. Stop immediately on any invalid observation.
    """
    _suite_inputs(expected, weights, max_slowdown)
    labels = list(labels)
    names = list(expected)
    workloads: dict[str, list[dict]] = {k: [] for k in names}
    for block, order in enumerate(orders(labels, rounds), 1):
        start = (block - 1) % len(names)
        for name in names[start:] + names[:start]:
            for k in order:
                row = dict(trial(k, name))
                _checked_seconds(row, expected[name])
                workloads[name].append(dict(row, case=k, block=block))
    choice = select_suite(labels, workloads, expected, weights=weights, max_slowdown=max_slowdown)
    return {"labels": labels, "signatures": dict(expected), "workloads": workloads, "choice": choice}
