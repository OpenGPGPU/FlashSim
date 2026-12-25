from copy import deepcopy
from itertools import product
from random import Random

import pytest

from flashsim import autotune, budget


def checked(label, workload):
    return {"seconds": {"a": 100, "b": 97, "c": 95, "d": 95}[label], "signature": workload}


def test_stops_after_six_wins_and_preserves_input_order():
    calls = []

    def trial(k, name):
        calls.append((k, name))
        return checked(k, name)

    keys = {"mix": "mix", "draw": "draw"}
    report = budget.calibrate("ab", trial, keys, rounds=8)
    choice = report["decision"]
    assert choice["reason"] == "certified" and choice["selected"] == "b"
    assert choice["blocks"] == 6 and len(calls) == 24
    assert calls[:8] == [
        ("a", "mix"),
        ("b", "mix"),
        ("a", "draw"),
        ("b", "draw"),
        ("b", "draw"),
        ("a", "draw"),
        ("b", "mix"),
        ("a", "mix"),
    ]
    assert choice == budget.certify("ab", report["workloads"], keys, rounds=8)
    assert "medians" not in choice


def test_irrecoverable_losses_and_complete_schedule():
    def trial(k, name):
        return {"seconds": 1, "signature": name}

    report = budget.calibrate("ab", trial, {"x": "x"}, rounds=8)
    assert report["decision"] == {
        "selected": "a",
        "blocks": 4,
        "rounds": 8,
        "reason": "certified",
        "possible": ["a"],
        "certain": ["a"],
    }
    complete = budget.calibrate("abcd", checked, {"x": "x"}, rounds=8)
    assert complete["decision"] == {"selected": "c", "blocks": 8, "rounds": 8, "reason": "complete"}


def test_slowdown_is_checked_even_with_tiny_weight():
    for peak, label in [(102, "b"), (102.001, "a")]:

        def trial(k, name, peak=peak):
            t = (90 if name == "fast" else peak) if k == "b" else 100
            return {"seconds": t, "signature": name}

        report = budget.calibrate(
            "ab",
            trial,
            {"fast": "fast", "slow": "slow"},
            weights={"fast": 100, "slow": 1},
            rounds=8,
        )
        assert report["decision"]["selected"] == label
        assert report["decision"]["blocks"] == 6


def test_earlier_candidate_must_be_excluded_from_tie_band():
    for speed, answer in [(91.8, "b"), (91.80001, "c")]:

        def trial(k, name, speed=speed):
            return {"seconds": {"a": 100, "b": speed, "c": 90, "d": 110}[k], "signature": name}

        report = budget.calibrate("abcd", trial, {"x": "x"}, rounds=16)
        assert report["decision"]["selected"] == answer
        assert report["decision"]["blocks"] == 12


def test_exhaustive_completion_of_boundary_prefix():
    keys = {"x": "x"}
    prefix = autotune.calibrate_suite("ab", checked, keys, rounds=6)["workloads"]
    choice = budget.certify("ab", prefix, keys, rounds=8)
    assert choice["selected"] == "b"
    for suffix in product((0.001, 97, 100, 10000), repeat=4):
        tail = [
            {"case": k, "seconds": t, "block": 7 + i // 2, "signature": "x"}
            for i, (k, t) in enumerate(zip("abba", suffix))
        ]
        assert autotune.select_suite("ab", {"x": prefix["x"] + tail}, keys)["selected"] == "b"


def test_ambiguous_prefix_can_still_flip():
    keys = {"x": "x"}
    prefix = autotune.calibrate_suite("ab", checked, keys, rounds=6)["workloads"]
    prefix["x"][1]["seconds"] = 110
    assert budget.certify("ab", prefix, keys, rounds=8)["selected"] is None
    full = autotune.calibrate_suite("ab", checked, keys, rounds=8)["workloads"]
    full["x"][:12] = prefix["x"]
    assert autotune.select_suite("ab", full, keys)["selected"] == "b"
    for r in full["x"][12:]:
        if r["case"] == "b":
            r["seconds"] = 110
    assert autotune.select_suite("ab", full, keys)["selected"] == "a"


@pytest.mark.parametrize("labels,rounds", [("ab", 10), ("abc", 24), ("abcd", 16)])
def test_replay_against_fixed_horizon_selector(labels, rounds):
    rng = Random(350)
    keys = {"x": "x", "y": "y"}
    weights = {"x": 2.0, "y": 0.25}
    for _ in range(64):

        def trial(k, name):
            return {
                "seconds": rng.choice([80.5, 85, 88.1, 90, 94, 97, 100, 102, 130]),
                "signature": name,
            }

        full = autotune.calibrate_suite(labels, trial, keys, weights=weights, rounds=rounds)
        source = {name: iter(rows) for name, rows in full["workloads"].items()}
        online = budget.calibrate(
            labels,
            lambda k, name, source=source: next(source[name]),
            keys,
            rounds=rounds,
            weights=weights,
        )
        assert online["decision"]["selected"] == full["choice"]["selected"]
        for name, rows in online["workloads"].items():
            assert rows == full["workloads"][name][: len(rows)]


def test_fail_closed_on_bad_input_and_short_prefix():
    keys = {"x": "x"}
    with pytest.raises(ValueError, match="signature"):
        budget.calibrate("ab", lambda k, name: checked(k, "wrong"), keys, rounds=8)
    prefix = autotune.calibrate_suite("ab", checked, keys, rounds=6)["workloads"]
    for change in [{"block": 0}, {"seconds": float("nan")}, {"case": "c"}, {"signature": "z"}]:
        damaged = deepcopy(prefix)
        damaged["x"][0].update(change)
        with pytest.raises(ValueError):
            budget.certify("ab", damaged, keys, rounds=8)
    for bad in [prefix["x"][1:], prefix["x"][:10], prefix["x"][:4]]:
        with pytest.raises(ValueError):
            budget.certify("ab", {"x": bad}, keys, rounds=8)
    for planned in [4, 7]:
        with pytest.raises(ValueError):
            budget.certify("ab", prefix, keys, rounds=planned)
